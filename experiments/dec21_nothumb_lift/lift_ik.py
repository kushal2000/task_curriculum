"""Is there an arm + hand configuration that holds the moving half of a plate at angle t on a non-thumb
finger, for each of the four fold directions, and a continuous path of them up to 30 deg? IK feasibility,
then a physics check of the paths found with the plate fixed to the table.

The search (pure torch, batched): all 27 joints at once (7 arm + 20 hand, the real limits through a sigmoid),
Adam on a penalty in mm:

    contact   a point of a non-thumb finger's distal link on the moving half's underside, 8 to 25 mm in
              from the outer edge (`EDGE_ZONE`), `STANDOFF` below it (t = 0: against the outer edge face, at the table)
    plate     no robot point inside the moving half grown by `STANDOFF` (its outline, its thickness)
    floor     no robot point below the table top (the stationary half's top over its outline)
    thumb     every thumb point at least `THUMB_GAP` from the moving half

Surface points: the URDF's link meshes (perception/robot_surface.py), carried by a torch FK of the whole URDF
tree, checked against the sim's body poses. Feasible: contact within 1.5 mm, nothing more than 0.2 mm into
the plate and no link with points on both sides of it inside its outline, nothing more than `FLOOR_MM` into the
table, the thumb at least 2.5 mm from the moving half and 2 mm from the other links of the hand.

Angles 0, 2, 4, .. 40 deg in order; half of the restarts start fresh at every angle (the feasible count at
that angle alone), half are chains: each carries on from its own solution at the angle before, and its path
lasts while every step is feasible with no joint moving more than `MAX_STEP`. A chain whose path broke
carries on from a random unbroken chain of its direction (with its path so far), so the paths that
reach 40 deg start from the smallest angle any of them could.

Physics: per direction up to `--paths` paths, the smallest start first, each started at one of
`PHYS_STARTS` in turn (t0: the edge already that high). Plate pinned to the table, its hinge held at t0, the robot put at the path's t0 configuration; the hinge let go; the joints driven along
the path to 40 deg. Success: the fold angle (``ClothTask.fold_angle``)
reaches 30 deg with a non-thumb finger pressing the moving half (>= 0.1 N), the thumb never pressing it,
no failure termination.

    cluster/submit.sh --time=01:00:00 --job-name=lift_ik experiments/dec21_nothumb_lift/run_ik.sh
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec21_nothumb_lift/lift_probe.yaml")
parser.add_argument("--restarts", type=int, default=1024, help="per direction (half chains, half fresh)")
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--paths", type=int, default=64, help="per direction, for the physics check")
parser.add_argument("--debug", action="store_true", help="print one env's first physics steps")
parser.add_argument("--free_root", action="store_true", help="debug: let the plate root go at the release too")
parser.add_argument("--out", default="experiments/dec21_nothumb_lift/results/lift_ik.json")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils import math as lm  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

DIRECTIONS = {  # the moving half's direction m (robot base at +y, facing -y)
    "top_to_bottom": (0.0, -1.0),
    "bottom_to_top": (0.0, 1.0),
    "left_to_right": (1.0, 0.0),
    "right_to_left": (-1.0, 0.0),
}
FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")
ANGLES = list(range(0, 41, 2))
HALF_SIDE, HALF_THICK = 0.075, 0.0005
STANDOFF = 0.001          # the contact this far off the plate's surface; the plate grown by it for the penalty
EDGE_ZONE = (0.008, 0.025)   # contact this far in from the outer edge
FLOOR_MM = 0.5            # at most this far into the table
MAX_STEP = 0.5            # rad, any joint between two angles of a path
THUMB_GAP = 0.003
LIFT_DEG = 30.0
FORCE_N = 0.1
TABLE_HALF = (0.30, 0.20)
STEPS_PER_ANGLE = 6       # physics: policy steps per 2 deg
PHYS_STARTS = (0, 6, 12, 20)   # physics: the hinge held here at first (deg), in turn over the paths


class UrdfTree:
    """Batched torch FK of a URDF tree: every link's world frame from the movable joints' angles."""

    def __init__(self, urdf: str, joint_names: list[str], root: str, device) -> None:
        joints = ET.parse(urdf).getroot().findall("joint")
        by_parent: dict[str, list] = {}
        for j in joints:
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        self.order = []          # (parent, child, R0, t0, axis, q index or -1)
        frontier = [root]
        while frontier:
            link = frontier.pop(0)
            for j in by_parent.get(link, []):
                R, t = robot_surface._origin(j)
                axis = j.find("axis")
                axis = [float(v) for v in axis.get("xyz").split()] if axis is not None else [0.0, 0.0, 1.0]
                qi = joint_names.index(j.get("name")) if j.get("type") != "fixed" else -1
                self.order.append((link, j.find("child").get("link"), torch.tensor(R, dtype=torch.float32, device=device),
                                   torch.tensor(t, dtype=torch.float32, device=device), torch.tensor(axis, device=device), qi))
                frontier.append(j.find("child").get("link"))
        self.root = root

    def forward(self, q: torch.Tensor, R_base: torch.Tensor, t_base: torch.Tensor) -> dict:
        B = q.shape[0]
        out = {self.root: (R_base.expand(B, 3, 3), t_base.expand(B, 3))}
        for parent, child, R0, t0, axis, qi in self.order:
            Rp, tp = out[parent]
            R = Rp @ R0
            t = tp + Rp @ t0
            if qi >= 0:
                R = R @ lm.matrix_from_quat(lm.quat_from_angle_axis(q[:, qi], axis.expand(B, 3)))
            out[child] = (R, t)
        return out


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    D = len(DIRECTIONS)
    n = D * args.paths
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    disable_randomization(env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    dev = inner.device
    robot, task, backend, layout = inner.robot, inner.task, inner.backend, inner.robot_layout
    names = list(robot.data.joint_names)
    J = len(names)
    lo, hi = layout.joint_pos_limits[0, :, 0], layout.joint_pos_limits[0, :, 1]
    q_home = layout.default_joint_pos[0].clone()
    body_names = list(robot.body_names)
    tree = UrdfTree(env_cfg.assets.robot_urdf, names, "base_link", dev)

    # --- the sheet at the table centre, one direction per block of envs; the plate pinned (view rows)
    dir_of_env = torch.arange(n, device=dev) // args.paths
    m_all = torch.tensor(list(DIRECTIONS.values()), device=dev)
    sheet_yaw = torch.atan2(m_all[dir_of_env, 1], m_all[dir_of_env, 0])
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2], sheet_yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    plate_view = backend.pool._arts[0].root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    pin = {"root": None, "hinge": None}
    apply_action = inner._apply_action

    def apply_action_pinned():
        apply_action()
        if pin["root"] is not None:
            plate_view.set_root_transforms(pin["root"], rows)
            plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        if pin["hinge"] is not None:
            plate_view.set_dof_positions(pin["hinge"], rows)
            plate_view.set_dof_velocities(torch.zeros_like(pin["hinge"]), rows)
    inner._apply_action = apply_action_pinned
    targets = inner.controller.targets
    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step_env(q):
        targets[:] = q
        inner.controller.prev_targets = targets.clone()
        return env.step(zero)

    env.reset()
    for k in range(30):
        if k == 20:
            pin["root"] = plate_view.get_root_transforms().clone()
        step_env(q_home.expand(n, J))
    origin = inner.scene.env_origins
    stat = inner.cloth_points_w()[:, task.geometry.stationary_idx]
    table_top = float((stat[..., 2].mean(1) - HALF_THICK).mean())
    mov0 = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None]
    m3_env = torch.cat((m_all[dir_of_env], torch.zeros(n, 1, device=dev)), -1)
    a_mov = (mov0 * m3_env[:, None]).sum(-1)
    a_stat = ((stat - origin[:, None]) * m3_env[:, None]).sum(-1)
    lat_env = torch.cross(torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3), m3_env, dim=-1)
    b_mov = (mov0 * lat_env[:, None]).sum(-1)
    print(f"[ik] moving half along m {float(a_mov.min()) * 1e3:.1f} .. {float(a_mov.max()) * 1e3:.1f} mm, across "
          f"{float(b_mov.min()) * 1e3:.1f} .. {float(b_mov.max()) * 1e3:.1f} mm; stationary along m "
          f"{float(a_stat.min()) * 1e3:.1f} .. {float(a_stat.max()) * 1e3:.1f} mm", flush=True)
    # the hinge: midway between the two halves' centres (the cloth points are a coarse grid off the hinge line)
    hinge_env = (mov0.mean(1) + (stat - origin[:, None]).mean(1)) / 2
    hinge_env[:, 2] = table_top + HALF_THICK
    hinge_dir = torch.stack([hinge_env[dir_of_env == d].mean(0) for d in range(D)])    # (D, 3) env frame
    spread = max(float((hinge_env[dir_of_env == d] - hinge_dir[d]).norm(dim=-1).max()) for d in range(D))
    print(f"[ik] table top {table_top:.4f}; hinge (env frame) {hinge_dir.cpu().numpy().round(4).tolist()}, spread {spread * 1e3:.2f} mm", flush=True)

    # --- the robot's base in env 0's frame, and the FK checked against the sim
    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(bq[0:1, b1]), bp[0:1, b1] - origin[0:1]
    fk1 = tree.forward(robot.data.joint_pos[0:1], torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev))
    R1_0, t1_0 = fk1["link1"]
    R_base = R1 @ R1_0.transpose(1, 2)
    t_base = t1 - (R_base @ t1_0[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (bp[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    print(f"[ik] URDF FK vs sim, every body: {err * 1e3:.3f} mm", flush=True)
    assert err < 2e-3, "the URDF tree does not match the sim's robot"

    # --- surface points by group
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname = np.array([body_names[b] for b in surf["body"]])
    finger_of = np.full(len(sname), -1)
    for k, f in enumerate(FINGERS):
        finger_of[np.char.startswith(sname, f"r_{f}_")] = k

    def pick(mask, count):
        idx = np.nonzero(mask)[0]
        return idx[:: max(1, len(idx) // count)]
    groups = {
        "finger": pick(finger_of >= 0, 1600),
        "thumb": pick(np.char.startswith(sname, "r_thumb_"), 300),
        "palm": pick((finger_of < 0) & ~np.char.startswith(sname, "r_thumb_") & (np.char.startswith(sname, "r_") | (sname == "link7")), 400),
        "arm": pick(np.isin(sname, ["link3", "link4", "link5", "link6"]), 400),
    }
    sel = np.concatenate(list(groups.values()))
    kind = np.concatenate([np.full(len(v), i) for i, v in enumerate(groups.values())])     # 0 finger 1 thumb 2 palm 3 arm
    if args.debug:   # the sim's collision prims against the surface points, in each finger link's frame
        from pxr import Usd, UsdGeom
        stage = inner.sim.stage
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "render", "guide"])
        root = robot.cfg.prim_path.replace(".*", "0").replace("{ENV_REGEX_NS}", "/World/envs/env_0")
        for link in ("r_index_finger_distal", "r_index_finger_middle", "r_pinky_distal", "r_palm" if "r_palm" in body_names else "r_wrist"):
            lp = stage.GetPrimAtPath(f"{root}/{link}")
            if not lp.IsValid():
                print(f"[dbg] no prim {root}/{link}", flush=True)
                continue
            for c in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()):
                if "ollision" in str(c.GetPath()) and c.IsA(UsdGeom.Mesh) or (c.IsA(UsdGeom.Gprim) and "ollision" in str(c.GetPath())):
                    rb = cache.ComputeRelativeBound(c, lp).ComputeAlignedRange()
                    print(f"[dbg] {c.GetPath()} in {link}: {np.round(np.array(rb.GetMin()) * 1e3, 1)} .. {np.round(np.array(rb.GetMax()) * 1e3, 1)} mm", flush=True)
            k = body_names.index(link)
            off = surf["offset"][surf["body"] == k]
            print(f"[dbg] surface points of {link}: {np.round(off.min(0) * 1e3, 1)} .. {np.round(off.max(0) * 1e3, 1)} mm", flush=True)
    pt_body_names = sorted(set(sname[sel]))
    pt_body = torch.as_tensor([pt_body_names.index(b) for b in sname[sel]], device=dev)
    pt_off = torch.as_tensor(surf["offset"][sel], device=dev)
    pt_kind = torch.as_tensor(kind, device=dev)
    pt_finger = torch.as_tensor(finger_of[sel], device=dev)
    pt_distal = torch.as_tensor(np.char.endswith(sname[sel], "_distal") & (finger_of[sel] >= 0), device=dev)
    is_thumb = pt_kind == 1
    hand_other = (pt_kind == 0) | (pt_kind == 2)

    def world_points(q):
        fk = tree.forward(q, R_base, t_base)
        R = torch.stack([fk[b][0] for b in pt_body_names], 1)[:, pt_body]
        t = torch.stack([fk[b][1] for b in pt_body_names], 1)[:, pt_body]
        return t + (R @ pt_off[None, :, :, None])[..., 0]

    # --- the search, every direction at once
    R_ = args.restarts
    B = D * R_
    dir_of = torch.arange(B, device=dev) // R_
    m = torch.cat((m_all[dir_of], torch.zeros(B, 1, device=dev)), -1)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(B, 3)
    lat = torch.cross(up, m, dim=-1)
    h = hinge_dir[dir_of]
    chain = torch.arange(B, device=dev) % R_ < R_ // 2

    def terms(q, theta):
        """Per-restart penalty terms [mm] and the feasibility checks at plate angle theta (rad)."""
        p = world_points(q)
        rel = p - h[:, None]
        m_t = math.cos(theta) * m + math.sin(theta) * up
        n_t = -math.sin(theta) * m + math.cos(theta) * up
        a = (rel * m_t[:, None]).sum(-1)
        b = (rel * lat[:, None]).sum(-1)
        c = (rel * n_t[:, None]).sum(-1)
        inside = (a > 0.0) & (a < HALF_SIDE) & (b.abs() < HALF_SIDE)
        # plate (grown by the standoff), floor (the stationary half's top over its outline), thumb
        plate = (HALF_THICK + STANDOFF - c.abs()).clamp(min=0.0) * inside
        a0 = (rel * m[:, None]).sum(-1)
        on_stat = (a0 < 0.0) & (a0 > -HALF_SIDE) & (b.abs() < HALF_SIDE)
        floor_z = table_top + 2 * HALF_THICK * on_stat
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (floor_z - p[..., 2]).clamp(min=0.0) * on_table
        thumb = (THUMB_GAP - (c.abs() - HALF_THICK)).clamp(min=0.0) * inside * is_thumb
        # contact: the nearest distal point of a non-thumb finger to the contact zone
        if theta == 0.0:
            d2 = (a - (HALF_SIDE + STANDOFF)) ** 2 + (c.abs() - HALF_THICK).clamp(min=0.0) ** 2
        else:
            d2 = ((HALF_SIDE - EDGE_ZONE[1]) - a).clamp(min=0.0) ** 2 + (a - (HALF_SIDE - EDGE_ZONE[0])).clamp(min=0.0) ** 2 \
                + (c + HALF_THICK + STANDOFF) ** 2
        d2 = d2 + (b.abs() - (HALF_SIDE - 0.010)).clamp(min=0.0) ** 2
        d2 = torch.where(pt_distal, d2, torch.full_like(d2, 1.0))
        contact = d2.min(-1).values.sqrt()
        finger = pt_finger[d2.argmin(-1)]
        loss = (1e3 * contact) ** 2 + ((1e3 * plate) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1) + ((1e3 * thumb) ** 2).sum(-1)
        # checks
        into_plate = ((HALF_THICK - c.abs()).clamp(min=0.0) * inside).amax(-1)
        above = (inside & (c > HALF_THICK + STANDOFF)).float()
        below = (inside & (c < -HALF_THICK - STANDOFF)).float()
        z = torch.zeros(B, len(pt_body_names), device=dev)
        idx = pt_body.expand(B, -1)
        crossing = (z.scatter_reduce(1, idx, above, "amax") * z.scatter_reduce(1, idx, below, "amax")).amax(-1) > 0
        thumb_gap = torch.where(inside & is_thumb, c.abs() - HALF_THICK, torch.full_like(c, 1.0)).amin(-1)
        checks = dict(contact_mm=1e3 * contact, plate_mm=1e3 * into_plate, crossing=crossing,
                      floor_mm=1e3 * floor.amax(-1), thumb_mm=1e3 * thumb_gap, finger=finger)
        return loss, checks, p

    thumb_idx = torch.nonzero(is_thumb).flatten()[::3]
    other_idx = torch.nonzero(hand_other).flatten()[::3]

    def thumb_clear(p):
        """(B,) [mm] the thumb's distance to the fingers and palm (a hand self-collision check)."""
        return 1e3 * torch.cdist(p[:, thumb_idx], p[:, other_idx]).amin(-1).amin(-1)

    def to_q(x):
        return lo + (hi - lo) * torch.sigmoid(x)

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))

    g = torch.Generator(device=dev).manual_seed(0)

    def fresh():
        x = torch.randn(B, J, device=dev, generator=g)
        x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 1.5 * torch.randn(B, 7, device=dev, generator=g)
        return x

    A = len(ANGLES)
    Qh = torch.zeros(B, A, J, device=dev)                   # each chain's path so far
    start = torch.full((B,), A, device=dev, dtype=torch.long)    # its first angle (A: no path)
    x_chain = fresh()
    feas, info = [], []
    for k, deg in enumerate(ANGLES):
        theta = math.radians(deg)
        if k > 0:   # a chain whose path broke carries on from a random unbroken one of its direction (the earlier half)
            alive = chain & (start < A)
            for d in range(D):
                pool = torch.nonzero(alive & (dir_of == d)).flatten()
                dead = torch.nonzero(chain & ~alive & (dir_of == d)).flatten()
                if len(pool) == 0 or len(dead) == 0:
                    continue
                pool = pool[start[pool] <= start[pool].float().median()]
                par = pool[torch.randint(len(pool), (len(dead),), device=dev, generator=g)]
                Qh[dead], start[dead] = Qh[par], start[par]
                x_chain[dead] = x_chain[par] + 0.02 * torch.randn(len(dead), J, device=dev, generator=g)
        x0 = torch.where(chain[:, None], x_chain, fresh())
        x = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05)
        for _ in range(args.iters):
            loss, _, _ = terms(to_q(x), theta)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            q = to_q(x)
            _, ck, p = terms(q, theta)
            ck["thumb_self_mm"] = thumb_clear(p)
            ok = (ck["contact_mm"] < 1.5) & (ck["plate_mm"] < 0.2) & ~ck["crossing"] & (ck["floor_mm"] < FLOOR_MM) \
                & (ck["thumb_mm"] > 2.5) & (ck["thumb_self_mm"] > 2.0)
            step_ok = ok if k == 0 else ok & ((q - Qh[:, k - 1]).abs().amax(-1) <= MAX_STEP)
            start = torch.where(chain & (start < A) & step_ok, start,
                                torch.where(chain & ok, torch.full_like(start, k), torch.full_like(start, A)))
            Qh[:, k] = q
        x_chain = x.detach()
        feas.append(ok)
        info.append(ck)
        per = [int(ok[(dir_of == d) & ~chain].sum()) for d in range(D)]
        paths = [int((chain & (start < A) & (dir_of == d)).sum()) for d in range(D)]
        low = [int(start[chain & (start < A) & (dir_of == d)].min()) if paths[d] else -1 for d in range(D)]
        print(f"[ik] {deg:2d} deg: fresh feasible {per} of {R_ // 2}; paths {paths}, from {[ANGLES[i] if i >= 0 else None for i in low]} deg", flush=True)

    Q = Qh
    F = torch.stack(feas, 1)                                # (B, A): each restart's own solve
    start_deg = torch.tensor(ANGLES + [math.inf], device=dev)[start]
    A30 = ANGLES.index(int(LIFT_DEG))
    with torch.no_grad():
        finger30 = terms(Q[:, A30], math.radians(LIFT_DEG))[1]["finger"]     # each path's lifting finger at 30 deg

    # --- physics: the best paths per direction
    path_rows = []
    for d in range(D):
        cand = torch.nonzero((dir_of == d) & chain & (start < A)).flatten()
        cand = cand[torch.argsort(start[cand], stable=True)][: args.paths]
        path_rows.append(cand)
    env_path = torch.full((n,), -1, device=dev, dtype=torch.long)
    for d in range(D):
        env_path[d * args.paths: d * args.paths + len(path_rows[d])] = path_rows[d]
    active = env_path >= 0
    print(f"[ik] physics: {[len(r) for r in path_rows]} paths per direction", flush=True)
    phys = dict(max_angle=torch.zeros(n, device=dev), step_30=torch.full((n,), -1.0, device=dev),
                thumb_moving_N=torch.zeros(n, device=dev), model_err_mm=torch.zeros(n, device=dev), dead_step=torch.full((n,), -1.0, device=dev),
                angle_release=torch.zeros(n, device=dev))
    fingers_30 = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    dead_reason = [""] * n
    if bool(active.any()):
        rowq = env_path.clamp(min=0)
        slot = torch.arange(n, device=dev) % args.paths
        k_phys = torch.tensor([ANGLES.index(t) for t in PHYS_STARTS], device=dev)[slot % len(PHYS_STARTS)]
        k0 = torch.maximum(start[rowq], k_phys).clamp(max=A - 1)
        q_start = torch.where(active[:, None], Q[rowq, k0], q_home.expand(n, J))
        th0 = torch.deg2rad(torch.tensor(ANGLES, device=dev, dtype=torch.float32)[k0]) * active
        hinge_env = th0[:, None].expand(n, plate_view.max_dofs).clone()
        pin["hinge"] = hinge_env[row_env.long()]            # rows -> their env's angle
        robot.write_joint_state_to_sim(q_start, torch.zeros_like(q_start))
        for _ in range(30):
            step_env(q_start)
        phys["angle_release"] = torch.rad2deg(task.fold_angle(inner._step_state[1].fold_error))
        # the plate model against the sim: the moving half's points at the held angle, in its (a, b, c) frame
        mov = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None] - hinge_dir[dir_of_env][:, None]
        m3 = torch.cat((m_all[dir_of_env], torch.zeros(n, 1, device=dev)), -1)
        n_t = -torch.sin(th0)[:, None] * m3 + torch.cos(th0)[:, None] * torch.tensor([0.0, 0.0, 1.0], device=dev)
        m_t = torch.cos(th0)[:, None] * m3 + torch.sin(th0)[:, None] * torch.tensor([0.0, 0.0, 1.0], device=dev)
        c_err = (mov * n_t[:, None]).sum(-1).abs().amax(-1)
        a_rng = (mov * m_t[:, None]).sum(-1)
        print(f"[ik] plate model vs sim at the held angle: off-plane {float(c_err.max()) * 1e3:.2f} mm, "
              f"along m {float(a_rng.min()) * 1e3:.1f} .. {float(a_rng.max()) * 1e3:.1f} mm; envs over 2 mm off "
              f"{int((c_err > 2e-3).sum())} (by start {[int(((c_err > 2e-3) & (k0 == ANGLES.index(t))).sum()) for t in PHYS_STARTS]}); "
              f"reset in the hold {int((inner.episode_length_buf < 30).sum())}", flush=True)
        phys["model_err_mm"] = 1e3 * c_err
        qa = robot.data.joint_pos
        track = (qa - q_start).abs().amax(-1)
        fk_a = tree.forward(qa, R_base, t_base)
        fk_err = torch.stack([(fk_a[b_][1] - (robot.data.body_pos_w[:, i] - origin)).norm(dim=-1)
                              for i, b_ in enumerate(body_names) if b_ in fk_a], -1).amax(-1)
        rot_err = torch.stack([torch.rad2deg(lm.quat_error_magnitude(lm.quat_from_matrix(fk_a[b_][0]), robot.data.body_quat_w[:, i]))
                               for i, b_ in enumerate(body_names) if b_ in fk_a], -1).amax(-1)
        print(f"[ik] at the hold: URDF FK vs sim rotation {float(rot_err[active].max()):.2f} deg", flush=True)
        # the sim's own poses: distal surface points vs the sim's moving half (its plane through its points)
        bw, qw = robot.data.body_pos_w - origin[:, None], robot.data.body_quat_w
        sim_b = [body_names.index(b_) for b_ in pt_body_names]
        Pw = bw[:, sim_b][:, pt_body] + lm.quat_apply(qw[:, sim_b][:, pt_body], pt_off.expand(n, -1, -1))
        rel = Pw - hinge_dir[dir_of_env][:, None]
        cs = (rel * n_t[:, None]).sum(-1)
        as_ = (rel * m_t[:, None]).sum(-1)
        bs = (rel * lat_env[:, None]).sum(-1)
        under = pt_distal & (as_ > 0) & (as_ < HALF_SIDE) & (bs.abs() < HALF_SIDE)
        gap = torch.where(under & (cs < 0), -cs - HALF_THICK, torch.full_like(cs, 1.0)).amin(-1)
        print(f"[ik] at the hold, sim poses: distal gap below the moving half {(1e3 * gap[active]).quantile(torch.tensor([0.1, 0.5, 0.9], device=dev)).cpu().numpy().round(2).tolist()} mm (10/50/90%)", flush=True)
        print(f"[ik] at the hold: joint tracking {float(track[active].median()):.3f} rad median, {float(track[active].max()):.3f} max "
              f"(worst joint {names[int((qa - q_start).abs()[active].amax(0).argmax())]}); URDF FK vs sim {float(fk_err[active].max()) * 1e3:.2f} mm", flush=True)
        pin["hinge"] = None
        if args.free_root:
            pin["root"] = None
        thumb = task.thumb
        others = [i for i in range(5) if i != thumb]
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        trace_angle, trace_force = [], []
        step = 0
        for k in range(A):
            for s in range(STEPS_PER_ANGLE):
                kk = torch.minimum(torch.maximum(k0, torch.full_like(k0, k)), torch.full_like(k0, A - 1))
                prev = (kk - 1).clamp(min=0)
                prev = torch.maximum(prev, k0)
                w = (s + 1) / STEPS_PER_ANGLE
                q = torch.lerp(Q[rowq, prev], Q[rowq, kk], w)
                q = torch.where(active[:, None], q, q_home.expand(n, J))
                _, _, terminated, truncated, _ = step_env(q)
                angle = torch.rad2deg(task.fold_angle(inner._step_state[1].fold_error))
                force = backend.finger_contact_force()
                pressing = force[..., 0] >= FORCE_N
                trace_angle.append(angle)
                if args.debug and step < 40:
                    e = int(torch.nonzero(active & (k0 == ANGLES.index(12))).flatten()[0])
                    bw, qw = robot.data.body_pos_w - origin[:, None], robot.data.body_quat_w
                    Pw = bw[e, sim_b][pt_body] + lm.quat_apply(qw[e, sim_b][pt_body], pt_off)
                    th = torch.deg2rad(angle[e])
                    mt = torch.cos(th) * m3[e] + torch.sin(th) * torch.tensor([0.0, 0.0, 1.0], device=dev)
                    nt = -torch.sin(th) * m3[e] + torch.cos(th) * torch.tensor([0.0, 0.0, 1.0], device=dev)
                    rel = Pw - hinge_dir[dir_of_env[e]]
                    ce, ae, be = rel @ nt, rel @ mt, rel @ lat_env[e]
                    und = pt_distal & (ae > 0) & (ae < HALF_SIDE) & (be.abs() < HALF_SIDE)
                    gp = torch.where(und, ce.abs() - HALF_THICK, torch.full_like(ce, 1.0)).min()
                    jerr = (robot.data.joint_pos[e] - q[e]).abs()
                    print(f"[dbg] env {e} step {step}: angle {float(angle[e]):.2f}, distal gap {float(gp) * 1e3:.2f} mm, "
                          f"hand joint err max {float(jerr[7:].max()):.3f} ({names[7 + int(jerr[7:].argmax())]}), arm {float(jerr[:7].max()):.4f}, "
                          f"force {force[e, :, 0].cpu().numpy().round(3).tolist()} / stat {force[e, :, 1].cpu().numpy().round(3).tolist()}", flush=True)
                trace_force.append(force[:, others, 0].sum(-1))
                watch = alive & (phys["step_30"] < 0)
                phys["thumb_moving_N"] = torch.where(watch, torch.maximum(phys["thumb_moving_N"], force[:, thumb, 0]), phys["thumb_moving_N"])
                phys["max_angle"] = torch.where(alive, torch.maximum(phys["max_angle"], angle), phys["max_angle"])
                first = watch & (angle >= LIFT_DEG)
                phys["step_30"] = torch.where(first, torch.full_like(angle, step), phys["step_30"])
                fingers_30 = torch.where(first[:, None], pressing, fingers_30)
                done = (terminated | truncated) & alive
                for e in torch.nonzero(done).flatten().tolist():
                    dead_reason[e] = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
                phys["dead_step"] = torch.where(done, torch.full_like(angle, step), phys["dead_step"])
                alive &= ~done
                step += 1
        success = (phys["step_30"] >= 0) & ~((phys["dead_step"] >= 0) & (phys["dead_step"] <= phys["step_30"])) \
            & fingers_30[:, others].any(-1) & (phys["thumb_moving_N"] < FORCE_N) & active
        trace_angle = torch.stack(trace_angle, 1)[:, ::2].cpu().numpy()
        trace_force = torch.stack(trace_force, 1)[:, ::2].cpu().numpy()
    else:
        success = torch.zeros(n, dtype=torch.bool, device=dev)
        trace_angle = trace_force = np.zeros((n, 0))

    # --- results
    out = {"meta": dict(angles=ANGLES, restarts=R_, iters=args.iters, table_top=table_top, fk_err_mm=err * 1e3,
                        standoff_mm=STANDOFF * 1e3, edge_zone_mm=[1e3 * v for v in EDGE_ZONE], floor_mm=FLOOR_MM, max_step_rad=MAX_STEP, thumb_gap_mm=THUMB_GAP * 1e3,
                        joint_names=names, plate_half_side=HALF_SIDE), "directions": {}}
    for d, dname in enumerate(DIRECTIONS):
        rows_d = dir_of == d
        fresh_rows = rows_d & ~chain
        per_angle = []
        for k, deg in enumerate(ANGLES):
            fk_ = F[:, k]
            used = info[k]["finger"]
            fingers = {FINGERS[f]: int((fk_ & rows_d & (used == f)).sum()) for f in range(4)}
            per_angle.append(dict(deg=deg, feasible_fresh=int((fk_ & fresh_rows).sum()), feasible_chain=int((fk_ & rows_d & chain).sum()),
                                  contact_fingers=fingers))
        st = start_deg[rows_d & chain]
        envs = torch.arange(d * args.paths, d * args.paths + len(path_rows[d]), device=dev)
        paths = []
        for e in envs.tolist():
            row = int(env_path[e])
            paths.append(dict(start_deg=float(start_deg[row]), phys_start_deg=ANGLES[int(k0[e])] if bool(active.any()) else None, max_angle=float(phys["max_angle"][e]), step_30=float(phys["step_30"][e]),
                              angle_release=float(phys["angle_release"][e]), model_err_mm=float(phys["model_err_mm"][e]), thumb_moving_N=float(phys["thumb_moving_N"][e]),
                              fingers_at_30=[layout.spec.fingertip_link_names[k][2:-7] for k in range(5) if bool(fingers_30[e, k])],
                              dead_reason=dead_reason[e], success=bool(success[e]),
                              contact_finger_at_30=FINGERS[int(finger30[row])],
                              trace_angle=np.round(trace_angle[e], 1).tolist(), trace_force=np.round(trace_force[e], 2).tolist()))
        # an example for the picture: the first path that lifted (else the first), its points at its start, 30 and 40 deg
        example = None
        if len(path_rows[d]):
            lifted = [i for i, pp in enumerate(paths) if pp["success"]]
            row = int(path_rows[d][lifted[0] if lifted else 0])
            ks = sorted({int(start[row]), ANGLES.index(30), A - 1})
            pts = {}
            with torch.no_grad():
                for k in ks:
                    p = world_points(Q[row: row + 1, k])[0]
                    keep = torch.arange(p.shape[0], device=dev)[::2]
                    pts[str(ANGLES[k])] = dict(points=np.round(p[keep].cpu().numpy(), 4).tolist(),
                                               kind=pt_kind[keep].cpu().tolist(),
                                               q=[round(float(v), 4) for v in Q[row, k]])
            example = dict(row=row, lifted=bool(lifted), finger=FINGERS[int(finger30[row])], start_deg=float(start_deg[row]), poses=pts,
                           m=[float(v) for v in m[row]], hinge=[float(v) for v in h[row]])
        out["directions"][dname] = dict(
            per_angle=per_angle,
            chains=int((rows_d & chain).sum()),
            chains_with_path=int(torch.isfinite(st).sum()),
            min_start_deg=float(st.min()) if torch.isfinite(st).any() else None,
            start_hist={str(a): int((st == a).sum()) for a in ANGLES},
            physics=paths,
            physics_success=int(sum(pp["success"] for pp in paths)),
            physics_by_start={str(t): [int(sum(pp["success"] for pp in paths if pp["phys_start_deg"] == t)),
                                       int(sum(pp["phys_start_deg"] == t for pp in paths))] for t in PHYS_STARTS},
            example=example,
        )
        print(f"[ik] {dname}: paths {out['directions'][dname]['chains_with_path']}/{out['directions'][dname]['chains']}, "
              f"smallest start {out['directions'][dname]['min_start_deg']} deg; physics {out['directions'][dname]['physics_success']}/{len(paths)} "
              f"lifted to 30 deg; by start angle {out['directions'][dname]['physics_by_start']}", flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"[ik] wrote {path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
