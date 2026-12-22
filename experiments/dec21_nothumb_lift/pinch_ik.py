"""One static pose, by IK: the plate fixed, one half flat on the table, the other raised 30 deg. Can the
four non-thumb fingers all reach under the raised half while the thumb is on top of it? For each of the
four fold directions.

The search (pure torch, batched): all 27 joints (7 arm + 20 hand, the real limits through a sigmoid), Adam
on a penalty in mm, from `--restarts` random starts per direction and thumb mode, in `--rounds` rounds:
after each round the worst 3/4 of each group start again from a perturbed copy of the best 1/4 (so the
final counts are not independent tries -- they say whether a pose exists, and how many near it):

    fingers   each of index, middle, ring, pinky: a point of its distal link `STANDOFF` below the raised
              half's underside, inside its outline (`MARGIN` in from every edge)
    thumb     a point of the thumb's distal link over the raised half's top surface, inside its outline:
              "touch" `STANDOFF` above it, "above" anywhere above it; no thumb point under the raised half
    plate     no robot point inside either half (grown by `STANDOFF`)
    table     no robot point below the table top over the table
    through   no link with points on both sides of the raised half inside its outline (the smaller side's depth)
    hand      the thumb's and the four fingers' points at least `SELF_GAP` from the other digits' points
    arm       (``--arm_margin``) every arm joint that fraction of its range in from its limits

Surface points: the URDF's collision meshes (perception/robot_surface.py), carried by a torch FK of the
whole URDF tree, checked against the sim's body poses. A pose counts when every finger asked for is within
`TOL_MM` of its target, nothing is more than 0.2 mm into a plate or 0.5 mm into the table, no link has
points on both sides of the raised half inside its outline, and the digits keep `SELF_GAP` minus 0.5 mm.

The best pose per direction is then put in the sim with the plate held at 30 deg, and the same distances
are measured from the sim's own body poses.

    cluster/submit.sh --time=00:40:00 --job-name=pinch_ik experiments/dec21_nothumb_lift/run_pinch.sh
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
parser.add_argument("--restarts", type=int, default=512, help="per direction and thumb mode")
parser.add_argument("--iters", type=int, default=500, help="per round")
parser.add_argument("--rounds", type=int, default=6, help="after each round but the last, the worst 3/4 of each group restart from the best 1/4")
parser.add_argument("--raise_deg", type=float, default=30.0)
parser.add_argument("--arm_margin", type=float, default=0.0, help="every arm joint at least this fraction of its range from its limits")
parser.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0), help="the plate centre moved by this (x, y) [m]")
parser.add_argument("--out", default="experiments/dec21_nothumb_lift/results/pinch_ik.json")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils import math as lm  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from fold_angle import fold_angle_deg  # noqa: E402
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

DIRECTIONS = {  # the raised half's direction m (robot base at +y, facing -y)
    "top_to_bottom": (0.0, -1.0),
    "bottom_to_top": (0.0, 1.0),
    "left_to_right": (1.0, 0.0),
    "right_to_left": (-1.0, 0.0),
}
FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")
MODES = ("touch", "above")
HALF_SIDE, HALF_THICK = 0.075, 0.0005
STANDOFF = 0.001
MARGIN = 0.005
TOL_MM = 1.5
SELF_GAP = 0.002
TABLE_HALF = (0.30, 0.20)


class UrdfTree:
    """Batched torch FK of a URDF tree: every link's frame from the movable joints' angles."""

    def __init__(self, urdf: str, joint_names: list[str], root: str, device) -> None:
        joints = ET.parse(urdf).getroot().findall("joint")
        by_parent: dict[str, list] = {}
        for j in joints:
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        self.order = []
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

    def forward(self, q, R_base, t_base) -> dict:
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
    n = D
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

    # --- one plate per env at the table centre, env d raised toward direction d; the plate pinned (view rows)
    m_all = torch.tensor(list(DIRECTIONS.values()), device=dev)
    sheet_yaw = torch.atan2(m_all[:, 1], m_all[:, 0])
    shift = torch.tensor(args.shift, device=dev)
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2] + shift, sheet_yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    plate_view = backend.pool._arts[0].root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev).long()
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
    stat = inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]
    mov = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None]
    table_top = float((stat[..., 2].mean(1) - HALF_THICK).mean())
    hinge = (mov.mean(1) + stat.mean(1)) / 2                 # midway between the halves' centres (env frame)
    hinge[:, 2] = table_top + HALF_THICK
    print(f"[pinch] table top {table_top:.4f}; hinge {hinge.cpu().numpy().round(4).tolist()}", flush=True)

    # --- the robot's base in the env frame, and the FK checked against the sim
    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    b1 = body_names.index("link1")
    fk1 = tree.forward(robot.data.joint_pos[0:1], torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev))
    R_base = lm.matrix_from_quat(bq[0:1, b1]) @ fk1["link1"][0].transpose(1, 2)
    t_base = bp[0:1, b1] - origin[0:1] - (R_base @ fk1["link1"][1][..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (bp[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    print(f"[pinch] URDF FK vs sim, every body: {err * 1e3:.3f} mm", flush=True)
    assert err < 2e-3

    # --- surface points by digit
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname = np.array([body_names[b] for b in surf["body"]])
    digit = np.full(len(sname), -1)                         # 0..3 fingers, 4 thumb, -1 palm / arm
    for k, f in enumerate(FINGERS + ("thumb",)):
        digit[np.char.startswith(sname, f"r_{f}_")] = k

    def pick(mask, count):
        idx = np.nonzero(mask)[0]
        return idx[:: max(1, len(idx) // count)]
    sel = np.concatenate([
        pick(digit >= 0, 2200),
        pick((digit < 0) & (np.char.startswith(sname, "r_") | (sname == "link7")), 400),
        pick(np.isin(sname, ["link3", "link4", "link5", "link6"]), 400),
    ])
    pt_body_names = sorted(set(sname[sel]))
    pt_body = torch.as_tensor([pt_body_names.index(b) for b in sname[sel]], device=dev)
    pt_off = torch.as_tensor(surf["offset"][sel], device=dev)
    pt_digit = torch.as_tensor(digit[sel], device=dev)
    pt_distal = torch.as_tensor(np.char.endswith(sname[sel], "_distal"), device=dev)
    pt_arm = torch.as_tensor(np.isin(sname[sel], ["link3", "link4", "link5", "link6"]), device=dev)
    # the digits' points for the self-gap check: middle and distal links of each digit, every 2nd point
    self_idx = torch.nonzero((pt_digit >= 0) & torch.as_tensor(np.char.endswith(sname[sel], "_distal") | np.char.endswith(sname[sel], "_middle"), device=dev)).flatten()[::4]
    self_digit = pt_digit[self_idx]
    other_digit = self_digit[:, None] != self_digit[None, :]

    def world_points(q):
        f = tree.forward(q, R_base, t_base)
        R = torch.stack([f[b][0] for b in pt_body_names], 1)[:, pt_body]
        t = torch.stack([f[b][1] for b in pt_body_names], 1)[:, pt_body]
        return t + (R @ pt_off[None, :, :, None])[..., 0]

    # --- the batch: direction x thumb mode x restarts
    R_ = args.restarts
    M = len(MODES)
    B = D * M * R_
    dir_of = torch.arange(B, device=dev) // (M * R_)
    mode_of = (torch.arange(B, device=dev) // R_) % M
    touch = mode_of == 0
    up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(B, 3)
    m = torch.cat((m_all[dir_of], torch.zeros(B, 1, device=dev)), -1)
    lat = torch.cross(up, m, dim=-1)
    h = hinge[dir_of]
    th = math.radians(args.raise_deg)
    m_t = math.cos(th) * m + math.sin(th) * up
    n_t = -math.sin(th) * m + math.cos(th) * up

    def terms(q):
        p = world_points(q)
        rel = p - h[:, None]
        a = (rel * m_t[:, None]).sum(-1)
        b = (rel * lat[:, None]).sum(-1)
        c = (rel * n_t[:, None]).sum(-1)
        a0 = (rel * m[:, None]).sum(-1)
        z = rel[..., 2]
        in_mov = (a > 0) & (a < HALF_SIDE) & (b.abs() < HALF_SIDE)
        in_stat = (a0 < 0) & (a0 > -HALF_SIDE) & (b.abs() < HALF_SIDE)
        # plates (grown by the standoff) and table
        pen_mov = (HALF_THICK + STANDOFF - c.abs()).clamp(min=0) * in_mov
        pen_stat = (HALF_THICK + STANDOFF - z.abs()).clamp(min=0) * in_stat
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (-(z + HALF_THICK) - 0.0).clamp(min=0) * on_table      # below the table top
        # targets: inside the outline with a margin
        out_a = (MARGIN - a).clamp(min=0) ** 2 + (a - (HALF_SIDE - MARGIN)).clamp(min=0) ** 2
        out_b = (b.abs() - (HALF_SIDE - MARGIN)).clamp(min=0) ** 2
        d_under = out_a + out_b + (c + HALF_THICK + STANDOFF) ** 2
        d_over = torch.where(touch[:, None], out_a + out_b + (c - HALF_THICK - STANDOFF) ** 2,
                             out_a + out_b + (HALF_THICK + STANDOFF - c).clamp(min=0) ** 2)
        big = torch.full_like(d_under, 1.0)
        finger_d2 = torch.stack([torch.where(pt_distal & (pt_digit == k), d_under, big).amin(-1) for k in range(4)], -1)
        thumb_d2 = torch.where(pt_distal & (pt_digit == 4), d_over, big).amin(-1)
        finger_d, thumb_d = finger_d2.detach().sqrt(), thumb_d2.detach().sqrt()      # (no sqrt in the loss: NaN at 0)
        # no thumb point under the raised half
        thumb_under = ((-c).clamp(min=0) * in_mov * (pt_digit == 4)).amax(-1)
        # digits apart
        ps = p[:, self_idx]
        sq = (ps * ps).sum(-1)
        dd = (sq[:, :, None] + sq[:, None, :] - 2 * ps @ ps.transpose(1, 2)).clamp(min=0) + 1e-10
        dd = dd.sqrt()                                     # (cdist's backward is NaN at the zero diagonal)
        self_gap = torch.where(other_digit, dd, torch.full_like(dd, 1.0)).amin(-1).amin(-1)
        arm_out = ((lo_m - q[:, :7]).clamp(min=0) + (q[:, :7] - hi_m).clamp(min=0)).amax(-1)     # [rad]
        loss = 1e4 * ((lo_m - q[:, :7]).clamp(min=0) ** 2 + (q[:, :7] - hi_m).clamp(min=0) ** 2).sum(-1) * 1e2 \
            + 1e6 * finger_d2.sum(-1) + 1e6 * thumb_d2 + (1e3 * thumb_under) ** 2 \
            + ((1e3 * pen_mov) ** 2).sum(-1) + ((1e3 * pen_stat) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1) \
            + (1e3 * (SELF_GAP - torch.where(other_digit, dd, torch.full_like(dd, 1.0))).clamp(min=0)).pow(2).sum((-1, -2))
        # a link through the raised half: points of it on both sides inside the outline. Penalised by the
        # smaller of its two sides' depths (the slab penalty alone lets a link jump across between points)
        zb = torch.zeros(B, len(pt_body_names), device=dev)
        idx = pt_body.expand(B, -1)
        up_side = zb.scatter_reduce(1, idx, (c * in_mov).clamp(min=0), "amax", include_self=True)
        down_side = zb.scatter_reduce(1, idx, (-c * in_mov).clamp(min=0), "amax", include_self=True)
        through = torch.minimum(up_side, down_side)                      # (B, links) [m]
        loss = loss + ((1e3 * through) ** 2).sum(-1)
        # checks
        above = (in_mov & (c > HALF_THICK + STANDOFF)).float()
        below = (in_mov & (c < -HALF_THICK - STANDOFF)).float()
        crossing = (zb.scatter_reduce(1, idx, above, "amax") * zb.scatter_reduce(1, idx, below, "amax")).amax(-1) > 0
        plate_mm = 1e3 * torch.maximum(((HALF_THICK - c.abs()).clamp(min=0) * in_mov).amax(-1),
                                       ((HALF_THICK - z.abs()).clamp(min=0) * in_stat).amax(-1))
        ck = dict(arm_out=arm_out, finger_mm=1e3 * finger_d, thumb_mm=1e3 * thumb_d, thumb_under_mm=1e3 * thumb_under,
                  plate_mm=plate_mm, floor_mm=1e3 * floor.amax(-1), crossing=crossing, self_mm=1e3 * self_gap)
        return loss, ck, p

    lo_m = lo[:7] + args.arm_margin * (hi[:7] - lo[:7])
    hi_m = hi[:7] - args.arm_margin * (hi[:7] - lo[:7])

    def to_q(x):
        return lo + (hi - lo) * torch.sigmoid(x)

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))

    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(B, J, device=dev, generator=g)
    x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 1.5 * torch.randn(B, 7, device=dev, generator=g)
    group = dir_of * M + mode_of                              # one (direction, thumb mode) per group
    for rnd in range(args.rounds):
        x = x.detach().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=0.005)
        for it in range(args.iters):
            loss, _, _ = terms(to_q(x))
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            sched.step()
        print(f"[pinch] round {rnd}: median loss {float(loss.median()):.1f}, best per group "
              f"{[round(float(loss[group == k].min()), 2) for k in range(D * M)]}", flush=True)
        if rnd == args.rounds - 1:
            break
        # resample: in each group the worst 3/4 restart from a copy of one of the best 1/4, perturbed
        with torch.no_grad():
            x = x.detach().clone()
            for k in range(D * M):
                rr = torch.nonzero(group == k).flatten()
                order = rr[torch.argsort(loss[rr].detach())]
                keep, drop = order[: len(order) // 4], order[len(order) // 4:]
                par = keep[torch.randint(len(keep), (len(drop),), device=dev, generator=g)]
                x[drop] = x[par] + 0.3 * torch.randn(len(drop), J, device=dev, generator=g)

    with torch.no_grad():
        q = to_q(x)
        loss, ck, p = terms(q)
        clean = (ck["arm_out"] < 0.01) & (ck["plate_mm"] < 0.2) & (ck["floor_mm"] < 0.5) & ~ck["crossing"] & (ck["self_mm"] > 1e3 * SELF_GAP - 0.5)
        thumb_ok = (ck["thumb_mm"] < TOL_MM) & (ck["thumb_under_mm"] < 0.2)
        fingers_ok = ck["finger_mm"] < TOL_MM                       # (B, 4)
        n_fingers = (fingers_ok & clean[:, None] & thumb_ok[:, None]).sum(-1)
        ok = fingers_ok.all(-1) & clean & thumb_ok

    out = {"meta": dict(arm_margin=args.arm_margin, shift=list(args.shift), raise_deg=args.raise_deg, hinge_z=float(hinge[0, 2]), restarts=R_, iters=args.iters, table_top=table_top, fk_err_mm=err * 1e3,
                        standoff_mm=STANDOFF * 1e3, margin_mm=MARGIN * 1e3, tol_mm=TOL_MM, self_gap_mm=SELF_GAP * 1e3,
                        joint_names=names, plate_half_side=HALF_SIDE), "directions": {}}
    best_rows = []
    for d, dname in enumerate(DIRECTIONS):
        res = {}
        for mi, mode in enumerate(MODES):
            r = (dir_of == d) & (mode_of == mi)
            hist = [int((n_fingers[r] == k).sum()) for k in range(5)]
            per_finger = {FINGERS[k]: int((fingers_ok[r, k] & clean[r] & thumb_ok[r]).sum()) for k in range(4)}
            # the best row: all four if any (smallest loss), else the most fingers, then the smallest loss
            rr = torch.nonzero(r).flatten()
            key = -n_fingers[rr].float() * 1e9 + loss[rr]
            best = int(rr[key.argmin()])
            res[mode] = dict(feasible=int(ok[r].sum()), fingers_hist=hist, per_finger=per_finger,
                             best=dict(row=best, n_fingers=int(n_fingers[best]), ok=bool(ok[best]),
                                       finger_mm=[round(float(v), 2) for v in ck["finger_mm"][best]],
                                       thumb_mm=round(float(ck["thumb_mm"][best]), 2), plate_mm=round(float(ck["plate_mm"][best]), 3),
                                       floor_mm=round(float(ck["floor_mm"][best]), 3), self_mm=round(float(ck["self_mm"][best]), 2),
                                       crossing=bool(ck["crossing"][best]),
                                       q=[round(float(v), 4) for v in q[best]]))
            print(f"[pinch] {dname} thumb {mode}: all four {res[mode]['feasible']}/{R_}; fingers placed (0..4) {hist}; "
                  f"per finger {per_finger}; best {res[mode]['best']['finger_mm']} mm, thumb {res[mode]['best']['thumb_mm']} mm", flush=True)
        out["directions"][dname] = res
        best_rows.append(res["touch"]["best"]["row"])

    # --- the sim's own poses at the best "touch" solution per direction, the plate held at the raise angle
    qb = q[torch.tensor(best_rows, device=dev)]
    pin["hinge"] = torch.full((n, plate_view.max_dofs), th, device=dev)
    robot.write_joint_state_to_sim(qb, torch.zeros_like(qb))
    for _ in range(5):
        step_env(qb)
    angle = fold_angle_deg(inner)
    bw, qw = robot.data.body_pos_w - origin[:, None], robot.data.body_quat_w
    sim_b = [body_names.index(b_) for b_ in pt_body_names]
    Pw = bw[:, sim_b][:, pt_body] + lm.quat_apply(qw[:, sim_b][:, pt_body], pt_off.expand(n, -1, -1))
    mov_now = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None]
    for d, dname in enumerate(DIRECTIONS):
        rel = Pw[d] - hinge[d]
        md = torch.cat((m_all[d], torch.zeros(1, device=dev)))
        mt, nt = math.cos(th) * md + math.sin(th) * up[0], -math.sin(th) * md + math.cos(th) * up[0]
        a, c = rel @ mt, rel @ nt
        b = rel @ torch.cross(up[0], md, dim=-1)
        inside = (a > 0) & (a < HALF_SIDE) & (b.abs() < HALF_SIDE)
        under = [float(torch.where(inside & pt_distal & (pt_digit == k), (c + HALF_THICK).abs(), torch.full_like(c, 1.0)).min()) * 1e3 for k in range(4)]
        over = float(torch.where(inside & pt_distal & (pt_digit == 4), (c - HALF_THICK).abs(), torch.full_like(c, 1.0)).min()) * 1e3
        plane_err = float(((mov_now[d] - hinge[d]) @ nt).abs().max()) * 1e3
        joint_err = float((robot.data.joint_pos[d] - qb[d]).abs().max())
        out["directions"][dname]["sim_check"] = dict(fold_angle=float(angle[d]), plate_plane_err_mm=plane_err, joint_err_rad=joint_err,
                                                     finger_gap_mm=[round(v, 2) for v in under], thumb_gap_mm=round(over, 2))
        print(f"[pinch] sim check {dname}: plate at {float(angle[d]):.1f} deg (plane err {plane_err:.2f} mm), joint err {joint_err:.3f} rad; "
              f"finger distal to underside {[round(v, 2) for v in under]} mm, thumb to top {over:.2f} mm", flush=True)
        # points for the picture: the best "touch" pose and the best "above" pose, every 2nd point, with digit
        for mode in MODES:
            row = out["directions"][dname][mode]["best"]["row"]
            keep = torch.arange(p.shape[1], device=dev)[::2]
            kind = torch.where(pt_digit >= 0, pt_digit, torch.where(pt_arm, torch.full_like(pt_digit, 6), torch.full_like(pt_digit, 5)))
            out["directions"][dname][mode]["best"]["points"] = np.round(1e3 * (p[row, keep] - h[row]).cpu().numpy(), 1).tolist()
            out["directions"][dname][mode]["best"]["kind"] = kind[keep].cpu().tolist()
            # every URDF link's frame (rotation row-major, then translation [m]; hinge at the origin), for a mesh view
            with torch.no_grad():
                frames = tree.forward(q[row: row + 1], R_base, t_base)
            out["directions"][dname][mode]["best"]["links"] = {
                link: [round(float(v), 6) for v in R[0].flatten()] + [round(float(v), 6) for v in (t[0] - hinge[d])]
                for link, (R, t) in frames.items()}
        out["directions"][dname]["m"] = [float(v) for v in m_all[d]]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"[pinch] wrote {path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
