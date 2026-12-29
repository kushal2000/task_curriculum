"""Scripted physics tests of the hinged plates, no policy: one env per parameter set (plate mass, hinge stiffness,
damping and armature are written per env), every env runs the same script.

  release  the moving half held at an angle (175 / 120 / 60 / 20 deg), then let go; the hand stays away
  press    five fingertips on the flat sheet (four fingers on the moving half, the thumb on the stationary one), the
           joint targets then pushed 2 / 5 / 10 / 20 mm into the sheet and the table, held, taken back
  pinch    the moving half held at 45 deg; four finger pads under it and the thumb's pad on top close on it, it is let
           go into the grasp, the targets squeezed 1 / 3 / 6 mm into it from both sides, held, then the hand opens

Each phase writes <out>/<phase>.npz (per policy step and env: hinge angles and speeds, the sheet's grid points, each
finger's force on each half, each pad's distance to each half's plane; for a few envs the hand's surface points);
<out>/meta.json has the parameter of every env. analyse.py makes the tables and the pictures.

    cluster/submit.sh --time=01:00:00 --job-name=hinge_probe experiments/dec23_hinge_bounce/run_probe.sh --grid round1 --out <dir>
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec23_hinge_bounce/probe_world.yaml")
parser.add_argument("--grid", default="round1")
parser.add_argument("--tests", nargs="+", default=["release", "press", "press_edge", "pinch"])
parser.add_argument("--design", default="split_d0_a100")
parser.add_argument("--side", type=float, default=0.15, help="the sheet's side [m] (as fold_pool.size_range)")
parser.add_argument("--restarts", type=int, default=768)
parser.add_argument("--rounds", type=int, default=5)
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--contact_margin", type=float, default=0.005)
parser.add_argument("--pin_root", action="store_true", help="press tests: the sheet's root plate (of the half the thumb is on) stays where it is, so the sheet cannot slide")
parser.add_argument("--record", action="store_true", help="also <phase>_rec.pkl: meshes and body poses of the picture envs, for render_mujoco.py")
parser.add_argument("--fold_hinges", nargs="*", default=None, help="release test: fold these hinges (by child plate) instead of the design's half fold")
parser.add_argument("--release_steps", type=int, default=240, help="release test: control steps recorded after the release (60 per second)")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from isaaclab.utils import math as lm  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from grids import GRIDS  # noqa: E402

DIRECTIONS = {"top_to_bottom": (0.0, -1.0), "bottom_to_top": (0.0, 1.0), "left_to_right": (1.0, 0.0), "right_to_left": (-1.0, 0.0)}
DIGITS = ("index_finger", "middle_finger", "ring_finger", "pinky", "thumb")
HALF_THICK = 0.0005
GAP = 0.001
EDGE_IN = (0.010, 0.045)
SIDE_IN = 0.012
SLIT_CLEAR = 0.004
THUMB_IN = 0.012
THUMB_CREASE = (0.012, 0.045)
PAD_CONE = 0.6
PAD_FACE = 0.82
FACE_W = 900.0
ARM_HOME_W = 6.0
TABLE_HALF = (0.30, 0.20)
PRE = 0.015               # the pads this far off the sheet before and after a test
RELEASE_ANGLES = (175.0, 120.0, 60.0, 20.0)
PRESS_DEPTHS = (0.002, 0.005, 0.010, 0.020)
EDGE_DEPTHS = (0.010, 0.030)
EDGE_ZONE = (0.002, 0.010)      # press_edge: the pads this far in from the outer edges (the fingers on the moving half's, the thumb on the stationary half's)
LIFT = 0.04               # pinch: the pinched sheet is then lifted this far, and let go there
PINCH_ANGLE = 45.0
PINCH_DEPTHS = (0.003, 0.010)
N_PIC = 16


class UrdfTree:
    """Batched torch FK of a URDF tree: every link's world frame from the movable joints' angles."""

    def __init__(self, urdf: str, joint_names: list[str], root: str, device) -> None:
        by_parent: dict[str, list] = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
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
            t = tp + (Rp @ t0[:, None])[..., 0]
            if qi >= 0:
                R = R @ lm.matrix_from_quat(lm.quat_from_angle_axis(q[:, qi], axis.expand(B, 3)))
            out[child] = (R, t)
        return out


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    grid = GRIDS[args.grid]()
    n = len(grid)
    D = len(DIRECTIONS)
    margin = float(args.contact_margin)
    L = args.side / 2
    design = yaml.safe_load(next((Path(isaacsimenvs.__file__).parent / "tasks/cloth/config/designs").rglob(f"{args.design}.yaml")).read_text())
    fold = next(iter(design["folds"].values()))[0]
    if args.fold_hinges:
        fold = {c: 180 for c in args.fold_hinges}
    moving_plates = {k: v for k, v in design["plates"].items() if min(p[0] for p in v) >= 0.0}
    slit_u = sorted(max(p[1] for p in v) for v in moving_plates.values())[0] if len(moving_plates) == 2 else None
    PH = HALF_THICK + margin
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    env_cfg.rigid_cloth.contact_margin = margin
    env_cfg.fold_pool.shapes = [args.design]
    env_cfg.fold_pool.size_range = [args.side, args.side]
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
    up1 = torch.tensor([0.0, 0.0, 1.0], device=dev)
    all_ids = torch.arange(n, device=dev)
    decim = int(env_cfg.decimation)
    print(f"[probe] {n} envs, grid {args.grid}, sim dt {float(env_cfg.sim.dt):.6f} x decimation {decim}", flush=True)

    m_all = torch.tensor(list(DIRECTIONS.values()), device=dev)
    sheet_yaw = torch.atan2(m_all[all_ids % D, 1], m_all[all_ids % D, 0])     # until a test picks its direction: all four
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2], sheet_yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    art = backend.pool._arts[0]
    plate_view = art.root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    assert sorted(row_env.tolist()) == list(range(n)), "one plate articulation per env"
    env_row = torch.argsort(row_env)
    art_joints = list(art.joint_names)
    full = []
    for nm in art_joints:
        child = [c for c in design["hinges"] if nm.endswith(c)]
        assert len(child) == 1, f"hinge joint {nm} matches {child} of {list(design['hinges'])}"
        full.append(math.radians(fold.get(child[0], 0.0)))                 # hinges outside the half fold stay flat
    full = torch.tensor(full, device=dev)
    fsign = torch.where(full == 0, torch.ones_like(full), torch.sign(full))
    is_moving_hinge = torch.tensor([any(nm.endswith(c) for c in moving_plates) for nm in art_joints], device=dev)
    print(f"[probe] hinges {art_joints}, full fold {full.tolist()}, moving {is_moving_hinge.tolist()}", flush=True)

    # ---- the per-env physics
    keep, local = backend.pool_rows(0, all_ids)
    assert keep is None or bool(keep.all()), "every env carries the sheet"
    l_cpu = local.to("cpu", torch.int32)
    mass0, inertia0 = plate_view.get_masses().clone(), plate_view.get_inertias().clone()
    par = {k: torch.tensor([float(g[k]) for g in grid], device=dev) for k in ("mass_scale", "stiffness", "damping", "armature")}
    nj = len(art_joints)
    par_j = {k: par[k][:, None].expand(-1, nj).contiguous() for k in ("stiffness", "damping", "armature")}
    if "S" in grid[0] and grid[0].get("per_hinge"):
        # every hinge from the weight it has to hold (hinge_formula.py): stiffness = S x k1, damping = zeta x critical, armature = inertia
        from hinge_formula import hinge_thresholds
        th = hinge_thresholds(design, args.side, adjacent=bool(grid[0].get("adjacent")))
        child_of = [next(c for c in design["hinges"] if nm.endswith(c)) for nm in art_joints]
        k1 = torch.tensor([th[c]["k1"] for c in child_of], device=dev, dtype=torch.float32)
        I = torch.tensor([th[c]["I"] for c in child_of], device=dev, dtype=torch.float32)
        S, zeta = (torch.tensor([float(g[k]) for g in grid], device=dev)[:, None] for k in ("S", "zeta"))
        ms = par["mass_scale"][:, None]
        par_j["stiffness"] = S * ms * k1
        arm = torch.tensor([float(g.get("arm", 1.0)) for g in grid], device=dev)[:, None]      # armature J = arm x I
        par_j["armature"] = (arm * ms * I).expand(-1, nj).contiguous()
        par_j["damping"] = zeta * 2.0 * torch.sqrt(par_j["stiffness"] * (1.0 + arm) * ms * I)
        print(f"[probe] per hinge: {child_of}, k1 at 1 kg/m2 {k1.tolist()}, inertia {I.tolist()}", flush=True)

    def write_physics() -> None:
        art.write_joint_stiffness_to_sim(par_j["stiffness"], env_ids=local)
        art.write_joint_damping_to_sim(par_j["damping"], env_ids=local)
        art.write_joint_armature_to_sim(par_j["armature"], env_ids=local)
        sc = par["mass_scale"].cpu()
        masses, inertias = mass0.clone(), inertia0.clone()
        masses[l_cpu.long()] = mass0[l_cpu.long()] * sc[:, None]
        inertias[l_cpu.long()] = inertia0[l_cpu.long()] * sc.view(-1, 1, 1)
        plate_view.set_masses(masses, l_cpu)
        plate_view.set_inertias(inertias, l_cpu)

    pin = {"root": None, "hinge": None}
    peak = {"dof_vel": torch.zeros(n, device=dev), "root_speed": torch.zeros(n, device=dev)}
    apply_action = inner._apply_action

    def apply_action_pinned():
        apply_action()
        if pin["root"] is not None:
            plate_view.set_root_transforms(pin["root"], rows)
            plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        if pin["hinge"] is not None:
            plate_view.set_dof_positions(pin["hinge"], rows)
            plate_view.set_dof_velocities(torch.zeros_like(pin["hinge"]), rows)
        # every physics step: the fastest hinge and root since the last record
        peak["dof_vel"] = torch.maximum(peak["dof_vel"], plate_view.get_dof_velocities()[env_row].abs().amax(-1))
        peak["root_speed"] = torch.maximum(peak["root_speed"], plate_view.get_root_velocities()[env_row][:, :3].norm(dim=-1))
    inner._apply_action = apply_action_pinned
    targets = inner.controller.targets
    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step_env(q):
        targets[:] = q
        inner.controller.prev_targets = targets.clone()
        return env.step(zero)

    def fresh():
        """Reset, the physics written again; the sheet flat and settled. Returns its root transforms."""
        env.reset()
        write_physics()
        for _ in range(30):
            step_env(q_home.expand(n, J))
        return plate_view.get_root_transforms().clone()

    root0 = fresh()
    got = {"stiffness": art.root_physx_view.get_dof_stiffnesses(), "damping": art.root_physx_view.get_dof_dampings(),
           "armature": art.root_physx_view.get_dof_armatures()}
    for k, v in got.items():
        err = float((v.to(dev)[env_row] - par_j[k]).abs().max())
        print(f"[probe] {k} read back from PhysX: max error {err:.3g}", flush=True)
        assert err <= 1e-6 + 1e-4 * float(par_j[k].abs().max()), f"{k} did not reach the simulator"
    m_err = float((plate_view.get_masses()[l_cpu.long()].sum(1) / mass0[l_cpu.long()].sum(1) - par["mass_scale"].cpu()).abs().max())
    print(f"[probe] mass scale read back: max error {m_err:.3g}; sheet mass at scale 1: {float(mass0[0].sum()) * 1e3:.2f} g", flush=True)
    assert m_err < 1e-3

    origin = inner.scene.env_origins
    g = task.geometry
    dir_of_env0 = all_ids % D

    def frame_now():
        pts = inner.cloth_points_w() - origin[:, None]
        stat, mov = pts[:, g.stationary_idx], pts[:, g.moving_idx]
        hinge = (mov.mean(1) + stat.mean(1)) / 2
        hinge[:, 2] = stat[..., 2].mean(1)
        return hinge, stat.mean(1)

    hinge_env, _ = frame_now()
    hinge_z = float(hinge_env[:, 2].median())
    table_top = hinge_z - PH
    hinge_dir = torch.stack([hinge_env[dir_of_env0 == d].median(0).values for d in range(D)])
    hinge_dir[:, 2] = hinge_z
    print(f"[probe] table top {table_top:.4f}, sheet mid-plane {hinge_z:.4f}; hinge per direction {hinge_dir.cpu().numpy().round(4).tolist()}", flush=True)

    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(bq[0:1, b1]), bp[0:1, b1] - origin[0:1]
    eye, z3 = torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev)
    R1_0, t1_0 = tree.forward(robot.data.joint_pos[0:1], eye, z3)["link1"]
    R_base = R1 @ R1_0.transpose(1, 2)
    t_base = t1 - (R_base @ t1_0[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (bp[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    print(f"[probe] URDF FK vs sim: {err * 1e3:.3f} mm", flush=True)
    assert err < 2e-3

    # ---- the hand's surface points and pads
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname = np.array([body_names[b] for b in surf["body"]])
    digit_of = np.full(len(sname), -1)
    for k, f in enumerate(DIGITS):
        digit_of[np.char.startswith(sname, f"r_{f}_")] = k
    distal = np.char.endswith(sname, "_distal") & (digit_of >= 0)
    pad_n = torch.tensor([0.0, 1.0, 0.0], device=dev)
    off_np = surf["offset"]
    radial = off_np.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True).clip(1e-9)
    is_pad = distal & (radial[:, 1] > PAD_CONE)

    def pick(mask, count):
        idx = np.nonzero(mask)[0]
        return idx[:: max(1, len(idx) // count)]
    groups = {
        "pad": pick(is_pad, 1500),
        "finger": pick((digit_of >= 0) & (digit_of < 4) & ~is_pad, 1400),
        "thumb": pick((digit_of == 4) & ~is_pad, 350),
        "palm": pick((digit_of < 0) & (np.char.startswith(sname, "r_") | (sname == "link7")), 400),
        "arm": pick(np.isin(sname, ["link3", "link4", "link5", "link6"]), 400),
    }
    sel = np.concatenate(list(groups.values()))
    pt_body_names = sorted(set(sname[sel]))
    pt_body = torch.as_tensor([pt_body_names.index(b) for b in sname[sel]], device=dev)
    pt_off = torch.as_tensor(off_np[sel], device=dev)
    pt_digit = torch.as_tensor(digit_of[sel], device=dev)
    pt_pad = torch.as_tensor(is_pad[sel], device=dev)
    is_thumb = pt_digit == 4
    hand_other = (pt_digit >= 0) & (pt_digit < 4) | torch.as_tensor(np.char.startswith(sname[sel], "r_") & (digit_of[sel] < 0), device=dev)
    pad_masks = [pt_pad & (pt_digit == f) for f in range(5)]
    distal_names = [f"r_{f}_distal" for f in DIGITS]
    pic_pts = torch.as_tensor(np.nonzero(np.isin(np.arange(len(sel)), np.arange(0, len(sel), 3)) & ~np.isin(sname[sel], ["link3", "link4"]))[0], device=dev)

    def world_points(q):
        f = tree.forward(q, R_base, t_base)
        R = torch.stack([f[b][0] for b in pt_body_names], 1)[:, pt_body]
        t = torch.stack([f[b][1] for b in pt_body_names], 1)[:, pt_body]
        pads = torch.stack([f[b][0] @ pad_n for b in distal_names], 1)
        return t + (R @ pt_off[None, :, :, None])[..., 0], pads

    with torch.no_grad():
        p_home, pads_home = world_points(q_home[None])
    hand = (pt_digit >= 0) | hand_other
    print(f"[probe] at home the hand's lowest point is {float(p_home[0, hand, 2].min() - table_top) * 1e3:.0f} mm above the table; "
          f"pad normals z {pads_home[0, :, 2].cpu().numpy().round(2).tolist()}", flush=True)
    assert float(pads_home[0, :4, 2].mean()) < -0.3

    # ---- the pose solver: pads on the sheet
    R_ = args.restarts
    B = D * R_
    dir_of = torch.arange(B, device=dev) // R_
    patterns = [z for z in itertools.product((0, 1), repeat=4) if 0 < sum(z) < 4] if slit_u is not None else [(0, 0, 0, 0)]
    pat_z = torch.tensor(patterns, device=dev)
    slit_b = slit_u * L * float(design.get("aspect", 1.0)) if slit_u is not None else None
    zone_b = ((slit_b + SLIT_CLEAR, L - SIDE_IN), (-L + SIDE_IN, slit_b - SLIT_CLEAR)) if slit_u is not None else ((-L + SIDE_IN, L - SIDE_IN),)
    f_idx = torch.arange(4, device=dev)

    def box(v, lo_, hi_):
        return (lo_ - v).clamp(min=0.0) ** 2 + (v - hi_).clamp(min=0.0) ** 2

    geo = {"edge": EDGE_IN, "thumb": THUMB_CREASE, "lift": 0.0}

    def terms(q, dirs, theta, mode, f_off, t_off, hard=1.0):
        """``mode`` press: finger pads on TOP of the moving half, the thumb's on top of the stationary half.
        pinch: finger pads UNDER the moving half, the thumb's on top of it. ``f_off`` / ``t_off``: the pads' distance
        from the sheet's shell (negative: inside it)."""
        Bq = q.shape[0]
        m = torch.cat((m_all[dirs], torch.zeros(Bq, 1, device=dev)), -1)
        up = up1.expand(Bq, 3)
        lat = torch.cross(up, m, dim=-1)
        h = hinge_dir[dirs] + geo["lift"] * up1
        p, pads = world_points(q)
        rel = p - h[:, None]
        m_t = math.cos(theta) * m + math.sin(theta) * up
        n_t = -math.sin(theta) * m + math.cos(theta) * up
        a = (rel * m_t[:, None]).sum(-1)
        b = (rel * lat[:, None]).sum(-1)
        c = (rel * n_t[:, None]).sum(-1)
        a0 = (rel * m[:, None]).sum(-1)
        side = 1.0 if mode == "press" else -1.0
        thumb_on_moving = mode == "pinch"
        in_mov = (a > 0.0) & (a < L + margin) & (b.abs() < L + margin)
        on_stat = (a0 < 0.0) & (a0 > -L - margin) & (b.abs() < L + margin)
        slab = PH + (GAP if f_off >= 0 else f_off)                       # how far from the mid-plane the hand must stay
        plate = (slab - c.abs()).clamp(min=0.0) * in_mov if slab > 0 else torch.zeros_like(c)
        stat_top = 2 * PH + (GAP if (thumb_on_moving or t_off >= 0) else t_off)
        mov_floor = (2 * PH + f_off) if (mode == "press" and f_off < 0) else 0.0
        floor_z = table_top + stat_top * on_stat + (mov_floor * in_mov if theta < 0.05 else 0.0)
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (floor_z - p[..., 2]).clamp(min=0.0) * on_table
        d_ac = box(a, L - geo["edge"][1], L - geo["edge"][0]) + (c - side * (PH + f_off)) ** 2
        per = torch.stack([torch.stack([torch.where(pad_masks[f], d_ac + box(b, *zb), torch.full_like(d_ac, 1.0)).amin(-1) for zb in zone_b], -1)
                           for f in range(4)], 1)                        # (B, 4, zones)
        cost = per[:, f_idx, pat_z].sum(-1)                               # (B, patterns)
        contact2, pat = cost.min(-1)
        worst = per[:, f_idx, pat_z].gather(1, pat[:, None, None].expand(-1, 1, 4))[:, 0].amax(-1)
        face = -side * (pads[:, :4] * n_t[:, None]).sum(-1)
        face_loss = ((PAD_FACE - face).clamp(min=0.0) ** 2).sum(-1)
        if thumb_on_moving:
            d_th = box(a, THUMB_IN, L - THUMB_IN) + box(b, -L + THUMB_IN, L - THUMB_IN) + (c - PH - t_off) ** 2
            th_face = -(pads[:, 4] * n_t).sum(-1)
            thumb_clear = (-c).clamp(min=0.0) * in_mov * is_thumb
        else:
            d_th = box(a0, -geo["thumb"][1], -geo["thumb"][0]) + box(b, -L + THUMB_IN, L - THUMB_IN) + (p[..., 2] - (table_top + 2 * PH + t_off)) ** 2
            th_face = -pads[:, 4, 2]
            thumb_clear = torch.zeros_like(c)
        thumb2 = torch.where(pad_masks[4], d_th, torch.full_like(d_th, 1.0)).amin(-1)
        loss = 1e6 * (contact2 + thumb2) + FACE_W * (face_loss + (PAD_FACE - th_face).clamp(min=0.0) ** 2) \
            + hard * (((1e3 * plate) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1) + ((1e3 * thumb_clear) ** 2).sum(-1)) \
            + ARM_HOME_W * ((q[:, :7] - q_home[:7]) ** 2).sum(-1)
        checks = dict(contact_mm=1e3 * worst.sqrt(), thumb_mm=1e3 * thumb2.sqrt(), plate_mm=1e3 * plate.amax(-1), floor_mm=1e3 * floor.amax(-1),
                      face=face.amin(-1), thumb_face=th_face)
        return loss, checks, p

    thumb_idx = torch.nonzero(is_thumb).flatten()[::3]
    other_idx = torch.nonzero(hand_other).flatten()[::3]

    def to_q(x):
        return lo + (hi - lo) * torch.sigmoid(x)

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))

    gen = torch.Generator(device=dev).manual_seed(0)

    def solve(theta, mode):
        """The best contact pose over the four directions: (q (J,), direction index)."""
        x = torch.randn(B, J, device=dev, generator=gen)
        x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 0.7 * torch.randn(B, 7, device=dev, generator=gen)
        for rnd in range(args.rounds):
            x = x.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05 if rnd == 0 else 0.02)
            for it in range(args.iters):
                loss, _, _ = terms(to_q(x), dir_of, theta, mode, GAP, GAP, hard=0.02 if rnd == 0 and it < args.iters // 2 else 1.0)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                q_r = to_q(x)
                loss, ck, p = terms(q_r, dir_of, theta, mode, GAP, GAP)
                self_mm = 1e3 * torch.cdist(p[:, thumb_idx], p[:, other_idx]).amin(-1).amin(-1)
                conds = [ck["contact_mm"] < 1.5, ck["thumb_mm"] < 1.5, (ck["plate_mm"] < 0.2) & (ck["floor_mm"] < 0.5),
                         ck["face"] > PAD_FACE - 0.03, ck["thumb_face"] > PAD_FACE - 0.03, self_mm > 2.0]
                ok = torch.stack(conds).all(0)
                print(f"[probe]   {mode} {math.degrees(theta):.0f} deg round {rnd}: feasible {[int(ok[dir_of == d].sum()) for d in range(D)]}, "
                      f"conditions {torch.stack(conds).float().mean(1).cpu().numpy().round(2).tolist()}", flush=True)
                if rnd < args.rounds - 1:
                    xn = x.detach().clone()
                    score = loss + 1e4 * (~ok)
                    for d in range(D):
                        rows_d = torch.nonzero(dir_of == d).flatten()
                        order = rows_d[torch.argsort(score[rows_d])]
                        best = order[: R_ // 4]
                        parent = best[torch.randint(len(best), (len(order) - len(best),), device=dev, generator=gen)]
                        noise = torch.randn(len(parent), J, device=dev, generator=gen)
                        xn[order[len(best):]] = x.detach()[parent] + noise * torch.where(torch.arange(J, device=dev) < 7, 0.08, 0.25)
                    x = xn
        if not bool(ok.any()):
            return None, None
        score = torch.where(ok, loss, torch.full_like(loss, float("inf")))
        i = int(score.argmin())
        return q_r[i].detach().clone(), int(dir_of[i])

    def shifted(q0, d, theta, mode, f_off, t_off, lift=0.0):
        """``q0`` moved so the pads sit at the new offsets (a short descent from q0: the same contact, nearer or deeper)."""
        x = from_q(q0[None]).clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.004)
        dirs = torch.tensor([d], device=dev)
        geo["lift"] = lift
        for _ in range(500 if lift == 0.0 else 1500):
            loss, _, _ = terms(to_q(x), dirs, theta, mode, f_off, t_off)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            q1 = to_q(x)
            _, ck, _ = terms(q1, dirs, theta, mode, f_off, t_off)
        geo["lift"] = 0.0
        print(f"[probe]   {mode} offsets {f_off * 1e3:+.1f} / {t_off * 1e3:+.1f} mm, lift {lift * 1e3:.0f} mm: pads off target {float(ck['contact_mm']):.2f} / {float(ck['thumb_mm']):.2f} mm, "
              f"joints moved {float((q1[0] - q0).abs().max()):.3f} rad", flush=True)
        return q1[0].detach()

    # ---- recording
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    flagged = [i for i, g_ in enumerate(grid) if g_.get("pic")]
    pic_envs = torch.as_tensor(flagged or sorted(set(np.linspace(0, n - 1, min(N_PIC, n)).round().astype(int).tolist())), device=dev)
    tip_names = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
    digit_tip = torch.tensor([tip_names.index(f) for f in DIGITS], device=dev)

    def plane(pts):
        c = pts.mean(1, keepdim=True)
        _, _, vh = torch.linalg.svd(pts - c, full_matrices=False)
        nrm = vh[:, 2]
        return c[:, 0], nrm * torch.sign(nrm[:, 2:3] + 1e-9)

    def shell_penetration():
        """``(n,)`` [m] how far the deepest finger link is inside a plate's contact shell: the shell minus PhysX's
        separation of the colliders (``backends/rigid/penetration.py`` counts only what is past the whole shell)."""
        depth = torch.zeros(n, device=dev)
        pen = backend.penetration
        for view, sensor_env, _finger, _plate_moving in pen.views or []:
            _f, _p, _n, separation, pair_counts, pair_starts = view.get_contact_data(dt=pen.physics_dt)
            pair_counts = pair_counts.to(dev).long()
            num = int(pair_counts.sum())
            if num == 0:
                continue
            counts = pair_counts.flatten()
            pair_of = torch.repeat_interleave(torch.arange(counts.numel(), device=dev), counts)
            rank = torch.arange(num, device=dev) - (torch.cumsum(counts, 0) - counts)[pair_of]
            idx = pair_starts.to(dev).long().flatten()[pair_of] + rank
            d_ = (margin - separation.to(dev).reshape(-1)[idx]).clamp(min=0.0)
            depth.scatter_reduce_(0, sensor_env[pair_of // pair_counts.shape[1]], d_, "amax")
        return depth

    scene_rec = None
    if args.record:
        from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene

        scene_rec = PhysxScene(inner)
        rec_envs = pic_envs.cpu().tolist()
        rec_idx = [(k, torch.as_tensor([inst[w] for w in rec_envs if w in inst], device=dev), {w: j for j, w in enumerate(x for x in rec_envs if x in inst)})
                   for k, (_a, _r, inst, _b) in enumerate(scene_rec.assets)]
        rec_shapes = {w: [(s_.key, s_.label, s_.verts, s_.faces, s_.kind, s_.rgb) for s_ in scene_rec.shapes(w)] for w in rec_envs}
        rec_origin = inner.scene.env_origins.cpu().numpy()

    class Rec:
        def __init__(self, name):
            self.name, self.d, self.dead, self.marks = name, {}, torch.zeros(n, dtype=torch.bool, device=dev), {}
            self.frames = {w: [] for w in rec_envs} if scene_rec is not None else None
            peak["dof_vel"].zero_()
            peak["root_speed"].zero_()

        def mark(self, label):
            self.marks[label] = len(self.d.get("hinge", []))

        def step(self, q):
            _, _, term, trunc, _ = step_env(q)
            self.dead |= term | trunc
            pts = inner.cloth_points_w() - origin[:, None]
            hq = plate_view.get_dof_positions()[env_row]
            force = backend.finger_contact_force()
            with torch.no_grad():
                p, _ = world_points(robot.data.joint_pos)
            dist = []
            for idx in (g.moving_idx, g.stationary_idx):
                c, nrm = plane(pts[:, idx])
                s = ((p - c[:, None]) * nrm[:, None]).sum(-1)                # (n, points) signed distance to the half's plane
                dist.append(torch.stack([torch.where(pad_masks[f], s.abs(), torch.full_like(s, 9.0)).amin(-1) for f in range(5)], -1))
            row = dict(hinge=torch.rad2deg(hq * fsign), hinge_vel=plate_view.get_dof_velocities()[env_row] * fsign,
                       points=pts, root_vel=plate_view.get_root_velocities()[env_row], force=force[:, digit_tip] if force is not None else torch.zeros(n, 5, 2, device=dev),
                       pad_dist=torch.stack(dist, -1), peak_dof_vel=peak["dof_vel"].clone(), peak_root_speed=peak["root_speed"].clone(),
                       dead=self.dead.clone(), slab_depth=backend.penetration._read_depth(), shell_pen=shell_penetration(), hand=p[pic_envs][:, pic_pts], joint_err=(robot.data.joint_pos - q).abs().amax(-1))
            peak["dof_vel"].zero_()
            peak["root_speed"].zero_()
            for k, v in row.items():
                self.d.setdefault(k, []).append(v.detach().cpu())
            if self.frames is not None:
                pose = {k: torch.cat([scene_rec.assets[k][0].data.body_pos_w[idx], scene_rec.assets[k][0].data.body_quat_w[idx]], dim=-1).cpu().numpy()
                        for k, idx, _m in rec_idx if idx.numel()}
                for w in rec_envs:
                    f = {}
                    for k, _idx, m in rec_idx:
                        if w in m:
                            p_ = pose[k][m[w]].copy()
                            p_[:, :3] -= rec_origin[w]
                            f[k] = p_.astype(np.float32)
                    self.frames[w].append(f)

        def save(self, **extra):
            arr = {k: torch.stack(v).numpy().astype(np.float32 if k != "dead" else bool) for k, v in self.d.items()}
            np.savez_compressed(out_dir / f"{self.name}.npz", **arr, marks=json.dumps(self.marks), **extra)
            if self.frames is not None:
                import pickle

                with open(out_dir / f"{self.name}_rec.pkl", "wb") as h:
                    pickle.dump(dict(shapes=rec_shapes, frames=self.frames, marks=self.marks, dt=float(env_cfg.sim.dt) * decim, table_top=table_top, shell=margin), h)
            print(f"[probe] {self.name}: {len(self.d['hinge'])} steps, {int(self.dead.sum())} envs terminated; saved", flush=True)

    def set_direction(d):
        sheet_yaw[:] = math.atan2(float(m_all[d, 1]), float(m_all[d, 0]))

    def hinge_rows(deg):
        return (full * deg / 180.0).expand(n, -1).clone()

    def place_sheet(root, deg):
        h = hinge_rows(deg)
        plate_view.set_root_transforms(root, rows)
        plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        plate_view.set_dof_positions(h, rows)
        plate_view.set_dof_velocities(torch.zeros_like(h), rows)
        return h

    def ramp(rec, qa, qb, steps):
        for i in range(steps):
            s = (i + 1) / steps
            rec.step(((1 - s) * qa + s * qb).expand(n, J))

    def hold(rec, q, steps):
        for _ in range(steps):
            rec.step(q.expand(n, J))

    meta = dict(grid=grid, args=vars(args), hydra=hydra_args, sim_dt=float(env_cfg.sim.dt), decimation=decim, table_top=table_top, sheet_mid=hinge_z,
                shell=PH, half_side=L, moving_idx=g.moving_idx.cpu().tolist(), stationary_idx=g.stationary_idx.cpu().tolist(), hinges=art_joints,
                moving_hinge=is_moving_hinge.cpu().tolist(), pic_envs=pic_envs.cpu().tolist(), digits=DIGITS, hand_is_pad=pt_pad[pic_pts].cpu().tolist(), sheet_mass_g=float(mass0[0].sum()) * 1e3,
                phases={})

    # ---- release
    if "release" in args.tests:
        set_direction(2)
        for deg in RELEASE_ANGLES:
            root = fresh()
            rec = Rec(f"release_{deg:.0f}")
            pin["root"], pin["hinge"] = root, place_sheet(root, deg)
            hold(rec, q_home, 3)
            pin["root"], pin["hinge"] = None, None
            rec.mark("release")
            hold(rec, q_home, int(args.release_steps))
            rec.save()
            meta["phases"][rec.name] = dict(test="release", angle=deg, direction=2)

    # ---- press and pinch
    for test, mode, theta_deg, depths in (("press", "press", 0.0, PRESS_DEPTHS), ("press_edge", "press", 0.0, EDGE_DEPTHS), ("pinch", "pinch", PINCH_ANGLE, PINCH_DEPTHS)):
        if test not in args.tests:
            continue
        theta = math.radians(theta_deg)
        geo["edge"], geo["thumb"] = (EDGE_ZONE, (L - EDGE_ZONE[1], L - EDGE_ZONE[0])) if test == "press_edge" else (EDGE_IN, THUMB_CREASE)
        q0, d = solve(theta, mode)
        if q0 is None:
            print(f"[probe] {test}: NO feasible pose, skipped", flush=True)
            continue
        print(f"[probe] {test}: pose in direction {list(DIRECTIONS)[d]}", flush=True)
        set_direction(d)
        q_pre = shifted(q0, d, theta, mode, PRE, PRE)
        for depth in depths:
            q_in = shifted(q0, d, theta, mode, -depth, -depth)
            root = fresh()
            hinge_now, _ = frame_now()
            print(f"[probe] {test} {depth * 1e3:.0f} mm: hinge in the sim {hinge_now.median(0).values.cpu().numpy().round(4).tolist()}, "
                  f"solved for {hinge_dir[d].cpu().numpy().round(4).tolist()}", flush=True)
            rec = Rec(f"{test}_{depth * 1e3:.0f}mm")
            pin["root"], pin["hinge"] = root, place_sheet(root, theta_deg)
            qn = q_pre.expand(n, J).contiguous()
            robot.write_joint_state_to_sim(qn, torch.zeros_like(qn))
            hold(rec, q_pre, 10)
            if mode == "press":
                pin["root"], pin["hinge"] = (root if args.pin_root else None), None
                hold(rec, q_pre, 10)
            rec.mark("close")
            ramp(rec, q_pre, q0, 30)
            hold(rec, q0, 10)
            pin["root"], pin["hinge"] = (root if args.pin_root and mode == "press" else None), None
            rec.mark("free")
            hold(rec, q0, 30)
            rec.mark("push")
            ramp(rec, q0, q_in, 30)
            rec.mark("hold")
            hold(rec, q_in, 60)
            q_from, q_to = q_in, q_pre
            if test == "pinch":
                q_from, q_to = shifted(q_in, d, theta, mode, -depth, -depth, lift=LIFT), shifted(q_pre, d, theta, mode, PRE, PRE, lift=LIFT)
                rec.mark("lift")
                ramp(rec, q_in, q_from, 40)
                hold(rec, q_from, 30)
            rec.mark("open")
            ramp(rec, q_from, q_to, 20)
            rec.mark("after")
            hold(rec, q_to, 90)
            pin["root"] = None
            rec.save(q_pre=q_pre.cpu().numpy(), q0=q0.cpu().numpy(), q_in=q_in.cpu().numpy())
            meta["phases"][rec.name] = dict(test=mode, variant=test, depth=depth, angle=theta_deg, direction=d)

    (out_dir / "meta.json").write_text(json.dumps(meta))
    print(f"[probe] wrote {out_dir}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
