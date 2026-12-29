"""Scripted initial states for the fold on a split sheet, the pose chosen by the fold direction and the sheet's size. No policy.

Who lifts (always from the MIDDLE of the moving part's far edge, never a corner):
  top_to_bottom, right_to_left   the four non-thumb fingers, pads under the moving part, centred along the crease
  bottom_to_top, left_to_right   the thumb, pad under the moving part (on the slit of a split sheet: it carries both pieces)
What the other side of the hand does (`--other`):
  pinch   (a large sheet, it does not slide)  it closes on the moving part's upper face, opposite the lifter
  hold    (a small sheet, it slides)          it presses the stationary part onto the table, near the crease

Per angle and direction:
  1. solve   all 27 joints at once (Adam, the real limits through a sigmoid): the pads on their faces and facing them,
             no robot point in the plates (grown by their contact shell) or the table, the arm pulled weakly home.
  2. place   every hinge at the angle, the robot at the solution, joint targets 1 mm further into each contact.
  3. check   let go, wait, hold. Kept: no termination; the sheet still; the stationary part moved under 1 cm; the lifter
             and the other side both carry force; NO robot point deeper than 2 mm in a plate's contact shell.
  4. store   the state after the hold: joint positions / velocities, joint targets, the sheet's root pose / velocity and
             hinge angles / velocities. A state is labelled by the angle the sheet settled at.

    cluster/submit.sh --time=01:30:00 --job-name=reset_bank_pose_small_hold experiments/dec22_reset_bank/run_pose.sh --size 0.10 --other hold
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
parser.add_argument("--experiment", default="experiments/dec22_reset_bank/split_world.yaml")
parser.add_argument("--angles", type=float, nargs="+", default=[70.0, 55.0, 40.0, 25.0, 15.0], help="the angle the sheet is placed at; it settles lower")
parser.add_argument("--other", choices=("pinch", "hold"), default="hold", help="what the non-lifting side of the hand does")
parser.add_argument("--size", type=float, default=0.15, help="the sheet's side [m]")
parser.add_argument("--design", default="split_d0_a100")
parser.add_argument("--restarts", type=int, default=1024, help="solves per direction and angle; each round the worse three quarters restart from the better quarter")
parser.add_argument("--rounds", type=int, default=6)
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--per_cell", type=int, default=512, help="solutions checked in the sim per direction and angle")
parser.add_argument("--contact_margin", type=float, default=0.005, help="the plates' contact shell [m]")
parser.add_argument("--show", type=int, default=8, help="kept states per cell written with link frames, for the page")
parser.add_argument("--out", default="experiments/dec22_reset_bank/results/pose_15cm_hold")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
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
HALF_SIDE, HALF_THICK = args.size / 2, 0.0005
THUMB_LIFTS = ("bottom_to_top", "left_to_right")      # the thumb lifts in these directions, the four fingers in the others
GAP = 0.001               # the contact this far off the plate's shell
EDGE_IN = (0.010, 0.040)      # finger pads this far in from the moving part's outer edge
SIDE_IN = 0.012           # and at least this far from its side edges
CENTRE_MM = 8.0           # the lifter's contact (the four fingers' mean) this close to the middle of the edge
TOP_IN = (0.008, 0.045)   # --other pinch: the pads on the upper face this far in from the outer edge
OPPOSITE = 0.020          # and within this of the lifter along the crease
HOLD_CREASE = 0.010       # --other hold: the pads on the stationary part at least this far from the crease
MIN_ANGLE = 5.0           # a state whose sheet settled flatter than this is not a lifted state
PEN_MAX = 0.002           # a robot point may be this deep in a plate's contact shell after the hold
SLIT_CLEAR = 0.004        # and from the slit between the two moving pieces
THUMB_IN = 0.012          # the thumb's pad at least this far inside its face's outline
THUMB_CREASE = (0.010, 0.035)   # --thumb stationary: its pad this far from the crease, where it keeps the crease down
PAD_CONE = 0.6            # pad points: surface points whose direction off the link's axis is within ~53 deg of the pad normal
PAD_FACE = 0.82           # a pad faces its plate: cos of the angle between the pad normal and the plate's (~35 deg)
PAD_FACE_KEEP = 0.7       # the same after the hold (45 deg)
FACE_W = 900.0            # mm^2 per unit of (PAD_FACE - cos)^2
PRELOAD = 0.001           # joint targets this far into each contact
FLOOR_MM = 0.5
THUMB_GAP = 0.003
ARM_HOME_W = 6.0         # mm^2 per rad^2 of the arm off home
FORCE_N = 0.02
TABLE_HALF = (0.30, 0.20)
PIN_STEPS, SETTLE_STEPS, HOLD_STEPS, LONG_STEPS = 3, 30, 15, 45
COUNT_N = 0.1             # the task counts a finger from this force (multi_finger.contact_force)
STILL_DEG = 2.0           # the sheet's angle may change this much over the hold
MAX_ANGLE_ERR, MAX_SHIFT = 5.0, 0.01


def fold_angle_deg(env) -> torch.Tensor:
    fold_error = env._step_state[1].fold_error
    return torch.rad2deg(2.0 * torch.acos((fold_error / env.task.flat_fold_err).clamp(0.0, 1.0)))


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
    D, P = len(DIRECTIONS), args.per_cell
    n = D * P
    margin = float(args.contact_margin)
    design = yaml.safe_load(next((Path(isaacsimenvs.__file__).parent / "tasks/cloth/config/designs").rglob(f"{args.design}.yaml")).read_text())
    fold = next(iter(design["folds"].values()))[0]                       # hinge child -> its angle at the full fold [deg]
    moving_plates = {k: v for k, v in design["plates"].items() if min(p[0] for p in v) >= 0.0}
    assert len(moving_plates) == 2, "two moving pieces"
    slit_u = sorted(max(p[1] for p in v) for v in moving_plates.values())[0]      # the slit, in units of L along y
    PH = HALF_THICK + margin                 # the plate's half thickness with its shell
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    env_cfg.rigid_cloth.contact_margin = margin
    env_cfg.fold_pool.size_range = [args.size, args.size]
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

    dir_of_env = torch.arange(n, device=dev) // P
    m_all = torch.tensor(list(DIRECTIONS.values()), device=dev)
    sheet_yaw = torch.atan2(m_all[dir_of_env, 1], m_all[dir_of_env, 0])
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2], sheet_yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    plate_view = backend.pool._arts[0].root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    assert sorted(row_env.tolist()) == list(range(n)), "one plate articulation per env"
    env_row = torch.argsort(row_env)         # env -> its row
    full = []
    for nm in backend.pool._arts[0].joint_names:
        child = [c for c in fold if nm.endswith(c)]
        assert len(child) == 1, f"hinge joint {nm} matches {child} of {list(fold)}"
        full.append(math.radians(fold[child[0]]))
    full = torch.tensor(full, device=dev)                                  # (dofs,) each hinge at the full fold
    is_moving_hinge = torch.tensor([any(nm.endswith(c) for c in moving_plates) for nm in backend.pool._arts[0].joint_names], device=dev)
    print(f"[bank] sheet hinges {list(backend.pool._arts[0].joint_names)}, full fold {full.tolist()}, moving {is_moving_hinge.tolist()}", flush=True)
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
    for _ in range(30):
        step_env(q_home.expand(n, J))
    root0 = plate_view.get_root_transforms().clone()
    art = backend.pool._arts[0]
    piece_body = {k: [i for i, nm in enumerate(art.body_names) if nm.endswith(k)] for k in design["plates"]}
    assert all(len(v) == 1 for v in piece_body.values()), f"plate bodies {list(art.body_names)} against {list(design['plates'])}"
    piece_body = {k: v[0] for k, v in piece_body.items()}
    Rb0, tb0 = lm.matrix_from_quat(art.data.body_quat_w).clone(), art.data.body_pos_w.clone()      # the flat sheet's plate frames
    origin = inner.scene.env_origins
    stat = inner.cloth_points_w()[:, task.geometry.stationary_idx]
    mov0 = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None]
    hinge_env = (mov0.mean(1) + (stat - origin[:, None]).mean(1)) / 2
    hinge_z = float(stat[..., 2].mean())
    lat_env = torch.cross(up1.expand(n, 3), torch.cat((m_all[dir_of_env], torch.zeros(n, 1, device=dev)), -1), dim=-1)
    hinge_env[:, 2] = hinge_z
    table_top = hinge_z - PH
    hinge_dir = torch.stack([hinge_env[dir_of_env == d].mean(0) for d in range(D)])
    stat_c0 = (stat - origin[:, None]).mean(1)
    print(f"[bank] table top {table_top:.4f}, hinge z {hinge_z:.4f}, shell {margin * 1e3:.1f} mm; hinge (env frame) "
          f"{hinge_dir.cpu().numpy().round(4).tolist()}", flush=True)

    # the robot's base in the env frame, the URDF FK checked against the sim
    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(bq[0:1, b1]), bp[0:1, b1] - origin[0:1]
    eye, z3 = torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev)
    R1_0, t1_0 = tree.forward(robot.data.joint_pos[0:1], eye, z3)["link1"]
    R_base = R1 @ R1_0.transpose(1, 2)
    t_base = t1 - (R_base @ t1_0[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (bp[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    print(f"[bank] URDF FK vs sim: {err * 1e3:.3f} mm", flush=True)
    assert err < 2e-3

    # the sheet model against the sim: every hinge at 40 deg (pinned), then the moving pieces alone told apart
    th = math.radians(40.0)
    pin["root"] = root0
    pin["hinge"] = (full * th / math.pi).expand(n, -1).clone()
    for _ in range(4):
        step_env(q_home.expand(n, J))
    m3e = torch.cat((m_all[dir_of_env], torch.zeros(n, 1, device=dev)), -1)
    pts = inner.cloth_points_w() - origin[:, None] - hinge_env[:, None]
    mov_p, stat_p = pts[:, task.geometry.moving_idx], pts[:, task.geometry.stationary_idx]
    n_t = -math.sin(th) * m3e + math.cos(th) * up1
    off_plane = (mov_p * n_t[:, None]).sum(-1).abs().amax()
    print(f"[bank] sheet at 40 deg: moving points off the plane {float(off_plane) * 1e3:.2f} mm, stationary points z "
          f"{float(stat_p[..., 2].abs().amax()) * 1e3:.2f} mm", flush=True)
    assert off_plane < 2e-3 and stat_p[..., 2].abs().amax() < 2e-3, "the hinge angles do not give the fold"
    L = HALF_SIDE
    slit_b = slit_u * L * float(design.get("aspect", 1.0))
    print(f"[bank] moving pieces: slit at b = {slit_b * 1e3:.1f} mm (sheet y; b = up x m)", flush=True)
    pin["hinge"] = None
    pin["root"] = None

    # surface points by group; the pads
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname = np.array([body_names[b] for b in surf["body"]])
    DIGITS = FINGERS + ("thumb",)
    digit_of = np.full(len(sname), -1)
    for k, f in enumerate(DIGITS):
        digit_of[np.char.startswith(sname, f"r_{f}_")] = k
    distal = np.char.endswith(sname, "_distal") & (digit_of >= 0)
    # The pad normal in a distal link's frame: its joint turns about +x with flexion positive and the link runs along
    # -z, so flexing carries the tip towards +y. Checked below at home (palm to the table: the finger pads face down).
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
    print(f"[bank] pad points per digit {[int(m_.sum()) for m_ in pad_masks]} of {len(sel)} surface points", flush=True)
    distal_names = [f"r_{f}_distal" for f in DIGITS]

    def world_points(q):
        f = tree.forward(q, R_base, t_base)
        R = torch.stack([f[b][0] for b in pt_body_names], 1)[:, pt_body]
        t = torch.stack([f[b][1] for b in pt_body_names], 1)[:, pt_body]
        pads = torch.stack([f[b][0] @ pad_n for b in distal_names], 1)          # (B, 5, 3) pad normals, world
        return t + (R @ pt_off[None, :, :, None])[..., 0], pads

    with torch.no_grad():
        pads_home = world_points(q_home[None])[1][0]
    print(f"[bank] pad normals at home (z): {pads_home[:, 2].cpu().numpy().round(2).tolist()} (fingers, then the thumb)", flush=True)
    assert float(pads_home[:4, 2].mean()) < -0.3, "the finger pads do not face the table at home: the pad normal's sign is wrong"

    R_ = args.restarts
    B = D * R_
    dir_of = torch.arange(B, device=dev) // R_
    m = torch.cat((m_all[dir_of], torch.zeros(B, 1, device=dev)), -1)
    up = up1.expand(B, 3)
    lat = torch.cross(up, m, dim=-1)
    h = hinge_dir[dir_of]
    pinch = args.other == "pinch"
    lift_thumb = torch.tensor([d in THUMB_LIFTS for d in DIRECTIONS], device=dev)[dir_of]      # (B,)
    is_lifter = torch.stack([~lift_thumb] * 4 + [lift_thumb], 1)                                # (B, 5) DIGITS order

    def box(v, lo_, hi_):
        return (lo_ - v).clamp(min=0.0) ** 2 + (v - hi_).clamp(min=0.0) ** 2

    def faces(rel, p, theta):
        """Per surface point: the squared distance to the lifter's place (under the moving part's far edge) and to the
        other side's place (the moving part's upper face, or the stationary part's)."""
        m_t = math.cos(theta) * m + math.sin(theta) * up
        n_t = -math.sin(theta) * m + math.cos(theta) * up
        a = (rel * m_t[:, None]).sum(-1)
        b = (rel * lat[:, None]).sum(-1)
        c = (rel * n_t[:, None]).sum(-1)
        a0 = (rel * m[:, None]).sum(-1)
        sides = box(b, -L + SIDE_IN, L - SIDE_IN)
        under = box(a, L - EDGE_IN[1], L - EDGE_IN[0]) + sides + (c + PH + GAP) ** 2
        if pinch:
            other = box(a, L - TOP_IN[1], L - TOP_IN[0]) + sides + (c - PH - GAP) ** 2
        else:
            other = box(a0, -L + THUMB_IN, -HOLD_CREASE) + sides + (p[..., 2] - (table_top + 2 * PH + GAP)) ** 2
        return a, b, c, a0, n_t, under, other

    def terms(q, theta, hard=1.0):
        p, pads = world_points(q)
        rel = p - h[:, None]
        a, b, c, a0, n_t, under, other = faces(rel, p, theta)
        in_mov = (a > 0.0) & (a < L + margin) & (b.abs() < L + margin)
        on_stat = (a0 < 0.0) & (a0 > -L - margin) & (b.abs() < L + margin)
        plate = (PH + GAP - c.abs()).clamp(min=0.0) * in_mov
        floor_z = table_top + 2 * PH * on_stat
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (floor_z + GAP * on_stat - p[..., 2]).clamp(min=0.0) * on_table
        # each digit's best pad point for its place
        d2, bb = [], []
        for f in range(5):
            v, i = torch.where(pad_masks[f], torch.where(is_lifter[:, f, None], under, other), torch.full_like(under, 1.0)).min(-1)
            d2.append(v)
            bb.append(b.gather(1, i[:, None])[:, 0])
        d2, bb = torch.stack(d2, 1), torch.stack(bb, 1)                    # (B, 5)
        n_face = (pads * n_t[:, None]).sum(-1)
        facing = torch.where(is_lifter, n_face, -n_face if pinch else -pads[..., 2])     # (B, 5) cos between a pad and its face
        face_loss = ((PAD_FACE - facing).clamp(min=0.0) ** 2).sum(-1)
        # the lifter in the middle of the edge: the four fingers' mean on the sheet's centre line, the thumb on the slit
        fingers_b, thumb_b = bb[:, :4].mean(-1), bb[:, 4]
        lift_b = torch.where(lift_thumb, thumb_b, fingers_b)
        centre = lift_b - torch.where(lift_thumb, torch.full_like(lift_b, slit_b), torch.zeros_like(lift_b))
        slit = ((SLIT_CLEAR - (bb[:, :4] - slit_b).abs()).clamp(min=0.0) * ~lift_thumb[:, None]).amax(-1)     # lifting fingers off the slit
        opposite = torch.where(lift_thumb, fingers_b, thumb_b) - lift_b
        extra = centre ** 2 + slit ** 2 + (box(opposite, -OPPOSITE, OPPOSITE) if pinch else 0.0)
        loss = 1e6 * (d2.sum(-1) + extra) + FACE_W * face_loss \
            + hard * (((1e3 * plate) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1)) \
            + ARM_HOME_W * ((q[:, :7] - q_home[:7]) ** 2).sum(-1)
        into_plate = ((PH - c.abs()).clamp(min=0.0) * in_mov).amax(-1)
        above = (in_mov & (c > PH + GAP)).float()
        below = (in_mov & (c < -PH - GAP)).float()
        z = torch.zeros(B, len(pt_body_names), device=dev)
        idx = pt_body.expand(B, -1)
        crossing = (z.scatter_reduce(1, idx, above, "amax") * z.scatter_reduce(1, idx, below, "amax")).amax(-1) > 0
        big = torch.full_like(d2, -1.0)
        checks = dict(lift_mm=1e3 * torch.where(is_lifter, d2, big).amax(-1).clamp(min=0.0).sqrt(),
                      other_mm=1e3 * torch.where(is_lifter, big, d2).amax(-1).clamp(min=0.0).sqrt(),
                      plate_mm=1e3 * into_plate, crossing=crossing,
                      floor_mm=1e3 * (floor_z - p[..., 2]).clamp(min=0.0).mul(on_table).amax(-1),
                      face=facing.amin(-1), centre_mm=1e3 * centre.abs(), slit_mm=1e3 * slit,
                      opposite_ok=(opposite.abs() < OPPOSITE + 0.003) if pinch else torch.ones_like(crossing))
        return loss, checks, p

    digit_cols = torch.stack([torch.tensor([nm.startswith(f"r_{f}_") for nm in names], device=dev) for f in DIGITS])    # (5, J)

    def push_steps(q, theta):
        """``(B, 5, J)`` per digit: the joint change (that digit's own joints) that moves its contact point one metre
        further into its face, to first order."""
        q = q.detach().clone().requires_grad_(True)
        p, _ = world_points(q)
        a, b, c, a0, n_t, under, other = faces(p - h[:, None], p, theta)
        out = []
        for f in range(5):
            lf = is_lifter[:, f, None]
            push = torch.where(lf, c, -c if pinch else -p[..., 2])
            i = torch.where(pad_masks[f], torch.where(lf, under, other), torch.full_like(under, 1.0)).argmin(-1)
            g_, = torch.autograd.grad(push.gather(1, i[:, None]).sum(), q, retain_graph=True)
            g_ = g_ * digit_cols[f]
            out.append(g_ / (g_ ** 2).sum(-1, keepdim=True).clamp(min=1e-6))
        return torch.stack(out, 1).detach()

    thumb_idx = torch.nonzero(is_thumb).flatten()[::3]
    other_idx = torch.nonzero(hand_other).flatten()[::3]

    def to_q(x):
        return lo + (hi - lo) * torch.sigmoid(x)

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))

    g = torch.Generator(device=dev).manual_seed(0)
    thumb = task.thumb
    tip_names = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
    tip_digit = [DIGITS.index(nm) for nm in tip_names]             # the sim's fingertip order -> DIGITS
    others = [i for i in range(5) if i != thumb]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_joints = list(backend.pool._arts[0].joint_names)
    summary = dict(meta=dict(angles=args.angles, other=args.other, size=args.size, thumb_lifts=list(THUMB_LIFTS), pen_max=PEN_MAX, design=args.design, restarts=R_, rounds=args.rounds, per_cell=P, contact_margin=margin,
                             hold_steps=HOLD_STEPS, long_steps=LONG_STEPS, settle_steps=SETTLE_STEPS, force_n=FORCE_N, count_n=COUNT_N, still_deg=STILL_DEG, max_angle_err=MAX_ANGLE_ERR, max_shift_m=MAX_SHIFT,
                             plate_half_side=HALF_SIDE, table_top=table_top, hinge_z=hinge_z, joint_names=names,
                             fingertips=tip_names, experiment=args.experiment, sheet_hinges=art_joints,
                             plates=design["plates"], aspect=float(design.get("aspect", 1.0)), slit_b=slit_b,
                             hinge_stiffness=float(env_cfg.rigid_cloth.joint_stiffness)),
                   cells=[])
    bank = {}
    x_prev = None

    for deg in args.angles:
        theta = math.radians(deg)
        q_list, ok_list = [], []
        if x_prev is None:
            x = torch.randn(B, J, device=dev, generator=g)
            x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 0.7 * torch.randn(B, 7, device=dev, generator=g)
        else:   # the last angle's solutions, the sheet now lower
            x = x_prev + 0.05 * torch.randn(B, J, device=dev, generator=g)
        for rnd in range(args.rounds):
            x = x.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05 if rnd == 0 else 0.02)
            for it in range(args.iters):
                # the first round finds the contacts before it is held out of the plates and the table
                loss, _, _ = terms(to_q(x), theta, hard=0.02 if x_prev is None and rnd == 0 and it < args.iters // 2 else 1.0)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                q_r = to_q(x)
                loss, ck, p = terms(q_r, theta)
                self_mm = 1e3 * torch.cdist(p[:, thumb_idx], p[:, other_idx]).amin(-1).amin(-1)
                conds = [ck["lift_mm"] < 1.5, ck["other_mm"] < 1.5, (ck["plate_mm"] < 0.2) & ~ck["crossing"] & (ck["floor_mm"] < FLOOR_MM),
                         ck["face"] > PAD_FACE - 0.03, (ck["centre_mm"] < CENTRE_MM) & (ck["slit_mm"] < 1.0) & ck["opposite_ok"], self_mm > 2.0]
                ok_r = torch.stack(conds).all(0)
                why_solve = torch.stack(conds).float().mean(1)
                print(f"[bank]   {deg:.0f} deg round {rnd}: feasible {[int(ok_r[dir_of == d].sum()) for d in range(D)]}, "
                      f"conditions {why_solve.cpu().numpy().round(2).tolist()}", flush=True)
                if rnd == args.rounds - 1:
                    q_list.append(q_r.detach())
                    ok_list.append(ok_r)
                    x_keep = x.detach().clone()
                else:   # per direction: the better quarter stays, the rest restart from it with noise
                    xn = x.detach().clone()
                    score = loss + 1e4 * (~ok_r)
                    for d in range(D):
                        rows_d = torch.nonzero(dir_of == d).flatten()
                        order = rows_d[torch.argsort(score[rows_d])]
                        best = order[: R_ // 4]
                        par = best[torch.randint(len(best), (len(order) - len(best),), device=dev, generator=g)]
                        noise = torch.randn(len(par), J, device=dev, generator=g)
                        xn[order[len(best):]] = x.detach()[par] + noise * torch.where(torch.arange(J, device=dev) < 7, 0.08, 0.25)
                    x = xn
            del opt, loss, p
        x_prev = x_keep
        q, ok = torch.cat(q_list), torch.cat(ok_list)
        dir_all = dir_of
        feas = [int(ok[dir_all == d].sum()) for d in range(D)]
        share = why_solve.cpu().numpy().round(2).tolist()
        print(f"[bank] {deg:.0f} deg: solved {feas} of {R_} per direction (last round); share of solves meeting each condition "
              f"(lifter on / other side on / no penetration / pads face / in the middle / thumb clear of the fingers): {share}", flush=True)

        # the sim check: up to P solutions per direction, one env each
        env_sol = torch.full((n,), -1, device=dev, dtype=torch.long)
        for d in range(D):
            cand = torch.nonzero(ok & (dir_all == d)).flatten()
            cand = cand[torch.randperm(len(cand), device=dev, generator=g)][:P]
            env_sol[d * P: d * P + len(cand)] = cand
        active = env_sol >= 0
        q_env = torch.where(active[:, None], q[env_sol.clamp(min=0)], q_home.expand(n, J))
        # each digit's push direction, solved in the solver's batch layout (direction blocks of R_): the envs' blocks of P padded to R_
        q_pad = q_home.expand(B, J).clone()
        slot = (torch.arange(n, device=dev) // P) * R_ + torch.arange(n, device=dev) % P
        q_pad[slot] = q_env
        U = push_steps(q_pad, theta)[slot]                                  # (n, 5, J)
        env.reset()
        hinge_rows = (full * theta / math.pi).expand(n, -1).clone()
        pin["root"], pin["hinge"] = root0, hinge_rows
        plate_view.set_root_transforms(root0, rows)
        plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        plate_view.set_dof_positions(hinge_rows, rows)
        plate_view.set_dof_velocities(torch.zeros_like(hinge_rows), rows)
        robot.write_joint_state_to_sim(q_env, torch.zeros_like(q_env))
        dead = torch.zeros(n, dtype=torch.bool, device=dev)
        reason = [""] * n

        def step_checked(tg):
            _, _, term, trunc, _ = step_env(tg)
            done = (term | trunc) & ~dead
            for e in torch.nonzero(done).flatten().tolist():
                reason[e] = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
            dead.__ior__(done)

        def moving_angle():
            hq_ = plate_view.get_dof_positions()[env_row]
            return hq_, torch.rad2deg((hq_ * torch.sign(full))[:, is_moving_hinge])
        for _ in range(PIN_STEPS):
            step_checked(q_env)
        pin["root"], pin["hinge"] = None, None
        tgt_env = torch.minimum(torch.maximum(q_env + PRELOAD * U.sum(1) * active[:, None], lo), hi)
        for _ in range(SETTLE_STEPS):
            step_checked(tgt_env)
        _, ang_a = moving_angle()
        for _ in range(HOLD_STEPS):
            step_checked(tgt_env)
        dead10 = dead.clone()
        hq, ang_mov = moving_angle()
        angle10 = ang_mov.mean(-1)
        still = (ang_mov - ang_a).abs().amax(-1) <= STILL_DEG
        together = (ang_mov[:, 0] - ang_mov[:, 1]).abs() <= 8.0
        stat_c = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1)
        shift10 = (stat_c - stat_c0)[:, :2].norm(dim=-1)
        force = backend.finger_contact_force()                      # (n, 5, [moving, stationary])
        on_mov, on_stat_f = force[..., 0] >= FORCE_N, force[..., 1] >= FORCE_N
        lt = torch.tensor([d in THUMB_LIFTS for d in DIRECTIONS], device=dev)[dir_of_env]
        fingers_mov, fingers_stat = on_mov[:, others].sum(-1), on_stat_f[:, others].sum(-1)
        n_lift = torch.where(lt, on_mov[:, thumb].long(), fingers_mov)
        lift_ok = torch.where(lt, on_mov[:, thumb], fingers_mov >= 2)
        if pinch:
            other_ok = torch.where(lt, fingers_mov >= 1, on_mov[:, thumb])
        else:
            other_ok = torch.where(lt, fingers_stat >= 1, on_stat_f[:, thumb])
        n_count = torch.where(lt, (force[:, thumb, 0] >= COUNT_N).long(), (force[:, others, 0] >= COUNT_N).sum(-1))
        # penetration, measured in the sim: every hand point carried into each plate's own flat frame
        with torch.no_grad():
            pw = torch.cat([world_points(robot.data.joint_pos[i:i + 512])[0] for i in range(0, n, 512)]) + origin[:, None]
        Rb, tb = lm.matrix_from_quat(art.data.body_quat_w), art.data.body_pos_w
        pen = torch.zeros(n, device=dev)
        piece_T = {}
        for k, j in piece_body.items():
            Rrel = Rb0[:, j] @ Rb[:, j].transpose(1, 2)                                  # current -> flat
            flat = ((pw - tb[:, j, None]) @ Rrel.transpose(1, 2)) + tb0[:, j, None] - origin[:, None] - hinge_env[:, None]
            pa, pb_, pz = (flat * m3e[:, None]).sum(-1), (flat * lat_env[:, None]).sum(-1), flat[..., 2]
            xs, ys = [v[0] * L for v in design["plates"][k]], [v[1] * L * float(design.get("aspect", 1.0)) for v in design["plates"][k]]
            inside = (pa > min(xs) + 0.001) & (pa < max(xs) - 0.001) & (pb_ > min(ys) + 0.001) & (pb_ < max(ys) - 0.001)
            pen = torch.maximum(pen, ((PH - pz.abs()).clamp(min=0.0) * inside).amax(-1))
            R_fc = Rrel.transpose(1, 2)                                                  # flat -> current, about the hinge point
            H = origin + hinge_env
            piece_T[k] = (R_fc, (R_fc @ (H - tb0[:, j])[..., None])[..., 0] + tb[:, j] - H)
        clean = pen <= PEN_MAX
        state = dict(
            joint_pos=robot.data.joint_pos.clone(), joint_vel=robot.data.joint_vel.clone(), joint_targets=tgt_env.clone(),
            sheet_root=plate_view.get_root_transforms()[env_row].clone(), sheet_root_vel=plate_view.get_root_velocities()[env_row].clone(),
            hinge_pos=hq.clone(), hinge_vel=plate_view.get_dof_velocities()[env_row].clone(),
            env_origin=origin.clone(),
        )
        frames = tree.forward(robot.data.joint_pos, R_base, t_base)
        shift_vec = (stat_c - stat_c0).clone()
        for _ in range(LONG_STEPS - HOLD_STEPS):
            step_checked(tgt_env)
        angle30 = moving_angle()[1].mean(-1)
        base_ok = active & ~dead10 & still & together & (shift10 <= MAX_SHIFT) & (angle10 >= MIN_ANGLE)
        kept = base_ok & lift_ok & other_ok & clean
        stable = kept & ~dead & ((angle30 - angle10).abs() <= STILL_DEG)
        print(f"[bank] {deg:.0f} deg placed, settled at {float(angle10[active].median()) if bool(active.any()) else float('nan'):.0f} deg (median): kept {[int(kept[dir_of_env == d].sum()) for d in range(D)]} of "
              f"{[int(active[dir_of_env == d].sum()) for d in range(D)]}; still there at {LONG_STEPS} steps "
              f"{[int(stable[dir_of_env == d].sum()) for d in range(D)]}; kept if penetration were allowed "
              f"{[int((base_ok & lift_ok & other_ok)[dir_of_env == d].sum()) for d in range(D)]}; penetration median "
              f"{1e3 * float(pen[active].median()) if bool(active.any()) else 0.0:.1f} mm, angle change over the hold median "
              f"{float((ang_mov - ang_a).abs().amax(-1)[active].median()) if bool(active.any()) else 0.0:.1f} deg, shift median "
              f"{1e3 * float(shift10[active].median()) if bool(active.any()) else 0.0:.1f} mm; "
              f"terminated {int((dead10 & active).sum())}", flush=True)
        bank[f"{deg:.0f}"] = dict(**{k: v.cpu() for k, v in state.items()}, direction=dir_of_env.cpu(), kept=kept.cpu(), stable=stable.cpu(),
                                  angle=angle10.cpu(), angle_long=angle30.cpu(), shift=shift10.cpu(), finger_force=force.cpu(),
                                  n_lifting=n_lift.cpu(), n_at_count_force=n_count.cpu(), joint_solved=q_env.cpu(), penetration=pen.cpu(), other_ok=other_ok.cpu())
        for d, dname in enumerate(DIRECTIONS):
            e_d = dir_of_env == d
            act = active & e_d
            why = {}
            for e in torch.nonzero(act & ~kept).flatten().tolist():
                if bool(dead10[e]):
                    w = "terminated: " + reason[e]
                elif float(angle10[e]) < MIN_ANGLE:
                    w = "sheet fell flat"
                elif not bool(still[e]):
                    w = "sheet still moving"
                elif not bool(together[e]):
                    w = "the two moving pieces apart"
                elif float(shift10[e]) > MAX_SHIFT:
                    w = "sheet moved"
                elif not bool(lift_ok[e]):
                    w = "lifter carries no load"
                elif not bool(other_ok[e]):
                    w = "other side carries no load"
                else:
                    w = "penetration"
                why[w] = why.get(w, 0) + 1
            ks = torch.nonzero(kept & e_d).flatten()
            fing = {tip_names[i]: int(on_mov[ks, i].sum()) for i in range(5)}
            shown = []
            for e in ks[: args.show].tolist():
                shown.append(dict(
                    angle=round(float(angle10[e]), 1), angle_long=round(float(angle30[e]), 1), shift_mm=round(1e3 * float(shift10[e]), 1),
                    shift=[round(float(v), 4) for v in shift_vec[e, :2]], stable=bool(stable[e]),
                    hinges={art_joints[j][-2:]: round(float(torch.rad2deg(hq[e, j] * torch.sign(full[j]))), 1) for j in range(len(art_joints))},
                    force={tip_names[i]: round(float(force[e, i, 0]), 2) for i in range(5)},
                    force_stationary={tip_names[i]: round(float(force[e, i, 1]), 2) for i in range(5)},
                    q=[round(float(v), 4) for v in state["joint_pos"][e]], penetration_mm=round(1e3 * float(pen[e]), 1),
                    pieces={k: [round(float(v), 5) for v in R[e].flatten()] + [round(float(v), 5) for v in t[e]] for k, (R, t) in piece_T.items()},
                    frames={link: [round(float(v), 5) for v in R[e].flatten()] + [round(float(v), 5) for v in (t[e] - hinge_dir[d])]
                            for link, (R, t) in frames.items()}))
            summary["cells"].append(dict(
                direction=dname, m=[float(v) for v in m_all[d]], angle=deg, solved=feas[d], checked=int(act.sum()), kept=int(len(ks)),
                stable=int((stable & e_d).sum()), kept_if_penetration_allowed=int((base_ok & lift_ok & other_ok & e_d).sum()), lifter="thumb" if dname in THUMB_LIFTS else "fingers",
                penetration_mm_median=round(1e3 * float(pen[act].median()), 1) if int(act.sum()) else None,
                rejected=why, pressing_fingers=fing, n_lifting_hist=torch.bincount(n_lift[ks], minlength=5).tolist(),
                angle_min=round(float(angle10[ks].min()), 1) if len(ks) else None, angle_max=round(float(angle10[ks].max()), 1) if len(ks) else None,
                angle_mean=round(float(angle10[ks].mean()), 1) if len(ks) else None,
                shift_mm_median=round(1e3 * float(shift10[ks].median()), 1) if len(ks) else None,
                force_median=round(float(force[ks][:, others, 0].sum(-1).median()), 2) if len(ks) else None,
                thumb_force_median=round(float(force[ks, thumb].sum(-1).median()), 2) if len(ks) else None,
                arm_off_home_rad=round(float((state["joint_pos"][ks, :7] - q_home[:7]).abs().amax(-1).median()), 2) if len(ks) else None,
                shown=shown))
    torch.save(bank, out_dir / "bank.pt")
    (out_dir / "summary.json").write_text(json.dumps(summary))
    print(f"[bank] wrote {out_dir}/bank.pt and summary.json", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
