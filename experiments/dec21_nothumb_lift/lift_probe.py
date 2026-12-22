"""Can the arm and hand lift the moving half of a plate to 30 deg with the fingers other than the thumb?

Mainly an IK feasibility test, checked in physics with the plate fixed to the table. One env per (fold
direction, hand strategy). The hand holds a fixed posture. The four non-thumb fingers' distal links are
steered as one frame: their mean tip-end point C and their mean direction (finger axis f, pad normal n).
Every waypoint's arm pose is solved before anything moves: damped least squares on the URDF's arm chain,
8 restarts, the real joint limits; the hand taken as it hangs from link7 after the settle. Each solution
is then checked against the table, the plate at that waypoint's angle, and the thumb.

    top_to_bottom   the moving half on the far side (-y), turned over toward the robot
    bottom_to_top   the moving half on the near side (+y), turned over away from the robot
    left_to_right   the moving half on the robot's left (+x: the robot at +y looks toward -y)
    right_to_left   the moving half on the robot's right (-x)

Plate frame: h the hinge's midpoint, m from the hinge out over the moving half, L half the side; the
moving half at angle t has in-plane direction m_t and normal n_t.

--mode flat (the whole lift, the pry included):
    high / hover   C 3 cm past the outer edge, the fingers' lowest point 10 / 3 cm above the table
    lower          C 1.2 cm past the edge, the fingers' lowest point `press` below the table top
    push           C to 1.5 cm in under the edge at that height (a force command, not a pose)
    lift 5..50     under the plate: the fingers' highest point inside the plate's outline 1 mm below its
                   underside, C 8 mm in from the outer edge, the fingers turned with the plate

--mode raised (the carry: the plate's edge already up at --raised_deg, the hinge held there until the
fingers are under it, then let go):
    high           C 4 cm past the edge, the fingers' lowest point 10 cm above the table
    hover / slide  C from 3 cm outside the raised edge to 8 mm inside it, on the underside's plane
    lift           from raised_deg + 5 to 50 deg, as in flat

The stationary half is pinned to the table in every physics step (both modes): the plate cannot slide.

IK feasible (per waypoint): C within 5 mm and the finger frame within 3 deg; no part of the arm, palm or
thumb more than 2 mm into the table, no finger more than 2 mm into it (lower / push: the press + 2 mm);
with the plate up or under it: no link through or inside the moving half; under it (hover, slide, lift):
the thumb at least 3 mm from the moving half, and (C inside the outline) a non-thumb finger within 3 mm
of the underside.

Physics success: the moving half reaches 30 deg (``ClothTask.fold_angle``) after the release, with no
failure termination up to then, at least one non-thumb finger pressing it (>= 0.1 N) at that step, and
the thumb never pressing it (>= 0.1 N) before. The thumb may touch the stationary half.

    experiments/dec21_nothumb_lift/run.sh --mode raised [--contact_margin 0.005] [--out <json>]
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
parser.add_argument("--experiment", default="experiments/dec21_nothumb_lift/lift_probe.yaml")
parser.add_argument("--mode", choices=("flat", "raised"), default="raised")
parser.add_argument("--raised_deg", type=float, default=15.0)
parser.add_argument("--contact_margin", type=float, default=0.0, help="the plates' contact shell [m] (dec20: 0, dec15: 0.005)")
parser.add_argument("--out", default="experiments/dec21_nothumb_lift/results/lift_probe.json")
parser.add_argument("--capture", default="", help="comma-separated env ids: an interactive HTML replay of each (wandb cloth viewer)")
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

# Fold direction -> the moving half's direction m in the world (robot base at +y, facing -y).
DIRECTIONS = {
    "top_to_bottom": (0.0, -1.0),
    "bottom_to_top": (0.0, 1.0),
    "left_to_right": (1.0, 0.0),
    "right_to_left": (-1.0, 0.0),
}
ROLLS = {"pad_down": 0.0, "pad_up": 180.0, "side_a": 90.0, "side_b": -90.0}
PITCHES_DEG = (10.0, 30.0, 50.0, 70.0)
YAWS_DEG = (-45.0, 0.0, 45.0)
PRESS_M = (0.002, 0.006)
CURLS = {"straight": (0.0, 0.0, 0.0), "curled": (0.3, 0.4, 0.3), "hook": (0.5, 1.2, 0.8)}   # mcp_flex, pip, dip
THUMBS = {                                                                                # cmc_flex, cmc_abd, mcp, ip
    "zero": (0.0, 0.0, 0.0, 0.0),
    "flex_in": (1.29, -1.48, 0.0, 0.0),
    "flex_out": (-0.35, 0.70, 0.0, 0.0),
}
VARIANTS = [
    dict(direction=d, roll=r, pitch_deg=p, yaw_deg=y, press=pr, curl=c, thumb=t)
    for d, r, p, y, pr, c, t in itertools.product(DIRECTIONS, ROLLS, PITCHES_DEG, YAWS_DEG, PRESS_M, CURLS, THUMBS)
]

FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")
TIP_END = 0.0257          # tip end on the distal link's -z [m] (collision mesh)
LIFT_DEG = 30.0
FORCE_N = 0.1
HALF_SIDE = 0.075
HALF_THICK = 0.0005
UNDER_GAP = 0.001         # the fingers' highest point this far below the underside
CONTACT_IN = 0.008        # C this far in from the outer edge under the plate
TABLE_HALF = (0.30, 0.20)
ARM_LINKS = [f"link{i}" for i in range(1, 8)]
REACH_M, REACH_DEG, DEPTH_M, THUMB_GAP, TOUCH_M = 0.005, 3.0, 0.002, 0.003, 0.003
SETTLE, HOLD = 60, 60
LIFT_A = np.arange(5.0, 51.0, 5.0)

# Waypoints: (name, steps, plate angle [deg], rule, along m [m] (past the edge for "table", from the hinge
# along m_t for "under"), the table rule's value: the fingers' lowest point above the table [m] or "-press").
if args.mode == "flat":
    WAYPOINTS = (
        [("high", 150, 0.0, "table", 0.03, 0.10), ("hover", 60, 0.0, "table", 0.03, 0.03), ("lower", 60, 0.0, "table", 0.012, "-press")]
        + [(f"push{k}", 15, 0.0, "table", float(s), "-press") for k, s in enumerate(np.linspace(0.012, -0.015, 7)[1:])]
        + [(f"lift{int(a)}", 12, float(a), "under", HALF_SIDE - CONTACT_IN, None) for a in LIFT_A]
    )
else:
    _r = float(args.raised_deg)
    WAYPOINTS = (
        [("high", 150, _r, "table", 0.04, 0.10), ("hover", 60, _r, "under", HALF_SIDE + 0.03, None)]
        + [(f"slide{k}", 20, _r, "under", float(d), None) for k, d in enumerate(np.linspace(HALF_SIDE + 0.03, HALF_SIDE - CONTACT_IN, 5)[1:])]
        + [(f"lift{int(a)}", 12, float(a), "under", HALF_SIDE - CONTACT_IN, None) for a in LIFT_A if a > _r]
    )
RELEASE = next(i for i, w in enumerate(WAYPOINTS) if w[0].startswith("lift"))   # raised: the hinge let go here
UPTO_30 = [i for i, w in enumerate(WAYPOINTS) if not w[0].startswith("lift") or w[2] <= LIFT_DEG]


def frame(f, n):
    """(..., 3, 3) rotation with columns f, n (made orthogonal to f), f x n."""
    f = lm.normalize(f)
    n = lm.normalize(n - (n * f).sum(-1, keepdim=True) * f)
    return torch.stack((f, n, torch.cross(f, n, dim=-1)), dim=-1)


def rotate(axis, angle, v):
    return lm.quat_apply(lm.quat_from_angle_axis(angle, axis), v)


def rotvec(R):
    """(..., 3, 3) -> (..., 3) axis-angle."""
    return lm.axis_angle_from_quat(lm.quat_from_matrix(R))


class ArmChain:
    """The URDF's base_link -> link7 chain (7 revolute joints) as batched torch FK."""

    def __init__(self, urdf: str, device) -> None:
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
        self.R0, self.t0, self.axis = [], [], []
        for link in ARM_LINKS:
            j = joints[link]
            R, t = robot_surface._origin(j)
            self.R0.append(torch.tensor(R, dtype=torch.float32, device=device))
            self.t0.append(torch.tensor(t, dtype=torch.float32, device=device))
            self.axis.append(torch.tensor([float(v) for v in j.find("axis").get("xyz").split()], device=device))

    def joint(self, k: int, q: torch.Tensor):
        """(R, t) of link k+1 in its parent's frame at joint angle q (B,)."""
        Rq = lm.matrix_from_quat(lm.quat_from_angle_axis(q, self.axis[k].expand(q.shape[0], 3)))
        return self.R0[k] @ Rq, self.t0[k].expand(q.shape[0], 3)

    def forward(self, q: torch.Tensor, R_base: torch.Tensor, t_base: torch.Tensor) -> list:
        """[(R, t) world] of link1 .. link7 for arm joints q (B, 7)."""
        out, R, t = [], R_base, t_base
        for k in range(7):
            Rj, tj = self.joint(k, q[:, k])
            t = t + (R @ tj[..., None])[..., 0]
            R = R @ Rj
            out.append((R, t))
        return out


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    n = len(VARIANTS)
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    env_cfg.rigid_cloth.contact_margin = float(args.contact_margin)
    disable_randomization(env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    dev = inner.device
    robot, task, backend, layout = inner.robot, inner.task, inner.backend, inner.robot_layout
    plate_view = backend.pool._arts[0].root_physx_view            # the one pool shape, every env
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    assert sorted(row_env.tolist()) == list(range(n)), "one plate articulation per env"

    # --- per-env strategy
    m_xy = torch.tensor([DIRECTIONS[v["direction"]] for v in VARIANTS], device=dev)
    m = torch.cat((m_xy, torch.zeros(n, 1, device=dev)), dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
    lat = torch.cross(up, m, dim=-1)
    sheet_yaw = torch.atan2(m_xy[:, 1], m_xy[:, 0])        # plate2's +x half moves
    roll = torch.deg2rad(torch.tensor([ROLLS[v["roll"]] for v in VARIANTS], device=dev))
    pitch = torch.deg2rad(torch.tensor([v["pitch_deg"] for v in VARIANTS], device=dev))
    hand_yaw = torch.deg2rad(torch.tensor([v["yaw_deg"] for v in VARIANTS], device=dev))
    press = torch.tensor([v["press"] for v in VARIANTS], device=dev)
    u = rotate(up, hand_yaw, -m)                           # the fingers point from the edge toward the hinge, +- yaw
    f_d = torch.cos(pitch)[:, None] * u - torch.sin(pitch)[:, None] * up
    n_d = rotate(f_d, roll, -(torch.sin(pitch)[:, None] * u + torch.cos(pitch)[:, None] * up))
    R_fingers = frame(f_d, n_d)
    lift_axis = lm.normalize(torch.cross(m, up, dim=-1))   # turns m toward +z

    def plate_dirs(theta):
        """(m_t, n_t) of the moving half at angle theta (n,) [rad]."""
        c, s = torch.cos(theta)[:, None], torch.sin(theta)[:, None]
        return c * m + s * up, -s * m + c * up

    names = list(robot.data.joint_names)
    hand_pose = torch.zeros(n, len(names), device=dev)
    for i, v in enumerate(VARIANTS):
        for finger in FINGERS:
            for joint, q in zip(("mcp_flex", "pip", "dip"), CURLS[v["curl"]]):
                hand_pose[i, names.index(f"r_{finger}_{joint}")] = q
        for joint, q in zip(("cmc_flex", "cmc_abd", "mcp", "ip"), THUMBS[v["thumb"]]):
            hand_pose[i, names.index(f"r_thumb_{joint}")] = q
    hand_ids = torch.as_tensor(layout.hand_joint_ids, device=dev)
    arm_ids = torch.as_tensor(layout.arm_joint_ids, device=dev)
    lo, hi = layout.joint_pos_limits[0, :, 0], layout.joint_pos_limits[0, :, 1]
    hand_pose = torch.maximum(torch.minimum(hand_pose, hi), lo)
    q_home = layout.default_joint_pos[:, arm_ids]
    arm_lo, arm_hi = lo[arm_ids], hi[arm_ids]

    # --- the sheet at the table centre at each env's yaw; the policy's action mapping off; the plate pinned
    def write_sheet(env_ids, pose_w):
        backend.pool.place(env_ids, pose_w[:, :2], sheet_yaw[env_ids])
    backend.write_sheet = write_sheet
    inner.controller.process = lambda actions, start: None

    pin = {"root": None, "hinge": None}         # view rows: (n, 7) root transform (xyzw); (n, 1) hinge angle; None: free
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

    body_names = list(robot.body_names)
    link_body = [body_names.index(name) for name in ARM_LINKS]
    distal = [body_names.index(f"r_{f}_distal") for f in FINGERS]
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    surf_name = np.array([body_names[b] for b in surf["body"]])
    finger_of = np.full(len(surf_name), -1)
    for k, f in enumerate(FINGERS):
        finger_of[np.char.startswith(surf_name, f"r_{f}_")] = k
    sel_finger = np.nonzero(finger_of >= 0)[0]
    sel_finger = sel_finger[:: max(1, len(sel_finger) // 1500)]
    sel_rest = np.nonzero((finger_of < 0) & (np.char.startswith(surf_name, "r_") | (surf_name == "link7")))[0]
    sel_rest = sel_rest[:: max(1, len(sel_rest) // 800)]
    sel_arm = np.nonzero(np.isin(surf_name, ["link3", "link4", "link5", "link6"]))[0]
    sel_arm = sel_arm[:: max(1, len(sel_arm) // 600)]
    sel_hand = np.concatenate((sel_finger, sel_rest))
    n_finger = len(sel_finger)
    all_sel_name = np.concatenate((surf_name[sel_hand], surf_name[sel_arm]))
    point_body = torch.as_tensor(np.concatenate((surf["body"][sel_hand], surf["body"][sel_arm])), device=dev)
    point_finger = torch.as_tensor(np.concatenate((finger_of[sel_hand], np.full(len(sel_arm), -1))), device=dev)
    point_thumb = torch.as_tensor(np.char.startswith(all_sel_name, "r_thumb_"), device=dev)
    n_body = len(body_names)
    thumb = task.thumb
    others = [i for i in range(5) if i != thumb]
    tip_names = [s[2:-len("_distal")] for s in layout.spec.fingertip_link_names]
    chain = ArmChain(env_cfg.assets.robot_urdf, dev)

    targets = inner.controller.targets
    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step_env(arm):
        targets[:, arm_ids] = arm
        targets[:, hand_ids] = hand_pose[:, hand_ids]
        inner.controller.prev_targets = targets.clone()
        return env.step(zero)

    capture = [int(i) for i in args.capture.split(",") if i]
    viewers = {}
    if capture:
        from isaacsimenvs.scripts.visualization.wandb_viewer.cloth_viewer import ClothPoseViewerWrapper

        out_dir = Path(args.out).with_suffix("")
        for i in capture:
            viewers[i] = ClothPoseViewerWrapper(env, output_dir=out_dir, capture_len=10**6, env_id=i)
            viewers[i]._frames = []

    def record():
        for w in viewers.values():
            w._frames.append(w._capture_frame())

    # --- settle: the sheet lands, then is pinned (raised: its hinge set up and held)
    env.reset()
    raised = math.radians(args.raised_deg)
    hinge_sign = 1.0
    for k in range(SETTLE):
        if k == 30:
            pin["root"] = plate_view.get_root_transforms().clone()
            stat_flat = inner.cloth_points_w()[:, task.geometry.stationary_idx].clone()
            if args.mode == "raised":
                pin["hinge"] = torch.full((n, plate_view.max_dofs), raised, device=dev)
        if k == 40 and args.mode == "raised":
            got = float(torch.rad2deg(task.fold_angle(inner._step_state[1].fold_error)).median())
            if got < 0.5 * args.raised_deg:
                hinge_sign = -1.0
                pin["hinge"][:] = -raised
            print(f"[probe] hinge at +{args.raised_deg:g} deg read {got:.1f} deg: sign {hinge_sign:+g}", flush=True)
        step_env(q_home)
        record()
    angle0 = torch.rad2deg(task.fold_angle(inner._step_state[1].fold_error))
    print(f"[probe] after the settle: fold angle {float(angle0.min()):.1f} .. {float(angle0.max()):.1f} deg", flush=True)

    # --- the plan
    table_top = stat_flat[..., 2].mean(1) - HALF_THICK - float(args.contact_margin)   # 1 mm plate on its shell
    # The hinge's midpoint, on the plate's mid-plane: the flat stationary half's centroid + L/2 along m.
    h = stat_flat.mean(1) + 0.5 * HALF_SIDE * m
    pts = inner.cloth_points_w()
    moving = pts[:, task.geometry.moving_idx].mean(1) - h
    cos = (lm.normalize(moving[:, :2]) * m_xy).sum(-1)
    print(f"[probe] moving half along m: cos min {float(cos.min()):.3f}; table top {float(table_top.mean()):.4f}", flush=True)
    assert float(cos.min()) > 0.99, "a sheet's moving half is not where its direction puts it"
    origin = inner.scene.env_origins

    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    q_now = robot.data.joint_pos[:, arm_ids]
    R1, t1 = lm.matrix_from_quat(bq[:, link_body[0]]), bp[:, link_body[0]]
    Rj, tj = chain.joint(0, q_now[:, 0])                                 # link1 = base . joint1
    R_base = R1 @ Rj.transpose(1, 2)
    t_base = t1 - (R_base @ tj[..., None])[..., 0]
    fk = chain.forward(q_now, R_base, t_base)
    R7, t7 = lm.matrix_from_quat(bq[:, link_body[6]]), bp[:, link_body[6]]
    fk_err_m = float((fk[6][1] - t7).norm(dim=-1).max())
    fk_err_deg = float(torch.rad2deg(rotvec(fk[6][0].transpose(1, 2) @ R7).norm(dim=-1)).max())
    print(f"[probe] arm FK vs sim at link7: {fk_err_m * 1e3:.2f} mm, {fk_err_deg:.2f} deg", flush=True)
    assert fk_err_m < 2e-3 and fk_err_deg < 0.5, "the URDF chain does not match the sim's arm"

    # The hand as it hangs from link7, in link7's frame: tip ends, finger frame, surface points.
    def in_link7(p):
        return (p - t7[:, None]) @ R7
    dq = bq[:, distal]
    tips = bp[:, distal] + lm.quat_apply(dq, torch.tensor([0.0, 0.0, -TIP_END], device=dev).expand(n, 4, 3))
    c_local = in_link7(tips).mean(1)
    f_w = lm.quat_apply(dq, torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 4, 3)).mean(1)
    n_w = lm.quat_apply(dq, torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, 4, 3)).mean(1)
    RD_local = R7.transpose(1, 2) @ frame(f_w, n_w)
    hb = torch.as_tensor(surf["body"][sel_hand], device=dev)
    hand_w = bp[:, hb] + lm.quat_apply(bq[:, hb], torch.as_tensor(surf["offset"][sel_hand], device=dev).expand(n, -1, -1))
    hand_local = in_link7(hand_w)
    arm_link = torch.tensor([link_body.index(int(b)) for b in surf["body"][sel_arm]], device=dev)
    arm_off = torch.as_tensor(surf["offset"][sel_arm], device=dev)

    RS = 8                                                               # IK restarts
    rep = lambda x: x.repeat_interleave(RS, 0)  # noqa: E731
    Rb, tb, c_loc, RD_loc, hand_loc = rep(R_base), rep(t_base), rep(c_local), rep(RD_local), rep(hand_local)
    org, ttop, hh, ll, prs = rep(origin), rep(table_top), rep(h), rep(lat), rep(press)

    def pose(q):
        fk = chain.forward(q, Rb, tb)
        R7_, t7_ = fk[6]
        return fk, R7_, t7_, t7_ + (R7_ @ c_loc[..., None])[..., 0], R7_ @ RD_loc

    def points(fk):
        """(B, P, 3) the hand's points then the arm's, world."""
        R7_, t7_ = fk[6]
        hand = t7_[:, None] + hand_loc @ R7_.transpose(1, 2)
        Rk = torch.stack([fk[k][0] for k in range(7)], 1)[:, arm_link]   # (B, Pa, 3, 3)
        tk = torch.stack([fk[k][1] for k in range(7)], 1)[:, arm_link]
        arm = tk + (Rk @ arm_off[None, :, :, None])[..., 0]
        return torch.cat((hand, arm), 1)

    def plate_coords(p, m_t, n_t):
        """(a along m_t from the hinge, b lateral, c along n_t) of points p, relative to the moving half."""
        rel = p - hh[:, None]
        return (rel * m_t[:, None]).sum(-1), (rel * ll[:, None]).sum(-1), (rel * n_t[:, None]).sum(-1)

    def rule_offset(fingers, C, rule, m_t, n_t):
        """How far the rule's extreme finger point is from C along the rule's direction: table, the
        lowest point along +z; under, the highest along n_t inside the plate's outline (all of them
        when none is inside)."""
        if rule == "table":
            return fingers[..., 2].min(-1).values - C[:, 2]
        a, b, c = plate_coords(fingers, m_t, n_t)
        inside = (a > -0.002) & (a < HALF_SIDE) & (b.abs() < HALF_SIDE)
        top_in = torch.where(inside, c, torch.full_like(c, -math.inf)).max(-1).values
        top = torch.where(inside.any(-1), top_in, c.max(-1).values)
        return top - ((C - hh) * n_t).sum(-1)

    def check(fk, theta_deg, rule, along, value, m_t, n_t):
        """bad (B,) and its parts: the table depth of the arm / palm / thumb and of the fingers, plate
        hit, the thumb's gap to the moving half, which fingers touch its underside (B, 4)."""
        p = points(fk)
        rel = p[..., :2] - org[:, None, :2]
        on_table = (rel[..., 0].abs() < TABLE_HALF[0]) & (rel[..., 1].abs() < TABLE_HALF[1])
        depth = (ttop[:, None] - p[..., 2]).clamp(min=0.0) * on_table
        is_finger = point_finger >= 0
        depth_rest = (depth * ~is_finger).amax(-1)
        depth_finger = (depth * is_finger).amax(-1)
        allow = DEPTH_M + (prs if value == "-press" else 0.0)
        bad = (depth_rest > DEPTH_M) | (depth_finger > allow)
        plate_hit = torch.zeros_like(bad)
        thumb_gap = torch.full_like(depth_rest, math.inf)
        contact = torch.zeros(bad.shape[0], 4, dtype=torch.bool, device=dev)
        if rule == "under" or theta_deg > 0.0:
            a, b, c = plate_coords(p, m_t, n_t)
            inside = (a > 0.0) & (a < HALF_SIDE) & (b.abs() < HALF_SIDE)
            above = (inside & (c > HALF_THICK + 1e-3)).float()
            below = (inside & (c < -HALF_THICK - 1e-3)).float()
            idx = point_body.expand(p.shape[0], -1)
            z = torch.zeros(p.shape[0], n_body, device=dev)
            crossing = (z.scatter_reduce(1, idx, above, "amax") * z.scatter_reduce(1, idx, below, "amax")).amax(-1) > 0
            plate_hit = crossing | (inside & (c.abs() < HALF_THICK)).any(-1)
            gap = torch.where(inside, (c.abs() - HALF_THICK).clamp(min=0.0), torch.full_like(c, math.inf))
            thumb_gap = torch.where(point_thumb, gap, torch.full_like(gap, math.inf)).amin(-1)
            for k in range(4):
                contact[:, k] = torch.where(point_finger == k, gap, torch.full_like(gap, math.inf)).amin(-1) < TOUCH_M
            bad = bad | plate_hit
            if rule == "under":
                bad = bad | (thumb_gap < THUMB_GAP)
                if along < HALF_SIDE:              # C under the plate: a finger must be touching it
                    bad = bad | ~contact.any(-1)
        return bad, depth_rest, depth_finger, plate_hit, thumb_gap, contact

    W_ROT = 0.1   # m per rad

    def solve(name, theta_deg, rule, along, value, q_prev, iters=100):
        """The best of RS damped least-squares runs per env (dict of (n, ...) tensors)."""
        theta = torch.deg2rad(torch.full((n,), theta_deg, device=dev))
        m_t, n_t = plate_dirs(theta)
        if rule == "table":
            C_base = h + (HALF_SIDE + along) * m
            C_base[:, 2] = 0.0
            target = table_top - press if value == "-press" else table_top + value
            nu = up
            R_goal = R_fingers
        else:
            C_base = h + along * m_t
            target = torch.full((n,), -(HALF_THICK + UNDER_GAP), device=dev)
            nu = n_t
            R_goal = lm.matrix_from_quat(lm.quat_from_angle_axis(theta, lift_axis)) @ R_fingers
        g = torch.Generator(device=dev).manual_seed(0)
        init = arm_lo + (arm_hi - arm_lo) * torch.rand(n, RS, 7, device=dev, generator=g)
        init[:, 0], init[:, 1] = q_prev, q_home
        init[:, 2:4] = (q_prev[:, None] + 0.3 * (init[:, 2:4] - q_prev[:, None])).clamp(arm_lo, arm_hi)
        q = init.reshape(-1, 7)
        Cb, Rg, tg, mt, nt, nub = rep(C_base), rep(R_goal), rep(target), rep(m_t), rep(n_t), rep(nu)
        eye = torch.eye(7, device=dev)

        def goal(q):
            """C's goal: C_base, moved along the rule's direction until its extreme finger point is at target."""
            _, R7_, t7_, C, _ = pose(q)
            fingers = t7_[:, None] + hand_loc[:, :n_finger] @ R7_.transpose(1, 2)
            off = rule_offset(fingers, C, rule, mt, nt)
            return Cb + (tg - off)[:, None] * nub

        def error(q, Cg):
            _, _, _, C, RD = pose(q)
            return torch.cat((Cg - C, W_ROT * rotvec(Rg @ RD.transpose(1, 2))), -1)

        for _ in range(iters):
            Cg = goal(q)
            e = error(q, Cg)
            eps = 1e-4
            J = torch.stack([(error(q + eps * eye[k], Cg) - e) / -eps for k in range(7)], -1)
            step = torch.linalg.solve(J.transpose(1, 2) @ J + 1e-4 * eye, J.transpose(1, 2) @ e[..., None])[..., 0]
            step = step * (0.2 / step.abs().amax(-1, keepdim=True).clamp(min=0.2))
            q = torch.maximum(torch.minimum(q + step, arm_hi), arm_lo)
        Cg = goal(q)
        fk, _, _, C, RD = pose(q)
        e_m = (Cg - C).norm(dim=-1)
        e_deg = torch.rad2deg(rotvec(Rg @ RD.transpose(1, 2)).norm(dim=-1))
        bad, d_rest, d_finger, plate_hit, thumb_gap, contact = check(fk, theta_deg, rule, along, value, mt, nt)
        jump = (q.reshape(n, RS, 7) - q_prev[:, None]).abs().amax(-1)
        reached = (e_m < REACH_M) & (e_deg < REACH_DEG)
        score = (e_m / REACH_M + e_deg / REACH_DEG).reshape(n, RS) + 10.0 * bad.reshape(n, RS) + 0.5 * jump
        best = score.argmin(-1)
        pick = lambda x: x.reshape(n, RS, *x.shape[1:])[torch.arange(n, device=dev), best]  # noqa: E731
        return dict(name=name, q=pick(q), ok=pick(reached & ~bad), e_m=pick(e_m), e_deg=pick(e_deg), d_rest=pick(d_rest),
                    d_finger=pick(d_finger), plate_hit=pick(plate_hit), thumb_gap=pick(thumb_gap), contact=pick(contact))

    plan, q_prev = [], q_now.clone()
    for name, _steps, theta_deg, rule, along, value in WAYPOINTS:
        wp = solve(name, theta_deg, rule, along, value, q_prev)
        plan.append(wp)
        q_prev = wp["q"]
        print(f"[probe] plan {name}: feasible {int(wp['ok'].sum())}/{n}", flush=True)
    feasible = torch.stack([plan[i]["ok"] for i in UPTO_30], -1).all(-1)
    for d in DIRECTIONS:
        rows = torch.tensor([v["direction"] == d for v in VARIANTS], device=dev)
        print(f"[probe] {d}: IK feasible to 30 deg {int((feasible & rows).sum())}/{int(rows.sum())}", flush=True)

    # --- run the plan
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    rec = {k: torch.full((n,), v, device=dev) for k, v in (
        ("max_angle", 0.0), ("step_30", -1.0), ("thumb_moving_N", 0.0), ("thumb_stationary_N", 0.0),
        ("dead_step", -1.0), ("angle_release", math.nan), ("angle_lift_end", math.nan))}
    fingers_30 = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    fingers_max = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    dead_reason = [""] * n
    schedule = [(i, k) for i, w in enumerate(WAYPOINTS) for k in range(w[1])] + [(len(WAYPOINTS) - 1, None)] * HOLD
    step, q_from, current = SETTLE, q_now.clone(), 0
    released = args.mode == "flat"
    for i, k in schedule:
        if i != current:
            q_from, current = plan[current]["q"], i
        if i == RELEASE and not released:
            pin["hinge"], released = None, True
            rec["angle_release"] = torch.rad2deg(task.fold_angle(inner._step_state[1].fold_error))
        s = 1.0 if k is None else (k + 1) / WAYPOINTS[i][1]
        s = s * s * (3.0 - 2.0 * s)
        _, _, terminated, truncated, _ = step_env(torch.lerp(q_from, plan[i]["q"], s))
        record()

        state, view = inner._step_state
        angle = torch.rad2deg(task.fold_angle(view.fold_error))
        force = backend.finger_contact_force()                         # (N, 5, 2): moving, stationary
        pressing = force[..., 0] >= FORCE_N
        live = alive.clone()
        watch = live & (rec["step_30"] < 0)
        rec["thumb_moving_N"] = torch.where(watch, torch.maximum(rec["thumb_moving_N"], force[:, thumb, 0]), rec["thumb_moving_N"])
        rec["thumb_stationary_N"] = torch.where(watch, torch.maximum(rec["thumb_stationary_N"], force[:, thumb, 1]), rec["thumb_stationary_N"])
        if released:
            better = live & (angle > rec["max_angle"])
            rec["max_angle"] = torch.where(better, angle, rec["max_angle"])
            fingers_max = torch.where(better[:, None], pressing, fingers_max)
            first = watch & (angle >= LIFT_DEG)
            rec["step_30"] = torch.where(first, torch.full_like(angle, step), rec["step_30"])
            fingers_30 = torch.where(first[:, None], pressing, fingers_30)
        done = (terminated | truncated) & alive
        for e in torch.nonzero(done).flatten().tolist():
            dead_reason[e] = ",".join(k_ for k_, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
        rec["dead_step"] = torch.where(done, torch.full_like(angle, step), rec["dead_step"])
        alive &= ~done
        if step == SETTLE + sum(w[1] for w in WAYPOINTS) - 1:
            rec["angle_lift_end"] = torch.where(alive, angle, torch.full_like(angle, math.nan))
        if step % 60 == 0:
            print(f"[probe] step {step} ({WAYPOINTS[i][0]}) alive {int(alive.sum())}/{n} max angle {float(rec['max_angle'].max()):.1f} deg "
                  f">=30: {int((rec['step_30'] >= 0).sum())}", flush=True)
        step += 1
    rec["angle_end"] = torch.where(alive, angle, torch.full_like(angle, math.nan))
    for i, w in viewers.items():
        v = VARIANTS[i]
        tag = "_".join(str(v[k]) for k in ("direction", "roll", "pitch_deg", "yaw_deg", "press", "curl", "thumb"))
        html = w.output_dir / f"env{i:04d}_{tag}.html"
        html.write_text(w._build_html(w._frames), encoding="utf-8")
        print(f"[probe] wrote {html}", flush=True)

    # --- results
    out = []
    for i, v in enumerate(VARIANTS):
        r = {k: float(t[i]) for k, t in rec.items()}
        r["ik"] = {
            wp["name"]: dict(ok=bool(wp["ok"][i]), mm=round(float(wp["e_m"][i]) * 1e3, 2), deg=round(float(wp["e_deg"][i]), 2),
                             table_mm=round(float(wp["d_rest"][i]) * 1e3, 1), finger_table_mm=round(float(wp["d_finger"][i]) * 1e3, 1),
                             plate_hit=bool(wp["plate_hit"][i]), thumb_gap_mm=round(min(float(wp["thumb_gap"][i]), 1.0) * 1e3, 1),
                             contact=[FINGERS[k] for k in range(4) if bool(wp["contact"][i, k])])
            for wp in plan
        }
        r["ik_feasible"] = bool(feasible[i])
        r["ik_first_fail"] = next((plan[j]["name"] for j in UPTO_30 if not bool(plan[j]["ok"][i])), None)
        r["fingers_at_30"] = [tip_names[k] for k in range(5) if bool(fingers_30[i, k])]
        r["fingers_at_max"] = [tip_names[k] for k in range(5) if bool(fingers_max[i, k])]
        r["dead_reason"] = dead_reason[i]
        r["success"] = bool(
            r["step_30"] >= 0
            and not (0 <= r["dead_step"] <= r["step_30"])
            and any(bool(fingers_30[i, k]) for k in others)
            and r["thumb_moving_N"] < FORCE_N
        )
        out.append({**v, **r})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(mode=args.mode, raised_deg=args.raised_deg, contact_margin=args.contact_margin, lift_deg=LIFT_DEG,
                force_N=FORCE_N, experiment=args.experiment, reach_m=REACH_M, reach_deg=REACH_DEG,
                waypoints=[w[0] for w in WAYPOINTS], fk_err_m=fk_err_m, hinge_sign=hinge_sign)
    path.write_text(json.dumps({"meta": meta, "envs": out}))
    print(f"[probe] wrote {path}", flush=True)
    for d in DIRECTIONS:
        rows = [r for r in out if r["direction"] == d]
        feas = [r for r in rows if r["ik_feasible"]]
        print(f"[probe] {d}: IK feasible {len(feas)}/{len(rows)}, of those lifted to 30 deg in physics "
              f"{sum(r['success'] for r in feas)}, any success {sum(r['success'] for r in rows)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
