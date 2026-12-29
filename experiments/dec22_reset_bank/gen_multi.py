"""Scripted initial states for the fold on a split sheet: MANY kinds of pose, none prescribed. Training decides which it uses.

One run = one kind of pose, in all four fold directions, on sheets of every size (fold_pool.size_range) with the training's
plate physics (hinge_from_geometry, mass 1-10 x):
  --lifter fingers   the four non-thumb fingers' pads under the moving part, anywhere (off the slit)
  --lifter thumb     the thumb's pad under the moving part, anywhere along the fold direction, on the slit of the split sheet
                     (one digit under one piece would lift only that piece)
  --other pinch      the other side of the hand on the moving part's upper face, near the lifter
  --other hold       ... pressing the stationary part onto the table
  --other free       ... at least 1.5 cm clear of the sheet
  --roles thumb=under index=under    any other grouping, a role per digit (under / top / stat, the rest free): here the
                     thumb and the index finger lift, one under each moving piece, and the other three touch nothing
  --design <name>    another sheet (with env.fold_pool.shapes=[<name>]). When its moving half bends itself (strips, center_precise:
                     hinges beside the crease) the pose is solved on the half held flat, the contacts may lie on any of its pieces,
                     and a state's angle is that of the line from the crease to the far edge; `crease_angle` is the crease hinge's.

Per angle, each env has its own sheet (size, mass, hinge draw) and gets its own solve:
  1. solve   all 27 joints at once (Adam, the real limits through a sigmoid): the pads on their faces and facing them,
             no robot point in the plates (grown by their contact shell) or the table, the arm pulled weakly home.
  2. place   every hinge at the angle, the robot at the solution, joint targets 1 mm further into each contact.
  3. check   let go, wait, hold. Kept: no termination; the sheet still and not flat; the stationary part moved under 1 cm
             and tilted under 5 deg; the lifter carries load and the other side does what its kind says; no robot point
             deeper than 2 mm in a plate's contact shell.
  4. store   the state after the hold: joint positions / velocities, joint targets, the sheet's root pose / velocity and
             hinge angles / velocities, the sheet's size. A state is labelled by the angle the sheet settled at.

    cluster/submit.sh --time=01:30:00 --job-name=reset_bank_multi_fingers_pinch experiments/dec22_reset_bank/run_multi.sh --lifter fingers --other pinch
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
parser.add_argument("--experiment", default="experiments/dec22_reset_bank/multi_world.yaml")
parser.add_argument("--angles", type=float, nargs="+", default=[70.0, 55.0, 40.0, 25.0, 15.0], help="the angle the sheet is placed at; it settles lower")
parser.add_argument("--lifter", choices=("fingers", "thumb"), default="fingers")
parser.add_argument("--other", choices=("pinch", "hold", "free"), default="pinch", help="what the non-lifting side of the hand does")
parser.add_argument("--design", default="split_d0_a100")
parser.add_argument("--roles", nargs="+", default=None, metavar="DIGIT=ROLE",
                    help="instead of --lifter / --other, a role per digit (index, middle, ring, pinky, thumb): under (lifts), top (on the "
                         "moving part's upper face), stat (presses the stationary part); digits not named stay free")
parser.add_argument("--arm_home_w", type=float, default=6.0, help="mm^2 per rad^2 of the arm off home")
parser.add_argument("--under_from", type=float, default=0.25, help="the lifter's pads at least this share of the half's length from the crease")
parser.add_argument("--other_fingers", type=int, default=2, help="thumb lifts: this many of the four fingers pinch / hold (the rest only stay out of the sheet)")
parser.add_argument("--approach", action="store_true",
                    help="the states BEFORE the lift instead: the sheet flat and untouched, the hand on its way from home. The arrived pose is "
                         "the lifted pose at 15 deg with the whole hand moved straight out from under the sheet and down to the table (same "
                         "orientation); then the joint-space line from home to it at --fractions")
parser.add_argument("--fractions", type=float, nargs="+", default=[1.0, 2 / 3, 1 / 3], help="--approach: how far along home -> arrived; the first must be 1")
parser.add_argument("--handover", default=None, metavar="CHECKPOINT",
                    help="after the check, hand every state that held to this keypoint policy (its hand action is an absolute position, low-passed "
                         "against the stored target) and write handover.json: does the sheet stay up while the policy takes over")
parser.add_argument("--handover_steps", type=int, default=40)
parser.add_argument("--handover_expl_coef", type=float, default=50.0, help="the SAPG block the policy is run at")
parser.add_argument("--policy_config", default="pretrained_policy/config.yaml")
parser.add_argument("--restore", default=None, metavar="BANK",
                    help="no generation: restore states of this merged bank (merge_bank.py) in freshly drawn envs (--seed), each env a state of its "
                         "direction whose sheet is within --restore_tol of its own, hold the stored targets 45 steps and write restore.json")
parser.add_argument("--restore_tol", type=float, default=0.005, help="[m] sheet side")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--top_preload", type=float, default=0.004,
                    help="[m] the joint targets of the digits pressing from above (on the moving part's upper face or on the stationary part) this far "
                         "into the contact; the lifting digits 1 mm. At 1 mm a pinching digit carries almost no force (12-27: thumb median 0.0-0.06 N)")
parser.add_argument("--pull_from", type=float, default=15.0, help="--approach: [deg] the lifted pose that is pulled out from under the sheet")
parser.add_argument("--pull_bank", default=None, metavar="BANK", help="--approach: the lifted poses to pull out are this run's kept states at 15 deg (a bank.pt of the "
                    "same pose, made with the same --seed and --per_cell: env i is the same sheet) instead of a fresh solve")
parser.add_argument("--withdraw", default=None, metavar="APPROACH_BANK",
                    help="no solve: every lifted state of --pull_bank at --pull_from deg whose arrived pose is in this bank (the --approach run made from "
                         "it: env i is the same sheet) is restored, then its joint targets go from the lifted state's to the arrived pose in steps "
                         "(--withdraw_fractions). After each step the state is kept if a digit still carries the moving part, which is lower "
                         "than before: the states between flat and lifted (dec27_agentReset: a policy trained on the bank never got under the edge)")
parser.add_argument("--insert", action="store_true", help="--withdraw the other way: from the arrived pose (sheet flat, pads outside the edge) the targets go "
                    "to the lifted state's; kept = a digit carries the moving part at 3 deg or more. Can a scripted reach lift the flat sheet at all?")
parser.add_argument("--rest_deg", type=float, default=0.0, help="--insert: the moving pieces' hinge springs are neutral at this angle instead of flat (a "
                    "sheet whose edge does not lie on the table); the sheet first settles 60 steps and its resting angle is printed")
parser.add_argument("--withdraw_fractions", type=float, nargs="+", default=[0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
parser.add_argument("--settle_steps", type=int, default=30, help="policy steps between letting go and the check; a sheet with many hinges sags for seconds (their "
                    "damping is 1.5-3 x critical): 240")
parser.add_argument("--align", choices=("mean", "each"), default="mean", help="a pinch on a sheet that bends, one digit lifting: the digits on top opposite it "
                    "along the fold on average, or each of them (fewer poses at low angles)")
parser.add_argument("--load_mm", type=float, default=0.0, help="after letting go, over the first two thirds of the settling, a digit on the moving part that carries under "
                    "LOAD_N goes up to this much further into its face (a pinch on a sheet that bends: often only one of the fingers on top touches)")
parser.add_argument("--rounds", type=int, default=5, help="solve rounds; after each the worse three quarters restart from the better quarter")
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--per_cell", type=int, default=512, help="envs (sheets) per direction")
parser.add_argument("--contact_margin", type=float, default=0.005, help="the plates' contact shell [m]")
parser.add_argument("--show", type=int, default=8, help="kept states per cell written with link frames, for the page")
parser.add_argument("--out", default="experiments/dec22_reset_bank/results/multi_fingers_pinch")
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
HALF_THICK = 0.0005
GAP = 0.001               # the contact this far off the plate's shell
EDGE_IN = 0.008           # the lifter's pads at least this far in from the moving part's outer edge
UNDER_FROM = args.under_from
FREE_CLEAR = 0.015        # --other free: its pads this far from the sheet
MAX_TILT = 5.0            # deg the stationary part may tilt
SIDE_IN = 0.008           # and at least this far from its side edges
CENTRE_MM = 4.0           # the lifter's contact (the four fingers' mean) this close to the middle of the edge
TOP_IN = (0.008, 0.045)   # --other pinch: the pads on the upper face this far in from the outer edge
OPPOSITE_FOLD = 0.006     # a sheet that bends: a pinch's two sides also this close along the fold (else the pieces between them turn and one side comes off)
OPPOSITE = 0.030          # and within this of the lifter along the crease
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
ARM_HOME_W = args.arm_home_w
FORCE_N = 0.02
TABLE_HALF = (0.30, 0.20)
PIN_STEPS, SETTLE_STEPS, HOLD_STEPS, LONG_STEPS = 3, args.settle_steps, 15, 45
COUNT_N = 0.1             # the task counts a finger from this force (multi_finger.contact_force)
USED_N = 0.05             # a digit is USED from this force on its face; a named digit below it does not count in the state's label
LOAD_N, LOAD_STEP = 0.15, 0.00005   # --load_mm: a digit under this force goes this much [m] further in per policy step
STILL_DEG = 2.0           # the sheet's angle may change this much over the hold
MAX_ANGLE_ERR, MAX_SHIFT = 5.0, 0.01
# --approach: the arrived pose and what "untouched" means
PULL_FROM = args.pull_from          # deg: the arrived pose is the lifted pose at this angle, the whole hand moved out from under the sheet
OUT_FROM = 0.010                    # until its lifting pads are this far outside the moving part's far edge (off its contact shell)
LOW = 0.003                         # and down until its lowest point is this high above the table
PULL_MM = 3.0                       # the hand's points may miss the moved pose by this much (mean)
FLAT_DEG, FLAT_SHIFT = 2.0, 0.002   # the sheet stayed flat and in place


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
    crease_children = set(fold)
    bends = any(child not in crease_children for child in design["hinges"])      # the halves have hinges of their own beside the crease
    if bends:                   # no slit
        slit_u = 0.0
    else:
        assert len(moving_plates) == 2, "two moving pieces"
        slit_u = sorted(max(p[1] for p in v) for v in moving_plates.values())[0]      # the slit, in units of L along y
    PH = HALF_THICK + margin                 # the plate's half thickness with its shell
    env_cfg.scene.num_envs = n
    env_cfg.seed = args.seed
    env_cfg.rigid_cloth.contact_margin = margin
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
    controller_process = inner.controller.process
    inner.controller.process = lambda actions, start: None
    player, handover, last_obs = None, [], [None]
    if args.handover:
        from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer
        player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=args.handover, num_envs=n, device=str(inner.device),
                                  num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=args.handover_expl_coef)
    plate_view = backend.pool._arts[0].root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    assert sorted(row_env.tolist()) == list(range(n)), "one plate articulation per env"
    env_row = torch.argsort(row_env)         # env -> its row
    full = []
    for nm in backend.pool._arts[0].joint_names:
        child = [c for c in design["hinges"] if nm.endswith(c)]
        assert len(child) == 1, f"hinge joint {nm} matches {child} of {list(design['hinges'])}"
        full.append(math.radians(fold.get(child[0], 0.0)))
    full = torch.tensor(full, device=dev)                                  # (dofs,) each hinge at the full fold
    is_moving_hinge = torch.tensor([any(nm.endswith(c) for c in moving_plates if c in crease_children) for nm in backend.pool._arts[0].joint_names], device=dev)
    fold_sign = torch.where(full == 0.0, torch.ones_like(full), torch.sign(full))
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
    root_j = piece_body[next(k for k in design["plates"] if k not in fold)]          # the stationary root plate
    far_j = piece_body[max(moving_plates, key=lambda k: max(p[0] for p in moving_plates[k]))]        # the moving piece at the far edge
    # the piece whose tilt is limited: the root; on a sheet that bends the stationary half's outermost piece (the ones at the crease may bulge)
    still_j = piece_body[min((k for k in design["plates"] if k not in moving_plates), key=lambda k: min(p[0] for p in design["plates"][k]))] if bends else root_j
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
    aspect = float(design.get("aspect", 1.0))
    L_env = torch.as_tensor(backend.env_size_np, dtype=torch.float32, device=dev) / 2          # (n,) each env's half side
    print(f"[bank] sheet sides {2e2 * float(L_env.min()):.1f} to {2e2 * float(L_env.max()):.1f} cm; slit at {slit_u:+.2f} of the half side", flush=True)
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

    R_ = P                    # one solve per env: solver row i is env i (its direction, its sheet)
    B = D * R_
    L = L_env[:, None]        # (B, 1) against the surface points
    slit_b = slit_u * aspect * L_env
    dir_of = torch.arange(B, device=dev) // R_
    m = torch.cat((m_all[dir_of], torch.zeros(B, 1, device=dev)), -1)
    up = up1.expand(B, 3)
    lat = torch.cross(up, m, dim=-1)
    h = hinge_dir[dir_of]
    # a role per digit, DIGITS order (index, middle, ring, pinky, thumb): under / top / stat / free
    if args.roles:
        named = dict(item.split("=") for item in args.roles)
        short = {"index": "index_finger", "middle": "middle_finger", "ring": "ring_finger", "pinky": "pinky", "thumb": "thumb"}
        assert set(named) <= set(short) and set(named.values()) <= {"under", "top", "stat"}, f"--roles {args.roles}"
        role = [next((r for k, r in named.items() if short[k] == f), "free") for f in DIGITS]
        relax = 0                          # every named digit must be on its face
    else:
        other_role = {"pinch": "top", "hold": "stat", "free": "free"}[args.other]
        role = ["under"] * 4 + [other_role] if args.lifter == "fingers" else [other_role] * 4 + ["under"]
        relax = args.other_fingers if args.lifter == "thumb" and other_role != "free" else 0     # of the four fingers, this many count
    under_i = [f for f in range(5) if role[f] == "under"]
    top_i = [f for f in range(5) if role[f] == "top"]
    assert under_i, "no digit lifts"
    is_lifter = torch.tensor([r == "under" for r in role], device=dev).expand(B, 5)
    print(f"[bank] roles {dict(zip(DIGITS, role))}", flush=True)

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
        over_mov = (a > -margin) & (a < L + margin) & (b.abs() < L + margin)
        over_stat = (a0 < margin) & (a0 > -L - margin) & (b.abs() < L + margin)
        # free: the pad's clearance from the sheet (the moving part's plane inside its outline, the stationary part's top), wanted over FREE_CLEAR
        clear = torch.minimum(torch.where(over_mov, c.abs() - PH, torch.full_like(c, 1.0)),
                              torch.where(over_stat, p[..., 2] - table_top - 2 * PH, torch.full_like(c, 1.0)))
        cost = dict(under=box(a, UNDER_FROM * L, L - EDGE_IN) + sides + (c + PH + GAP) ** 2,
                    top=box(a, UNDER_FROM * L, L - EDGE_IN) + sides + (c - PH - GAP) ** 2,
                    stat=box(a0, -L + THUMB_IN, -HOLD_CREASE) + sides + (p[..., 2] - (table_top + 2 * PH + GAP)) ** 2,
                    free=(FREE_CLEAR - clear).clamp(min=0.0) ** 2)
        return a, b, c, a0, n_t, cost

    def terms(q, theta, hard=1.0):
        p, pads = world_points(q)
        rel = p - h[:, None]
        a, b, c, a0, n_t, cost = faces(rel, p, theta)
        in_mov = (a > 0.0) & (a < L + margin) & (b.abs() < L + margin)
        on_stat = (a0 < 0.0) & (a0 > -L - margin) & (b.abs() < L + margin)
        plate = (PH + GAP - c.abs()).clamp(min=0.0) * in_mov
        floor_z = table_top + 2 * PH * on_stat
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (floor_z + GAP * on_stat - p[..., 2]).clamp(min=0.0) * on_table
        # each digit's best pad point for its place
        d2, bb, aa = [], [], []
        for f in range(5):
            if role[f] == "free":       # its WORST pad point counts
                d2.append(torch.where(pad_masks[f], cost["free"], torch.zeros_like(c)).amax(-1))
                bb.append(torch.zeros(B, device=dev))
                aa.append(torch.zeros(B, device=dev))
                continue
            v, i = torch.where(pad_masks[f], cost[role[f]], torch.full_like(c, 1.0)).min(-1)
            d2.append(v)
            bb.append(b.gather(1, i[:, None])[:, 0])
            aa.append(a.gather(1, i[:, None])[:, 0])
        d2, bb = torch.stack(d2, 1), torch.stack(bb, 1)                    # (B, 5)
        used = torch.ones_like(is_lifter)
        if relax:                       # the thumb lifts and the four fingers pinch / hold: only the best `relax` of them count
            rank = d2[:, :4].argsort(-1).argsort(-1)
            used = torch.cat((rank < relax, used[:, 4:]), -1)
        d2 = d2 * used
        n_face = (pads * n_t[:, None]).sum(-1)
        want = dict(under=n_face, top=-n_face, stat=-pads[..., 2], free=torch.ones_like(n_face))
        facing = torch.stack([want[role[f]][:, f] for f in range(5)], 1)   # (B, 5) cos between a pad and its face
        facing = torch.where(used, facing, torch.ones_like(facing))
        face_loss = ((PAD_FACE - facing).clamp(min=0.0) ** 2).sum(-1)
        # the two moving pieces: one lifter sits on the slit and carries both, several have one at least under each and none on the slit
        side = bb[:, under_i] - slit_b[:, None]
        if bends:                       # no slit: the pads may lie on any piece
            centre = slit = both = torch.zeros(B, device=dev)
        elif len(under_i) == 1:
            centre, slit, both = side[:, 0], torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        else:
            centre = torch.zeros(B, device=dev)
            slit = (SLIT_CLEAR - side.abs()).clamp(min=0.0).amax(-1)
            both = (SLIT_CLEAR - side.amax(-1)).clamp(min=0.0) + (SLIT_CLEAR + side.amin(-1)).clamp(min=0.0)
        if top_i:                       # the digits on the upper face near the lifters along the crease
            top_b = (bb[:, top_i] * used[:, top_i]).sum(-1) / used[:, top_i].sum(-1)
            opposite = top_b - bb[:, under_i].mean(-1)
            if bends:
                aa = torch.stack(aa, 1)
                along = (aa[:, top_i] * used[:, top_i]).sum(-1) / used[:, top_i].sum(-1) - aa[:, under_i].mean(-1)
                if len(under_i) == 1 and args.align == "each":       # one digit lifts: EACH digit on top opposite it, one on another piece only turns that piece away
                    along = ((aa[:, top_i] - aa[:, under_i]).abs() * used[:, top_i]).amax(-1)
                centre = (along.abs() - OPPOSITE_FOLD).clamp(min=0.0)       # its limit after the solve: CENTRE_MM more
        else:
            opposite = torch.zeros(B, device=dev)
        extra = centre ** 2 + slit ** 2 + both ** 2 + box(opposite, -OPPOSITE, OPPOSITE)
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
                      face=facing.amin(-1), centre_mm=1e3 * centre.abs(), slit_mm=1e3 * torch.maximum(slit, both),
                      opposite_ok=opposite.abs() < OPPOSITE + 0.003)
        return loss, checks, p

    digit_cols = torch.stack([torch.tensor([nm.startswith(f"r_{f}_") for nm in names], device=dev) for f in DIGITS])    # (5, J)

    def push_steps(q, theta):
        """``(B, 5, J)`` per digit: the joint change (that digit's own joints) that moves its contact point one metre
        further into its face, to first order."""
        q = q.detach().clone().requires_grad_(True)
        p, _ = world_points(q)
        a, b, c, a0, n_t, cost = faces(p - h[:, None], p, theta)
        into = dict(under=c, top=-c, stat=-p[..., 2])
        out = []
        for f in range(5):
            if role[f] == "free":
                out.append(torch.zeros_like(q))
                continue
            i = torch.where(pad_masks[f], cost[role[f]], torch.full_like(c, 1.0)).argmin(-1)
            g_, = torch.autograd.grad(into[role[f]].gather(1, i[:, None]).sum(), q, retain_graph=True)
            near = cost[role[f]].gather(1, i[:, None]) < 0.003 ** 2          # a digit that is not on a face is not pushed
            g_ = g_ * digit_cols[f] * near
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
    summary = dict(meta=dict(angles=args.angles, lifter=args.lifter, other=args.other, roles=dict(zip(DIGITS, role)), sizes=[2 * float(L_env.min()), 2 * float(L_env.max())], pen_max=PEN_MAX, max_tilt=MAX_TILT, design=args.design, restarts=R_, rounds=args.rounds, per_cell=P, contact_margin=margin,
                             hold_steps=HOLD_STEPS, long_steps=LONG_STEPS, settle_steps=SETTLE_STEPS, force_n=FORCE_N, count_n=COUNT_N, used_n=USED_N, intended=None, still_deg=STILL_DEG, max_angle_err=MAX_ANGLE_ERR, max_shift_m=MAX_SHIFT,
                             table_top=table_top, hinge_z=hinge_z, joint_names=names,
                             fingertips=tip_names, experiment=args.experiment, sheet_hinges=art_joints,
                             plates=design["plates"], aspect=aspect, slit_u=slit_u, approach=args.approach, fractions=args.fractions if args.approach else None,
                             hinge_stiffness=float(env_cfg.rigid_cloth.joint_stiffness)),
                   cells=[])
    bank = {}
    x_prev = None

    if args.restore:
        bank_r = torch.load(args.restore, weights_only=False)
        g_r = torch.Generator().manual_seed(args.seed)
        size_env, dir_cpu = (2 * L_env).cpu(), dir_of_env.cpu()
        pick = torch.full((n,), -1, dtype=torch.long)
        for e in range(n):
            cand = torch.nonzero((bank_r["direction"] == dir_cpu[e]) & ((bank_r["size"] - size_env[e]).abs() <= args.restore_tol)).flatten()
            if len(cand):
                pick[e] = cand[torch.randint(len(cand), (1,), generator=g_r)]
        has = (pick >= 0).to(dev)
        idx = pick.clamp(min=0)
        q_r = torch.where(has[:, None], bank_r["joint_pos"][idx].to(dev), q_home.expand(n, J))
        tg_r = torch.where(has[:, None], bank_r["joint_targets"][idx].to(dev), q_home.expand(n, J))
        root_env = bank_r["sheet_root"][idx].to(dev).clone()
        root_env[:, :3] += origin
        env.reset()
        root_rows = torch.where(has[row_env, None], root_env[row_env], root0)
        hinge_rows = (bank_r["hinge_pos"][idx].to(dev) * has[:, None])[row_env]
        plate_view.set_root_transforms(root_rows, rows)
        plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        plate_view.set_dof_positions(hinge_rows, rows)
        plate_view.set_dof_velocities(torch.zeros_like(hinge_rows), rows)
        robot.write_joint_state_to_sim(q_r, torch.zeros_like(q_r))
        pin["root"], pin["hinge"] = root_rows, hinge_rows
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        for k in range(PIN_STEPS + LONG_STEPS):
            if k == PIN_STEPS:
                pin["root"], pin["hinge"] = None, None
            _, _, term, trunc, _ = step_env(tg_r)
            ended |= term | trunc
        hq_r = plate_view.get_dof_positions()[env_row]
        ang_r = torch.rad2deg((hq_r * torch.sign(full))[:, is_moving_hinge])
        shift_r = (plate_view.get_root_transforms()[env_row][:, :2] - root_env[:, :2]).norm(dim=-1)
        touch = (backend.finger_contact_force() >= FORCE_N).any(-1).any(-1)
        stage_r, angle_b = bank_r["stage"][idx].to(dev), bank_r["angle"][idx].to(dev)
        flat_r = stage_r < 0
        good = has & ~ended & torch.where(flat_r, (ang_r.abs().amax(-1) <= FLAT_DEG) & (shift_r <= FLAT_SHIFT) & ~touch,
                                           ((ang_r.mean(-1) - angle_b).abs() <= 3.0) & (shift_r <= MAX_SHIFT) & touch)
        off = (bank_r["size"][idx] - size_env).abs().to(dev)
        rows_out = []
        for name_, m_ in (("flat stage", flat_r), ("lifted", ~flat_r)):
            for lo_, hi_ in ((0.0, 0.001), (0.001, 0.0025), (0.0025, 0.005)):
                sel_ = has & m_ & (off >= lo_) & (off < hi_)
                rows_out.append(dict(stage=name_, size_off_mm=[1e3 * lo_, 1e3 * hi_], states=int(sel_.sum()), good=int((sel_ & good).sum()), ended=int((sel_ & ended).sum()),
                                     angle_change_median=round(float((ang_r.mean(-1) - angle_b)[sel_].median()), 1) if bool(sel_.any()) else None))
                print(f"[restore] {name_}, sheet off by {1e3 * lo_:.1f}-{1e3 * hi_:.1f} mm: {rows_out[-1]['good']} of {rows_out[-1]['states']} good, "
                      f"{rows_out[-1]['ended']} episodes ended, angle change median {rows_out[-1]['angle_change_median']}", flush=True)
        print(f"[restore] envs without a state within {1e3 * args.restore_tol:.1f} mm: {int((~has).sum())} of {n}", flush=True)
        (out_dir / "restore.json").write_text(json.dumps(dict(bank=args.restore, seed=args.seed, tol=args.restore_tol, rows=rows_out, no_state=int((~has).sum()))))
        torch.save(dict(pick=pick, good=good.cpu(), ended=ended.cpu(), size_off=off.cpu()), out_dir / "restore.pt")
        env.close()
        return
    if args.withdraw:
        lifted = torch.load(args.pull_bank, weights_only=False)[f"{PULL_FROM:.0f}"]
        arrived = torch.load(args.withdraw, weights_only=False)["-1"]
        assert torch.allclose(lifted["size"], (2 * L_env).cpu(), atol=1e-6) and torch.allclose(arrived["size"], lifted["size"], atol=1e-6), "not this run's sheets"
        pair = (lifted["stable"] & arrived["stable"]).to(dev)
        q0, tg0, tg1 = lifted["joint_pos"].to(dev), lifted["joint_targets"].to(dev), arrived["joint_targets"].to(dev)
        start = lifted
        if args.insert:
            start, q0, tg0, tg1 = arrived, arrived["joint_pos"].to(dev), tg1, tg0
        root_rows, hinge_rows = start["sheet_root"].to(dev)[row_env], start["hinge_pos"].to(dev)[row_env]
        env.reset()
        plate_view.set_root_transforms(root_rows, rows)
        plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        plate_view.set_dof_positions(hinge_rows, rows)
        plate_view.set_dof_velocities(torch.zeros_like(hinge_rows), rows)
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        pin["root"], pin["hinge"] = root_rows, hinge_rows
        ended = torch.zeros(n, dtype=torch.bool, device=dev)

        def step_w(tg):
            _, _, term, trunc, _ = step_env(tg)
            ended.__ior__(term | trunc)

        def angle_w():
            return torch.rad2deg((plate_view.get_dof_positions()[env_row] * torch.sign(full))[:, is_moving_hinge])
        for k in range(PIN_STEPS + HOLD_STEPS):
            if k == PIN_STEPS:
                pin["root"], pin["hinge"] = None, None
            step_w(tg0)
        if args.insert and args.rest_deg > 0.0:
            rest = (full / math.pi * math.radians(args.rest_deg) * is_moving_hinge).expand(n, -1).clone()
            plate_view.set_dof_position_targets(rest[row_env].contiguous(), rows)
            for _ in range(60):
                step_w(tg0)
            a_rest = angle_w().mean(-1)[pair]
            size_p = (2 * L_env)[pair]
            print(f"[insert] springs neutral at {args.rest_deg:.0f} deg: the sheet rests at {float(a_rest.quantile(0.1)):.1f} / {float(a_rest.median()):.1f} / {float(a_rest.quantile(0.9)):.1f} deg "
                  f"(10 % / median / 90 %); sheets under 15 cm {float(a_rest[size_p < 0.15].median()):.1f}, over 20 cm {float(a_rest[size_p > 0.20].median()):.1f}; ended {int((pair & ended).sum())}", flush=True)
        angle_start, s_prev = angle_w().mean(-1), 0.0
        for s_now in args.withdraw_fractions:
            for k in range(40):                                                    # 2/3 s per step of the way
                step_w(tg0 + (s_prev + (s_now - s_prev) * (k + 1) / 40) * (tg1 - tg0))
            tg = tg0 + s_now * (tg1 - tg0)
            for _ in range(HOLD_STEPS):
                step_w(tg)
            ang_a = angle_w()
            state = dict(
                joint_pos=robot.data.joint_pos.clone(), joint_vel=robot.data.joint_vel.clone(), joint_targets=tg.clone(),
                sheet_root=plate_view.get_root_transforms()[env_row].clone(), sheet_root_vel=plate_view.get_root_velocities()[env_row].clone(),
                hinge_pos=plate_view.get_dof_positions()[env_row].clone(), hinge_vel=plate_view.get_dof_velocities()[env_row].clone(), env_origin=origin.clone(),
            )
            force = backend.finger_contact_force().clone()
            shift = (plate_view.get_root_transforms()[env_row][:, :2] - lifted["sheet_root"].to(dev)[:, :2]).norm(dim=-1)
            for _ in range(LONG_STEPS - HOLD_STEPS):
                step_w(tg)
            ang_b = angle_w()
            carried = (force[..., 0] >= USED_N).any(-1)
            kept = pair & ~ended & carried & (ang_a.mean(-1) >= 1.0) & (ang_a.mean(-1) <= angle_start - 2.0) & (shift <= MAX_SHIFT) & ((ang_b - ang_a).abs().amax(-1) <= STILL_DEG)
            if args.insert:
                kept = pair & ~ended & carried & (ang_a.mean(-1) >= 3.0)
                print(f"[insert] {s_now:.2f}: sheet moved {1e3 * float(shift[pair].median()):.1f} mm (median), a digit on the moving part {int((pair & carried).sum())}, "
                      f"angle over 1 / 3 / 8 deg {[int((pair & (ang_a.mean(-1) >= a_)).sum()) for a_ in (1, 3, 8)]} of {int(pair.sum())}, ended {int((pair & ended).sum())}", flush=True)
            bank[f"w{s_now:g}"] = dict(**{k_: v.cpu() for k_, v in state.items()}, direction=dir_of_env.cpu(), kept=kept.cpu(), stable=kept.cpu(), angle=ang_a.mean(-1).cpu(),
                                       finger_force=force.cpu(), label=lifted["label"], size=(2 * L_env).cpu())
            a_kept = ang_a.mean(-1)[kept]
            print(f"[withdraw] {s_now:.2f} of the way: kept {[int(kept[dir_of_env == d].sum()) for d in range(D)]} of {[int(pair[dir_of_env == d].sum()) for d in range(D)]}, "
                  f"angle {float(a_kept.min()) if len(a_kept) else 0:.1f} .. {float(a_kept.median()) if len(a_kept) else 0:.1f} .. {float(a_kept.max()) if len(a_kept) else 0:.1f} deg; "
                  f"still carried {int((pair & ~ended & carried).sum())}, ended {int((pair & ended).sum())}", flush=True)
            summary["cells"].append(dict(fraction=s_now, kept=int(kept.sum()), pairs=int(pair.sum())))
            s_prev = s_now
        torch.save(bank, out_dir / "bank.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary))
        env.close()
        return
    assert not args.approach or args.fractions[0] == 1.0
    # --approach: a "cell" is a fraction of the way, coded -1 (arrived), -2, -3 ... in place of the angle
    for deg in ([-float(k + 1) for k in range(len(args.fractions))] if args.approach else args.angles):
        theta = 0.0 if args.approach else math.radians(deg)
        theta_s = math.radians(PULL_FROM) if args.approach else theta        # the angle the pose is solved at
        solve_now = not args.approach or x_prev is None
        q_list, ok_list = [], []
        if x_prev is None:
            x = torch.randn(B, J, device=dev, generator=g)
            x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 0.7 * torch.randn(B, 7, device=dev, generator=g)
        else:   # the last angle's solutions, the sheet now lower
            x = x_prev + 0.05 * torch.randn(B, J, device=dev, generator=g)
        for rnd in range(args.rounds if solve_now and not args.pull_bank else 0):
            x = x.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05 if rnd == 0 else 0.02)
            for it in range(args.iters):
                # the first round finds the contacts before it is held out of the plates and the table
                loss, _, _ = terms(to_q(x), theta_s, hard=0.02 if x_prev is None and rnd == 0 and it < args.iters // 2 else 1.0)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                q_r = to_q(x)
                loss, ck, p = terms(q_r, theta_s)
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
        if solve_now:
            if args.pull_bank:
                b15 = torch.load(args.pull_bank, weights_only=False)[f"{PULL_FROM:.0f}"]
                assert torch.allclose(b15["size"], (2 * L_env).cpu(), atol=1e-6), "the bank's sheets are not this run's sheets"
                q_list, ok_list, x_keep = [b15["joint_solved"].to(dev)], [b15["kept"].to(dev)], x
                why_solve = torch.zeros(6, device=dev)
            x_prev = x_keep
            q, ok = torch.cat(q_list), torch.cat(ok_list)
            if args.approach:       # the lifted pose, pulled straight out: the hand keeps its orientation, one reach forward puts the pads under the sheet
                with torch.no_grad():
                    p_up = world_points(q)[0]
                    a0 = ((p_up - h[:, None]) * m[:, None]).sum(-1)
                    under_pad = torch.stack([pad_masks[f] for f in under_i]).any(0)
                    hand = hand_other | is_thumb
                    out_by = L[:, 0] + margin + OUT_FROM - a0[:, under_pad].amin(-1)
                    down_by = table_top + LOW - p_up[:, hand, 2].amin(-1)
                    target = p_up[:, hand] + out_by[:, None, None] * m[:, None] + down_by[:, None, None] * up[:, None]
                x = from_q(q).clone().requires_grad_(True)
                opt = torch.optim.Adam([x], lr=0.02)
                for it in range(600):
                    q_p = to_q(x)
                    miss = ((world_points(q_p)[0][:, hand] - target) ** 2).sum(-1).mean(-1)
                    ck = terms(q_p, 0.0)[1]
                    loss = 1e6 * miss + 100.0 * (ck["plate_mm"] ** 2 + ck["floor_mm"] ** 2)
                    opt.zero_grad()
                    loss.sum().backward()
                    opt.step()
                with torch.no_grad():
                    q = to_q(x).detach()
                    miss_mm = 1e3 * ((world_points(q)[0][:, hand] - target) ** 2).sum(-1).mean(-1).sqrt()
                    ck = terms(q, 0.0)[1]
                    ok = ok & (miss_mm < PULL_MM) & (ck["plate_mm"] < 0.2) & ~ck["crossing"] & (ck["floor_mm"] < FLOOR_MM)
                    print(f"[bank] pulled out from {PULL_FROM:.0f} deg: {[int(ok[dir_of == d].sum()) for d in range(D)]} of {[int(torch.cat(ok_list)[dir_of == d].sum()) for d in range(D)]}; "
                          f"moved out {1e2 * float(out_by.median()):.1f} cm (median), miss {float(miss_mm.median()):.1f} mm (median)", flush=True)
                del opt, loss
            q_arrived, ok_arrived = q, ok
        else:       # part of the way from home to the arrived pose; a pose in a plate or the table is not checked
            with torch.no_grad():
                q = q_home + args.fractions[int(-deg) - 1] * (q_arrived - q_home)
                ck = terms(q, theta)[1]
                ok = ok_arrived & (ck["plate_mm"] < 0.2) & ~ck["crossing"] & (ck["floor_mm"] < FLOOR_MM)
        dir_all = dir_of
        feas = [int(ok[dir_all == d].sum()) for d in range(D)]
        share = why_solve.cpu().numpy().round(2).tolist()
        print(f"[bank] {deg:.0f} deg: solved {feas} of {R_} per direction (last round); share of solves meeting each condition "
              f"(lifter on / other side on / no penetration / pads face / in the middle / thumb clear of the fingers): {share}", flush=True)

        # the sim check: up to P solutions per direction, one env each
        active = ok.clone()
        q_env = torch.where(active[:, None], q, q_home.expand(n, J))
        U = torch.zeros(n, 5, J, device=dev) if args.approach else push_steps(q_env, theta)                                        # (n, 5, J) each digit's push direction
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
            last_obs[0], _, term, trunc, _ = step_env(tg)
            done = (term | trunc) & ~dead
            for e in torch.nonzero(done).flatten().tolist():
                reason[e] = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
            dead.__ior__(done)

        def moving_angle():
            hq_ = plate_view.get_dof_positions()[env_row]
            if bends:           # the crease-to-far-edge line first, then every hinge
                R_, t_ = lm.matrix_from_quat(art.data.body_quat_w), art.data.body_pos_w

                def now(j, p0):         # where a point of piece j, at p0 on the flat sheet, is now
                    return (R_[:, j] @ Rb0[:, j].transpose(1, 2) @ (p0 - tb0[:, j])[..., None])[..., 0] + t_[:, j]
                at_crease = origin + hinge_env
                to_edge = now(far_j, at_crease + L_env[:, None] * m3e) - now(root_j, at_crease)
                line = torch.atan2(to_edge[:, 2], (to_edge * m3e).sum(-1))
                return hq_, torch.rad2deg(torch.cat((line[:, None], hq_ * fold_sign), -1))
            return hq_, torch.rad2deg((hq_ * torch.sign(full))[:, is_moving_hinge])

        def one_angle(ang):
            return ang[:, 0] if bends else ang.mean(-1)
        for _ in range(PIN_STEPS):
            step_checked(q_env)
        pin["root"], pin["hinge"] = None, None
        preload = torch.tensor([args.top_preload if r in ("top", "stat") else PRELOAD for r in role], device=dev)        # per digit
        tgt_env = torch.minimum(torch.maximum(q_env + (U * preload[None, :, None]).sum(1) * active[:, None], lo), hi)
        push = preload.expand(n, 5).clone()                         # [m] per digit, DIGITS order
        for k in range(SETTLE_STEPS):
            if args.load_mm > 0.0 and k < 2 * SETTLE_STEPS // 3 and not args.approach:      # a digit that carries too little goes further in, slowly
                f_ = backend.finger_contact_force()[..., 0]
                weak = torch.zeros(n, 5, dtype=torch.bool, device=dev)
                for i in range(5):
                    if role[tip_digit[i]] in ("under", "top"):
                        weak[:, tip_digit[i]] = f_[:, i] < LOAD_N
                push = torch.where(weak & (push < preload + 1e-3 * args.load_mm), push + LOAD_STEP, push)
                tgt_env = torch.minimum(torch.maximum(q_env + (U * push[..., None]).sum(1) * active[:, None], lo), hi)
            step_checked(tgt_env)
        _, ang_a = moving_angle()
        for _ in range(HOLD_STEPS):
            step_checked(tgt_env)
        dead10 = dead.clone()
        hq, ang_mov = moving_angle()
        angle10 = one_angle(ang_mov)
        still = (ang_mov - ang_a).abs().amax(-1) <= STILL_DEG
        together = torch.ones(n, dtype=torch.bool, device=dev) if bends else (ang_mov[:, 0] - ang_mov[:, 1]).abs() <= 8.0
        crease10 = torch.rad2deg((hq * fold_sign)[:, is_moving_hinge]).mean(-1)
        stat_c = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1)
        shift10 = (stat_c - stat_c0)[:, :2].norm(dim=-1)
        force = backend.finger_contact_force()                      # (n, 5, [moving, stationary])
        on_mov, on_stat_f = force[..., 0] >= FORCE_N, force[..., 1] >= FORCE_N
        sim_of = {r: [i for i in range(5) if role[tip_digit[i]] == r] for r in ("under", "top", "stat", "free")}      # the sim's fingertip order
        # Yibo (12-27). A digit is USED from USED_N on its face; a state is labelled by the digits it uses (4 fingers under with 2
        # loaded = a 2-finger lift). Lift (no used digit on top): two digits under at COUNT_N. Pinch (a used digit on top): the
        # thumb at COUNT_N, two of the other digits at COUNT_N, one digit under at least.
        sim_role = [role[tip_digit[i]] for i in range(5)]
        face = torch.stack([force[:, i, 1] if sim_role[i] == "stat" else force[:, i, 0] for i in range(5)], 1)       # each digit's force on its own face
        r_mask = {r: torch.tensor([s == r for s in sim_role], device=dev) for r in ("under", "top", "stat", "free")}
        on_part = r_mask["under"] | r_mask["top"]
        is_thumb_sim = torch.arange(5, device=dev) == thumb
        used = (face >= USED_N) & ~r_mask["free"]
        strong = (face >= COUNT_N) & on_part
        n_lift = (used & r_mask["under"]).sum(-1)
        pinching = (used & r_mask["top"]).any(-1)
        lift_ok = torch.where(pinching, (strong & is_thumb_sim).any(-1) & ((strong & ~is_thumb_sim).sum(-1) >= 2) & (n_lift >= 1),
                              (strong & r_mask["under"]).sum(-1) >= 2)
        other_ok = torch.ones(n, dtype=torch.bool, device=dev)
        if sim_of["free"]:              # a free digit touches nothing
            other_ok &= ~(on_mov | on_stat_f)[:, sim_of["free"]].any(-1)
        n_count = (force[:, sim_of["under"], 0] >= COUNT_N).sum(-1)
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
            corners = [(v[0], v[1] * aspect) for v in design["plates"][k]]                   # convex, counter-clockwise
            inside = torch.ones_like(pa, dtype=torch.bool)
            for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
                inside &= ((x1 - x0) * (pb_ - y0 * L) - (y1 - y0) * (pa - x0 * L)) / math.hypot(x1 - x0, y1 - y0) > 0.001
            pen = torch.maximum(pen, ((PH - pz.abs()).clamp(min=0.0) * inside).amax(-1))
            R_fc = Rrel.transpose(1, 2)                                                  # flat -> current, about the hinge point
            H = origin + hinge_env
            piece_T[k] = (R_fc, (R_fc @ (H - tb0[:, j])[..., None])[..., 0] + tb[:, j] - H)
        clean = pen <= PEN_MAX
        tilt = torch.rad2deg(torch.acos((Rb0[:, still_j] @ Rb[:, still_j].transpose(1, 2))[:, 2, 2].clamp(-1.0, 1.0)))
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
        angle30 = one_angle(moving_angle()[1])
        base_ok = active & ~dead10 & still & together & (shift10 <= MAX_SHIFT) & (angle10 >= MIN_ANGLE) & (tilt <= MAX_TILT)
        kept = base_ok & lift_ok & other_ok & clean
        stable = kept & ~dead & ((angle30 - angle10).abs() <= STILL_DEG)
        if args.approach:       # nothing touches the sheet and it stayed where it was
            untouched = ~(force >= FORCE_N).any(-1).any(-1)
            flat_ok = (ang_mov.abs().amax(-1) <= FLAT_DEG) & (shift10 <= FLAT_SHIFT) & (tilt <= MAX_TILT)
            base_ok, lift_ok, other_ok = active & ~dead10 & flat_ok, untouched, torch.ones_like(untouched)
            kept = base_ok & lift_ok & clean
            stable = kept & ~dead
        print(f"[bank] {deg:.0f} deg placed, settled at {float(angle10[active].median()) if bool(active.any()) else float('nan'):.0f} deg (median): kept {[int(kept[dir_of_env == d].sum()) for d in range(D)]} of "
              f"{[int(active[dir_of_env == d].sum()) for d in range(D)]}; still there at {LONG_STEPS} steps "
              f"{[int(stable[dir_of_env == d].sum()) for d in range(D)]}; kept if penetration were allowed "
              f"{[int((base_ok & lift_ok & other_ok)[dir_of_env == d].sum()) for d in range(D)]}; penetration median "
              f"{1e3 * float(pen[active].median()) if bool(active.any()) else 0.0:.1f} mm, angle change over the hold median "
              f"{float((ang_mov - ang_a).abs().amax(-1)[active].median()) if bool(active.any()) else 0.0:.1f} deg, shift median "
              f"{1e3 * float(shift10[active].median()) if bool(active.any()) else 0.0:.1f} mm; "
              f"terminated {int((dead10 & active).sum())}", flush=True)
        if player is not None:
            # The policy takes over from the held state: the controller runs again, its previous target is the stored one (also what the
            # policy observes as prev_action_targets), the LSTM starts empty. An env whose episode ends is counted and left out.
            inner.controller.process = controller_process
            player.reset_rnn()
            obs, ended = last_obs[0]["policy"], torch.zeros(n, dtype=torch.bool, device=dev)
            end_why = {}
            marks = {}
            for k in range(1, args.handover_steps + 1):
                with torch.no_grad():
                    action = player.get_action(obs, deterministic=True)
                obs_d, _, term, trunc, _ = env.step(action.to(dev))
                obs = obs_d["policy"]
                for e in torch.nonzero((term | trunc) & ~ended & stable).flatten().tolist():
                    w = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
                    end_why[w] = end_why.get(w, 0) + 1
                ended |= term | trunc
                if k in (5, 10, 20, args.handover_steps):
                    ang_k = one_angle(moving_angle()[1])
                    f_k = backend.finger_contact_force()[..., 0]
                    marks[k] = (ang_k.clone(), (f_k >= COUNT_N).sum(-1), ended.clone())
            inner.controller.process = lambda actions, start: None
            for d, dname in enumerate(DIRECTIONS):
                s_d = stable & (dir_of_env == d)
                row = dict(direction=dname, angle=deg, states=int(s_d.sum()), ended=end_why if d == 0 else None, steps={})
                for k, (ang_k, nf, end_k) in marks.items():
                    alive = s_d & ~end_k
                    change = (ang_k - angle30)[alive]
                    row["steps"][k] = dict(alive=int(alive.sum()), up=int((alive & (ang_k >= angle30 - 5.0)).sum()), higher=int((alive & (ang_k >= angle30 + 5.0)).sum()),
                                           flat=int((alive & (ang_k < MIN_ANGLE)).sum()), two_fingers=int((alive & (nf >= 2)).sum()),
                                           change_median=round(float(change.median()), 1) if len(change) else None)
                handover.append(row)
                print(f"[handover] {deg:.0f} deg {dname}: {row['states']} states; " + "; ".join(
                    f"step {k}: up {v['up']}, higher {v['higher']}, flat {v['flat']}, two fingers {v['two_fingers']}, ended {row['states'] - v['alive']}, change {v['change_median']}" for k, v in row["steps"].items()), flush=True)
            print(f"[handover] {deg:.0f} deg episodes ended: {end_why}", flush=True)
        short_of = {"index_finger": "index", "middle_finger": "middle", "ring_finger": "ring", "pinky": "pinky", "thumb": "thumb"}

        def label_of(row):        # "index+middle|thumb|": the digits used under / on top / on the stationary part, DIGITS order
            return "|".join("+".join(short_of[f] for f in DIGITS if role[DIGITS.index(f)] == r and row[tip_digit.index(DIGITS.index(f))]) for r in ("under", "top", "stat"))
        intended = label_of([True] * 5)
        summary["meta"]["intended"] = intended
        label = [intended] * n if args.approach else [label_of(row) for row in used.cpu().tolist()]
        bank[f"{deg:.0f}"] = dict(**{k: v.cpu() for k, v in state.items()}, direction=dir_of_env.cpu(), kept=kept.cpu(), stable=stable.cpu(),
                                  angle=angle10.cpu(), crease_angle=crease10.cpu(), angle_long=angle30.cpu(), shift=shift10.cpu(), finger_force=force.cpu(),
                                  n_lifting=n_lift.cpu(), used=used.cpu(), label=label, n_at_count_force=n_count.cpu(), joint_solved=q_env.cpu(), penetration=pen.cpu(), other_ok=other_ok.cpu(), tilt=tilt.cpu(), size=(2 * L_env).cpu())
        for d, dname in enumerate(DIRECTIONS):
            e_d = dir_of_env == d
            act = active & e_d
            why = {}
            for e in torch.nonzero(act & ~kept).flatten().tolist():
                if bool(dead10[e]):
                    w = "terminated: " + reason[e]
                elif args.approach:
                    w = "sheet moved" if not bool(base_ok[e]) else "touching the sheet" if not bool(lift_ok[e]) else "penetration"
                elif float(angle10[e]) < MIN_ANGLE:
                    w = "sheet fell flat"
                elif not bool(still[e]):
                    w = "sheet still moving"
                elif not bool(together[e]):
                    w = "the two moving pieces apart"
                elif float(shift10[e]) > MAX_SHIFT:
                    w = "sheet moved"
                elif float(tilt[e]) > MAX_TILT:
                    w = "stationary part tilted"
                elif not bool(lift_ok[e]):
                    w = "lifter carries no load"
                elif not bool(other_ok[e]):
                    w = "other side carries no load"
                else:
                    w = "penetration"
                why[w] = why.get(w, 0) + 1
            for lab in sorted({label[e] for e in torch.nonzero(kept & e_d).flatten().tolist()}) or [intended]:
                is_lab = torch.tensor([l == lab for l in label], device=dev)
                ks = torch.nonzero(kept & e_d & is_lab).flatten()
                fing = {tip_names[i]: int(on_mov[ks, i].sum()) for i in range(5)}
                shown = []
                for e in ks[: args.show].tolist():
                    shown.append(dict(
                        angle=round(float(angle10[e]), 1), crease=round(float(crease10[e]), 1), angle_long=round(float(angle30[e]), 1), shift_mm=round(1e3 * float(shift10[e]), 1),
                        shift=[round(float(v), 4) for v in shift_vec[e, :2]], stable=bool(stable[e]),
                        hinges={art_joints[j][-2:]: round(float(torch.rad2deg(hq[e, j] * fold_sign[j])), 1) for j in range(len(art_joints))},
                        force={tip_names[i]: round(float(force[e, i, 0]), 2) for i in range(5)},
                        force_stationary={tip_names[i]: round(float(force[e, i, 1]), 2) for i in range(5)},
                        q=[round(float(v), 4) for v in state["joint_pos"][e]], size=round(2 * float(L_env[e]), 4), tilt=round(float(tilt[e]), 1), penetration_mm=round(1e3 * float(pen[e]), 1),
                        pieces={k: [round(float(v), 5) for v in R[e].flatten()] + [round(float(v), 5) for v in t[e]] for k, (R, t) in piece_T.items()},
                        frames={link: [round(float(v), 5) for v in R[e].flatten()] + [round(float(v), 5) for v in (t[e] - hinge_dir[d])]
                                for link, (R, t) in frames.items()}))
                summary["cells"].append(dict(
                    direction=dname, label=lab, m=[float(v) for v in m_all[d]], angle=deg, solved=feas[d], checked=int(act.sum()), kept=int(len(ks)),
                    stable=int((stable & e_d & is_lab).sum()), kept_if_penetration_allowed=int((base_ok & lift_ok & other_ok & e_d).sum()), lifter="thumb" if len(under_i) == 1 else "fingers",
                    size_kept=[round(2 * float(L_env[ks].min()), 3), round(2 * float(L_env[ks].max()), 3)] if len(ks) else None,
                    kept_by_size=[int((kept & e_d & is_lab & (2 * L_env >= lo_) & (2 * L_env < lo_ + 0.05)).sum()) for lo_ in (0.10, 0.15, 0.20)],
                    checked_by_size=[int((act & (2 * L_env >= lo_) & (2 * L_env < lo_ + 0.05)).sum()) for lo_ in (0.10, 0.15, 0.20)],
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
    if player is not None:
        (out_dir / "handover.json").write_text(json.dumps(dict(checkpoint=args.handover, expl_coef=args.handover_expl_coef, steps=args.handover_steps, rows=handover)))
    print(f"[bank] wrote {out_dir}/bank.pt and summary.json", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
