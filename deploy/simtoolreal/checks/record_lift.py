"""Record the Play policy lifting the flat eraser 10 cm in its training env, for robot.mode=openloop.

Runs on the TRAINING branch's code (kushal/2026-10-30_pretraining_real), like record_sim_rollout.py.
On the cluster: scripts/cluster/bos14_simtoolreal_lift.sh. By hand:

    cd <branch worktree>
    PYTHONPATH=$PWD:$PWD/rl_games .venv_isaacsim/bin/python \
        /home/yiboc/mit/task_curriculum_deployment/deploy/simtoolreal/checks/record_lift.py --headless \
        --checkpoint <nov6_dr.txt> --out <dir>

The scene (randomization off, as record_sim_rollout.py):
  - the object: the env's procedural eraser (a box), its size range pinned to the DexToolBench
    flat_eraser mesh's bounding box (12.5 x 2.8 x 5 cm; the mesh is a box: hull = bbox to 2 %), density
    --density (DexToolBench's 400 kg/m^3 -> 70 g);
  - its start: lying on its 12.5 x 5 cm face (90 deg about x, as DexToolBench's start poses), long side
    along env x, centre at (--x, --y) on the table top, at rest;
  - the goal: the start pose raised by --lift, the same orientation, fixed (after each hit the env
    sets the same goal again), so the policy lifts and then holds;
  - the robot starts at home (spec default_q), no joint noise; no episode ends but a fall.

Step 1 (policy): --num_envs identical envs run the policy for --steps. An env "holds" if it never
ended and over the last --hold_s the box centre stayed within --hold_z_m (2 cm) of the goal height and the
env's keypoint distance stayed under --hold_kp_m. It is "clean" if, besides, the box never came
back down to the table (DROPPED_M) once lifted 5 cm: a drop and re-grasp works only with feedback
(the box lands elsewhere each time). policy_envs.npz keeps every env's box trajectory.

Step 2 (open loop in sim, choosing): up to --candidates clean envs (the earliest lifts) have their
joint targets sent unchanged (the env's own _replay_target_lab_order hook, no policy), each to
several envs from the same start. The one that lifts and holds most often is saved. Lifts and
holds here: never ended, and the box stayed more than lift - 3 cm above its start over the last
--hold_s.

Step 3 (open loop in sim, other starts): the saved targets sent to envs whose start differs: the
box shifted in x / y, turned about z, or the hand's kp and kd scaled (the real hand's torque
constant is unknown, so its gains are a guess). It says how well the box has to be placed.

--goals train: instead of one goal --lift above the start, goals as in training (the first uniform in
the target volume with a random rotation, then each one the last moved up to 10 cm per axis and turned
up to 90 deg), but the volume's floor raised to --lift above the start, so every goal is at least that
high. Each env gets its own goal sequence. "Holds" then means: never ended, never dropped, and the box
stayed above lift - 3 cm over the last --hold_s; candidates are ranked by how many goals they reached.
openloop.npz then also has goals_pos / goals_quat / goals_mesh_pos, the goal at every step. With
--save_top k the k best (open loop in sim first) are saved, each to <out>/top<i>/.

--goal_box (with --goals train, on by default: DEFAULT_GOAL_BOX, the part of the table the camera
sees; --no_goal_box or --goal_mins / --goal_maxs turn it off): a box in the robot base frame the
whole eraser stays in. Training's sampler draws the goals as usual (the eraser centre's
volume: the box, each face moved in by half the eraser's thinnest side, which no rotation can beat),
and every goal with a corner of the eraser outside the box is drawn again: the first goal a new
position and rotation, a later one a new step and turn from the last. The goals are then training's,
kept to the ones that fit. openloop_meta.json has goal_box_draws (draws per kept goal) and
goal_box_overhang (0 if every goal fit).

--single_goal (with --goals train): one goal per env, training's first (in the box, at least --lift
above the start, a random rotation); after a hit the env sets the same goal again, so the policy reaches
it and holds. "Holds" is then --goals lift's rule on the env's own goal (never ended; the last --hold_s
within --hold_z_m of its height and under --hold_kp_m keypoint distance); the open-loop replays, height
only (within --hold_z_m of the goal's). goals_reached is 1 if the env hit the goal, else 0.

--table_margin_m M: candidates only from the clean envs whose robot (every collision-mesh vertex from link3 on past the
table's near edge, at any x: table_clearance.py) stays at least M above the table top through the whole policy run.
openloop_meta.json has envs_table_clear. The open-loop replay of a saved one can still come closer: check
the saved rollouts with table_clearance.py.

Out (<out>/):
  openloop.npz        what robot.mode=openloop sends (targets) and shows (the sim object and goal);
                      every pose in the env frame, wxyz; object poses both of the box centre and of
                      the DexToolBench mesh's own frame (the one the viewer draws)
  openloop_meta.json  the settings, the chosen env, step-1 counts
  robustness.json     step 3, one row per start condition (step 2 is in openloop_meta.json)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

DEFAULT_TASK = "Isaacsimenvs-PlayFlexivWujiHumanLikeRealTable-Direct-v0"   # the left hand on the real lab table
                                                                         # and its foam pad (origin/joy_left_train)
DEPLOY_REPO = Path(__file__).resolve().parents[3]   # deploy/simtoolreal/checks -> repo root
MESH = DEPLOY_REPO / "deploy" / "simtoolreal" / "objects" / "flat_eraser" / "flat_eraser.obj"
LEFT_SPEC = DEPLOY_REPO / "deploy" / "simtoolreal" / "spec" / "spec_flexiv_wuji_left_hl.json"
DROP_M = 0.001               # start this far above the table, so it settles without a jump
SIM_WIDER_DEG = 5.0          # every arm joint limit in the sim spec is this much wider than the real
                             # Rizon 4s's (aioflexiv status: q_min / q_max)
DROPPED_M = 0.02             # once lifted (5 cm), back below this above its start = dropped
ROBOT_ROOT_ENV = (0.0, 0.8, 0.0)   # spec robot_root_pos_env (both hands; no rotation): base -> env adds it
# --goal_box default (robot base frame, xmin ymin zmin xmax ymax zmax): x +-0.2375 (the old training table's
# width), from 0.31 m out to 0.86 m (6 cm past training's goal range at 0.80), z 0.443 - 0.607: 0.116 - 0.28 m
# above the foam pad's top (0.327), the heights chosen 2026-12-15 for the camera's view.
DEFAULT_GOAL_BOX = (-0.2375, -0.86, 0.443, 0.2375, -0.31, 0.607)
GOAL_BOX_MAX_DRAWS = 10_000  # --goal_box: draws per goal before giving up (the box is too small)


def mesh_box(path: Path):
    """(extents (3,), centre of the bounding box in the mesh frame (3,)) of an .obj, in metres."""
    import numpy as np
    with open(path) as f:
        v = np.array([line.split()[1:4] for line in f if line.startswith("v ")], dtype=np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    return hi - lo, 0.5 * (lo + hi)


def goal_volume_from_box(box_base, size) -> tuple[list[float], list[float]]:
    """--goal_box (xmin ymin zmin xmax ymax zmax, robot base frame) -> the eraser centre's target volume
    (mins, maxs) in the env frame: every face moved in by half the eraser's thinnest side (size (3,)),
    as close to a face as the centre of a box that size can get, whatever its rotation."""
    margin = 0.5 * min(float(v) for v in size)
    lo, hi = [float(v) for v in box_base[:3]], [float(v) for v in box_base[3:]]
    if any(a >= b for a, b in zip(lo, hi)):
        raise SystemExit(f"--goal_box {box_base}: want xmin ymin zmin xmax ymax zmax")
    mins = [lo[i] + margin + ROBOT_ROOT_ENV[i] for i in range(3)]
    maxs = [hi[i] - margin + ROBOT_ROOT_ENV[i] for i in range(3)]
    if any(a >= b for a, b in zip(mins, maxs)):
        raise SystemExit(f"--goal_box {box_base}: thinner than the eraser")
    return mins, maxs


def fit_goals_in_box(reset_utils, box_base, size, stats: dict) -> None:
    """Wrap the env's goal samplers (reset_utils.sample_absolute_goal_pose / sample_delta_goal_pose,
    called by _reset_goal_pose) so that every goal keeps the whole box of size (3,) inside box_base
    (robot base frame): the rows that do not fit are drawn again with the same sampler and arguments.
    stats gets "goals" (kept) and "draws" (made)."""
    import torch
    absolute, delta = reset_utils.sample_absolute_goal_pose, reset_utils.sample_delta_goal_pose

    def inside(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        """(N,) every corner inside; pos (N, 3) env-local = env frame, quat (N, 4) wxyz."""
        over = box_overhang(pos.double().cpu().numpy(), quat.double().cpu().numpy(), size, box_base)
        return torch.as_tensor(over <= 1e-6, device=pos.device)

    def until_inside(draw, n: int):
        pos, quat = draw(torch.arange(n))
        pos, quat = pos.clone(), quat.clone()
        ok = inside(pos, quat)
        stats["draws"] += n
        for _ in range(GOAL_BOX_MAX_DRAWS):
            if bool(ok.all()):
                stats["goals"] += n
                return pos, quat
            idx = torch.nonzero(~ok)[:, 0]
            p, q = draw(idx.cpu())
            pos[idx], quat[idx] = p, q
            ok[idx] = inside(p, q)
            stats["draws"] += len(idx)
        raise RuntimeError(f"--goal_box {box_base}: {int((~ok).sum())} goals still do not fit after "
                           f"{GOAL_BOX_MAX_DRAWS} draws; make the box bigger")

    def absolute_in_box(*, n_envs, **kw):
        return until_inside(lambda idx: absolute(n_envs=len(idx), **kw), n_envs)

    def delta_in_box(*, prev_pos, prev_quat_wxyz, **kw):
        return until_inside(lambda idx: delta(prev_pos=prev_pos[idx.to(prev_pos.device)],
                                              prev_quat_wxyz=prev_quat_wxyz[idx.to(prev_pos.device)], **kw),
                            prev_pos.shape[0])

    reset_utils.sample_absolute_goal_pose = absolute_in_box
    reset_utils.sample_delta_goal_pose = delta_in_box


def box_overhang(pos, quat, size, box_base) -> "np.ndarray":
    """How far (m) a box of size (3,), centred at pos (..., 3) and turned by quat (..., 4, wxyz), both env
    frame, sticks out of box_base (robot base frame), over its 8 corners and 6 faces; 0 = inside."""
    import numpy as np
    half = 0.5 * np.asarray(size, dtype=np.float64)
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half    # (8, 3)
    w, x, y, z = (np.asarray(quat, dtype=np.float64)[..., None, i] for i in range(4))
    t = 2 * np.cross(np.stack([x, y, z], -1), c)                                          # R(q) c
    corners = np.asarray(pos, dtype=np.float64)[..., None, :] + c + w[..., None] * t + np.cross(
        np.stack([x, y, z], -1), t)
    lo = np.asarray(box_base[:3], dtype=np.float64) + ROBOT_ROOT_ENV
    hi = np.asarray(box_base[3:], dtype=np.float64) + ROBOT_ROOT_ENV
    return np.maximum(np.maximum(lo - corners, corners - hi), 0.0).max(axis=(-1, -2))


def conditions() -> list[dict]:
    """Step 2's start conditions: dx, dy (m), yaw (deg, about z), hand gain scale."""
    c = [dict(dx=0.0, dy=0.0, yaw=0.0, kp=1.0)]
    for d in (-0.02, -0.01, 0.01, 0.02):
        c += [dict(dx=d, dy=0.0, yaw=0.0, kp=1.0), dict(dx=0.0, dy=d, yaw=0.0, kp=1.0)]
    for d in (-0.02, -0.01, 0.01, 0.02):
        c += [dict(dx=d, dy=d, yaw=0.0, kp=1.0), dict(dx=d, dy=-d, yaw=0.0, kp=1.0)]
    for y in (-20.0, -10.0, -5.0, 5.0, 10.0, 20.0):
        c += [dict(dx=0.0, dy=0.0, yaw=y, kp=1.0)]
    for k in (0.5, 0.7, 1.4, 2.0):
        c += [dict(dx=0.0, dy=0.0, yaw=0.0, kp=k)]
    return c


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--policy_config", default=str(DEPLOY_REPO / "pretrained_policy" / "config.yaml"))
    p.add_argument("--out", required=True)
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=600, help="policy steps (60 Hz) in the rollout")
    p.add_argument("--lift", type=float, default=0.10, help="m, goal above the start")
    p.add_argument("--x", type=float, default=0.0, help="env x of the box centre (table centre: 0)")
    p.add_argument("--y", type=float, default=0.29, help="env y of the box centre (table centre: 0.29)")
    p.add_argument("--yaw", type=float, default=0.0, help="deg about z; 0 = long side along env x")
    p.add_argument("--arm_margin_deg", type=float, default=None,
                   help="clamp the policy's arm targets this far inside the REAL arm's joint limits (the sim's "
                        "minus 5 deg). The real arm stalls 6-8 deg short of its limits. None: the sim's limits")
    p.add_argument("--delays", action="store_true",
                   help="policy rollout with training's obs and action delays (up to 3 steps) and object-state "
                        "delay (up to 10 steps), no object-pose noise; the open-loop replays have none")
    p.add_argument("--density", type=float, default=400.0, help="kg/m^3 (DexToolBench: 400)")
    p.add_argument("--hold_s", type=float, default=1.0, help="the end window that must hold")
    p.add_argument("--hold_kp_m", type=float, default=0.03, help="keypoint distance limit while holding")
    p.add_argument("--hold_z_m", type=float, default=0.02, help="box height limit from the goal's while holding")
    p.add_argument("--candidates", type=int, default=8, help="clean rollouts screened open loop in step 2")
    p.add_argument("--expl_coef", type=float, default=0.0, help="SAPG block (0 = last)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--goals", choices=("lift", "train"), default="lift",
                   help="lift: one goal --lift above the start; train: training's goal sequence, every goal "
                        "at least --lift above the start")
    p.add_argument("--goal_mins", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="--goals train: the target volume's env-frame mins instead of training's (z still at least "
                        "--lift above the start), e.g. to keep goals in the camera's view")
    p.add_argument("--goal_maxs", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="--goals train: the target volume's env-frame maxs instead of training's")
    p.add_argument("--goal_box", type=float, nargs=6, default=None,
                   metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
                   help="--goals train: keep the whole eraser in this robot-base-frame box (goals that do not "
                        "fit are drawn again), instead of --goal_mins / --goal_maxs. Default: DEFAULT_GOAL_BOX")
    p.add_argument("--no_goal_box", action="store_true",
                   help="--goals train: no box, training's whole goal volume (or --goal_mins / --goal_maxs)")
    p.add_argument("--single_goal", action="store_true",
                   help="--goals train: one goal per env (training's first), set again after each hit")
    p.add_argument("--table_margin_m", type=float, default=None,
                   help="candidates only from envs whose robot stays this far above the table (policy run)")
    p.add_argument("--save_top", type=int, default=1, help="save this many candidates (--goals train: to top<i>/)")
    AppLauncher.add_app_launcher_args(p)
    args, hydra_args = p.parse_known_args()
    if args.goal_box is not None and args.no_goal_box:
        raise SystemExit("--goal_box and --no_goal_box: give one or the other")
    if (args.goal_box is None and not args.no_goal_box and args.goals == "train"
            and not (args.goal_mins or args.goal_maxs)):
        args.goal_box = list(DEFAULT_GOAL_BOX)
    if args.goal_box is not None and (args.goal_mins or args.goal_maxs):
        raise SystemExit("--goal_box replaces --goal_mins / --goal_maxs: give one or the other")
    if args.single_goal and args.goals != "train":
        raise SystemExit("--single_goal needs --goals train")
    if args.goal_box is not None and args.goals != "train":
        raise SystemExit("--goal_box needs --goals train")
    if args.goal_box is not None:
        args.goal_mins, args.goal_maxs = goal_volume_from_box(args.goal_box, mesh_box(MESH)[0])
        print(f"[lift] --goal_box {args.goal_box} (base frame): the whole eraser in it; its centre drawn in "
              f"{[round(v, 4) for v in args.goal_mins]} .. {[round(v, 4) for v in args.goal_maxs]} (env frame)",
              flush=True)
    sys.argv = [sys.argv[0]] + hydra_args
    app = AppLauncher(args).app  # noqa: F841

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.eval.player import PretrainedPlayer
    from isaacsimenvs.eval.protocol import disable_randomization
    from isaacsimenvs.tasks.play.utils import object_size_distributions as osd
    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

    TASK = args.task
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = args.num_envs
    hold_steps = int(round(args.hold_s * 60))

    # the eraser: pin the env's eraser size distribution to the mesh's box (in place: the generator
    # imported the list object itself)
    size, centre_in_mesh = mesh_box(MESH)
    i_eraser = [i for i, d in enumerate(osd.OBJECT_SIZE_DISTRIBUTIONS) if d.type == "eraser"]
    assert len(i_eraser) == 1, i_eraser
    osd.OBJECT_SIZE_DISTRIBUTIONS[i_eraser[0]] = dataclasses.replace(
        osd.OBJECT_SIZE_DISTRIBUTIONS[i_eraser[0]],
        handle_min_lengths=tuple(size), handle_max_lengths=tuple(size),
        handle_min_density=args.density, handle_max_density=args.density)
    mass = float(np.prod(size) * args.density)

    # start and goal (env frame, wxyz): flat = +90 deg about x (the mesh's 2.8 cm y side vertical)
    def yaw_quat(deg: float) -> np.ndarray:
        h = math.radians(deg) / 2
        return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])

    def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    q_flat = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])
    start_quat = qmul(yaw_quat(args.yaw), q_flat)
    if TASK != DEFAULT_TASK:
        raise SystemExit(f"--task {TASK}: only the left hand on the real table ({DEFAULT_TASK}) is set up")
    table_top = float(json.loads(LEFT_SPEC.read_text())["table_top_z_env"])   # the foam pad's top, 0.327
    start_pos = np.array([args.x, args.y, table_top + 0.5 * size[1] + DROP_M])
    goal_pos = start_pos + np.array([0.0, 0.0, args.lift])

    @hydra_task_config_with_yaml(TASK, "")
    def run(env_cfg, _agent_cfg) -> None:
        env_cfg.assets.handle_head_types = ("eraser",)
        env_cfg.assets.num_assets_per_type = n          # n identical boxes, one per env
        env_cfg.scene.num_envs = n
        env_cfg.seed = args.seed
        env_cfg.termination.eval_success_tolerance = float(env_cfg.termination.target_success_tolerance)
        disable_randomization(env_cfg)
        if args.delays:
            dr = env_cfg.domain_randomization
            dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = True
            dr.object_state_xyz_noise_std = 0.0
            dr.object_state_rotation_noise_degrees = 0.0
            print(f"[lift] delays on: obs {dr.obs_delay_max}, action {dr.action_delay_max}, object state "
                  f"{dr.object_state_delay_max} steps (max)", flush=True)
        env_cfg.reset.fixed_start_pose = tuple(float(v) for v in (*start_pos, *start_quat))
        if args.goals == "lift":
            env_cfg.reset.fixed_goal_pose = tuple(float(v) for v in (*goal_pos, *start_quat))
        else:
            env_cfg.reset.fixed_goal_pose = None
            mins = list(args.goal_mins or env_cfg.reset.target_volume_mins)
            mins[2] = max(mins[2], float(goal_pos[2]))         # the floor: --lift above the start
            env_cfg.reset.target_volume_mins = tuple(mins)
            if args.goal_maxs:
                env_cfg.reset.target_volume_maxs = tuple(args.goal_maxs)
            assert env_cfg.reset.target_volume_region_scale == 1.0, env_cfg.reset.target_volume_region_scale
            assert mins[2] < env_cfg.reset.target_volume_maxs[2], (mins, env_cfg.reset.target_volume_maxs)
            print(f"[lift] training goals in {mins} .. {list(env_cfg.reset.target_volume_maxs)} (env frame)",
                  flush=True)
        env_cfg.termination.max_consecutive_successes = 0      # no end on goal count
        env_cfg.termination.episode_length = 1_000_000          # nor on time
        env_cfg.episode_length_s = 1.0e5

        box_stats = {"goals": 0, "draws": 0}
        if args.goal_box is not None:
            from isaacsimenvs.tasks.play.utils import reset_utils
            fit_goals_in_box(reset_utils, args.goal_box, size, box_stats)
        if args.single_goal:      # after a hit: the same goal again (the first, from the absolute sampler)
            from isaacsimenvs.tasks.play.utils import reset_utils
            reset_utils.sample_delta_goal_pose = (
                lambda *, prev_pos, prev_quat_wxyz, **kw: (prev_pos.clone(), prev_quat_wxyz.clone()))
        env = gym.make(TASK, cfg=env_cfg)
        inner = env.unwrapped
        dev = inner.device
        perm_l2c, perm_c2l = inner._perm_lab_to_canon, inner._perm_canon_to_lab
        origins = inner.scene.env_origins
        joint_names = [inner.robot.joint_names[i] for i in perm_l2c.tolist()]
        top_offset = getattr(inner, "_table_top_offset", None)          # the train head's name for it
        top_offset = inner._table_half_height if top_offset is None else top_offset
        env_top = (inner._table_z_per_env + top_offset).cpu().numpy()
        assert np.allclose(env_top, table_top, atol=1e-4), (env_top, table_top)   # the env's table = the spec's
        print(f"[lift] {TASK}: {n} envs; box {np.round(100 * size, 2).tolist()} cm, {1000 * mass:.0f} g; "
              f"start {np.round(start_pos, 4).tolist()} goal {np.round(goal_pos, 4).tolist()}", flush=True)

        def tt(x) -> torch.Tensor:
            """Isaac Lab data may be a ProxyArray (warp); its torch view."""
            return x.torch if hasattr(x, "torch") else x

        # the action pipeline clamps arm targets to _arm_lower/_arm_upper every step (the joint_pos
        # observation is normalised with separate limits, left as trained)
        if args.arm_margin_deg is not None:
            shrink = math.radians(SIM_WIDER_DEG + args.arm_margin_deg)
            inner._arm_lower = inner._arm_lower + shrink
            inner._arm_upper = inner._arm_upper - shrink
            print(f"[lift] arm targets clamped {args.arm_margin_deg:.0f} deg inside the real limits: "
                  f"{np.round(np.degrees(inner._arm_lower[0].cpu().numpy()), 1).tolist()} .. "
                  f"{np.round(np.degrees(inner._arm_upper[0].cpu().numpy()), 1).tolist()} (lab order)", flush=True)

        def write_gains(kp: torch.Tensor, kd: torch.Tensor) -> None:
            """All envs' joint kp, kd (lab order). Newer Isaac Lab: *_index; this env's: the plain ones."""
            r = inner.robot
            if hasattr(r, "write_joint_stiffness_to_sim_index"):
                r.write_joint_stiffness_to_sim_index(stiffness=kp)
                r.write_joint_damping_to_sim_index(damping=kd)
            else:
                r.write_joint_stiffness_to_sim(kp)
                r.write_joint_damping_to_sim(kd)

        def to_np(t):
            return tt(t).detach().double().cpu().numpy().copy()

        def snapshot() -> dict:
            d = inner.robot.data
            return {"q": to_np(d.joint_pos[:, perm_l2c]), "dq": to_np(d.joint_vel[:, perm_l2c])}

        def object_now() -> dict:
            return {"object_pos": to_np(inner.object.data.root_pos_w - origins),
                    "object_quat": to_np(inner.object.data.root_quat_w),
                    "kp_dist": to_np(inner._keypoints_max_dist),
                    "goal_pos": to_np(inner.goal_viz.data.root_pos_w - origins),
                    "goal_quat": to_np(inner.goal_viz.data.root_quat_w)}

        def held(rec: dict) -> np.ndarray:
            """(n,) bool: never ended, and the last hold_steps near the goal (--goals train: above lift - 3 cm)."""
            if args.goals == "train" and not args.single_goal:
                low = rec["object_pos"][-hold_steps:, :, 2].min(axis=0) - start_pos[2]
                return ~rec["done"].any(axis=0) & (low > args.lift - 0.03)
            goal_z = rec["goal_pos"][-hold_steps:, :, 2] if args.single_goal else goal_pos[2]
            z_ok = np.abs(rec["object_pos"][-hold_steps:, :, 2] - goal_z) < args.hold_z_m
            kp_ok = rec["kp_dist"][-hold_steps:] < args.hold_kp_m
            return ~rec["done"].any(axis=0) & z_ok.all(axis=0) & kp_ok.all(axis=0)

        # ------------------------------------------------------------------ step 1: the policy
        pl = PretrainedPlayer(args.policy_config, args.checkpoint, num_envs=n, device=dev,
                              num_observations=int(inner.cfg.observation_space),
                              num_actions=int(inner.cfg.action_space), expl_coef=args.expl_coef)
        obs = env.reset()[0]["policy"]
        pl.reset_rnn()
        frames = []
        t0 = time.time()
        for t in range(args.steps):
            s = snapshot()
            with torch.no_grad():
                action = pl.get_action(obs, deterministic=True)
            obs_d, _r, term, trunc, _i = env.step(action)
            done = term | trunc
            frames.append({**s, **object_now(), "targets": to_np(inner._cur_targets[:, perm_l2c]),
                           "success": inner._is_success.cpu().numpy().copy(), "done": done.cpu().numpy().copy()})
            if done.any():
                pl.reset_rnn(done.nonzero(as_tuple=False).squeeze(-1))
            obs = obs_d["policy"]
            if (t + 1) % 120 == 0:
                print(f"[lift] policy step {t + 1}/{args.steps} ({time.time() - t0:.0f} s)", flush=True)
        rec = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        ok = held(rec)
        hits = rec["success"].any(axis=0)
        first_hit = np.where(hits, rec["success"].argmax(axis=0), -1)
        print(f"[lift] policy: {int(ok.sum())}/{n} envs lift and hold; {int(hits.sum())}/{n} hit the goal "
              f"at least once; {int(rec['done'].any(axis=0).sum())} ended (fall)", flush=True)
        meta = {
            "task": TASK, "checkpoint": str(args.checkpoint), "expl_coef": args.expl_coef, "seed": args.seed,
            "num_envs": n, "steps": args.steps, "dt": float(inner.step_dt), "joint_names": joint_names,
            "box_size_m": size.tolist(), "box_centre_in_mesh_m": centre_in_mesh.tolist(), "mesh": str(MESH),
            "density": args.density, "mass_kg": mass,
            "delays": bool(args.delays), "table_top_env": table_top, "arm_margin_deg": args.arm_margin_deg,
            "hold_z_m": args.hold_z_m, "hold_kp_m": args.hold_kp_m,
            "goal_volume_env": [list(env_cfg.reset.target_volume_mins), list(env_cfg.reset.target_volume_maxs)],
            "start_pos_env": start_pos.tolist(), "start_quat_wxyz": start_quat.tolist(),
            "goal_pos_env": goal_pos.tolist(), "lift_m": args.lift,
            "envs_holding": int(ok.sum()), "envs_hit_goal": int(hits.sum()),
            "first_hit_step_per_env": first_hit.tolist(),
        }
        # Once lifted (5 cm) the box must stay up to the end. A drop and re-grasp needs feedback (the
        # box lands somewhere else each time), so it cannot work open loop.
        z = rec["object_pos"][:, :, 2] - start_pos[2]
        up = z > 0.05
        first_up = np.where(up.any(axis=0), up.argmax(axis=0), args.steps)
        after_up = np.arange(args.steps)[:, None] >= first_up[None]
        no_drop = ~(after_up & (z < DROPPED_M)).any(axis=0)
        clean = ok & no_drop & (first_up < args.steps)
        print(f"[lift] {int(clean.sum())}/{n} lift and hold without dropping it on the way", flush=True)
        meta.update(envs_clean=int(clean.sum()), first_lift_step_per_env=first_up.tolist())
        if args.table_margin_m is not None:   # the robot off the table, every 2nd step of the policy run
            from table_clearance import TableClearance
            tc = TableClearance(joint_names)
            table_min = np.full(n, np.nan)
            for e in np.flatnonzero(clean):
                table_min[e] = tc.distance(rec["q"][::2, e])[0].min()
            clean &= table_min >= args.table_margin_m
            print(f"[lift] {int(clean.sum())} of them keep the robot {100 * args.table_margin_m:.1f} cm off the table",
                  flush=True)
            meta.update(table_margin_m=args.table_margin_m, envs_table_clear=int(clean.sum()),
                        table_min_above_m_per_env=[None if np.isnan(v) else float(v) for v in table_min])
        # every env's box over time, to see how the policy lifts (and drops)
        np.savez_compressed(out / "policy_envs.npz", object_pos=rec["object_pos"].astype(np.float32),
                            kp_dist=rec["kp_dist"].astype(np.float32), success=rec["success"], done=rec["done"],
                            holds=ok, clean=clean, first_lift_step=first_up, start_pos=start_pos)
        # goals reached: how often the goal moved (training: a new goal on each success)
        moved = np.linalg.norm(np.diff(rec["goal_pos"], axis=0), axis=-1) > 1e-6
        goals_reached = moved.sum(axis=0)
        if args.single_goal:      # the goal never moves: reached = hit at least once
            goals_reached = rec["success"].any(axis=0).astype(int)
        meta.update(goals=args.goals, single_goal=bool(args.single_goal), goals_reached_per_env=goals_reached.tolist())
        if args.goal_box is not None:     # how far the goals the envs set stick out of the box
            over = box_overhang(rec["goal_pos"], rec["goal_quat"], size, args.goal_box)    # (T, N)
            meta.update(goal_box_base=list(args.goal_box),
                        goal_box_draws=box_stats["draws"] / max(box_stats["goals"], 1),
                        goal_box_overhang={"inside_frac": float((over <= 1e-6).mean()),
                                           "mean_m": float(over.mean()), "max_m": float(over.max())})
            print(f"[lift] goals vs --goal_box: {box_stats['goals']} drawn to fit, "
                  f"{box_stats['draws'] / max(box_stats['goals'], 1):.1f} draws each; inside {100 * (over <= 1e-6).mean():.0f} % of steps, "
                  f"sticking out by {100 * over.mean():.1f} cm on average, {100 * over.max():.1f} cm at most",
                  flush=True)
        if args.goals == "train":
            print(f"[lift] goals reached by the clean envs: "
                  f"{np.bincount(goals_reached[clean]).tolist() if clean.any() else []} (count per number)", flush=True)
            order = np.lexsort((first_up, -goals_reached))           # most goals, then earliest lift
        else:
            order = np.argsort(first_up, kind="stable")
        cands = [int(i) for i in order if clean[i]][:args.candidates]
        if not cands:
            (out / "openloop_meta.json").write_text(json.dumps({**meta, "chosen_env": None}, indent=1) + "\n")
            print("[lift] no env lifted and held without a drop: nothing saved", flush=True)
            return

        # ------------------------------------------------------------------ open-loop replay in sim
        hand_lab = perm_l2c[7:]
        kp0, kd0 = tt(inner.robot.data.joint_stiffness).clone(), tt(inner.robot.data.joint_damping).clone()

        def start_pose(c: dict) -> np.ndarray:
            return np.r_[start_pos + np.array([c["dx"], c["dy"], 0.0]), qmul(yaw_quat(args.yaw + c["yaw"]), q_flat)]

        def replay(targets_env: np.ndarray, env_cond: list[dict]) -> dict:
            """Each env gets its own target sequence (n, T, 27), start pose and hand gain scale; no policy.
            ok: never ended, and over the last hold_s the box stayed more than lift - 3 cm above its
            start (height only: a shifted box ends shifted from the goal even when the grasp works)."""
            env.reset()
            ids = torch.arange(n, device=dev)
            pose_t = torch.as_tensor(np.stack([start_pose(c) for c in env_cond]), dtype=torch.float32, device=dev)
            pose_t[:, :3] += tt(origins)
            inner.object.write_root_pose_to_sim(pose_t, env_ids=ids)
            inner.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
            # kp and kd together: the hand's unknown torque constant scales both
            scale = torch.ones_like(kp0)
            scale[:, hand_lab] = torch.tensor([c["kp"] for c in env_cond], device=dev, dtype=kp0.dtype)[:, None]
            write_gains(kp0 * scale, kd0 * scale)
            tg = torch.as_tensor(targets_env, dtype=torch.float32, device=dev)[:, :, perm_c2l]
            frames = []
            for t in range(tg.shape[1]):
                inner._replay_target_lab_order = tg[:, t].contiguous()
                _o, _r, term, trunc, _i = env.step(torch.zeros(n, int(inner.cfg.action_space), device=dev))
                frames.append({**object_now(), "q": snapshot()["q"], "done": (term | trunc).cpu().numpy().copy()})
            inner._replay_target_lab_order = None
            write_gains(kp0, kd0)
            rr = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
            if args.single_goal:  # height only: within hold_z_m of the env's goal
                dz = np.abs(rr["object_pos"][-hold_steps:, :, 2] - rec["goal_pos"][-1, :, 2][None]).max(axis=0)
                rr["ok"] = ~rr["done"].any(axis=0) & (dz < args.hold_z_m)
            else:
                low = rr["object_pos"][-hold_steps:, :, 2].min(axis=0) - start_pos[2]
                rr["ok"] = ~rr["done"].any(axis=0) & (low > args.lift - 0.03)
            return rr

        # step 2: each candidate's targets replayed from the same start in n / len(cands) envs; keep
        # the one that works open loop most often (ties: the earlier lift)
        base = dict(dx=0.0, dy=0.0, yaw=0.0, kp=1.0)
        cand_of_env = np.array([cands[i % len(cands)] for i in range(n)])
        rr = replay(rec["targets"][:, cand_of_env].transpose(1, 0, 2), [base] * n)
        screen = []
        print("[lift] open loop in sim, same start, each candidate in several envs:", flush=True)
        for c in cands:
            m = cand_of_env == c
            screen.append({"env": c, "first_lift_s": float(first_up[c] * inner.step_dt),
                           "goals_reached": int(goals_reached[c]),
                           "open_loop_holds": int(rr["ok"][m].sum()), "of": int(m.sum())})
            print(f"   env {c:2d}: lifted at {screen[-1]['first_lift_s']:.1f} s, {goals_reached[c]} goals, "
                  f"open loop holds {screen[-1]['open_loop_holds']}/{screen[-1]['of']}", flush=True)
        ranked = sorted(screen, key=lambda s: (-s["open_loop_holds"] / s["of"], -s["goals_reached"],
                                               s["first_lift_s"]))
        meta.update(open_loop_screen=screen)
        meta_all = meta

        def save(best: dict, out_dir: Path) -> None:
            """Write one candidate: openloop.npz, openloop_meta.json, and step 3's robustness.json."""
            out_dir.mkdir(parents=True, exist_ok=True)
            e = best["env"]
            # one sim env that sent the chosen targets open loop and held (else any one): what the robot would do
            reps = np.flatnonzero(cand_of_env == e)
            r_ok = reps[rr["ok"][reps]]
            r = int(r_ok[0] if len(r_ok) else reps[0])
            replay_q, replay_pos, replay_quat = rr["q"][:, r], rr["object_pos"][:, r], rr["object_quat"][:, r]
            mean_kp = float(rec["kp_dist"][-hold_steps:, e].mean())
            meta = {**meta_all}
            meta.update(chosen_env=e, chosen_first_hit_step=int(first_hit[e]), chosen_first_lift_step=int(first_up[e]),
                        chosen_mean_kp_dist_hold_m=mean_kp, open_loop_screen=screen)

            def mesh_frame(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
                """Box-centre poses -> where the mesh's own frame is: centre - R(quat) c."""
                w, x, y, z = (quat[..., i] for i in range(4))
                c = centre_in_mesh
                # R(q) c for unit wxyz quaternions
                rc = np.stack([
                    (1 - 2 * (y * y + z * z)) * c[0] + 2 * (x * y - w * z) * c[1] + 2 * (x * z + w * y) * c[2],
                    2 * (x * y + w * z) * c[0] + (1 - 2 * (x * x + z * z)) * c[1] + 2 * (y * z - w * x) * c[2],
                    2 * (x * z - w * y) * c[0] + 2 * (y * z + w * x) * c[1] + (1 - 2 * (x * x + y * y)) * c[2],
                ], axis=-1)
                return pos - rc

            np.savez_compressed(
                out_dir / "openloop.npz",
                dt=np.float64(inner.step_dt), joint_names=np.array(joint_names),
                targets=rec["targets"][:, e], q=rec["q"][:, e], dq=rec["dq"][:, e],
                object_pos=rec["object_pos"][:, e], object_quat=rec["object_quat"][:, e],
                object_mesh_pos=mesh_frame(rec["object_pos"][:, e], rec["object_quat"][:, e]),
                kp_dist=rec["kp_dist"][:, e], success=rec["success"][:, e],
                replay_q=replay_q, replay_object_pos=replay_pos, replay_object_quat=replay_quat,
                replay_object_mesh_pos=mesh_frame(replay_pos, replay_quat), replay_holds=bool(rr["ok"][r]),
                goal_pos=goal_pos, goal_quat=start_quat, goal_mesh_pos=mesh_frame(goal_pos, start_quat),
                goals_pos=rec["goal_pos"][:, e], goals_quat=rec["goal_quat"][:, e],
                goals_mesh_pos=mesh_frame(rec["goal_pos"][:, e], rec["goal_quat"][:, e]),
                start_pos=start_pos, start_quat=start_quat, start_mesh_pos=mesh_frame(start_pos, start_quat),
                box_size=size, box_centre_in_mesh=centre_in_mesh,
                meta=np.array(json.dumps(meta)),
            )
            (out_dir / "openloop_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            print(f"[lift] saved env {e} (lifted at {best['first_lift_s']:.1f} s, {best['goals_reached']} goals, open loop holds "
                  f"{best['open_loop_holds']}/{best['of']}) -> {out_dir / 'openloop.npz'}", flush=True)

            # step 3: the saved targets from other starts
            conds = conditions()
            if len(conds) > n:
                print(f"[lift] step 3 skipped: {len(conds)} start conditions need as many envs (have {n})", flush=True)
                return
            env_cond = [conds[i] if i < len(conds) else conds[0] for i in range(n)]
            rr3 = replay(np.broadcast_to(rec["targets"][:, e], (n, *rec["targets"][:, e].shape)), env_cond)
            rows = []
            for i, c in enumerate(conds):
                rows.append({**c, "holds": bool(rr3["ok"][i]), "fell": bool(rr3["done"][:, i].any()),
                             "max_lift_m": float(rr3["object_pos"][:, i, 2].max() - start_pos[2]),
                             "end_lift_m": float(rr3["object_pos"][-1, i, 2] - start_pos[2]),
                             "final_kp_dist_m": float(rr3["kp_dist"][-1, i])})
            base_repeats = rr3["ok"][len(conds):] if n > len(conds) else rr3["ok"][:1]
            result = {"chosen_env": e, "conditions": rows,
                      "base_condition_repeats_holding": f"{int(base_repeats.sum())}/{len(base_repeats)}"}
            (out_dir / "robustness.json").write_text(json.dumps(result, indent=1) + "\n")
            print("[lift] open loop in sim (the saved targets, other starts):", flush=True)
            print("   dx cm  dy cm  yaw deg  hand gain  holds  fell  max lift cm  end lift cm", flush=True)
            for r in rows:
                print(f"   {100 * r['dx']:5.0f}  {100 * r['dy']:5.0f}  {r['yaw']:7.0f}  {r['kp']:9.1f}  "
                      f"{'yes' if r['holds'] else 'NO':>5}  {'yes' if r['fell'] else '-':>4}  "
                      f"{100 * r['max_lift_m']:11.1f}  {100 * r['end_lift_m']:11.1f}", flush=True)
            print(f"[lift] base condition repeated in the spare envs: {result['base_condition_repeats_holding']} hold",
                  flush=True)

        for rank, best in enumerate(ranked[:args.save_top]):
            save(best, out / f"top{rank}" if args.goals == "train" else out)


    run()
    os._exit(0)  # Kit shutdown hangs on these nodes


if __name__ == "__main__":
    main()
