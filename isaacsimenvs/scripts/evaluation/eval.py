"""Mean goals per episode, sampled one episode per environment.

    python isaacsimenvs/scripts/evaluation/eval.py --task Isaacsimenvs-PlayFlexivWujiRightHumanLike-Direct-v0 --num_envs 64

The metric is the number of sequential goals a policy reaches in one episode. The episode is the
honest unit here because the deadline **resets on every goal hit**
(``termination_utils.py:51``), so an episode lasts exactly as long as the policy keeps
succeeding: a failed episode ends within ``episode_length`` steps while a good one runs for
thousands.

That is also why this samples **the first completed episode from each environment**, rather than
the first N completed episodes overall. The latter is biased -- failures finish soonest, so they
would be resampled repeatedly while the successful episodes were still in progress, and the mean
would be dragged toward the failures.

Everything that defines the protocol is a flag with a recorded default, and every run writes the
resolved values into its JSON, so two numbers produced by this file are comparable by
construction.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

_T_START = time.perf_counter()  # build_s in the result: imports + env construction + warm-up

from isaacsimenvs.scripts.evaluation.contact_guard import (
    assert_no_buffer_overflow,
    capture_fd_output,
    raise_if_overflowed,
)
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization, set_present, use_single_object_variant

#: RC_TRACE=<n> prints the first n rollout steps as (obs, action, fold error) checksums, so two runs
#: that disagree can be diffed step by step instead of reasoned about.
_TRACE = int(os.environ.get("RC_TRACE", "0") or 0)

from isaacsimenvs import PRETRAINED_CHECKPOINT, PRETRAINED_CONFIG  # noqa: E402

DEFAULT_CHECKPOINT = str(PRETRAINED_CHECKPOINT)
DEFAULT_POLICY_CFG = str(PRETRAINED_CONFIG)

# Termination causes published by `play/utils/logging_utils.py`. Reported as a histogram: two
# backends can agree on the mean while failing for entirely different reasons, and that is not
# parity.
# "fold" / "fold_held" / "nonfinite" are cloth-only and simply stay all-False on other tasks --
# `logging_utils` emits a `done_<name>` extra for whatever the env put in `_termination_reasons`.
# Omitting "fold" was a real measurement hole: `ClothEnv` sets it, the harness never read it, and
# `_successes` was ALSO being incremented by the inherited 11.25 cm tool-pose criterion, so every
# "goals" number on the cloth task was ambiguous between a fold and a loose tool hit.
REASONS = (
    "fall",
    "max_successes",
    "hand_far",
    "timeout",
    "fold",
    "fold_held",
    "nonfinite",
    # With ``termination.success: surface``: the old keypoint criterion, recorded, not acted on.
    "fold_designated",
)

# iiwa14 fully extended plus the hand. An object above this is not being held -- it has been
# ejected by a solver blow-up. The distinction matters because `_lifted_object` latches on
# `z > threshold` with no upper bound (reward_utils.lifting_reward), so an ejection sets it
# permanently True and reads as the hoped-for result. Deformable objects are where this bites.
REACH_M = 1.40


def _summarise(goals: list[int], lengths: list[int]) -> dict:
    n = len(goals)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(goals)
    sd = statistics.pstdev(goals) if n > 1 else 0.0
    return {
        "n": n,
        "mean_goals_per_episode": round(mean, 4),
        "sem": round(sd / (n**0.5), 4) if n > 1 else None,
        "sd": round(sd, 4),
        "min": min(goals),
        "max": max(goals),
        "mean_episode_length": round(statistics.fmean(lengths), 1),
    }


#: Point-cloud goal groups (obs.pointcloud.goal): the student is shown the folded goal sheet.
GOAL_CLOUDS = ("goal_fixed", "goal_any", "goal_live")


def _student_checkpoint(path: str) -> dict | None:
    """The point-cloud student in ``path`` (``pc_rl.load_student_any``'s format), or ``None`` for an
    rl_games keypoint policy."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return None
    model = (ckpt[0] if 0 in ckpt else ckpt).get("model", {})
    if "env" in ckpt or "pc_args" in ckpt or "a2c_network.pointnet.out.0.weight" in model:
        from isaacsimenvs.scripts.distillation.pc_rl import load_student_any

        return load_student_any(path)
    return None


def _plain(v):
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


#: ``obs.pointcloud`` fields that change how fast the cloud is built, not what it is.
SPEED_ONLY = ("chunk", "use_warp", "compile_pointnet")


def _check_student_cloud(env_cfg, saved: dict) -> None:
    """The recipe's cloud must be the one the student was trained on (saved in its checkpoint):
    another point count, camera or goal changes what its network reads. A student trained on another
    task (the point-cloud Play student: its ``env`` names that task, not a cloth cloud) is not checked:
    the recipe defines its cloud."""
    if "obs" not in saved:
        print(f"[eval] student from {saved.get('task', 'another task')}: its cloud is the recipe's, not checked", flush=True)
        return
    obs = saved["obs"]
    wrong = [f"object {env_cfg.obs.object!r} != {obs['object']!r}"] if env_cfg.obs.object != obs["object"] else []
    for k, v in obs["pointcloud"].items():
        if k in SPEED_ONLY:
            continue
        have = getattr(env_cfg.obs.pointcloud, k, "<missing>")
        if _plain(have) != _plain(v):
            wrong.append(f"pointcloud.{k} {have!r} != {v!r}")
    if wrong:
        raise ValueError("the recipe's point cloud is not the student's: " + "; ".join(wrong))


def _goal_student_success(env_cfg) -> None:
    """In an evaluation world (``--protocol``) a goal point-cloud student is scored as it was trained
    to reach its goal: ``termination.success: surface`` -- the sheet and the goal sheet frozen with its
    goal cloud (``ref_step``) within ``surface.tolerance_frac`` x the side of each other, both ways,
    after the best in-plane placement; the keypoint criterion is recorded (``fold_designated``).
    Every other policy keeps the world's criterion. Without goal tasks (VBD) the goal sheet is the
    stage-1 half fold (``FoldGeometry.goal_sheet``)."""
    obs = getattr(env_cfg, "obs", None)
    if getattr(obs, "object", None) != "pointcloud" or obs.pointcloud.goal not in GOAL_CLOUDS:
        return
    if os.environ.get("EVAL_SUCCESS") == "keypoint":  # experiment: score by the world's keypoint fold criterion
        print("[episodes] goal point-cloud student, EVAL_SUCCESS=keypoint: keeping the world's criterion "
              f"({env_cfg.termination.success})", flush=True)
        return
    term = env_cfg.termination
    if str(term.success) in ("ordered", "hausdorff", "ordered_sym"):  # already scored against the placed goal
        print(f"[episodes] goal point-cloud student: keeping the world's {term.success} criterion "
              f"({1000 * float(term.ordered_tolerance):.1f} mm)", flush=True)
        return
    term.success = "surface"
    term.surface.ref_step = int(obs.pointcloud.ref_step)
    print(
        f"[episodes] goal point-cloud student ({obs.pointcloud.goal}): success surface, "
        f"tolerance {float(term.surface.tolerance_frac)} x side, goal frozen at step {term.surface.ref_step}, "
        f"in-place gate {float(term.max_in_place_dist)}",
        flush=True,
    )


def _env_params(inner) -> dict | None:
    """Rigid plates: each env's design, geometry and this episode's drawn physics (per-env lists), so ONE startup with
    ranges can be binned afterwards instead of one startup per setting. None for other envs."""
    b = getattr(inner, "backend", None)
    if b is None or not hasattr(b, "env_size_np"):
        return None
    import numpy as np
    import torch

    out = {}
    try:
        names = ([b.designs[int(d)].name for d in np.asarray(b.env_design_np)] if getattr(b, "variant_names", None) is not None
                 else [b.shapes[int(k)].name for k in np.asarray(b.env_shape_np)])
        out["design"] = names
        for k, a in (("length", b.env_size_np), ("width", b.env_width_np), ("slab", b.env_slab_np)):
            out[k] = [round(float(v), 5) for v in np.asarray(a)]
        mf = getattr(b, "material_fixed", None) or {}
        for k in ("c", "mass", "tau"):
            if k in mf:
                out[f"mat_{k}"] = [round(float(v), 6) for v in mf[k].cpu()]
        dr = getattr(b, "physics_dr", None)
        for k, v in (getattr(dr, "sample", None) or {}).items():
            if torch.is_tensor(v) and v.dim() == 1:
                out[k] = [round(float(x), 6) for x in v.cpu()]
    except Exception as e:  # noqa: BLE001 - logging only
        out["error"] = str(e)
    return out


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Mean goals per episode, one episode per env.")
    parser.add_argument("--task", default="Isaacsimenvs-PlayFlexivWujiRightHumanLike-Direct-v0")
    parser.add_argument(
        "--num_envs", type=int, default=None, help="Default: the --protocol's, else 64."
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=12000,
        help="Safety bound on policy steps. Episodes still running at this point are reported "
        "as censored rather than truncated into the mean.",
    )
    parser.add_argument(
        "--num_assets_per_type",
        type=int,
        default=4,
        help="Procedural object variants per handle+head type; 6 types, so the default is a "
        "24-object pool. This is the reference protocol's value (isaac_newton `run.py episodes` "
        "defaults to 4, and its tables call 6x4 the 'full pool'), and it is part of the task "
        "definition rather than a performance knob: `generate_handle_head_urdfs` shuffles the "
        "whole pool under a fixed seed, so changing the count changes *which* objects the envs "
        "get, not just how many exist. PlayEnvCfg ships 100 for training.",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="An rl_games keypoint policy, or a point-cloud student (distill_pc's student_*.pth or an "
        "RL-trained point-cloud actor): a student is recognised from the file and reads the env's cloud.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Build the env from this run recipe (the policy's training recipe) before the overrides. "
        "'auto': what is recorded next to the checkpoint (training_run.py): run.json's resolved env "
        "config if it has one (since 2026-11-23), else its recipe and env overrides (run.json / "
        "args.json). Default: the task's own config.",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Build the env from this evaluation world instead of the policy's recipe (recipe format, "
        "e.g. isaacsimenvs/tasks/cloth/config/eval/vbd.yaml): the same world for every policy; a "
        "point-cloud student brings its own cloud. Not with --experiment.",
    )
    parser.add_argument("--policy_config", default=DEFAULT_POLICY_CFG)
    parser.add_argument(
        "--sapg_expl_coef",
        type=float,
        default=50.0,
        help="SAPG block conditioning appended to the observation. 50.0 = block 0 (the released "
        "checkpoint's value), 0.0 = the last block, trained on task reward alone. See "
        "SAPG_EXPL_COEF in eval/player.py.",
    )
    parser.add_argument(
        "--success_tolerance",
        type=float,
        default=0.01,
        help="Play task: pins `termination.eval_success_tolerance`. Multiplied by reward.keypoint_scale "
        "(1.5) inside the env, so 0.01 is a 1.5 cm keypoint threshold -- the curriculum floor "
        "the checkpoint was trained down to. Unpinned, the criterion drifts with the tolerance "
        "curriculum and the number depends on how long the process has been running.",
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Keep domain randomisation on (default: off; see disable_randomization).",
    )
    parser.add_argument(
        "--skip_episodes",
        type=int,
        default=0,
        help="Score each env's (K+1)-th episode instead of its first: the first K run and are "
        "discarded, so the scored episode starts from the env's own reset, as most training "
        "episodes do. Raise --max_steps to fit them.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy's Gaussian, as in training (default: its mean).",
    )
    parser.add_argument(
        "--single_variant",
        action="store_true",
        help="Give every env the same object. Required for Newton (SolverMuJoCo rejects "
        "worlds whose collision shapes differ in type), and the matched setting to use on "
        "PhysX so the two are comparable.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--sim_device", default="cuda:0")
    parser.add_argument("--out", default=None, help="JSON output path.")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument(
        "--allow_overflow",
        action="store_true",
        help="skip the contact-buffer overflow check (results will be measured on dropped contacts)",
    )
    args_cli, hydra_args = parser.parse_known_args()
    if args_cli.protocol and args_cli.experiment:
        parser.error("--protocol is the evaluation's world, --experiment the policy's: give one")
    if args_cli.num_envs is None and not args_cli.protocol:
        args_cli.num_envs = 64
    train_overrides: list[str] = []
    # The env layer between task.yaml and the command line: a recipe name / path, or a composed recipe.
    env_layer = args_cli.experiment or args_cli.protocol
    if args_cli.experiment == "auto":
        from isaacsimenvs.scripts.evaluation.training_run import resolved_recipe, training_run, without_keys

        run_info = training_run(args_cli.checkpoint)
        if run_info is None:
            raise SystemExit(f"--experiment auto: no run.json / args.json near {args_cli.checkpoint}; name its recipe")
        env_layer = resolved_recipe(run_info)
        if env_layer is not None:  # the world as trained; the overrides are in it already
            args_cli.experiment = env_layer["files"][0]
        else:
            env_layer = args_cli.experiment = run_info["experiment"]
            train_overrides = without_keys(run_info["overrides"], hydra_args)
    sys.argv = [sys.argv[0]] + train_overrides + hydra_args

    # Kit is required by the PhysX backend and impossible for the Newton one, which runs kit-less
    # and has no Isaac Sim in its venv. Rather than a flag the caller has to remember to match to
    # the task, ask: AppLauncher raises ImportError precisely when the runtime is absent.
    #
    # Only that specific failure is tolerated. If Isaac Sim *is* installed, any launch error is a
    # real problem and propagates -- silently falling back to kit-less there would produce a run
    # that looks fine and used a different asset pipeline.
    try:
        app = AppLauncher(args_cli).app
    except ImportError as exc:
        app = None
        print(f"[episodes] running kit-less (no Isaac Sim runtime): {exc}", flush=True)

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401  gym.register side effects
    from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    student = _student_checkpoint(args_cli.checkpoint)

    @hydra_task_config_with_yaml(args_cli.task, "", experiment=env_layer)
    def run(env_cfg, agent_cfg) -> None:
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.sim_device
        env_cfg.seed = args_cli.seed
        # Play task only (the cloth task has no tool pool and no goal tolerance).
        set_present(env_cfg.assets, num_assets_per_type=args_cli.num_assets_per_type)
        set_present(env_cfg.termination, eval_success_tolerance=args_cli.success_tolerance)
        if not args_cli.randomize:
            disable_randomization(env_cfg)
        if args_cli.single_variant:
            use_single_object_variant()
        if student is not None:
            from isaacsimenvs.scripts.distillation.student import apply_student_env

            if args_cli.experiment is None:
                # No policy recipe (an evaluation world, --protocol): the student's cloud from its
                # checkpoint; its DR only with --randomize.
                apply_student_env(env_cfg, student["env"], with_dr=args_cli.randomize)
                _goal_student_success(env_cfg)
            else:
                _check_student_cloud(env_cfg, student["env"])

        env = gym.make(args_cli.task, cfg=env_cfg)
        inner = env.unwrapped
        device = inner.device
        num_envs = inner.num_envs

        if student is not None:
            from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer

            player = EnvCloudStudentPlayer(inner, student, args_cli.rl_device)
        else:
            player = PretrainedPlayer(
                config_path=args_cli.policy_config,
                checkpoint_path=args_cli.checkpoint,
                num_envs=num_envs,
                device=args_cli.rl_device,
                num_observations=int(inner.cfg.observation_space),
                num_actions=int(inner.cfg.action_space),
                expl_coef=args_cli.sapg_expl_coef,
            )

        # Reset, then one zero-action tick, matching the reference runner's timing. Getting this
        # wrong shifts the whole rollout by a step.
        obs, _ = env.reset()

        # Fail before measuring, not after. A contact-buffer overflow drops contacts silently --
        # the engine prints from a kernel straight to fd 1, which never reaches sys.stdout and
        # was greppable away by every result-line filter used here.
        if not args_cli.allow_overflow:
            assert_no_buffer_overflow(env)
            env.reset()

        obs, _ = env.reset()
        obs, *_ = env.step(torch.zeros((num_envs, inner.cfg.action_space), device=device))

        # The cloth env keeps its episode state on its task (ClothTask); Play keeps it on the env.
        task = getattr(inner, "task", None)
        goals = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        length = torch.zeros(num_envs, dtype=torch.long, device=device)
        steps_alive = torch.zeros(num_envs, dtype=torch.long, device=device)
        lifted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        max_obj_z = torch.full((num_envs,), -1e9, device=device)
        # EVAL_STABILITY=1 (rigid plates): per env, the sheet grid's peak point speed and the steps above
        # STAB_POP_MPS (1.5 m/s: a plate flicked far faster than the hand moves) -- contact pops, on the scored episode.
        stab = os.environ.get("EVAL_STABILITY", "0") == "1" and hasattr(getattr(inner, "backend", None), "read_points")
        pop_mps = float(os.environ.get("STAB_POP_MPS", "1.5"))
        peak_speed = torch.zeros(num_envs, device=device)
        env_params = None
        # EVAL_SIGNATURE=1 (pinned single-episode evals): the failure's shape on the scored episode, from the sheet grid (world): how far its centroid
        # was dragged (xy, max and last), its footprint (sqrt det of the xy covariance) relative to the start (min and
        # last: a half fold ~0.5, bunching or crumpling also shrinks it), and its highest point above where it lay.
        sig = os.environ.get("EVAL_SIGNATURE", "0") == "1" and hasattr(getattr(inner, "backend", None), "read_points")
        sig_p0 = None
        sig_drag_max = torch.zeros(num_envs, device=device); sig_drag_last = torch.zeros(num_envs, device=device)
        sig_area_min = torch.ones(num_envs, device=device); sig_area_last = torch.ones(num_envs, device=device)
        sig_lift_max = torch.zeros(num_envs, device=device)
        pop_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        contributed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # --skip_episodes: episodes each env has finished; an env is scored once this reaches K.
        ep_done = torch.zeros(num_envs, dtype=torch.long, device=device)
        skip = int(args_cli.skip_episodes)
        # Fold diagnostics, only for an env that defines a fold (duck-typed, so the cable and play
        # tasks are untouched).
        _has_fold = hasattr(inner, "fold_error") and hasattr(inner, "footprint_ratio")
        best_fold_err = torch.full((num_envs,), float("inf"), device=device) if _has_fold else None
        best_footprint = torch.full((num_envs,), float("inf"), device=device) if _has_fold else None
        # The surface criterion's distances (``termination.success: surface``), best over the episode.
        surface_success = bool(getattr(task, "surface", False))
        best_aligned_dist = torch.full((num_envs,), float("inf"), device=device) if surface_success else None
        best_in_place_dist = torch.full((num_envs,), float("inf"), device=device) if surface_success else None
        surface_layered = surface_success and bool(task.surface_layered)
        best_layered_dist = torch.full((num_envs,), float("inf"), device=device) if surface_layered else None
        best_layered_frozen = None
        # Layering (cloth only): the moving half's height above the stationary half where they overlap in xy,
        # median over the overlapping particles. A fold whose flap went THROUGH the bottom ply is negative.
        # Read each step; at an episode's end the previous step's value is kept (the env resets on done).
        _geom = getattr(task, "geometry", None) if task is not None else None
        _layer = _has_fold and _geom is not None and hasattr(_geom, "moving_idx") and hasattr(inner, "fold_view")
        gap_prev = torch.full((num_envs,), float("nan"), device=device) if _layer else None
        final_gap = torch.full((num_envs,), float("nan"), device=device) if _layer else None
        # Which half the policy actually folded: the half whose surface turned over (its grid normal
        # flipped). A policy may fold the "stationary" half onto the "moving" one -- the same fold,
        # mirrored -- and then the layering is measured with the roles swapped.
        flip_prev = torch.zeros(num_envs, dtype=torch.long, device=device) if _layer else None
        final_flip = torch.zeros(num_envs, dtype=torch.long, device=device) if _layer else None
        _rest_sign: list = []

        def _layer_gap() -> torch.Tensor:
            nonlocal flip_prev
            pts = inner.fold_view().points_w
            mv, st = pts[:, _geom.moving_idx], pts[:, _geom.stationary_idx]
            res = int(inner.cfg.cloth.resolution)
            if pts.shape[1] == res * res:
                g = pts.view(pts.shape[0], res, res, 3)
                nz = torch.linalg.cross(g[:, 1:, :-1] - g[:, :-1, :-1], g[:, :-1, 1:] - g[:, :-1, :-1], dim=-1)[..., 2]
                nz = nz.reshape(pts.shape[0], -1)  # one normal per grid cell, at its lower corner
                cell = torch.arange(res * res, device=pts.device).view(res, res)[:-1, :-1].reshape(-1)
                if not _rest_sign:  # the first call is at reset: the sheet lies flat, face up
                    _rest_sign.append(torch.sign(nz.mean()).item() or 1.0)
                up = nz * _rest_sign[0]
                in_mv = torch.isin(cell, _geom.moving_idx)
                in_st = torch.isin(cell, _geom.stationary_idx)
                mv_flip = (up[:, in_mv] < 0).float().mean(1) > 0.5
                st_flip = (up[:, in_st] < 0).float().mean(1) > 0.5
                flip_prev = torch.where(st_flip & ~mv_flip, 2, torch.where(mv_flip & ~st_flip, 1, 0))
                if mv.shape == st.shape:  # equal halves (the half folds); otherwise keep the roles
                    swap = (flip_prev == 2)[:, None, None]
                    mv, st = torch.where(swap, st, mv), torch.where(swap, mv, st)
            dxy = torch.cdist(mv[..., :2], st[..., :2])  # (N, Pm, Ps)
            dmin, j = dxy.min(dim=2)
            dz = mv[..., 2] - torch.gather(st[..., 2], 1, j)
            spacing = float(inner.cfg.cloth.size) / (int(inner.cfg.cloth.resolution) - 1)
            near = dmin < 0.6 * spacing
            dz = torch.where(near, dz, torch.full_like(dz, float("nan")))
            return torch.nanmedian(dz, dim=1).values

        reason = {name: torch.zeros(num_envs, dtype=torch.bool, device=device) for name in REASONS}
        # Any OTHER `done_<name>` the env publishes, per env -- e.g. the fold pool's
        # `shape_<shape>` / `fold_<shape>`, which is what splits a result by shape. Discovered from
        # the first finished episode, so a task that publishes none is untouched.
        extra_done: dict[str, torch.Tensor] = {}

        # Capture fd 1/2 across the rollout so kernel-level overflow warnings are visible. The
        # capture MUST be unwound on the exception path too: an earlier version only closed it on
        # success, so any mid-rollout error wrote its traceback into a discarded temp file and the
        # job died with no diagnostic at all.
        capture = None
        capture_cm = None
        if not args_cli.allow_overflow:
            capture_cm = capture_fd_output()
            capture = capture_cm.__enter__()

        step = 0
        t_rollout = time.perf_counter()
        build_s = t_rollout - _T_START
        try:
          while step < args_cli.max_steps and not bool(contributed.all()):
              action = player.get_action(obs["policy"], deterministic=not args_cli.stochastic)
              if _TRACE and step < _TRACE:
                  print(
                      f"[trace] step {step} obs {float(obs['policy'].double().sum()):+.6f} "
                      f"act {float(action.double().sum()):+.6f} "
                      f"err {float(inner.fold_error()[0]):.6f}",
                      flush=True,
                  )
              if os.environ.get("EVAL_DUMP") and step % 5 == 0 and step <= 80:  # debug: the policy's inputs, backend vs backend
                  def _cpu(x):
                      if isinstance(x, dict):
                          return {k: _cpu(v) for k, v in x.items()}
                      return x.detach().cpu() if torch.is_tensor(x) else x
                  _g = getattr(task, "geometry", None)
                  _d = {"obs": _cpu(obs["policy"]), "action": action.detach().cpu(),
                        "points_w": inner.fold_view().points_w.detach().cpu(),
                        "origins": inner.scene.env_origins.detach().cpu(),
                        "moving_idx": None if _g is None else _g.moving_idx.cpu(),
                        "stationary_idx": None if _g is None else _g.stationary_idx.cpu()}
                  for _k in ("pc_obs", "goal_pc", "pointcloud", "_goal_cloud"):
                      for _o in (inner, task):
                          if _o is not None and torch.is_tensor(getattr(_o, _k, None)):
                              _d[_k] = getattr(_o, _k).detach().cpu()
                  torch.save(_d, f"{os.environ['EVAL_DUMP']}_step{step}.pt")
                  if step == 80:
                      print("[eval] EVAL_DUMP done", flush=True)
                      os._exit(0)
              obs, _rew, terminated, truncated, extras = env.step(action.to(device))

              # Only while the env is on its scored episode (its first, after --skip_episodes). An env
              # that finished early keeps stepping until the others catch up, and counting those later
              # lifts would report a statistic about a set of episodes no other number here describes.
              scoring = ~contributed & (ep_done >= skip)
              lifted |= (task.lifted_object if task is not None else inner._lifted_object).bool() & scoring
              # The cloth env's object is the sheet's moving half; Play's is a rigid tool.
              obj_pos_w = inner.object_pos_w() if hasattr(inner, "object_pos_w") else inner.object.data.root_pos_w
              obj_z = (obj_pos_w - inner.scene.env_origins)[:, 2]
              max_obj_z = torch.where(scoring, torch.maximum(max_obj_z, obj_z), max_obj_z)
              if step == 1 and env_params is None:   # each env's drawn physics for its scored episode (sweeps: bin by these)
                  env_params = _env_params(inner)
              if sig:
                  _p = torch.nan_to_num(inner.backend.read_points()[0].float(), nan=0.0)   # (N, P, 3) world
                  if sig_p0 is None or step <= 12:   # the rest pose: once the sheet has landed (step ~12)
                      sig_p0 = _p.clone()
                  def _area(q):
                      d = q[..., :2] - q[..., :2].mean(dim=1, keepdim=True)
                      c = torch.einsum("npi,npj->nij", d, d) / q.shape[1]
                      return (c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] ** 2).clamp(min=0).sqrt()
                  _drag = (_p[..., :2].mean(1) - sig_p0[..., :2].mean(1)).norm(dim=-1)
                  _ar = _area(_p) / _area(sig_p0).clamp(min=1e-12)
                  _lift = (_p[..., 2].amax(1) - sig_p0[..., 2].mean(1))
                  sig_drag_max = torch.where(scoring, torch.maximum(sig_drag_max, _drag), sig_drag_max)
                  _live = scoring & ~(terminated | truncated).to(scoring.device).bool()   # not the auto-reset sheet
                  sig_drag_last = torch.where(_live, _drag, sig_drag_last)
                  sig_area_min = torch.where(scoring, torch.minimum(sig_area_min, _ar), sig_area_min)
                  sig_area_last = torch.where(_live, _ar, sig_area_last)
                  sig_lift_max = torch.where(scoring, torch.maximum(sig_lift_max, _lift), sig_lift_max)
              if stab:
                  _sp = inner.backend.read_points()[1].norm(dim=-1).amax(dim=-1)   # (N,) peak grid-point speed
                  _sp = torch.nan_to_num(_sp, nan=1e3, posinf=1e3)
                  peak_speed = torch.where(scoring, torch.maximum(peak_speed, _sp), peak_speed)
                  pop_steps += (scoring & (_sp > pop_mps)).long()
              steps_alive += scoring.long()

              # How CLOSE did it get? A pass/fail goal count cannot tell "nowhere near" from "just
              # outside the tolerance", and those imply completely different next steps. Tracked
              # only while the env is on its first episode, like every other statistic here.
              if best_fold_err is not None:
                  fe = inner.fold_error()
                  best_fold_err = torch.where(
                      scoring, torch.minimum(best_fold_err, fe), best_fold_err
                  )
                  fp = inner.footprint_ratio()
                  best_footprint = torch.where(
                      scoring, torch.minimum(best_footprint, fp), best_footprint
                  )
              if surface_success:
                  best_aligned_dist = torch.where(
                      scoring, torch.minimum(best_aligned_dist, task.aligned_dist), best_aligned_dist
                  )
                  best_in_place_dist = torch.where(
                      scoring, torch.minimum(best_in_place_dist, task.in_place_dist), best_in_place_dist
                  )
              if surface_layered:
                  best_layered_dist = torch.where(
                      scoring, torch.minimum(best_layered_dist, task.layered_dist), best_layered_dist
                  )
                  if hasattr(task, "layered_dist_frozen_goal"):   # surface.goal analytic: the old goal, same rollouts
                      if best_layered_frozen is None:
                          best_layered_frozen = torch.full_like(best_layered_dist, float("inf"))
                      best_layered_frozen = torch.where(
                          scoring, torch.minimum(best_layered_frozen, task.layered_dist_frozen_goal), best_layered_frozen
                      )

              done = (terminated.bool() | truncated.bool()) & scoring
              if _layer:
                  final_gap = torch.where(done, gap_prev, final_gap)
                  final_flip = torch.where(done, flip_prev, final_flip)
                  gap_prev = _layer_gap()
              if bool(done.any()):
                  idx = done.nonzero(as_tuple=True)[0]
                  final = extras["episode_final"]
                  # Pre-reset snapshot: log_step_metrics runs inside _get_rewards, which
                  # DirectRLEnv.step calls before _reset_idx zeroes _successes.
                  goals[idx] = final["successes"][idx].long()
                  length[idx] = steps_alive[idx]
                  for name in REASONS:
                      # A reason the env does not publish (the cloth-only ones, on Play) stays False.
                      if f"done_{name}" in final:
                          reason[name][idx] = final[f"done_{name}"][idx].bool()
                  for key, value in final.items():
                      name = key[len("done_"):]
                      if key.startswith("done_") and name not in REASONS:
                          if name not in extra_done:
                              extra_done[name] = torch.zeros(num_envs, dtype=torch.bool, device=device)
                          extra_done[name][idx] = value[idx].bool()
                  contributed |= done

              # An episode that has ended carries no hidden state worth keeping; the policy never
              # saw a rollout stitched across a reset.
              ended = terminated.bool() | truncated.bool()
              ep_done += (ended & (ep_done < skip)).long()
              if bool(ended.any()):
                  player.reset_rnn(ended.nonzero(as_tuple=True)[0])

              step += 1

              # The warm-up check steps with zero actions and cannot see contacts that only appear
              # once the hand closes on the object: a 24-segment cable passed it, then overflowed for
              # hundreds of steps. So poll the captured fd during the rollout too.
              if capture is not None and step % 25 == 0:
                  raise_if_overflowed(capture(), num_envs, f"the rollout (step {step})")
              if step % 500 == 0:
                  print(
                      f"[episodes] step {step}: {int(contributed.sum())}/{num_envs} envs done",
                      flush=True,
                  )

          ejected = max_obj_z > REACH_M
          rollout_s = time.perf_counter() - t_rollout  # every step syncs (contributed.all()), so wall time
        finally:
            if capture is not None:
                pending = capture()
                capture_cm.__exit__(None, None, None)
                sys.stdout.write(pending)
                sys.stdout.flush()
                capture = None

        if capture is not None:
            captured = capture()
            capture_cm.__exit__(None, None, None)
            capture = None
            raise_if_overflowed(captured, num_envs, "the rollout")
            sys.stdout.write(captured)

        done_mask = contributed.cpu()
        goals_l = goals.cpu()[done_mask].tolist()
        length_l = length.cpu()[done_mask].tolist()
        censored = int(num_envs - done_mask.sum())

        # A strict lower bound: count every censored env at the goals it had banked when the
        # budget ran out. Reported alongside, never instead of, the completed-only mean -- if the
        # two disagree materially, the budget is too small and the headline is not trustworthy.
        partial = (task.successes if task is not None else inner._successes).cpu()
        lb_goals = goals_l + partial[~done_mask].tolist()

        result = {
            "task": args_cli.task,
            "num_envs": num_envs,
            "max_steps": args_cli.max_steps,
            "steps_run": step,
            "build_s": round(build_s, 1),
            "rollout_s": round(rollout_s, 1),
            "checkpoint": args_cli.checkpoint,
            "policy": "pointcloud_student" if student is not None else "keypoint",
            "experiment": args_cli.experiment,
            "protocol": args_cli.protocol,
            "training_overrides": train_overrides,
            "sapg_expl_coef": args_cli.sapg_expl_coef if student is None else None,
            "success_tolerance": args_cli.success_tolerance,
            "keypoint_scale": getattr(inner.cfg.reward, "keypoint_scale", None),
            "randomization": bool(args_cli.randomize),
            "pinned_yaw_deg": None if args_cli.randomize else float(os.environ.get("PINNED_YAW_DEG", "180")),
            "stochastic": bool(args_cli.stochastic),
            "skip_episodes": skip,
            "single_variant": bool(args_cli.single_variant),
            "seed": args_cli.seed,
            "num_assets_per_type": getattr(inner.cfg.assets, "num_assets_per_type", None),
            "handle_head_types": list(getattr(inner.cfg.assets, "handle_head_types", [])),
            "modify_asset_frictions": getattr(inner.cfg.assets, "modify_asset_frictions", None),
            "max_consecutive_successes": getattr(inner.cfg.termination, "max_consecutive_successes", None),
            "completed": _summarise(goals_l, length_l),
            "lower_bound_including_censored": _summarise(lb_goals, length_l or [0]),
            "censored": censored,
            "lift_fraction": round(float((lifted & ~ejected).float().mean()), 4),
            "lift_fraction_unguarded": round(float(lifted.float().mean()), 4),
            "ejected": int(ejected.sum()),
            "max_obj_z": [round(float(v), 3) for v in max_obj_z.cpu()],
            **({"env_params": env_params} if env_params else {}),
            **({"signature": {k: [round(float(x), 4) for x in v.cpu()] for k, v in (
                ("drag_max_m", sig_drag_max), ("drag_last_m", sig_drag_last), ("area_min", sig_area_min),
                ("area_last", sig_area_last), ("lift_max_m", sig_lift_max))}} if sig else {}),
            **({"stability": {"pop_mps": pop_mps,
                              "peak_speed": [round(float(v), 3) for v in peak_speed.cpu()],
                              "pop_steps": pop_steps.cpu().tolist(),
                              "envs_with_pop": int((pop_steps > 0).sum()),
                              "pop_steps_total": int(pop_steps.sum())}} if stab else {}),
            # Flags are not mutually exclusive -- an env can trip several on its final step,
            # so these count reasons, not episodes, and may sum above n.
            "termination_reasons": {
                name: int(reason[name].cpu()[done_mask].sum()) for name in REASONS
            },
            "per_env_goals": goals.cpu().tolist(),
            "per_env_length": length.cpu().tolist(),
        }
        if extra_done:
            # Per env, False for a censored env (it never finished, so it published nothing).
            result["per_env_extra_done"] = {
                name: [bool(v) for v in t.cpu()] for name, t in sorted(extra_done.items())
            }
        if hasattr(getattr(inner, "backend", None), "env_size"):
            # The fold pool's per-env sheet side [m], fixed for the run.
            result["per_env_sheet_size"] = [round(float(v), 4) for v in inner.backend.env_size.cpu()]

        if _layer:
            fg = final_gap.cpu()
            ok = ~(fg < -0.002)  # NaN (no overlap) is not a through-fold
            succ = goals.cpu() > 0
            result["layering"] = {
                "final_gap_median_mm": [round(float(v) * 1000, 1) for v in fg],
                "successes": int(succ.sum()),
                "successes_flap_on_top": int((succ & ok).sum()),
                "successes_flap_through": int((succ & ~ok).sum()),
                # which half turned over at the end: 1 the moving half, 2 the stationary half (a mirrored fold,
                # its layering measured with the roles swapped), 0 neither / both / unknown
                "final_flipped_half": [int(v) for v in final_flip.cpu()],
                "successes_mirrored": int((succ & (final_flip.cpu() == 2)).sum()),
            }
        if best_fold_err is not None:
            fe = best_fold_err.cpu()
            fp = best_footprint.cpu()
            tol = float(inner.cfg.cloth.keypoint_tolerance)
            result["fold"] = {
                "keypoint_tolerance": tol,
                "max_folded_footprint": float(inner.cfg.cloth.max_folded_footprint),
                # Best (minimum) over the episode, per env: the closest the policy ever came.
                "best_fold_err": [round(float(v), 4) for v in fe],
                "best_footprint": [round(float(v), 4) for v in fp],
                "best_fold_err_mean": round(float(fe.mean()), 4),
                "best_fold_err_min": round(float(fe.min()), 4),
                "envs_within_tolerance": int((fe < tol).sum()),
                # A fold has to satisfy BOTH conditions at once; these counts are per-condition and
                # over the whole episode, so they are an upper bound on how close it came, not
                # evidence that both held on the same step.
                "envs_within_footprint": int(
                    (fp < float(inner.cfg.cloth.max_folded_footprint)).sum()
                ),
            }
        if surface_success:
            surface_cfg = inner.cfg.termination.surface
            surface_tolerance_m = task.surface_tolerance().cpu()
            aligned_dist, in_place_dist = best_aligned_dist.cpu(), best_in_place_dist.cpu()
            # The distance the criterion holds below the tolerance: the layered one, or the unlabelled one.
            criterion_dist = best_layered_dist.cpu() if surface_layered else aligned_dist
            result["surface"] = {
                "tolerance_frac": float(surface_cfg.tolerance_frac),
                "ref_step": int(surface_cfg.ref_step),
                "goal": str(getattr(surface_cfg, "goal", "frozen")),
                "layered": surface_layered,
                "max_in_place_dist": float(inner.cfg.termination.max_in_place_dist),
                "tolerance_m": [round(float(v), 4) for v in surface_tolerance_m],
                # Best (minimum) over the episode, per env, as best_fold_err: the two-sided max distances
                # to the frozen goal sheet -- after the in-plane placement unlabelled, and layered (each
                # ply with its own ply; the criterion when "layered"), and without the placement.
                "best_aligned_dist": [round(float(v), 4) for v in aligned_dist],
                "best_layered_dist": [round(float(v), 4) for v in best_layered_dist.cpu()] if surface_layered else None,
                "best_layered_dist_frozen_goal": [round(float(v), 4) for v in best_layered_frozen.cpu()]
                if best_layered_frozen is not None else None,
                "best_in_place_dist": [round(float(v), 4) for v in in_place_dist],
                "envs_within_tolerance": int((criterion_dist < surface_tolerance_m).sum()),
                # The continuous metric to chase: the criterion's distance, best per episode, summarised
                # over envs [m] (the median is robust to a few blown-up episodes; inf = never scored).
                "best_dist_median": round(float(criterion_dist.median()), 4),
                "best_dist_mean": round(float(criterion_dist[torch.isfinite(criterion_dist)].mean()), 4)
                if bool(torch.isfinite(criterion_dist).any()) else None,
            }
            print(f"Hausdorff distance to the goal configuration of the cloth (aligned, layered): best per episode, median {1000 * float(criterion_dist.median()):.1f} mm, "
                  f"{int((criterion_dist < surface_tolerance_m).sum())}/{num_envs} within tolerance", flush=True)

        summary = result["completed"]
        print("\n" + "=" * 72)
        print(f"{args_cli.task}  |  {num_envs} envs  |  first episode per env")
        print(
            f"goals/episode = {summary.get('mean_goals_per_episode')} "
            f"+/- {summary.get('sem')}   (n={summary.get('n')}, censored={censored})"
        )
        print(f"lift fraction = {result['lift_fraction']}"
              + (f"   (unguarded {result['lift_fraction_unguarded']}, "
                 f"{result['ejected']} ejected above {REACH_M} m)" if int(ejected.sum()) else ""))
        print(f"termination   = {result['termination_reasons']}")
        print(f"mean ep length= {summary.get('mean_episode_length')} steps")
        if censored:
            lb = result["lower_bound_including_censored"]
            print(
                f"NOTE {censored} env(s) censored at the step budget; lower bound counting "
                f"their partial goals = {lb.get('mean_goals_per_episode')}. Raise --max_steps."
            )
        cap_hits = result["termination_reasons"]["max_successes"]
        if cap_hits > 0.1 * max(summary.get("n", 1), 1):
            print(
                f"WARNING {cap_hits} episodes ended on max_consecutive_successes="
                f"{result['max_consecutive_successes']}: the mean is right-censored and "
                "cross-backend comparison understates any difference."
            )
        print("=" * 72 + "\n")

        if args_cli.out:
            out = Path(args_cli.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2))
            print(f"[episodes] wrote {out}")

        env.close()

    run()

    # Kit shutdown can hang; force-exit rather than wait for a clean teardown.
    if app is not None:
        del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
