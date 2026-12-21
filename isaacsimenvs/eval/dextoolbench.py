"""Evaluate a Play-family checkpoint on one DexToolBench task (object + trajectory).

A port of upstream SimToolReal's ``dextoolbench/eval_isaacsim.py`` (github.com/tylerlum/simtoolreal
@ 313d5aea) to the Play env, so policies trained here on any robot -- the Flexiv + Wuji included --
are scored by the same protocol and metric as the released SimToolReal policy:

* one env, every randomization off (``protocol.disable_randomization``), deterministic actions;
* the DexToolBench object (``assets/urdf/dextoolbench``, convex-decomposed scans) starts at the
  task's recorded pose, raised 3 cm, and the goal steps through the recorded trajectory
  (``assets/dextoolbench/trajectories``) one pose at a time;
* a goal counts when every fixed-size keypoint is within ``eval_success_tolerance`` (0.01) x
  ``keypoint_scale`` of its target for ``success_steps`` (1) step; the episode ends when all goals
  are reached, on the per-goal timeout, or on the run's other terminations;
* ``eval.json`` has upstream's schema (``avg_goal_pct``, ``avg_time_sec``, per-episode lists) plus
  what was evaluated and why each episode ended (``episode_end_reasons``: the termination flags of
  ``termination_utils.compute_terminations`` set on the final step, e.g. ``timeout`` or
  ``max_successes``).

The one adaptation is geometry. DexToolBench poses are recorded in the Kuka setup's frame: robot
root at env (0, 0.8, 0), the narrow table centred at (0, 0) with its top at z = 0.53. The Play
robots also sit at (0, 0.8, 0), but each run's table is wherever its config put it (the Flexiv
tables: centre (0, 0.29), top 0.28 or 0.327). Every start pose and goal is translated by the
difference of table-top centres, so the task keeps its place relative to the table; orientations
are unchanged. The table is the run's own (``cfg.assets.table_urdf``), so the policy sees the
surface it trained on.

The DexToolBench assets are not in this repo. Copy them from a SimToolReal checkout (fetched by its
``download_dextoolbench_data.py``) before running: ``assets/urdf/dextoolbench/`` (object URDFs and
meshes) and ``assets/dextoolbench/trajectories/`` (start pose and goals per task). Runs trained on
the real-table config also need ``assets/urdf/table_real_flexiv.urdf`` from the branch they trained on.

The env and agent config come from the run's saved ``.hydra/config.yaml`` (as ``viser_play`` does).
Keys the saved config has but this checkout's config classes do not (e.g. dexrl_st's
``reset.reset_arm_offset_*``) are dropped and listed; with randomization off they would not apply.

    python isaacsimenvs/eval/dextoolbench.py --run_dir train_dir/rl_training/<date>_<exp_name>/<time>/0_<name> \\
        [--checkpoint <.pth>] --object_category hammer --object_name claw_hammer \\
        --task_name swing_down --num_episodes 10

``eval.json`` goes to train_dir/eval/dextoolbench/<date>/<time>/ unless ``--output_dir`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
CONTROL_HZ = 60.0
#: Upstream's eval table (0.3 m tall, centred at z 0.38): the frame
#: the DexToolBench poses are recorded in.
KUKA_TABLE_TOP = (0.0, 0.0, 0.38 + 0.15)
#: Upstream eval_isaacsim.py's --z_offset default: the start pose is raised to clear the table.
START_Z_OFFSET = 0.03
TRAJECTORIES = REPO / "assets" / "dextoolbench" / "trajectories"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run_dir", required=True, help="<run>/0_<name> (has nn/ and ../.hydra)")
    p.add_argument("--checkpoint", default=None, help="a .pth; default the run's newest periodic one")
    p.add_argument("--object_category", required=True)
    p.add_argument("--object_name", required=True)
    p.add_argument("--task_name", required=True)
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--output_dir", default=None, help="default: this run's train_dir/eval dir")
    p.add_argument("--sapg_block", type=int, default=None,
                   help="SAPG exploration block; default the last (coefficient 0, task reward only)")
    p.add_argument("--rl_device", default="cuda:0")
    return p


def _launch_app():
    parser = _build_parser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    return AppLauncher(args).app, args


_app, _args = _launch_app()


def _known_only(saved: dict, cfg, path: str, dropped: list[str]) -> dict:
    """``saved`` without the keys ``cfg`` (a configclass) has no field for, recursively."""
    out = {}
    for key, value in saved.items():
        if not hasattr(cfg, key):
            dropped.append(f"{path}{key}")
            continue
        sub = getattr(cfg, key)
        if isinstance(value, dict) and sub is not None and not isinstance(sub, dict) and hasattr(sub, "__dict__"):
            out[key] = _known_only(value, sub, f"{path}{key}.", dropped)
        else:
            out[key] = value
    return out


def main() -> None:
    args = _args
    sys.argv = [sys.argv[0]]  # hydra_task_config_with_yaml parses the CLI

    import gymnasium as gym
    import numpy as np
    import torch
    import yaml

    import isaacsimenvs  # noqa: F401  gym.register side effects
    import rl_games

    # A shared venv may also hold another checkout's isaacsimenvs / rl_games (upstream SimToolReal's
    # rl_games differs from this fork); both must come from this repo.
    for mod in (isaacsimenvs, rl_games):
        if REPO not in Path(mod.__file__).resolve().parents:
            raise SystemExit(f"{mod.__name__} imported from {mod.__file__}, not {REPO}: put "
                             f"{REPO} and {REPO / 'rl_games'} first on PYTHONPATH")
    from isaacsimenvs.eval.dextoolbench_objects import DEXTOOLBENCH_OBJECTS
    from isaacsimenvs.eval.player import PretrainedPlayer
    from isaacsimenvs.eval.protocol import disable_randomization
    from isaacsimenvs.eval.viser_play import SAPG_MAX_COEF, Run, newest_checkpoint
    from isaacsimenvs.tasks.play.utils.table_geometry import urdf_table_top_offset
    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

    run = Run(Path(args.run_dir).resolve())
    if run.task is None:
        raise SystemExit(f"{run.name}: no task for robot {run.robot!r}")
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else newest_checkpoint(run)
    obj = DEXTOOLBENCH_OBJECTS[args.object_name]
    if obj.category != args.object_category:
        raise SystemExit(f"{args.object_name} is a {obj.category}, not a {args.object_category}")
    traj_path = TRAJECTORIES / args.object_category / args.object_name / f"{args.task_name}.json"
    traj = json.loads(traj_path.read_text())
    n_goals = len(traj["goals"])

    @hydra_task_config_with_yaml(run.task, "", log_group="eval/dextoolbench")
    def _run(env_cfg, _agent_cfg) -> None:
        saved_env = dict(run.config["env"])
        for key in ("observation_space", "state_space", "action_space", "num_observations",
                    "num_states", "num_actions"):
            saved_env.pop(key, None)
        dropped: list[str] = []
        env_cfg.from_dict(_known_only(saved_env, env_cfg, "env.", dropped))
        if dropped:
            print(f"[dextoolbench] saved config keys this checkout does not have (dropped): {dropped}",
                  flush=True)

        if env_cfg.obs.mode == "pointcloud":
            raise SystemExit("[dextoolbench] obs.mode=pointcloud scores and observes procedural box/cylinder "
                             "tools only (tasks/play/perception/object_surface.py); DexToolBench objects are meshes")
        env_cfg.scene.num_envs = 1
        env_cfg.seed = 0
        disable_randomization(env_cfg)
        rs = env_cfg.reset
        rs.table_reset_xy_range_m = (0.0, 0.0)
        rs.table_reset_yaw_range_deg = 0.0

        # Translate the Kuka-frame task onto this run's table (module docstring).
        table_urdf = str(REPO / env_cfg.assets.table_urdf) if not Path(env_cfg.assets.table_urdf).is_absolute() \
            else env_cfg.assets.table_urdf
        top = (rs.table_reset_xy[0], rs.table_reset_xy[1], rs.table_reset_z + urdf_table_top_offset(table_urdf))
        shift = np.array(top) - np.array(KUKA_TABLE_TOP)
        sp = np.array(traj["start_pose"], dtype=float)  # x y z qx qy qz qw
        sp[:3] += shift
        sp[2] += START_Z_OFFSET
        rs.fixed_start_pose = (sp[0], sp[1], sp[2], sp[6], sp[3], sp[4], sp[5])  # wxyz
        goals = np.array(traj["goals"], dtype=float)
        tmp = Path(tempfile.mkdtemp(prefix="dextoolbench_"))
        traj_file = tmp / "trajectory_isaac_format.json"
        traj_file.write_text(json.dumps({
            "pos": [(goals[:, :3] + shift).tolist()],
            "quat_wxyz": [goals[:, [6, 3, 4, 5]].tolist()],
        }))
        rs.fixed_trajectory_file = str(traj_file)
        rs.fixed_trajectory_count = 0

        env_cfg.assets.object_urdf = str(REPO / obj.decomposed_urdf)
        env_cfg.assets.object_scale = tuple(obj.scale)

        term = env_cfg.termination
        term.eval_success_tolerance = 0.01
        term.success_steps = 1
        term.max_consecutive_successes = n_goals

        env = gym.make(run.task, cfg=env_cfg)
        inner = env.unwrapped
        n_obs, n_act = int(inner.cfg.observation_space), int(inner.cfg.action_space)

        agent = run.config["agent"]
        agent["params"]["config"]["multi_gpu"] = False
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump({"train": agent}, f)
        blocks = run.num_blocks()
        block = blocks - 1 if args.sapg_block is None else min(args.sapg_block, blocks - 1)
        coef = float(np.linspace(SAPG_MAX_COEF, 0.0, blocks)[block]) if blocks > 1 else 0.0
        player = PretrainedPlayer(f.name, checkpoint, num_envs=1, device=args.rl_device,
                                  num_observations=n_obs, num_actions=n_act, expl_coef=coef)
        print(f"[dextoolbench] {run.name} {checkpoint.name} block {block}/{blocks} (coef {coef:g}); "
              f"{args.object_category}/{args.object_name}/{args.task_name} {n_goals} goals; "
              f"table {env_cfg.assets.table_urdf} top {np.round(top, 4).tolist()}, "
              f"shift {np.round(shift, 4).tolist()}; obs {n_obs} act {n_act}", flush=True)

        episode_goal_pcts: list[float] = []
        episode_lengths: list[int] = []
        episode_end_reasons: list[str] = []
        for ep in range(args.num_episodes):
            player.reset_rnn()
            obs, _ = env.reset()
            # Upstream's reset timing: one physics tick before the first policy action.
            obs, _, _, _, _ = env.step(torch.zeros((1, n_act), device=inner.device))
            step, done, goals_reached = 0, False, 0
            reason = "unknown"
            # Loop on the env's own done signal: episode_length_s is a per-goal timeout that the
            # env restarts at every goal reached (upstream eval_isaacsim.py, same reasoning).
            while not done:
                action = player.get_action(obs["policy"], deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action.to(inner.device))
                done = bool(terminated[0].item() or truncated[0].item())
                if done:  # step() already reset; the final count was copied before zeroing
                    goals_reached = max(goals_reached, int(inner._prev_episode_successes[0].item()))
                    # compute_terminations stores the flags of the step that ended the episode
                    reasons = getattr(inner, "_termination_reasons", {}) or {}
                    hit = [k for k, v in reasons.items() if bool(v[0].item())]
                    reason = "+".join(hit) if hit else "unknown"
                else:
                    goals_reached = max(goals_reached, int(inner._successes[0].item()))
                step += 1
            pct = 100.0 * goals_reached / n_goals
            episode_goal_pcts.append(pct)
            episode_lengths.append(step)
            episode_end_reasons.append(reason)
            print(f"[dextoolbench] episode {ep + 1}/{args.num_episodes}: {goals_reached}/{n_goals} "
                  f"goals ({pct:.0f}%), {step / CONTROL_HZ:.1f}s, ended by {reason}", flush=True)

        result = {
            "avg_goal_pct": float(np.mean(episode_goal_pcts)),
            "avg_time_sec": float(np.mean(episode_lengths) / CONTROL_HZ),
            "episode_goal_pcts": episode_goal_pcts,
            "episode_lengths": episode_lengths,
            "episode_end_reasons": episode_end_reasons,
            "run": run.name,
            "checkpoint": str(checkpoint),
            "task": run.task,
            "sapg_block": block,
            "sapg_coef": coef,
            "table_urdf": env_cfg.assets.table_urdf,
            "table_top": list(top),
            "shift": shift.tolist(),
            "num_goals": n_goals,
            "dropped_config_keys": dropped,
        }
        print(f"[dextoolbench] DONE avg_goal_pct={result['avg_goal_pct']:.1f} "
              f"avg_time_sec={result['avg_time_sec']:.1f}", flush=True)
        from hydra.core.hydra_config import HydraConfig

        out = Path(args.output_dir or HydraConfig.get().runtime.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval.json").write_text(json.dumps(result, indent=4))
        print(f"[dextoolbench] wrote {out / 'eval.json'}", flush=True)

    _run()

    import os
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # Kit teardown hangs (upstream does the same)


if __name__ == "__main__":
    main()
