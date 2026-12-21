"""Roll a policy out in its training sim on given goal poses: each goal in --repeats envs, closed loop.

Runs on the TRAINING branch's code (a worktree of origin/joy_left_train), like record_lift.py:

    cd <joy_left_train worktree>
    PYTHONPATH=$PWD:$PWD/rl_games <venv_isaacsim>/bin/python \\
        <deploy repo>/deploy/simtoolreal/checks/rollout_goals.py --headless \\
        --checkpoint <model.pth> --policy_config <its config.yaml> \\
        --goals_from <dir with top*/openloop.npz> --out <dir>

The scene: the real table and pad (the RealTable task), randomization off. The eraser (the flat_eraser
mesh's box) starts at rest, flat, where the goal files say (their start x, y and orientation, on the pad's
top). Each env gets one goal, the first goal of one top<i>/openloop.npz (what robot.mode=policy sends with
goals.from_rollout); it is set again after each hit, so the policy reaches it and holds. No episode ends
but a fall.

A policy config in the env:/agent: layout (a whole Hydra run config) is read with agent: as train:.

Out: <out>/rollouts.npz (every env's joints, targets, eraser and goal over time) and summary.json (per
goal: hits, time to the first hit, closest keypoint distance, falls). View with view_goal_rollouts.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from record_lift import DEFAULT_TASK, DROP_M, LEFT_SPEC, MESH, mesh_box   # noqa: E402


def goal_dirs(root: Path) -> list[Path]:
    dirs = sorted((d for d in root.glob("top*") if (d / "openloop.npz").exists()), key=lambda d: int(d.name[3:]))
    if not dirs:
        raise SystemExit(f"--goals_from {root}: no top*/openloop.npz")
    return dirs


def train_layout(config: Path, tmp: Path) -> Path:
    """The policy config as PretrainedPlayer reads it: env:/agent: -> agent: also as train:."""
    import yaml
    raw = yaml.safe_load(config.read_text())
    if "train" in raw or "agent" not in raw:
        return config
    out = tmp / "policy_config.yaml"
    out.write_text(yaml.safe_dump({**raw, "train": raw["agent"]}, sort_keys=False))
    return out


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--policy_config", required=True)
    p.add_argument("--goals_from", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=8, help="envs per goal")
    p.add_argument("--steps", type=int, default=1200, help="policy steps (60 Hz): the real runs' timeout")
    p.add_argument("--density", type=float, default=400.0)
    p.add_argument("--expl_coef", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    AppLauncher.add_app_launcher_args(p)
    args, hydra_args = p.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    app = AppLauncher(args).app  # noqa: F841

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.eval.player import PretrainedPlayer
    from isaacsimenvs.eval.protocol import disable_randomization
    from isaacsimenvs.tasks.play.utils import object_size_distributions as osd
    from isaacsimenvs.tasks.play.utils import reset_utils

    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

    dirs = goal_dirs(args.goals_from)
    G = []
    for d in dirs:
        z = np.load(d / "openloop.npz")
        G.append({"name": d.name, "pos": z["goals_pos"][0], "quat": z["goals_quat"][0],
                  "start_pos": z["start_pos"], "start_quat": z["start_quat"],
                  "table_top": json.loads(str(z["meta"])).get("table_top_env")})
    starts = {tuple(np.round(np.r_[g["start_pos"][:2], g["start_quat"]], 6)) for g in G}
    assert len(starts) == 1, f"the goal files have different starts: {starts}"
    n_goal, R = len(G), args.repeats
    n = n_goal * R
    goal_of_env = np.repeat(np.arange(n_goal), R)

    size, centre_in_mesh = mesh_box(MESH)
    i_eraser = [i for i, d in enumerate(osd.OBJECT_SIZE_DISTRIBUTIONS) if d.type == "eraser"]
    assert len(i_eraser) == 1, i_eraser
    osd.OBJECT_SIZE_DISTRIBUTIONS[i_eraser[0]] = dataclasses.replace(
        osd.OBJECT_SIZE_DISTRIBUTIONS[i_eraser[0]],
        handle_min_lengths=tuple(size), handle_max_lengths=tuple(size),
        handle_min_density=args.density, handle_max_density=args.density)

    table_top = float(json.loads(LEFT_SPEC.read_text())["table_top_z_env"])     # the pad's top
    start_quat = np.asarray(G[0]["start_quat"], dtype=np.float64)
    start_pos = np.r_[G[0]["start_pos"][:2], table_top + 0.5 * size[1] + DROP_M]
    goal_pos = np.stack([g["pos"] for g in G])
    goal_quat = np.stack([g["quat"] for g in G])
    print(f"[goals] {n_goal} goals x {R} = {n} envs; start {np.round(start_pos, 4).tolist()}; goal z "
          f"{goal_pos[:, 2].min():.3f} .. {goal_pos[:, 2].max():.3f}", flush=True)

    tmp = Path(tempfile.mkdtemp())
    policy_config = train_layout(Path(args.policy_config), tmp)

    @hydra_task_config_with_yaml(DEFAULT_TASK, "")
    def run(env_cfg, _agent_cfg) -> None:
        env_cfg.assets.handle_head_types = ("eraser",)
        env_cfg.assets.num_assets_per_type = n
        env_cfg.scene.num_envs = n
        env_cfg.seed = args.seed
        env_cfg.termination.eval_success_tolerance = float(env_cfg.termination.target_success_tolerance)
        disable_randomization(env_cfg)
        env_cfg.reset.fixed_start_pose = tuple(float(v) for v in (*start_pos, *start_quat))
        env_cfg.reset.fixed_goal_pose = None
        env_cfg.termination.max_consecutive_successes = 0
        env_cfg.termination.episode_length = 1_000_000
        env_cfg.episode_length_s = 1.0e5

        env = gym.make(DEFAULT_TASK, cfg=env_cfg)
        inner = env.unwrapped
        dev = inner.device
        gp = torch.as_tensor(goal_pos[goal_of_env], dtype=torch.float32, device=dev)
        gq = torch.as_tensor(goal_quat[goal_of_env], dtype=torch.float32, device=dev)

        def fixed_goal(env_, env_ids, mode):          # each env its own goal, every time
            pose = torch.cat([gp[env_ids] + env_.scene.env_origins[env_ids], gq[env_ids]], dim=-1)
            env_.goal_viz.write_root_pose_to_sim(pose, env_ids=env_ids)

        reset_utils._reset_goal_pose = fixed_goal
        perm_l2c = inner._perm_lab_to_canon
        origins = inner.scene.env_origins
        joint_names = [inner.robot.joint_names[i] for i in perm_l2c.tolist()]
        env_top = (inner._table_z_per_env + inner._table_top_offset).cpu().numpy()
        assert np.allclose(env_top, table_top, atol=1e-4), (env_top, table_top)

        def tt(x):
            return x.torch if hasattr(x, "torch") else x

        def to_np(t):
            return tt(t).detach().float().cpu().numpy().copy()

        pl = PretrainedPlayer(str(policy_config), args.checkpoint, num_envs=n, device=dev,
                              num_observations=int(inner.cfg.observation_space),
                              num_actions=int(inner.cfg.action_space), expl_coef=args.expl_coef)
        obs = env.reset()[0]["policy"]
        pl.reset_rnn()
        gpos0 = to_np(inner.goal_viz.data.root_pos_w - origins)
        assert np.allclose(gpos0, goal_pos[goal_of_env], atol=1e-4), "goals not set"
        frames, t0 = [], time.time()
        d = inner.robot.data
        for t in range(args.steps):
            q = to_np(d.joint_pos[:, perm_l2c])
            with torch.no_grad():
                action = pl.get_action(obs, deterministic=True)
            obs_d, _r, term, trunc, _i = env.step(action)
            done = term | trunc
            frames.append({"q": q, "targets": to_np(inner._cur_targets[:, perm_l2c]),
                           "object_pos": to_np(inner.object.data.root_pos_w - origins),
                           "object_quat": to_np(inner.object.data.root_quat_w),
                           "kp_dist": to_np(inner._keypoints_max_dist),
                           "success": inner._is_success.cpu().numpy().copy(), "done": done.cpu().numpy().copy()})
            if done.any():
                pl.reset_rnn(done.nonzero(as_tuple=False).squeeze(-1))
            obs = obs_d["policy"]
            if (t + 1) % 120 == 0:
                print(f"[goals] step {t + 1}/{args.steps} ({time.time() - t0:.0f} s)", flush=True)
        rec = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        dt = float(inner.step_dt)
        hit = rec["success"].any(axis=0)
        first_hit = np.where(hit, rec["success"].argmax(axis=0), -1)
        fell = rec["done"].any(axis=0)
        # until the first fall (the env resets after it)
        end = np.where(fell, rec["done"].argmax(axis=0), args.steps)
        min_kp = np.array([rec["kp_dist"][:max(e, 1), i].min() for i, e in enumerate(end)])
        rows = []
        for g in range(n_goal):
            m = goal_of_env == g
            fh = first_hit[m][first_hit[m] >= 0]
            rows.append({"goal": G[g]["name"], "goal_pos_env": goal_pos[g].tolist(), "goal_quat_wxyz": goal_quat[g].tolist(),
                         "envs": int(m.sum()), "hit": int(hit[m].sum()), "fell": int(fell[m].sum()),
                         "first_hit_s_median": float(np.median(fh) * dt) if len(fh) else None,
                         "min_kp_cm_median": float(100 * np.median(min_kp[m]))})
            print(f"[goals] {G[g]['name']:>5}: goal z {goal_pos[g, 2]:.3f}  hit {rows[-1]['hit']}/{R}  fell "
                  f"{rows[-1]['fell']}  first hit {rows[-1]['first_hit_s_median'] or float('nan'):.1f} s  "
                  f"closest {rows[-1]['min_kp_cm_median']:.1f} cm", flush=True)
        print(f"[goals] all: {int(hit.sum())}/{n} envs hit their goal; {int(fell.sum())} fell", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out / "rollouts.npz", dt=np.float64(dt), joint_names=np.array(joint_names),
            goal_of_env=goal_of_env, goal_names=np.array([g["name"] for g in G]),
            goal_pos=goal_pos, goal_quat=goal_quat, start_pos=start_pos, start_quat=start_quat,
            box_centre_in_mesh=centre_in_mesh, box_size=size, table_top_env=np.float64(table_top),
            q=rec["q"], targets=rec["targets"], object_pos=rec["object_pos"], object_quat=rec["object_quat"],
            kp_dist=rec["kp_dist"], success=rec["success"], done=rec["done"])
        summary = {"task": DEFAULT_TASK, "checkpoint": args.checkpoint, "policy_config": args.policy_config,
                   "goals_from": str(args.goals_from), "repeats": R, "steps": args.steps, "dt": dt,
                   "table_top_env": table_top, "start_pos_env": start_pos.tolist(),
                   "goal_files_table_top_env": sorted({g["table_top"] for g in G}),
                   "envs_hit": int(hit.sum()), "envs": n, "envs_fell": int(fell.sum()), "per_goal": rows}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"[goals] -> {args.out}", flush=True)

    run()
    os._exit(0)  # Kit shutdown hangs on these nodes


if __name__ == "__main__":
    main()
