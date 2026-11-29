"""Can a sheet physically reach its folded goal? Fold every env's sheet to its goal hinge state, let it settle,
and report the ordered (max point) distance to the goal per design and slab (Isaac Sim; run directly).

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.folded_goal_reach_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 32
"""

from __future__ import annotations

import argparse
import math
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--num_envs", type=int, default=32)
    p.add_argument("--start_frac", type=float, default=0.85, help="start at this fraction of the goal hinge angle")
    p.add_argument("--settle_steps", type=int, default=60)
    p.add_argument("--shapes", default=None, help="comma list: override fold_pool.shapes")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    # Test only: the startup write check passes at 95% of envs; with few envs per design one flap meeting the hand
    # (its docstring) fails it. The settle below is the measurement.
    from isaacsimenvs.tasks.cloth.backends.rigid import checks
    _verify = checks.verify_start_folds
    checks.verify_start_folds = lambda b, angle, **k: _verify(b, angle, share=0.0)

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.termination.ordered_tolerance = -1.0  # never "succeed": nothing resets on success mid-check
        deg = 180.0 * float(args.start_frac)
        if args.shapes:
            env_cfg.fold_pool.shapes = args.shapes.split(",")
        env_cfg.fold_pool.init_fold_prob = 1.0
        env_cfg.fold_pool.init_fold_deg = [deg, deg]
        env_cfg.fold_pool.init_fold_starts = "single"
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        env.reset()
        n, act = e.num_envs, int(e.cfg.action_space)
        hold = torch.zeros(n, act, device=e.device)
        b, g = e.backend, e.task.geometry._active_goal_tasks()
        ids = torch.arange(n, device=e.device)
        shape = b.pool.active.to(e.device)
        # The env's own folded starts (fold_pool.init_fold_prob = 1, sign-calibrated at startup): reset every env.
        e._reset_idx(ids)
        trace = []
        for _ in range(args.settle_steps):
            env.step(hold)
            trace.append(e.task.ordered_dist.clone())
        d = torch.stack(trace)                       # (T, N)
        final = d[-1]
        best = d.min(dim=0).values
        slab = np.asarray(b.env_slab_np)
        names = [b.shapes[int(s)].name for s in shape.tolist()]
        names_ = lambda i: f"{names[i]:14s}"  # noqa: E731
        resets = (e.episode_length_buf < args.settle_steps).tolist()
        from isaacsimenvs.tasks.cloth.backends.rigid.scene import hinge_abs
        q_now, q_goal = hinge_abs(b), g.m_q[g.task, 0]
        closed = ((q_now - q_goal).abs() * (q_goal > 0)).amax(dim=1)          # worst folding hinge off its goal [rad]
        hand = e.task.curr_fingertip_distances.min(dim=1).values
        print("[reach] env design        slab mm   final mm   best mm  hinge-off deg  hand cm", flush=True)
        for i in range(n):
            print(f"[reach] {i:3d} {names_(i)} {1000 * slab[i]:6.2f} {1000 * float(final[i]):9.2f} {1000 * float(best[i]):9.2f}"
                  f" {math.degrees(float(closed[i])):12.1f} {100 * float(hand[i]):8.1f}", flush=True)
        print("[reach] ----", flush=True)
        for si, art in enumerate(b.arts):
            rows = b.pool.members(si)
            from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
            jp = to_torch(art.data.joint_pos)
            for r in range(min(6, rows.numel())):
                print(f"[joints] env {int(rows[r])} {b.shapes[si].name}: " + ", ".join(
                    f"{nm.split('_')[-1]} {math.degrees(float(jp[r, k])):7.2f}" for k, nm in enumerate(art.joint_names)), flush=True)
        view = e.fold_view()
        goal = e.task.goal_now_w(view)
        diff = view.points_w - goal
        err = diff.norm(dim=-1)
        res = int(e.task.geometry.layout.resolution)
        for i in range(min(n, 12)):
            k = int(err[i].argmax())
            mv = bool(g.moving[g.task[i], k])
            print(f"[where] env {i} {names[i]} slab {1000 * slab[i]:.2f}: max at particle {k} (i={k // res}, j={k % res}, "
                  f"{'moving' if mv else 'in-place'}) d=({1000 * float(diff[i, k, 0]):+.2f}, {1000 * float(diff[i, k, 1]):+.2f}, "
                  f"{1000 * float(diff[i, k, 2]):+.2f}) mm; #points > 1 mm: {int((err[i] > 0.001).sum())}", flush=True)
        print("[reach] env design        slab mm   final mm   best mm   (5 mm = success)", flush=True)
        for i in range(n):
            print(f"[reach] {i:3d} {names[i]:14s} {1000 * slab[i]:6.2f} {1000 * float(final[i]):9.2f} {1000 * float(best[i]):9.2f}"
                  + ("   (reset during check)" if resets[i] else ""), flush=True)
        for nm in sorted(set(names)):
            m = torch.tensor([x == nm for x in names], device=e.device)
            print(f"[reach] {nm}: final median {1000 * float(final[m].median()):.2f} mm, "
                  f"reachable (<5 mm) {int((final[m] < 0.005).sum())}/{int(m.sum())}", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
