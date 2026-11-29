"""goal_task.on_table: the live goal stays on the table when the sheet is lifted (Isaac Sim; run directly).

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.goal_on_table_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--num_envs", type=int, default=16)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        env.reset()
        n, act = e.num_envs, int(e.cfg.action_space)
        hold = torch.zeros(n, act, device=e.device)  # zero action: hold the arm
        for _ in range(10):
            env.step(hold)
        g = e.task.geometry._active_goal_tasks()
        assert g is not None and g.on_table, "goal_task.on_table is not active"
        stay = ~g.moving[g.task]                       # (N, P) the part the fold leaves in place

        def gap():
            view = e.fold_view()
            goal = e.task.goal_now_w(view)
            d = (goal - view.points_w).norm(dim=-1)
            d = torch.where(stay, d, torch.zeros_like(d)).amax(dim=1)
            return d, goal[..., 2].mean(dim=1), view.points_w[..., 2].mean(dim=1)

        view = e.fold_view()
        for on in (False, True):
            g.on_table = on
            e.task.geometry._goal_sheet_cache = None
            goal = e.task.goal_now_w(view)
            dxy = torch.where(stay, (goal - view.points_w)[..., :2].norm(dim=-1), torch.zeros(1, device=e.device)).amax(1)
            dz = torch.where(stay, (goal - view.points_w)[..., 2].abs(), torch.zeros(1, device=e.device)).amax(1)
            print(f"[check] on_table={on}: xy gap mm {[round(1000 * x, 1) for x in dxy.tolist()]}", flush=True)
            print(f"[check] on_table={on}: z gap mm {[round(1000 * x, 1) for x in dz.tolist()]}", flush=True)
        print(f"[check] table_z {g.table_z.tolist() if g.table_z is not None else None}")
        print(f"[check] sheet z now {view.points_w[..., 2].mean(1).tolist()}")
        print(f"[check] stay count {stay.sum(1).tolist()} of {stay.shape[1]}; shapes {e.backend.shape_index.tolist() if hasattr(e.backend, 'shape_index') else '?'}")
        for _ in range(30):
            env.step(hold)
        view = e.fold_view()
        sc = torch.where(stay.unsqueeze(-1), view.points_w, torch.zeros(1, device=e.device)).sum(1)[:, 2] / stay.sum(1)
        top = e.task.table_z + e.scene.env_origins[:, 2] + 0.15
        import numpy as np
        slab = np.asarray(e.backend.env_slab_np)
        for i in range(n):
            print(f"[check] env {i}: stay z - table top {1000 * float(sc[i] - top[i]):6.2f} mm   slab {1000 * slab[i]:.2f} mm", flush=True)
        g.on_table = True
        e.task.geometry._goal_sheet_cache = None
        d0, gz0, sz0 = gap()
        print(f"[check] resting: in-place part vs its goal max {1000 * d0.max():.2f} mm (median {1000 * d0.median():.2f})")
        # Teleport every sheet 10 cm up (no reset: the latched goal height must hold).
        ids = torch.arange(n, device=e.device)
        pose = e.task.sample_sheet(ids)
        pose[:, 2] += 0.10
        e.backend.write_sheet(ids, e._to_world(ids, pose))
        env.step(hold)  # the write shows in the reads after a physics step
        d1, gz1, sz1 = gap()
        print(f"[check] lifted 10 cm: sheet z +{100 * (sz1 - sz0).mean():.1f} cm, goal z +{1000 * (gz1 - gz0).abs().max():.2f} mm "
              f"(max), in-place part vs goal min {100 * d1.min():.1f} cm")
        ok = bool(d0.max() < 0.003) and bool((gz1 - gz0).abs().max() < 0.002) and bool(d1.min() > 0.02)
        print("[check] PASS" if ok else "[check] FAIL", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
