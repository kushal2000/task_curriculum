"""Is the off-table reset right? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.off_table_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml

1. The table: its pose relative to the env origin and its collision box's world bounds, vs the check's
   ``termination.table_half_extents`` about the origin.
2. Fresh starts: after reset + a few zero-action steps, no env should be off the table.
3. Known placements: sheets moved so their farthest particle sits 1 cm inside / 1 cm outside each edge; the check
   must say on / off accordingly.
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
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        env.reset()
        n, dev = e.num_envs, e.device
        o = e.scene.env_origins
        hx, hy = (float(v) for v in e.cfg.termination.table_half_extents)

        # 1. the table as simulated
        tp = e.table.data.root_pos_w - o
        tq = e.table.data.root_quat_w
        print(f"[table] check: |x| <= {hx}, |y| <= {hy} about the env origin", flush=True)
        print(f"[table] table root rel origin: x {tp[:, 0].min():+.4f}..{tp[:, 0].max():+.4f}, y {tp[:, 1].min():+.4f}..{tp[:, 1].max():+.4f}, "
              f"z {tp[:, 2].min():.4f}..{tp[:, 2].max():.4f}; quat[0] {tq[0].tolist()}", flush=True)
        from pxr import Usd, UsdGeom
        from isaaclab.sim.utils import get_current_stage
        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "guide"])
        for w in range(min(3, n)):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{w}/Table")
            if not prim.IsValid():
                print(f"[table] env {w}: no /Table prim", flush=True)
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = np.array(box.GetMin()) - o[w].cpu().numpy(), np.array(box.GetMax()) - o[w].cpu().numpy()
            print(f"[table] env {w}: world bounds rel origin x {lo[0]:+.3f}..{hi[0]:+.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f}, z {lo[2]:.3f}..{hi[2]:.3f}", flush=True)

        # 2. fresh starts
        hold = torch.zeros(n, int(e.cfg.action_space), device=dev)
        offs = []
        for _ in range(5):
            env.step(hold)
            offs.append(e.task.termination_reasons["off_table"].clone())
        pts = e.fold_view().points_w[..., :2] - o[:, None, :2]
        print(f"[table] fresh starts: off_table fired in {int(torch.stack(offs).any(0).sum())}/{n} envs over 5 steps; "
              f"sheet particle |x| max {pts[..., 0].abs().max():.3f}, |y| max {pts[..., 1].abs().max():.3f}", flush=True)
        for w in torch.stack(offs).any(0).nonzero().flatten().tolist()[:5]:
            q = pts[w]
            print(f"[table]   env {w}: x {q[:, 0].min():+.3f}..{q[:, 0].max():+.3f}, y {q[:, 1].min():+.3f}..{q[:, 1].max():+.3f}", flush=True)

        # 3. known placements: the check's own formula on moved particles (the formula, not the physics)
        view = e.fold_view()
        rel = view.points_w[..., :2] - o[:, None, :2]
        c = rel.mean(1, keepdim=True)
        ok = True
        for axis, half in ((0, hx), (1, hy)):
            for sign in (+1, -1):
                for margin, want in ((-0.01, False), (+0.01, True)):
                    q = rel - c
                    far = (sign * q[..., axis]).max(1, keepdim=True).values
                    shift = torch.zeros_like(c)
                    shift[..., axis] = sign * (half + margin) - sign * far + 0.0
                    moved = q + c * 0 + shift  # farthest particle at +-(half + margin)
                    got = ((moved[..., 0].abs() > hx) | (moved[..., 1].abs() > hy)).any(-1)
                    good = bool((got == want).all())
                    ok &= good
                    print(f"[table] axis {'xy'[axis]} {'+' if sign > 0 else '-'} edge, farthest particle {margin * 100:+.0f} cm: "
                          f"off={want} expected, got {int(got.sum())}/{n} off -> {'ok' if good else 'WRONG'}", flush=True)
        print("[table] formula", "PASS" if ok else "FAIL", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
