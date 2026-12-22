"""Resting jitter of the rigid plates: does a sheet lying on the table (flat or folded) stay still? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.rest_jitter_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml [--folded] [hydra overrides]

The recipe's own sheets (every design, sizes, slabs, materials), the arm at its zero-action pose. After ``--settle`` policy
steps, over ``--measure`` more, per env: the RMS and the peak particle speed and the largest particle drift from where
it was when the window opened. Envs whose fingertips come within 10 cm of the sheet are left out (the arm, not jitter).
Prints per-design medians / p95 / max: a resting sheet should show ~0 speed and ~0 drift; contact buzz shows as a
speed floor of mm/s and drift that grows over the window.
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
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--folded", action="store_true", help="start every sheet folded (its goal fold, 179.9 deg)")
    p.add_argument("--settle", type=int, default=60)
    p.add_argument("--measure", type=int, default=180)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=None, help="per-env results (json)")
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
        env_cfg.fold_pool.goal_task.placement = "live"          # the recipe's start handling, not goal_random's
        env_cfg.termination.ordered_tolerance = -1.0            # nothing ends on success mid-measurement
        env_cfg.episode_length_s = 60.0                         # nor on time
        if args.folded:
            # The startup proof of the start-fold writes (checks.verify_start_folds) spawns every sheet 15 cm up at the
            # hand's height, where a few tall flaps meet the hand; that proof is not under test here (only printed).
            from isaacsimenvs.tasks.cloth.backends.rigid import checks
            _vsf = checks.verify_start_folds
            checks.verify_start_folds = lambda b, angle, **kw: _vsf(b, angle, share=0.0)
            env_cfg.fold_pool.init_fold_prob = 1.0
            env_cfg.fold_pool.init_fold_deg = [179.9, 179.9]
            env_cfg.fold_pool.init_fold_starts = "single"
        else:
            env_cfg.fold_pool.init_fold_prob = 0.0
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        env.reset()
        from isaacsimenvs.tasks.cloth.backends.rigid.scene import hinge_abs
        n, dev = e.num_envs, e.device
        start_deg = torch.rad2deg(hinge_abs(e.backend).amax(dim=1))             # as spawned, before any step
        hold = torch.zeros(n, int(e.cfg.action_space), device=dev)
        for _ in range(args.settle):
            env.step(hold)
        v0 = e.fold_view()
        start = v0.points_w.clone()
        settle_deg = torch.rad2deg(hinge_abs(e.backend).amax(dim=1))
        speeds, drifts, near = [], [], torch.zeros(n, dtype=torch.bool, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        for _ in range(args.measure):
            _o, _r, term, trunc, _x = env.step(hold)
            alive &= ~(term.bool() | trunc.bool())
            v = e.fold_view()
            speeds.append(v.points_vel_w.norm(dim=-1))                          # (N, P)
            drifts.append((v.points_w - start).norm(dim=-1).amax(dim=1))        # (N,)
            near |= e.task.curr_fingertip_distances.min(dim=1).values < 0.10
        sp = torch.stack(speeds)                                                # (T, N, P)
        rms = sp.pow(2).mean(dim=(0, 2)).sqrt()                                 # (N,)
        peak = sp.amax(dim=(0, 2))
        drift = torch.stack(drifts).amax(dim=0)
        keep = alive & ~near
        fold_deg = torch.rad2deg(hinge_abs(e.backend).amax(dim=1))              # 0 flat, 180 folded shut
        smp = e.backend.physics_dr.sample
        areal = (smp["mass"] * float(e.cfg.rigid_cloth.density)).cpu().numpy()
        shell = 1000 * smp["contact_radius"].cpu().numpy()
        names = [e.backend.shapes[int(s)].name for s in np.asarray(e.backend.env_shape_np).tolist()]
        mode = "folded" if args.folded else "flat"
        if args.out:
            import json
            from pathlib import Path
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            b_ = e.backend
            Path(args.out).write_text(json.dumps({"mode": mode, "keep": keep.tolist(), "alive": alive.tolist(), "near": near.tolist(),
                "rms_mm_s": (1000 * rms).tolist(), "peak_mm_s": (1000 * peak).tolist(), "drift_mm": (1000 * drift).tolist(),
                "fold_deg": fold_deg.tolist(), "start_deg": start_deg.tolist(), "after_settle_deg": settle_deg.tolist(),
                "hinge_k": smp["hinge_stiffness"].reshape(n, -1).amax(dim=1).tolist(), "areal": areal.tolist(), "shell_mm": shell.tolist(),
                "size": [float(x) for x in b_.env_size_np], "slab": [float(x) for x in b_.env_slab_np]}))
        print(f"[jitter] {args.tag} {mode}: kept {int(keep.sum())}/{n} envs (left out: {int((~alive).sum())} ended, "
              f"{int((near & alive).sum())} hand within 10 cm)", flush=True)
        for nm in sorted(set(names)):
            m = keep & torch.tensor([x == nm for x in names], device=dev)
            if not bool(m.any()):
                continue
            r, pk, d = (1000 * t[m].cpu().numpy() for t in (rms, peak, drift))
            print(f"[jitter] {args.tag} {mode} {nm:18s} n={int(m.sum()):2d}  rms speed mm/s med {np.median(r):7.3f} "
                  f"p95 {np.percentile(r, 95):7.3f}  peak speed mm/s med {np.median(pk):7.2f} max {pk.max():7.2f}  "
                  f"drift mm med {np.median(d):6.3f} max {d.max():6.3f}  share drift>1mm {np.mean(d > 1):.3f} "
                  f">10mm {np.mean(d > 10):.3f}  fold deg med {float(fold_deg[m].median()):.0f} "
                  f"still > 170 deg {float((fold_deg[m] > 170).float().mean()):.2f}", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
