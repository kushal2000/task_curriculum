"""Does every training geometry hold its designated fold? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.fold_hold_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.02 --out <csv>

One env per training geometry (``fold_pool.num_geometries`` envs: the geometry set depends on the seed only, so this
is exactly the training set). Every env starts in its DESIGNATED half fold -- the goal of every fold bucket and the
start of every move bucket -- through goal_random's own move start (179.9 deg), with the bending length pinned to
``--c`` and the density / bending time drawn from the buckets as in training. The hand stays at its zero-action pose.
After ``--steps`` (default: one 400-step episode) per env: the fold hinge's opening from its goal [deg] and the largest
particle drift from the folded pose one step in [mm]; "holds" = opening < 5 deg and drift < 5 mm (the success
tolerance). Also each env's analytic hold limit (goal_random's c_max at margin 0.8 and at the configured margin).
Writes one CSV row per env and prints per design x length-bin summaries.

ONE STARTUP, MANY CONDITIONS: ``--c`` takes several bending lengths and ``--rounds_designs`` several design-bucket
indices (``goal_task.design_buckets``, e.g. [box2-top-both, own] -> 0 1); every (design, c) pair is one round of
reset + ``--steps`` on the same envs, written to ``--out`` with ``{design}`` / ``{c}`` filled in (the design column
holds the bucket's name, the env's own design name for "own"). Startup (scene, cooking, goal tables) is paid once.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--c", type=float, nargs="+", required=True, help="bending length(s) [m]; one round each")
    p.add_argument("--rounds_designs", type=int, nargs="*", default=None,
                   help="design-bucket indices to run (goal_task.design_buckets); default: the configured draw")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--out", required=True)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml
    from isaacsimenvs.tasks.cloth.backends.rigid import checks
    from isaacsimenvs.tasks.cloth.mdp import goal_random as grm

    _vsf = checks.verify_start_folds          # the startup proof spawns sheets at hand height: printed only here
    checks.verify_start_folds = lambda b, angle, **kw: _vsf(b, angle, share=0.0)
    BIG = 1.0e9

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        K = int(env_cfg.fold_pool.num_geometries)
        env_cfg.scene.num_envs = K
        gt_cfg = env_cfg.fold_pool.goal_task
        c = float(args.c[0])
        gt_cfg.fold_c_edges = [c * (1 - 3e-4), c * (1 - 1e-4), c * (1 + 1e-4), c * (1 + 3e-4)]   # 3 bins, all ~c
        margin_cfg = float(gt_cfg.random_hold_margin)
        gt_cfg.random_hold_margin = BIG       # no move bucket barred, no c clipped: c is c everywhere
        env_cfg.termination.ordered_tolerance = -1.0
        env_cfg.episode_length_s = 60.0
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        gr = e.goal_random
        # Every env a MOVE: its start is the designated fold. A move without a feasible goal offset stays folded too
        # (the goal is not used here).
        _pre = gr.pre_reset

        force = {"c": None, "d": None}

        def pre_reset(ids):
            _pre(ids)
            gr.case[ids] = grm.MOVE
            if force["d"] is not None:   # this round's design, before the material is written (as pre_reset does)
                e.backend.set_design(ids, torch.full_like(ids, force["d"]))
            if force["c"] is not None:
                e.backend.material_fixed["c"][ids] = force["c"]
        gr.pre_reset = pre_reset
        gr.as_fold = lambda ids: None
        env.reset()
        n, dev, b = e.num_envs, e.device, e.backend
        bucket_names = list(getattr(gt_cfg, "design_buckets", None) or [])
        rounds = [(d, cc) for d in (args.rounds_designs if args.rounds_designs else [None]) for cc in args.c]
        for d_round, c_round in rounds:
            force["d"], force["c"] = d_round, float(c_round)
            c = float(c_round)
            out = args.out.format(design=bucket_names[d_round] if d_round is not None and bucket_names else "own",
                                  c=f"{c:g}")
            measure(env, e, n, dev, b, c, d_round, bucket_names, out, env_cfg, margin_cfg)
        env.close()

    def measure(env, e, n, dev, b, c, d_round, bucket_names, out_path, env_cfg, margin_cfg):
        e._reset_idx(torch.arange(n, device=dev))
        hold = torch.zeros(n, int(e.cfg.action_space), device=dev)
        from isaacsimenvs.tasks.cloth.backends.rigid.scene import hinge_abs
        g = e.task.geometry._active_goal_tasks()
        q_goal = g.m_q[g.task, 0]
        fold_j = q_goal > 0
        env.step(hold)
        start = e.fold_view().points_w.clone()
        q0 = hinge_abs(b)
        start_open = math.degrees(1) * ((q0 - q_goal).abs() * fold_j).amax(dim=1)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        near = torch.zeros(n, dtype=torch.bool, device=dev)
        drift = torch.zeros(n, device=dev)
        for _ in range(args.steps - 1):
            _o, _r, term, trunc, _x = env.step(hold)
            alive &= ~(term.bool() | trunc.bool())
            near |= e.task.curr_fingertip_distances.min(dim=1).values < 0.10
            drift = torch.maximum(drift, (e.fold_view().points_w - start).norm(dim=-1).amax(dim=1))
        q1 = hinge_abs(b)
        opening = math.degrees(1) * ((q1 - q_goal).abs() * fold_j).amax(dim=1)
        holds = (opening < 5.0) & (drift < 0.005)
        # Analytic limit: goal_random's c_max scales as margin^(1/3) (c^3 < margin L^2 W / (8 pi corr fac ratio)).
        gr = e.goal_random
        cmax_big = gr.c_max.to(dev)
        if cmax_big.dim() == 2:   # (N, designs): this round's design column
            cmax_big = cmax_big[:, d_round or 0]
        cmax_08 = cmax_big * (0.8 / BIG) ** (1 / 3)
        cmax_cfg = cmax_big * (margin_cfg / BIG) ** (1 / 3)
        mf = b.material_fixed
        w = mf["mass"] * float(env_cfg.rigid_cloth.density)
        names = [b.designs[int(d)].name for d in np.asarray(b.env_design_np).tolist()]   # each env's own design
        if d_round is not None and bucket_names and bucket_names[d_round] != "own":
            names = [bucket_names[d_round]] * n   # an emulated design: its rows are keyed by that design
        L, W, slab = (np.asarray(x) for x in (b.env_size_np, b.env_width_np, b.env_slab_np))
        lr = env_cfg.fold_pool.length_range
        lbin = np.clip(((L - lr[0]) / (lr[1] - lr[0]) * 3).astype(int), 0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cols = dict(env=range(n), design=names, length=L, width=W, slab=slab, c=mf["c"].cpu().numpy(),
                    w=w.cpu().numpy(), tau=mf["tau"].cpu().numpy(), start_open_deg=start_open.cpu().numpy(),
                    open_deg=opening.cpu().numpy(), drift_mm=1000 * drift.cpu().numpy(),
                    holds=holds.cpu().numpy().astype(int), alive=alive.cpu().numpy().astype(int),
                    hand_near=near.cpu().numpy().astype(int), cmax_m08=cmax_08.cpu().numpy(),
                    cmax_cfg=cmax_cfg.cpu().numpy())
        with open(out_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(cols.keys())
            for row in zip(*[list(v) for v in cols.values()]):
                wr.writerow([f"{x:.6g}" if isinstance(x, float | np.floating) else x for x in row])
        ok = (alive & ~near & (start_open < 5.0)).cpu().numpy()
        H = holds.cpu().numpy()
        pred = (mf["c"] < cmax_08).cpu().numpy()
        print(f"[hold] c={1000 * c:.1f} mm: {int(ok.sum())}/{n} envs usable (left out: {int((~alive).sum())} ended, "
              f"{int(near.sum())} hand within 10 cm, {int((start_open >= 5).sum())} not folded at the start)", flush=True)
        for nm in sorted(set(names)):
            for lb in range(3):
                m = ok & (np.array(names) == nm) & (lbin == lb)
                if not m.any():
                    continue
                print(f"[hold] c={1000 * c:.1f} mm {nm:18s} length bin {lb}: holds {H[m].mean():.3f} (n={int(m.sum())})  "
                      f"model(0.8) predicts {pred[m].mean():.3f}; disagree {np.mean(H[m] != pred[m]):.3f}  "
                      f"open deg med {np.median(cols['open_deg'][m]):.1f} max {cols['open_deg'][m].max():.1f}", flush=True)
        print(f"[hold] c={1000 * c:.1f} mm ALL: holds {H[ok].mean():.3f}; model(0.8) {pred[ok].mean():.3f}; "
              f"sim holds but model says no {np.mean(H[ok] & ~pred[ok]):.3f}; model says holds but sim opens "
              f"{np.mean(~H[ok].astype(bool) & pred[ok]):.3f}", flush=True)

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
