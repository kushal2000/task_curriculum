"""Can strips8 with hinges LOCKED by joint limits stand in for box2? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.locked_strips_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --c 0.014 [--perf]

Half the envs run box2, half strips8, on ONE sheet (same size, slab, material). strips8's six non-centre hinges get joint
limits [0, 0] at runtime (``write_joint_position_limit_to_sim``) and its centre hinge box2's own stiffness and damping,
so it should be box2 exactly. Every env starts in its goal fold (goal_random's move start, 179.9 deg) and runs one
400-step episode with the hand at its zero-action pose. Per design: the centre hinge's final angle, the worst locked
hinge excursion (rigidity), each plate's height span (a flat stack spans one slab per layer) and the largest drift.
``--perf``: 1024 envs of ONE design (``--design``), physics ms per policy step over 200 steps instead.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--c", type=float, default=0.014)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--perf", action="store_true")
    p.add_argument("--design", default="strips8-top-both", help="--perf: the one design (strips8 is locked to box2)")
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
    from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
    from isaacsimenvs.tasks.cloth.mdp import goal_random as grm

    _vsf = checks.verify_start_folds
    checks.verify_start_folds = lambda b, angle, **kw: _vsf(b, angle, share=0.0)

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        fp, gt = env_cfg.fold_pool, env_cfg.fold_pool.goal_task
        n = 1024 if args.perf else 16
        env_cfg.scene.num_envs = n
        fp.shapes = [args.design] if args.perf else ["box2-top-both", "strips8-top-both"]
        fp.one_shape_per_env = True
        fp.num_geometries = 0
        fp.length_range, fp.width_range, fp.thickness_range = [0.20, 0.20], [0.15, 0.15], [0.002, 0.002]
        c = float(args.c)
        gt.fold_c_edges = [c * (1 - 3e-4), c * (1 - 1e-4), c * (1 + 1e-4), c * (1 + 3e-4)]
        gt.fold_w_edges = [0.2999, 0.3, 0.3001]
        gt.fold_tau_edges = [0.2999, 0.3, 0.3001]
        gt.hold_limit_table = None
        gt.random_hold_margin = 1.0e9
        env_cfg.termination.ordered_tolerance = -1.0
        env_cfg.episode_length_s = 60.0
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        gr = e.goal_random
        _pre = gr.pre_reset

        def pre_reset(ids):
            _pre(ids)
            gr.case[ids] = grm.MOVE
        gr.pre_reset = pre_reset
        gr.as_fold = lambda ids: None
        env.reset()
        dev, b = e.device, e.backend
        e._reset_idx(torch.arange(n, device=dev))
        g = e.task.geometry._active_goal_tasks()
        names = [sh.name for sh in b.shapes]
        s8 = names.index("strips8-top-both") if "strips8-top-both" in names else None
        bx = names.index("box2-top-both") if "box2-top-both" in names else None
        if s8 is not None:
            art = b.arts[s8]
            rows = b.pool.members(s8)
            q_goal = g.m_q[g.task[rows], 0][:, : art.num_joints]
            centre = q_goal[0].argmax().item()
            locked = [j for j in range(art.num_joints) if j != centre]
            lim = to_torch(art.data.joint_pos_limits).clone()
            lim[:, locked, 0] = 0.0
            lim[:, locked, 1] = 0.0
            art.write_joint_position_limit_to_sim(lim)
            if bx is not None:   # the centre hinge = box2's hinge: same stiffness and damping
                kb = to_torch(b.arts[bx].data.joint_stiffness)[0, 0]
                db = to_torch(b.arts[bx].data.joint_damping)[0, 0]
                st = to_torch(art.data.joint_stiffness).clone()
                dm = to_torch(art.data.joint_damping).clone()
                st[:, centre], dm[:, centre] = kb, db
                art.write_joint_stiffness_to_sim(st)
                art.write_joint_damping_to_sim(dm)
                print(f"[locked] strips8 centre hinge {art.joint_names[centre]} given box2's k {float(kb):.3e} N m/rad, "
                      f"d {float(db):.3e}; locked {[art.joint_names[j] for j in locked]}", flush=True)
        hold = torch.zeros(n, int(e.cfg.action_space), device=dev)
        if args.perf:
            for _ in range(20):
                env.step(hold)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                env.step(hold)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 200
            print(f"[perf] {args.design}{' locked to box2' if s8 is not None else ''}: {n} envs, "
                  f"{1000 * dt:.1f} ms per env step (whole step, zero actions)", flush=True)
            env.close()
            return
        env.step(hold)
        start = e.fold_view().points_w.clone()
        drift = torch.zeros(n, device=dev)
        worst_locked = 0.0
        for _ in range(args.steps - 1):
            env.step(hold)
            drift = torch.maximum(drift, (e.fold_view().points_w - start).norm(dim=-1).amax(dim=1))
            if s8 is not None:
                q = to_torch(b.arts[s8].data.joint_pos)
                worst_locked = max(worst_locked, float(q[:, locked].abs().max()))
        top = e._table_top_w(torch.arange(n, device=dev)).cpu().numpy()
        for s_, nm in ((bx, "box2"), (s8, "strips8 locked to box2")):
            if s_ is None:
                continue
            art = b.arts[s_]
            rows = b.pool.members(s_).tolist()
            q = np.degrees(to_torch(art.data.joint_pos).cpu().numpy())
            jc = int(np.abs(q[0]).argmax())
            z = to_torch(art.data.body_pos_w)[:, :, 2].cpu().numpy() - top[rows][:, None]
            dr = 1000 * drift[torch.as_tensor(rows, device=dev)].cpu().numpy()
            print(f"[locked] c {1000 * c:.0f} mm {nm:24s}: centre hinge {np.median(q[:, jc]):+7.2f} deg (min {q[:, jc].min():+7.2f}); "
                  f"plate centre heights {1000 * np.median(z.min(1)):.2f}..{1000 * np.median(z.max(1)):.2f} mm (slab 2.00); "
                  f"drift median {np.median(dr):.2f} max {dr.max():.2f} mm"
                  + (f"; worst locked hinge excursion over the episode {math.degrees(worst_locked):.3f} deg" if s_ == s8 else ""),
                  flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
