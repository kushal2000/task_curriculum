"""goal_random (fold_pool.goal_task.placement=random): are the sampled problems possible and the goals right?
(Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.goal_random_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml

Over ``--rounds`` resets of every env, with zero actions (the arm holds; nothing touches the sheet):

* fold episodes: the goal's in-place part on the resting start (< 1 mm) -- the goal is the start folded in place.
* move episodes: the start is folded (fold hinge within 10 deg of 180 after 10 steps: the sign and the stability
  filter), the whole goal on the table and within reach, the goal at least ``random_min_move`` from the start
  (never solved at step 0), the offset inside its bucket's bin.
* every episode: the goal does not move over the steps.
* the case mix (about half moves at the start) and the demotions.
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
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.cloth.backends.rigid.scene import hinge_abs
    from isaacsimenvs.tasks.cloth.mdp.goal_curriculum import MOVE
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.fold_pool.goal_task.placement = "random"
        env_cfg.termination.ordered_tolerance = -1.0   # nothing succeeds mid-check (the sheet must stay put)
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        gr, gt = e.goal_random, e.task.geometry.goal_tasks
        assert gr is not None, "goal_random not built"
        n, dev = e.num_envs, e.device
        hold = torch.zeros(n, int(e.cfg.action_space), device=dev)
        valid = None
        hx, hy = (float(v) for v in e.cfg.termination.table_half_extents)
        tc = e.cfg.fold_pool
        ok_all = True

        def check(name, good, detail=""):
            nonlocal ok_all
            ok_all &= bool(good)
            print(f"[goal_random] {'ok  ' if good else 'FAIL'} {name} {detail}", flush=True)

        for rnd in range(args.rounds):
            ids = torch.arange(n, device=dev)
            drawn_move = None
            e._reset_idx(ids)
            move = gr.case == MOVE
            env.step(hold)
            goal1 = e.task.goal_now_w(e.fold_view()).clone()
            pts1 = e.fold_view().points_w.clone()
            for _ in range(10):
                env.step(hold)
            view = e.fold_view()
            goal10 = e.task.goal_now_w(view)
            ran = e.episode_length_buf >= 11          # not reset during the check (an off-table end etc.)
            # and not pushed: the zero action is no true hold (the arm drifts to its zero pose and can brush the sheet)
            ran = ran & ((view_pts := e.fold_view().points_w) - pts1).norm(dim=-1).amax(1).lt(0.003)
            move = move & ran
            pts = view.points_w
            fold = ~move & ran
            stay = ~gt.moving[gt.task]
            print(f"[goal_random] round {rnd}: {int(move.sum())}/{n} moves, {int(fold.sum())} folds; "
                  f"share {gr.stats()['sgs_share/move']:.2f}", flush=True)
            drift = (goal10 - goal1).norm(dim=-1).amax(1)[ran]
            check("goal fixed over 10 steps", drift.max() < 1e-5, f"(max drift {1000 * float(drift.max()):.4f} mm; "
                  f"{int((~ran).sum())} envs reset mid-check, excluded)")
            if bool(fold.any()):
                d = torch.where(stay, (goal10 - pts).norm(dim=-1), torch.zeros(1, device=dev)).amax(1)[fold]
                check("fold: goal's in-place part on the resting start", d.max() < 0.001, f"(max {1000 * float(d.max()):.3f} mm)")
                hand = e.task.curr_fingertip_distances.min(dim=1).values
                names = [e.backend.shapes[int(x)].name for x in e.backend.pool.active.tolist()]
                for i in fold.nonzero().flatten().tolist():
                    di = float(torch.where(stay[i], (goal10[i] - pts[i]).norm(dim=-1), torch.zeros(1, device=dev)).max())
                    if di > 0.001:
                        sheet_move = float((pts[i] - pts1[i]).norm(dim=-1).max())
                        print(f"[goal_random]   fold env {i} {names[i]}: in-place gap {1000 * di:.1f} mm, bucket {int(gr.bucket[i])}, "
                              f"sheet moved {1000 * sheet_move:.1f} mm since step 1, hand {100 * float(hand[i]):.1f} cm, "
                              f"ep len {int(e.episode_length_buf[i])}", flush=True)
            names_ = [e.backend.shapes[int(x)].name for x in e.backend.pool.active.tolist()]
            dr_k = e.backend.physics_dr.sample["hinge_stiffness"]
            if bool(move.any()):
                q = hinge_abs(e.backend)
                fold_j = gt.m_q[gt.task, 0].argmax(1)
                qf = torch.rad2deg(q.gather(1, fold_j.unsqueeze(1)).squeeze(1))[move]
                check("move: start is folded (fold hinge > 170 deg after 10 steps)", (qf > 170).all(),
                      f"(min {float(qf.min()):.1f} deg; {int((qf <= 170).sum())} open)")
                mi = move.nonzero().flatten()
                for j, i in enumerate(mi.tolist()):
                    if float(qf[j]) <= 170:
                        c = float(e.backend.material_fixed["c"][i])
                        print(f"[goal_random]   move env {i} {names_[i]}: fold {float(qf[j]):.1f} deg, c {100 * c:.2f} cm "
                              f"(limit {100 * float(gr.c_max[i]):.2f}), L {100 * float(gr.length[i]):.1f} W {100 * float(gr.width[i]):.1f} cm, "
                              f"k {float(dr_k[i]):.2e}", flush=True)
                rel = goal10[move][..., :2] - e.scene.env_origins[move][:, None, :2]
                m = float(tc.fit_margin)
                inside = ((rel[..., 0].abs() <= hx - m + 1e-4) & (rel[..., 1].abs() <= hy - m + 1e-4)).all(-1)
                check("move: goal wholly on the table", inside.all(), f"({int((~inside).sum())} not)")
                r = gr.reach_dir[:2]
                far = (rel @ r).amin(-1)
                check("move: goal within reach", (far >= -float(tc.reach_far) - 1e-4).all(), f"(min {float(far.min()):.3f} m)")
                dmove = (goal10 - pts).norm(dim=-1).amax(1)[move]
                check("move: goal not already reached at the start", (dmove >= float(tc.goal_task.random_min_move) - 0.002).all(),
                      f"(min {1000 * float(dmove.min()):.1f} mm)")
                od = gr.offset_dist[move]
                check("move: offsets within 0..random_max_dist", (od <= float(tc.goal_task.random_max_dist) + 1e-4).all(),
                      f"(dist {float(od.min()):.3f}..{float(od.max()):.3f} m)")
            # every episode: its material is the one its bucket drew (backend.material_fixed -> the DR's sample)
            dr = e.backend.physics_dr
            mf = e.backend.material_fixed
            check("material applied from the bucket", torch.allclose(dr.sample["bending_length"], mf["c"]),
                  f"(max diff {float((dr.sample['bending_length'] - mf['c']).abs().max()):.2e})")
            c_e = gr.c_e
            ok_c = (mf["c"] >= c_e[0] - 1e-6) & (mf["c"] <= c_e[-1] + 1e-6)
            check("bending length in range", ok_c.all())
            dec = gr.decode(gr.bucket.clamp(min=0) % gr.K)
            drawn = gr.bucket >= 0
            ar = torch.arange(gr.bucket.numel(), device=gr.bucket.device)
            cmax = gr.c_max[ar, dec["d"]]                                   # each env's limit for its bucket's design
            check("move material holds the fold (c below the env's limit)",
                  (mf["c"][move & drawn] <= cmax[move & drawn] + 1e-6).all())
            if getattr(gr.g, "hold_limit_table", None):   # measured limits: the fold goals obey them too
                check("fold material holds the fold (c below the env's measured limit)",
                      (mf["c"][~move & drawn] <= cmax[~move & drawn] + 1e-6).all(),
                      f"(worst {1000 * float((mf['c'] - cmax)[drawn].max()):+.2f} mm over)")
            yaw, fold_b, yi = gr.yaw, ~dec["move"], dec["yi"]
            in_bin = (yaw >= gr.yaw_e[yi] - 1e-4) & (yaw <= gr.yaw_e[yi + 1] + 1e-4)
            check("fold start heading inside its bucket's bin", (in_bin | ~fold_b | ~drawn).all())
            if gr.My > 1:   # move_yaw_buckets: the move's start heading is inside its bucket's bin too
                check("move start heading inside its bucket's bin", (in_bin | fold_b | ~drawn).all())
            if gr.K - gr.F == gr.F:
                check("as many move as fold buckets", True, f"({gr.F} fold, {gr.K - gr.F} move)")
            if gr.nb > 1:   # start_xy_bins: the start centre's cell coordinate inside the bucket's cell
                su = e.backend.start_u
                cell = torch.stack((dec["xi"] // gr.nb, dec["xi"] % gr.nb), dim=-1).float()
                lo, hi = -1.0 + 2.0 / gr.nb * cell, -1.0 + 2.0 / gr.nb * (cell + 1)
                inside = ((su >= lo - 1e-5) & (su <= hi + 1e-5)).all(-1)
                with_cell = drawn & (fold_b | (gr.Mxy > 1))
                check("start position inside its bucket's cell", (inside | ~with_cell).all(),
                      f"({int((~inside & with_cell).sum())} outside)")
            emu = getattr(e.backend, "emu", None)
            if gr.D > 1 and emu is not None:   # design_buckets: each env runs its bucket's design, locked hinges at 0
                check("design applied from the bucket", torch.equal(emu["design"][drawn], dec["d"][drawn]))
                from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
                art = e.backend.arts[0]
                lim = to_torch(art.data.joint_pos_limits)                    # (rows, J, 2)
                rows_env = e.backend.pool.members(0).to(lim.device)
                lock = emu["lock"][emu["design"][rows_env]]
                ok_l = (lim[lock].abs() < 1e-6).all() and (lim[~lock][:, 1] > 3.0).all()
                q = to_torch(art.data.joint_pos)
                check("locked hinges: limits 0 and at 0; free hinges: full range", bool(ok_l) and bool((q[lock].abs() < 0.02).all()),
                      f"(locked |q| max {float(q[lock].abs().max()) if bool(lock.any()) else 0.0:.4f} rad)")
        st = gr.stats()   # the logged sampling probabilities: a distribution, hold limits and move-only honoured
        tot = st["sgs_prob_case/fold"] + st["sgs_prob_case/move"]
        check("logged sampling probabilities sum to 1", abs(tot - 1.0) < 1e-4,
              f"(fold {st['sgs_prob_case/fold']:.3f}, move {st['sgs_prob_case/move']:.3f}, "
              f"{sum(k.startswith('sgs_prob_') for k in st)} keys)")
        if getattr(gr.g, "random_move_only", False):
            check("move-only: logged probability mass on moves", st["sgs_prob_case/move"] > 0.95,
                  f"({st['sgs_prob_case/move']:.3f})")
        print("[goal_random] PASS" if ok_all else "[goal_random] FAIL", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
