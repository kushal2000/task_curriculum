"""Red-team eval of a point-cloud policy on rigid-plate designs: one startup, a full grid. (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/dec01_v18_redteam/redteam_eval.py --headless \
        --checkpoint <policy.pth> --out <json> --reps 1 --eps 10 [hydra overrides: shapes, geometry_list, bucket edges, physics]

The env is runs/material_finetune.yaml plus the overrides: fold in place only, pinned heading, no hold table. Its
designs (fold_pool.shapes) x sheets (fold_pool.geometry_list) x material buckets (goal_task.fold_{c,w,tau}_edges) are
ALL run in this one startup: every (design, sheet, bucket) cell is forced onto ``--reps`` envs, each running ``--eps``
episodes with sampled actions (block ``--block`` of the SAPG checkpoint). Per cell: episodes, successes (the env's
criterion, held), the best and final distance to the goal, how the episodes ended, and the sheet's analytic fold-hold
limit (a bending length above it cannot stay folded, whatever the policy does). Writes one JSON with a row per cell.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--reps", type=int, default=1, help="envs per (design, sheet, bucket) cell")
    p.add_argument("--eps", type=int, default=10, help="episodes per env")
    p.add_argument("--block", type=int, default=-1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.pc_rl import load_student_any, student_from_rl
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        fp, g = env_cfg.fold_pool, env_cfg.fold_pool.goal_task
        n_shapes, n_sheets = len(list(fp.shapes)), len(list(fp.geometry_list))
        nb = (len(g.fold_c_edges) - 1) * (len(g.fold_w_edges) - 1) * (len(g.fold_tau_edges) - 1) * (len(g.fold_yaw_edges_deg) - 1)
        n = n_shapes * n_sheets * nb * args.reps
        env_cfg.scene.num_envs = n
        env_cfg.seed = args.seed
        print(f"[redteam] {n_shapes} designs x {n_sheets} sheets x {nb} fold buckets x {args.reps} envs = {n} envs, "
              f"{args.eps} episodes each", flush=True)
        env = gym.make(task, cfg=env_cfg)
        e = env.unwrapped
        dev, b, t, gr = e.device, e.backend, e.task, e.goal_random
        K, F = gr.K, gr.F
        assert F == nb, (F, nb)
        # --- the policy
        student = load_student_any(args.checkpoint)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        raw = raw[0] if isinstance(raw, dict) and 0 in raw else raw
        if args.block != -1:
            student["model"] = student_from_rl(raw["model"], block=args.block)
        std = torch.exp(raw["model"]["a2c_network.sigma"][args.block].float()).to(dev)
        player = EnvCloudStudentPlayer(e, student, dev)
        # --- each env's cell: its geometry is the scene's; its bucket cycles within the envs of that geometry
        variants = getattr(b, "variant_names", None) is not None
        design = [b.designs[int(b.env_design_np[i])].name if variants else b.shapes[int(b.env_shape_np[i])].name for i in range(n)]
        key = [(design[i], round(float(b.env_size_np[i]), 5), round(float(b.env_width_np[i]), 5), round(float(b.env_slab_np[i]), 6))
               for i in range(n)]
        seen, forced = {}, np.zeros(n, dtype=np.int64)
        for i in range(n):
            forced[i] = seen.get(key[i], 0) % F
            seen[key[i]] = seen.get(key[i], 0) + 1
        short = {k: v for k, v in seen.items() if v < F}
        if short:
            print(f"[redteam] WARNING {len(short)} geometries have fewer envs than buckets: {list(short.items())[:4]}", flush=True)
        forced_t = torch.as_tensor(forced, device=dev)
        sp, _pre = gr.sampler, gr.pre_reset

        def pre_reset(ids):
            sp.draw = lambda groups, allowed=None, _ids=ids: forced_t[_ids]
            _pre(ids)
        gr.pre_reset = pre_reset
        names = gr.bucket_names()
        c_max = gr.c_max[:, 0].float().cpu().numpy()
        reasons = ("fold", "timeout", "off_table", "finger_penetration", "fall", "hand_far", "nonfinite")
        acc = {k: np.zeros(n) for k in ("eps", "succ", "best_mm", "final_mm", *reasons)}
        mat = {k: np.zeros(n) for k in ("c", "w", "tau")}
        obs, _ = env.reset()
        obs = obs["policy"] if isinstance(obs, dict) else obs
        player.reset_rnn()
        best = torch.full((n,), float("inf"), device=dev)
        done_eps = torch.zeros(n, dtype=torch.long, device=dev)
        mf, dens = b.material_fixed, float(env_cfg.rigid_cloth.density)
        cur = {k: torch.zeros(n, device=dev) for k in ("c", "w", "tau")}

        def snap(ids):
            cur["c"][ids], cur["w"][ids], cur["tau"][ids] = mf["c"][ids], mf["mass"][ids] * dens, mf["tau"][ids]
        snap(torch.arange(n, device=dev))
        step, max_steps = 0, args.eps * 410 + 100
        while bool((done_eps < args.eps).any()) and step < max_steps:
            mu = player.get_action(obs, deterministic=True)
            obs, _r, term, trunc, _x = env.step((mu + std * torch.randn_like(mu)).clamp(-1.0, 1.0))
            obs = obs["policy"] if isinstance(obs, dict) else obs
            d = t.ordered_dist                                    # this step's, before any reset
            best = torch.minimum(best, torch.where(torch.isfinite(d), d, best))
            ended = term.bool() | trunc.bool()
            if bool(ended.any()):
                ids = ended.nonzero(as_tuple=True)[0]
                player.reset_rnn(ids)
                cnt = ids[done_eps[ids] < args.eps]
                if cnt.numel():
                    c = cnt.cpu().numpy()
                    acc["eps"][c] += 1
                    acc["succ"][c] += (t.prev_episode_successes[cnt] > 0).float().cpu().numpy()
                    acc["best_mm"][c] += 1000 * best[cnt].clamp(max=1.0).cpu().numpy()
                    acc["final_mm"][c] += 1000 * torch.nan_to_num(d[cnt], posinf=1.0).clamp(max=1.0).cpu().numpy()
                    for k in reasons:
                        if k in t.termination_reasons:
                            acc[k][c] += t.termination_reasons[k][cnt].float().cpu().numpy()
                    for k in mat:
                        mat[k][c] += cur[k][cnt].cpu().numpy()
                done_eps[ids] += 1
                best[ids] = float("inf")
                snap(ids)                                         # the next episode's material
            step += 1
            if step % 400 == 0:
                tot = int(acc["eps"].sum())
                print(f"[redteam] step {step}: {tot}/{n * args.eps} episodes, success {100 * acc['succ'].sum() / max(tot, 1):.1f}%", flush=True)
        dec = gr.decode(torch.arange(K, device=dev))
        rows = []
        for i in range(n):
            ne = max(acc["eps"][i], 1)
            j = int(forced[i])
            rows.append({"design": key[i][0], "length": key[i][1], "width": key[i][2], "slab": key[i][3], "bucket": names[j],
                         "ci": int(dec["ci"][j]), "wi": int(dec["wi"][j]), "ti": int(dec["ti"][j]),
                         "c": mat["c"][i] / ne, "w": mat["w"][i] / ne, "tau": mat["tau"][i] / ne, "c_max_analytic": float(c_max[i]),
                         "episodes": int(acc["eps"][i]), "successes": int(acc["succ"][i]),
                         "best_mm": acc["best_mm"][i] / ne, "final_mm": acc["final_mm"][i] / ne,
                         **{f"end_{k}": int(acc[k][i]) for k in reasons}})
        out = {"checkpoint": args.checkpoint, "tag": args.tag, "overrides": extra, "steps": step, "eps": args.eps, "reps": args.reps,
               "edges": {"c": list(map(float, g.fold_c_edges)), "w": list(map(float, g.fold_w_edges)), "tau": list(map(float, g.fold_tau_edges))},
               "success_tolerance_m": float(env_cfg.termination.ordered_tolerance), "rows": rows}
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
        tot = int(acc["eps"].sum())
        print(f"[redteam] wrote {args.out}: {len(rows)} cells, {tot} episodes, success {100 * acc['succ'].sum() / max(tot, 1):.1f}% "
              f"in {step} steps", flush=True)
        os._exit(0)

    run()


if __name__ == "__main__":
    main()
