"""Zero-shot success of a point-cloud Play policy per goal_random bucket (Isaac Sim; run directly, one shard per job).

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov29_bucket_eval/bucket_eval.py --headless \
        --checkpoint <play.pth> --shard 0 --num_shards 8 --out <dir> [hydra overrides: the training setup]

The env is the training recipe plus the overrides (pass v14b's). This shard's buckets are every ``num_shards``-th of the
K; each is FORCED onto ``--geoms`` envs on distinct geometries whose sheet may draw it (hold limits), each running
``--eps`` episodes. Every episode's outcome is read where goal_random records it (``pre_reset``: success, the ordered
distance at the end). The policy is the checkpoint's SAPG block ``--block`` (default -1: the last, block 5), actions
SAMPLED from its Gaussian (mean + exp(log-std) noise). Writes <out>/shard_<i>.json: per bucket its name, episodes,
successes, the final-distance median.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--num_shards", type=int, required=True)
    p.add_argument("--geoms", type=int, default=10)
    p.add_argument("--eps", type=int, default=10)
    p.add_argument("--num_envs", type=int, default=1000)
    p.add_argument("--block", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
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
    from isaacsimenvs.scripts.distillation.pc_rl import load_student_any, student_from_rl
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        dev, n = e.device, e.num_envs
        gr = e.goal_random
        K = gr.K
        # --- the policy: block `--block` folded in (student_from_rl), sampled with that block's std
        student = load_student_any(args.checkpoint)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        raw = raw[0] if isinstance(raw, dict) and 0 in raw else raw
        if args.block != -1:
            student["model"] = student_from_rl(raw["model"], block=args.block)
        std = torch.exp(raw["model"]["a2c_network.sigma"][args.block].float()).to(dev)
        player = EnvCloudStudentPlayer(e, student, dev)
        # --- this shard's buckets, each on --geoms envs of distinct geometries that may draw it
        mine = list(range(args.shard, K, args.num_shards))
        allowed = torch.cat([gr._allowed(c) for c in torch.arange(n, device=dev).split(1024)]).cpu().numpy()   # (n, K)
        geo_key = [(round(float(L), 5), round(float(W), 5), round(float(S), 6)) for L, W, S in
                   zip(e.backend.env_size_np, e.backend.env_width_np, e.backend.env_slab_np)]
        rng = np.random.default_rng(args.seed + args.shard)
        forced = np.full(n, -1)
        used = np.zeros(n, dtype=bool)
        for b in mine:
            cand = [i for i in rng.permutation(n) if allowed[i, b] and not used[i]]
            got, seen = [], set()
            for i in cand:
                if geo_key[i] in seen:
                    continue
                got.append(i); seen.add(geo_key[i])
                if len(got) == args.geoms:
                    break
            for i in got:
                forced[i] = b; used[i] = True
        spare = np.flatnonzero(forced < 0)                       # envs this shard does not score: any allowed bucket
        for i in spare:
            ok = np.flatnonzero(allowed[i])
            forced[i] = int(ok[0]) if ok.size else 0
        scored = torch.as_tensor(used, device=dev)
        forced_t = torch.as_tensor(forced, device=dev, dtype=torch.long)
        sp = gr.sampler
        sp.draw = lambda groups, allowed=None, _f=forced_t: None   # replaced per call below
        tally = {b: {"eps": 0, "succ": 0, "final_mm": []} for b in mine}
        done_eps = torch.zeros(n, dtype=torch.long, device=dev)
        _pre = gr.pre_reset

        def pre_reset(ids):
            b, ok = gr.bucket[ids], scored[ids] & (gr.bucket[ids] >= 0) & (done_eps[ids] < args.eps)
            if bool(ok.any()):
                s = (e.task.successes[ids] > 0)[ok].tolist()
                d = e.task.ordered_dist[ids][ok].tolist()
                for bb, ss, dd, ii in zip(b[ok].tolist(), s, d, ids[ok].tolist()):
                    t = tally[bb % K]
                    t["eps"] += 1; t["succ"] += int(ss); t["final_mm"].append(1000 * dd)
                done_eps[ids[ok]] += 1
            sp.draw = lambda groups, allowed=None, _ids=ids: forced_t[_ids]  # this reset's envs: their bucket (group 0)
            _pre(ids)
        gr.pre_reset = pre_reset
        obs, _ = env.reset()
        obs = obs["policy"] if isinstance(obs, dict) else obs
        player.reset_rnn()
        step, max_steps = 0, args.eps * 420 + 400
        while bool((done_eps[scored] < args.eps).any()) and step < max_steps:
            mu = player.get_action(obs, deterministic=True)
            act = (mu + std * torch.randn_like(mu)).clamp(-1.0, 1.0)          # sampled, as in training
            obs, _r, term, trunc, _x = env.step(act)
            obs = obs["policy"] if isinstance(obs, dict) else obs
            ended = (term.bool() | trunc.bool()).nonzero(as_tuple=True)[0]
            if ended.numel():
                player.reset_rnn(ended)
            step += 1
            if step % 400 == 0:
                print(f"[bucket_eval] shard {args.shard}: step {step}, scored episodes "
                      f"{int(done_eps[scored].clamp(max=args.eps).sum())}/{int(scored.sum()) * args.eps}", flush=True)
                touch = {k.split("/", 1)[1]: round(float(v), 2) for k, v in e.task.extras.items() if k.startswith("touch_recent/")}
                if touch:   # share of envs whose fingertip touched the sheet in the last second (mdp/task.py)
                    print(f"[bucket_eval] fingertips on the sheet within the last 1 s (share of envs): {touch}", flush=True)
        names = gr.bucket_names()
        out = {"checkpoint": args.checkpoint, "block": args.block, "shard": args.shard, "num_shards": args.num_shards,
               "steps": step, "buckets": []}
        for b in mine:
            t = tally[b]
            out["buckets"].append({"bucket": b, "name": names[b], "geoms": int((forced[used] == b).sum()),
                                   "episodes": t["eps"], "successes": t["succ"],
                                   "final_mm_median": float(np.median(t["final_mm"])) if t["final_mm"] else None})
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"shard_{args.shard}.json"), "w") as f:
            json.dump(out, f, indent=1)
        tot_e = sum(t["eps"] for t in tally.values()); tot_s = sum(t["succ"] for t in tally.values())
        print(f"[bucket_eval] shard {args.shard}: {len(mine)} buckets, {tot_e} episodes, success {tot_s}/{tot_e} "
              f"({100 * tot_s / max(tot_e, 1):.1f}%) in {step} steps", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
