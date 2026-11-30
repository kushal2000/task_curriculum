"""Zero-shot success of a policy on every goal_random bucket, per sheet design, on the rigid-plate training world.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov27_material_finetune/bucket_eval.py \
        --headless --checkpoint <nn/eval_epN.pth> --num_envs 4096 --steps 6000 --out outputs/bucket_eval/<name>.json \
        <hydra overrides>

The world is runs/material_finetune.yaml plus the overrides, with its training DR, sampled actions. Buckets are drawn
UNIFORMLY over the buckets each env may run (the SGS sampler at a huge temperature; the hold-limit table still bars
the materials a sheet cannot hold folded). Every finished episode's outcome (the training success, held) is counted
per (design, bucket); the JSON has the counts and the bucket decoding.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml")
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.scripts.evaluation.eval import _check_student_cloud, _student_checkpoint
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    student = _student_checkpoint(args.checkpoint)
    torch.manual_seed(args.seed)

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env_cfg.sim.device = "cuda:0"
        env_cfg.fold_pool.goal_task.sgs_temperature = 1.0e9   # uniform over each env's allowed buckets
        _check_student_cloud(env_cfg, student["env"])
        env = gym.make(task, cfg=env_cfg)
        inner = env.unwrapped
        gr = inner.goal_random
        b = inner.backend
        designs = [sh.name for sh in b.shapes]
        env_design = torch.as_tensor(np.asarray(b.env_shape_np), device=inner.device).long()
        K = gr.K
        succ = torch.zeros(len(designs), K, device=inner.device)
        tot = torch.zeros(len(designs), K, device=inner.device)
        allowed = gr._allowed(torch.arange(inner.num_envs, device=inner.device))   # (N, K)
        drawable = torch.zeros(len(designs), K, dtype=torch.bool, device=inner.device)
        for d in range(len(designs)):
            on = env_design == d
            if bool(on.any()):
                drawable[d] = allowed[on].any(0)
        local_of = {}
        rec = gr.sampler.record

        def record(configs, success):
            c = configs.to(inner.device, torch.long)
            ok = c >= 0
            if bool(ok.any()):
                # pre_reset passes self.bucket[ids]: map those back to their envs through the bucket values
                ids = local_of.get("ids")
                if ids is not None and ids.numel() == c.numel():
                    dd = env_design[ids][ok]
                    kk = c[ok] % K
                    y = success.to(inner.device)[ok].float()
                    succ.index_put_((dd, kk), y, accumulate=True)
                    tot.index_put_((dd, kk), torch.ones_like(y), accumulate=True)
            return rec(configs, success)

        gr.sampler.record = record
        pre = gr.pre_reset

        def pre_reset(ids):
            local_of["ids"] = ids
            try:
                return pre(ids)
            finally:
                local_of["ids"] = None

        gr.pre_reset = pre_reset

        player = EnvCloudStudentPlayer(inner, student, "cuda:0")
        obs, _ = env.reset()
        t0 = time.time()
        t_env, n_env_steps = 0.0, 0      # env.step only (the policy's inference is not timed), after 100 warm-up steps
        for step in range(args.steps):
            with torch.no_grad():
                action = player.get_action(obs["policy"], deterministic=False)
            if step >= 100:
                torch.cuda.synchronize()
                ts = time.time()
            obs, _r, terminated, truncated, _extras = env.step(action)
            if step >= 100:
                torch.cuda.synchronize()
                t_env += time.time() - ts
                n_env_steps += 1
            ended = terminated | truncated
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0])
            if (step + 1) % 500 == 0:
                n = int(tot.sum())
                rate = float(succ.sum() / tot.sum().clamp(min=1))
                print(f"[bucket_eval] step {step + 1}: {n} episodes, success {100 * rate:.1f}%, "
                      f"{time.time() - t0:.0f} s", flush=True)

        dec = {k: v.cpu().tolist() for k, v in gr.decode(torch.arange(K, device=inner.device)).items()}
        import subprocess
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
            vram_gb = sum(float(r.split(",")[1]) for r in q.strip().splitlines() if r.split(",")[0].strip() == str(os.getpid())) / 1024
        except Exception:
            vram_gb = float("nan")
        speed = {"env_steps_per_s": args.num_envs * n_env_steps / max(t_env, 1e-9), "ms_per_env_step": 1000 * t_env / max(n_env_steps, 1),
                 "vram_gb": vram_gb, "torch_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(f"[bucket_eval] speed: {speed['env_steps_per_s']:.0f} env-steps/s ({speed['ms_per_env_step']:.2f} ms per step of "
              f"{args.num_envs} envs, policy not timed), VRAM {vram_gb:.2f} GB", flush=True)
        out = {"speed": speed,
            "checkpoint": args.checkpoint, "experiment": args.experiment, "overrides": extra,
            "num_envs": args.num_envs, "steps": args.steps, "seed": args.seed, "designs": designs, "K": K, "F": gr.F,
            "edges": {"c": gr.c_e.tolist(), "w": gr.w_e.tolist(), "tau": gr.tau_e.tolist(),
                      "yaw_deg": torch.rad2deg(gr.yaw_e).tolist()},
            "decode": dec, "successes": succ.cpu().tolist(), "episodes": tot.cpu().tolist(),
            "drawable": drawable.cpu().tolist(),
            "envs_per_design": [int((env_design == d).sum()) for d in range(len(designs))],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out))
        if gr.D > 1:   # design buckets (emulation): report by the bucket's design, pooled over the pool shapes
            dd = gr.decode(torch.arange(K, device=inner.device))["d"]
            for d, nm in enumerate(gr.design_names):
                for name, case in (("fold", ~gr._dec_all["move"]), ("move", gr._dec_all["move"])):
                    m = (dd == d) & case
                    s_, n_ = succ[:, m].sum(0), tot[:, m].sum(0)
                    r = s_ / n_.clamp(min=1)
                    seen = n_ > 0
                    print(f"[bucket_eval] design bucket {nm} {name}: {int(n_.sum())} episodes, success "
                          f"{100 * float(s_.sum() / n_.sum().clamp(min=1)):.1f}% | buckets seen {int(seen.sum())}, "
                          f">=50% {int((r[seen] >= 0.5).sum())}, >=80% {int((r[seen] >= 0.8).sum())}", flush=True)
        for d, nm in enumerate(designs):
            for name, sl in (("fold", slice(0, gr.F)), ("move", slice(gr.F, K))):
                s, n, dr = succ[d, sl], tot[d, sl], drawable[d, sl]
                r = s / n.clamp(min=1)
                seen = n > 0
                print(f"[bucket_eval] {nm} {name}: {int(n.sum())} episodes, success {100 * float(s.sum() / n.sum().clamp(min=1)):.1f}%"
                      f" | buckets drawable {int(dr.sum())}, seen {int(seen.sum())}, >=50% {int((r[seen] >= 0.5).sum())},"
                      f" >=80% {int((r[seen] >= 0.8).sum())}", flush=True)
        print(f"[bucket_eval] wrote {args.out}", flush=True)
        env.close()

    run()


if __name__ == "__main__":
    main()
