"""Which operations in the env step cost time: torch.profiler over a few env steps of a recipe's env.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.scripts.evaluation.env_op_profile \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 2048

Writes to --out (default outputs/throughput/op_profile/):
  ops.txt        every op (CPU and its GPU kernels) by self time
  sites.txt      the same grouped by the Python call site (5 frames), so each cost traces to our code
  syncs.txt      the ops that block the CPU on the GPU (cudaStreamSynchronize / cudaMemcpy DtoH) by call site
  trace.json     a chrome://tracing / perfetto timeline
Random actions; physics included (sim.step shows as PhysX's own ops), so the env's share can be read against it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--out", default="outputs/throughput/op_profile")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.device = "cuda:0"
        env = gym.make(args.task, cfg=env_cfg)
        inner = env.unwrapped
        env.reset()
        n, act = int(inner.num_envs), int(inner.cfg.action_space)

        def step():
            env.step(torch.rand(n, act, device=inner.device) * 2.0 - 1.0)

        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True,
                     record_shapes=False) as prof:
            for _ in range(args.steps):
                with record_function("env_step"):
                    step()
            torch.cuda.synchronize()
        k = prof.key_averages()
        (out / "ops.txt").write_text(k.table(sort_by="self_cpu_time_total", row_limit=60) + "\n\nBY GPU TIME\n"
                                     + k.table(sort_by="self_cuda_time_total", row_limit=60))
        ks = prof.key_averages(group_by_stack_n=5)
        (out / "sites.txt").write_text(ks.table(sort_by="self_cpu_time_total", row_limit=80))
        sync = [e for e in ks if any(t in e.key for t in ("cudaStreamSynchronize", "cudaMemcpy", "aten::item",
                                                           "aten::_local_scalar_dense", "aten::nonzero"))]
        sync.sort(key=lambda e: -e.self_cpu_time_total)
        lines = [f"{e.self_cpu_time_total / 1000 / args.steps:9.3f} ms/step  {e.count // args.steps:4d}x/step  {e.key}\n"
                 + "\n".join(f"      {f}" for f in (e.stack or [])[:5]) for e in sync[:40]]
        (out / "syncs.txt").write_text("\n".join(lines))
        prof.export_chrome_trace(str(out / "trace.json"))
        tot = [e for e in k if e.key == "env_step"]
        print(f"[op_profile] {args.steps} steps; env_step {tot[0].cpu_time_total / 1000 / args.steps:.1f} ms/step (CPU wall)"
              if tot else "[op_profile] done", flush=True)
        print(f"[op_profile] wrote {out}/ops.txt, sites.txt, syncs.txt, trace.json", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
