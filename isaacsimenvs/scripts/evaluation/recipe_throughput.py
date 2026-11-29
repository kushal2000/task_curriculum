"""Env throughput of a training recipe: build the env exactly as the recipe does and time stepping it.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.scripts.evaluation.recipe_throughput \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml [--num_envs 24576]

Reports the startup time (scene build, assets, first reset) and env-steps per second over ``--steps`` policy
steps after ``--warmup`` untimed ones, with random actions in [-1, 1] (the policy's inference is not timed).
CUDA is synchronised around the timed region. Prints one JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--num_envs", type=int, default=None, help="default: the recipe's")
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--profile", action="store_true",
                   help="also time each phase of the env step (GPU-synchronised: slows the run, separate figure)")
    p.add_argument("--out", default=None)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    t_app = time.time()
    AppLauncher(args)

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        if args.num_envs:
            env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.device = "cuda:0"
        # The Isaac Lab steps every backend phase sits inside: the scene (spawn, clone, filter) and the PhysX parse.
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        from isaacsimenvs.tasks.cloth.startup_timing import phase

        def wrap(cls, name, label):
            fn = getattr(cls, name)

            def w(self, *a, **k):
                with phase(label):
                    return fn(self, *a, **k)

            setattr(cls, name, w)

        wrap(InteractiveScene, "__init__", "InteractiveScene (spawn + clone + _setup_scene)")
        wrap(SimulationContext, "reset", "SimulationContext.reset (PhysX parses the stage)")
        if hasattr(InteractiveScene, "filter_collisions"):
            wrap(InteractiveScene, "filter_collisions", "filter inter-env collisions")
        t0 = time.time()
        env = gym.make(args.task, cfg=env_cfg)
        inner = env.unwrapped
        env.reset()
        build_s = time.time() - t0
        n = int(inner.num_envs)
        act_dim = int(inner.single_action_space.shape[0]) if hasattr(inner, "single_action_space") else int(env.action_space.shape[-1])

        def step(k):
            for _ in range(k):
                a = torch.rand(n, act_dim, device=inner.device) * 2.0 - 1.0
                env.step(a)

        step(args.warmup)
        torch.cuda.synchronize()
        t1 = time.time()
        step(args.steps)
        torch.cuda.synchronize()
        dt = time.time() - t1
        phases = None
        if args.profile:
            # Each phase of DirectRLEnv.step wrapped in synchronised timers (instance attributes shadow the methods).
            phases = {}

            def timed(obj, name, label):
                fn = getattr(obj, name)

                def wrapper(*a, **k):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    out = fn(*a, **k)
                    torch.cuda.synchronize()
                    phases[label] = phases.get(label, 0.0) + time.perf_counter() - t
                    return out

                setattr(obj, name, wrapper)

            for name, label in (("_pre_physics_step", "actions: pre-physics"), ("_apply_action", "actions: apply (per substep)"),
                                ("_get_dones", "dones + success check"), ("_get_rewards", "rewards"),
                                ("_reset_idx", "resets (+ DR draws)"), ("_get_observations", "observations (point cloud)")):
                if hasattr(inner, name):
                    timed(inner, name, label)
            # Inside the dones (nested: reported as "sub:", not added to the total).
            pc = getattr(inner.observations, "pointcloud", None)
            for obj, name in ((inner, "sim_state"), (inner.task, "derive"), (inner.backend, "finger_penetration"),
                              (inner.task, "_update_hand_and_goal_metrics"), (inner.task, "_update_drift"),
                              (inner.task, "goal_now_w"), (inner.task, "is_folded"), (inner.task, "compute_dones"),
                              (inner.backend, "read_points"), (inner.task.geometry, "derive"), (inner.task, "_advance_gate"),
                              (inner.backend, "add_termination_reasons"), (inner.backend, "add_episode_final"),
                              (inner, "_publish_metrics"), (inner, "_publish_goal_random"), (inner, "_write_goal"),
                              (inner.task, "compute_reward"), (inner.observations, "build"),
                              (inner.observations, "guard_finite"), (pc, "observe"), (inner.observations, "_critic_grids"),
                              (inner.observations.proprio, "observe"), (inner.backend, "begin_reset"),
                              (inner.backend, "write_sheet"), (inner.backend, "end_reset")):
                if obj is None:
                    continue
                if hasattr(obj, name):
                    timed(obj, name, f"sub: {type(obj).__name__}.{name}")
            timed(inner.sim, "step", "physics (sim.step, per substep)")
            timed(inner.scene, "update", "scene update (per substep)")
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            step(args.steps)
            torch.cuda.synchronize()
            total = time.perf_counter() - t2
            phases = {k: round(1000 * v / args.steps, 2) for k, v in sorted(phases.items(), key=lambda kv: -kv[1])}
            phases["(total ms per policy step, profiled)"] = round(1000 * total / args.steps, 2)
            phases["(other: env.step overhead, wrappers)"] = round(1000 * total / args.steps - sum(
                v for k, v in phases.items() if not k.startswith(("(", "sub:"))), 2)
        res = dict(experiment=args.experiment, num_envs=n, steps=args.steps, app_and_build_s=round(time.time() - t_app - dt, 1),
                   env_build_s=round(build_s, 1), step_s=round(dt / args.steps, 4),
                   env_steps_per_s=round(n * args.steps / dt), policy_steps_per_s=round(args.steps / dt, 2),
                   gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), phase_ms_per_policy_step=phases)
        print("[recipe_throughput] " + json.dumps(res), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
