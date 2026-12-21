"""Golden rollout: does a change alter what Play does? Boots Kit (not a pytest file).

Builds the task the way train.py does (Play.yaml + command-line overrides), runs a fixed number of
steps under fixed random actions, and saves the resolved env config and every step's observations,
rewards and dones. ``--compare`` runs again and reports what differs from a saved file:

    export OMNI_KIT_ACCEPT_EULA=YES
    .venv_isaacsim/bin/python isaacsimenvs/tasks/play/tests/golden.py --out before_kp.pt
    .venv_isaacsim/bin/python isaacsimenvs/tasks/play/tests/golden.py --compare before_kp.pt
    .venv_isaacsim/bin/python isaacsimenvs/tasks/play/tests/golden.py --out before_pc.pt env.obs.mode=pointcloud

Extra arguments are Hydra overrides. Envs, steps and seed are fixed, so two runs of the same code match.
"""

from __future__ import annotations

import argparse
import os
import sys


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", default="Isaacsimenvs-PlayFlexivRightWuji-Direct-v0")
    parser.add_argument("--out", help="save the rollout here")
    parser.add_argument("--compare", help="compare against this saved rollout")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num_envs", type=int, default=64)
    AppLauncher.add_app_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    args.headless = True
    sys.argv = [sys.argv[0], f"env.scene.num_envs={args.num_envs}", "env.assets.num_assets_per_type=1",
                *overrides]
    _app = AppLauncher(args).app  # kept alive for the run

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

    result = {}

    @hydra_task_config_with_yaml(args.task, "", log_group="tests", exp_name="golden")
    def run(env_cfg, _agent_cfg) -> None:
        env_cfg.seed = 0
        env = gym.make(args.task, cfg=env_cfg)
        inner = env.unwrapped
        n, a = inner.num_envs, int(inner.cfg.action_space)
        gen = torch.Generator(device=inner.device).manual_seed(0)
        obs, _ = env.reset(seed=0)
        steps = {"policy": [obs["policy"].clone()], "critic": [obs["critic"].clone()], "reward": [], "terminated": [], "truncated": []}
        for _ in range(args.steps):
            act = 2.0 * torch.rand(n, a, device=inner.device, generator=gen) - 1.0
            obs, rew, term, trunc, _ = env.step(act)
            steps["policy"].append(obs["policy"].clone())
            steps["critic"].append(obs["critic"].clone())
            steps["reward"].append(rew.clone())
            steps["terminated"].append(term.clone())
            steps["truncated"].append(trunc.clone())
        result["tensors"] = {k: torch.stack(v).cpu() for k, v in steps.items()}
        result["config"] = _flatten(inner.cfg.to_dict())

    run()


    if args.out:
        torch.save(result, args.out)
        print(f"[golden] saved {args.out}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in result["tensors"].items()))
    if args.compare:
        ref = torch.load(args.compare, weights_only=False)
        same = True
        for k, v in ref["tensors"].items():
            w = result["tensors"].get(k)
            if w is None or w.shape != v.shape:
                print(f"[golden] {k}: shape {tuple(v.shape)} -> {None if w is None else tuple(w.shape)}")
                same = False
                continue
            diff = (w.float() - v.float()).abs().max().item()
            if diff > 0:
                bad = (w.float() - v.float()).abs().flatten(1).amax(1).nonzero()
                print(f"[golden] {k}: max |diff| {diff:.3g}, first differing step {int(bad[0]) if len(bad) else '-'}")
                same = False
        a, b = ref["config"], result["config"]
        for key in sorted(set(a) | set(b)):
            if str(a.get(key, "<absent>")) != str(b.get(key, "<absent>")):
                print(f"[golden] config {key}: {a.get(key, '<absent>')!r} -> {b.get(key, '<absent>')!r}")
        print("[golden] rollout IDENTICAL" if same else "[golden] rollout DIFFERS")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
