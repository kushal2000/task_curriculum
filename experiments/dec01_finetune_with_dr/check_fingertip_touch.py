"""Is the fingertip-pad contact condition (reward.all_fingertips_contact_window_s) right? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/dec01_finetune_with_dr/check_fingertip_touch.py \
        --headless --checkpoint <policy.pth> [--experiment <recipe>] [--num_envs 256] [--steps 800]

Rolls a policy (sampled actions) with the 1 s condition on and checks:
  1. the pad distance (backends/rigid/pad_contact.py) against PhysX's own contacts of the distal link with the plates
     (penetration.distal_link_contact: any side of the link, colliders under ~1 mm apart) -- an independent signal:
     a pad on the sheet must have a PhysX contact, and the pad distance must be small in most PhysX contacts;
  2. the POSITIVE case of the reward: in the first half of the envs every fingertip is FORCED to touch (the gate must
     be on in all of them, and fold progress / folds are paid there); in the second half the real pads decide;
  3. the gate against the touch history recomputed here; nothing paid, no fold entered, with the gate off.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="experiments/dec01_finetune_with_dr/box2_10cm_pinned.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=800)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.pc_rl import load_student_any
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.reward.all_fingertips_contact_window_s = 1.0
        env = gym.make(task, cfg=env_cfg)
        e = env.unwrapped
        dev, n, b, t = e.device, e.num_envs, e.backend, e.task
        W, tol = t.touch_window_steps, float(env_cfg.reward.fingertip_pad_contact_dist)
        student = load_student_any(args.checkpoint)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        raw = raw[0] if isinstance(raw, dict) and 0 in raw else raw
        std = torch.exp(raw["model"]["a2c_network.sigma"][-1].float()).to(dev)
        player = EnvCloudStudentPlayer(e, student, dev)

        forced = torch.arange(n, device=dev) < n // 2          # these envs: every fingertip "touches", every step
        real_touch = b.fingertip_touch
        seen = {}

        def fingertip_touch():                                  # what the env reads (cloth_env._get_dones)
            seen["dist"] = b.fingertip_pad_distance()
            seen["physx"] = b.penetration.distal_link_contact()
            return real_touch() | forced.unsqueeze(1)
        b.fingertip_touch = fingertip_touch
        print(f"[check] {n} envs ({int(forced.sum())} with every fingertip forced on), pad tolerance {tol * 1e3:g} mm, "
              f"window {W} steps", flush=True)

        obs, _ = env.reset()
        obs = obs["policy"] if isinstance(obs, dict) else obs
        age = torch.full((n, 5), 10**6, dtype=torch.long, device=dev)
        D_on, D_off = [], []
        z = lambda: dict(steps=0, gate_on=0, gate_mismatch=0, paid=0, paid_gate_off=0, folds=0, fold_gate_off=0)  # noqa: E731
        stat = {"forced": z(), "real": z()}
        pad_on, physx_on, both = torch.zeros(5, device=dev), torch.zeros(5, device=dev), torch.zeros(5, device=dev)
        for step in range(args.steps):
            mu = player.get_action(obs, deterministic=True)
            obs, _r, term, trunc, _x = env.step((mu + std * torch.randn_like(mu)).clamp(-1.0, 1.0))
            obs = obs["policy"] if isinstance(obs, dict) else obs
            ended = term.bool() | trunc.bool()
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0])
            touch = t.fingertip_touch                           # this step's flags, as the task took them
            age = torch.where(touch, torch.zeros_like(age), age + 1)
            gate_here, gate = (age <= W).all(dim=1), t.all_fingertips_gate
            paid, fold = t.reward_terms["keypoint_rew"] > 0, t.fold_bonus_mask
            for name, m in (("forced", forced), ("real", ~forced)):
                s = stat[name]
                s["steps"] += int(m.sum()); s["gate_on"] += int(gate[m].sum())
                s["gate_mismatch"] += int((gate_here != gate)[m].sum())
                s["paid"] += int(paid[m].sum()); s["paid_gate_off"] += int((paid & ~gate)[m].sum())
                s["folds"] += int(fold[m].sum()); s["fold_gate_off"] += int((fold & ~gate)[m].sum())
            d, px = seen["dist"], seen["physx"]                 # read in the dones, before any reset: every env valid
            pad = d <= tol
            pad_on += pad.float().sum(0); physx_on += px.float().sum(0); both += (pad & px).float().sum(0)
            D_on.append(d[px].cpu()); D_off.append(d[~px].cpu())
            age[ended] = 10**6
            if (step + 1) % 200 == 0:
                print(f"[check] step {step + 1}: {stat}", flush=True)
        tips = [k.removeprefix("r_").removesuffix("_distal").removesuffix("_finger") for k in t.robot.spec.fingertip_link_names]
        tot = n * args.steps
        f = lambda v: {k: round(float(x) / tot, 4) for k, x in zip(tips, v)}  # noqa: E731
        print(f"[check] share of env-steps: pad within {tol * 1e3:g} mm {f(pad_on)}")
        print(f"[check] share of env-steps: PhysX contact of the distal link (any side) {f(physx_on)}")
        print(f"[check] of the pad-on samples, with a PhysX contact: {(both.sum() / pad_on.sum().clamp(min=1)).item():.3f}; "
              f"of the PhysX contacts, with the pad on: {(both.sum() / physx_on.sum().clamp(min=1)).item():.3f}")
        don, doff = torch.cat(D_on).numpy() * 1e3, torch.cat(D_off).numpy() * 1e3
        q = [1, 5, 25, 50, 75, 95, 99]
        print(f"[check] pad distance [mm] WITH a PhysX contact ({don.size} samples): percentiles {q} = {np.percentile(don, q).round(2).tolist()}")
        print(f"[check] pad distance [mm] WITHOUT one ({doff.size} samples): percentiles {q} = {np.percentile(doff, q).round(2).tolist()}, min {doff.min():.2f}")
        for thr in (1, 2, 3, 5, 10, 20):
            a, c = int((don < thr).sum()), int((doff < thr).sum())
            print(f"[check]   pad within {thr:2d} mm: {a + c} samples, {100 * a / max(a + c, 1):.1f}% with a PhysX contact; "
                  f"{100 * (don < thr).mean():.1f}% of all PhysX contacts")
        print(f"[check] RESULT {stat}", flush=True)
        import os
        os._exit(0)

    run()


if __name__ == "__main__":
    main()
