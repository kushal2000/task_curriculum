"""Does the hand go for the sheet or for the goal ghost first? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov29_bucket_eval/reach_target_check.py --headless \
        --checkpoint <pth> --tag <name> [hydra overrides: the training setup, move problems]

1. Observation layout: the network's live / goal split (``n_live``) against the env's live-point count; the share of
   goal points that reach the policy (the cloud's crop box masks goal points outside it).
2. Behaviour, per move episode whose goal starts >= ``--min_sep`` from the sheet: the first step a fingertip pad
   comes within ``--touch`` of a sheet particle, and the first step it comes within ``--touch`` of a goal particle
   while every pad is still more than ``--clear`` from the sheet ("goal first"). Actions sampled (block --block).
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--block", type=int, default=-1)
    p.add_argument("--min_sep", type=float, default=0.08)
    p.add_argument("--touch", type=float, default=0.02)
    p.add_argument("--clear", type=float, default=0.04)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml
    from isaacsimenvs.scripts.distillation.pc_rl import load_student_any
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.tasks.cloth.mdp import goal_random as grm

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        dev, n = e.device, e.num_envs
        student = load_student_any(args.checkpoint)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        raw = raw[0] if isinstance(raw, dict) and 0 in raw else raw
        std = torch.exp(raw["model"]["a2c_network.sigma"][args.block].float()).to(dev)
        player = EnvCloudStudentPlayer(e, student, dev)
        # --- 1. layout
        pc = env_cfg.obs.pointcloud
        n_live_net = student["net_args"].get("n_live")
        print(f"[layout] {args.tag}: network n_live {n_live_net}, env live points {pc.n_points}, goal points "
              f"{getattr(pc, 'n_ref', '?')}, goal mode {pc.goal}; player expects {player.num_points} points x {player.point_dim} "
              f"(proprio {player.n_proprio}); split {'OK' if n_live_net in (None, pc.n_points) else 'MISMATCH'}", flush=True)
        obs, _ = env.reset()
        obs = obs["policy"] if isinstance(obs, dict) else obs
        player.reset_rnn()
        cloud = e.observations.pointcloud.cloud if hasattr(e.observations, "pointcloud") else None
        L = int(pc.n_points)
        sep0 = None
        first_sheet = torch.full((n,), -1, dtype=torch.long, device=dev)
        first_goal = torch.full((n,), -1, dtype=torch.long, device=dev)
        goal_vis = []
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(args.steps):
            state, view = e._step_state if getattr(e, "_step_state", None) is not None else (None, None)
            if state is not None:
                pads = e.task.fingertip_pads_w(state)                                   # (n, 5, 3)
                sheet = view.points_w
                goal = e.task.goal_now_w(view)
                if sep0 is None:
                    sep0 = (sheet.mean(1) - goal.mean(1)).norm(dim=-1)
                d_s = (pads.unsqueeze(2) - sheet.unsqueeze(1)).norm(dim=-1).amin(dim=(1, 2))
                d_g = (pads.unsqueeze(2) - goal.unsqueeze(1)).norm(dim=-1).amin(dim=(1, 2))
                hit_s = alive & (first_sheet < 0) & (d_s < args.touch)
                hit_g = alive & (first_goal < 0) & (d_g < args.touch) & (d_s > args.clear)
                first_sheet[hit_s] = t
                first_goal[hit_g] = t
            if cloud is not None and getattr(cloud, "last_mask", None) is not None:
                goal_vis.append(float(cloud.last_mask[:, L:].float().mean()))
            mu = player.get_action(obs, deterministic=True)
            act = (mu + std * torch.randn_like(mu)).clamp(-1.0, 1.0)
            obs, _r, term, trunc, _x = env.step(act)
            obs = obs["policy"] if isinstance(obs, dict) else obs
            alive &= ~(term.bool() | trunc.bool())                                     # first episode only
        move = (e.goal_random.case == grm.MOVE)
        far = move & (sep0 >= args.min_sep) if sep0 is not None else move
        fs, fg = first_sheet[far], first_goal[far]
        goal_first = ((fg >= 0) & ((fs < 0) | (fg < fs))).float().mean()
        sheet_first = ((fs >= 0) & ((fg < 0) | (fs < fg))).float().mean()
        neither = ((fs < 0) & (fg < 0)).float().mean()
        print(f"[layout] {args.tag}: goal points reaching the policy (not cropped / masked): "
              f"{100 * float(np.mean(goal_vis)) if goal_vis else float('nan'):.1f}% on average", flush=True)
        print(f"[reach] {args.tag}: {int(far.sum())} move episodes with the goal >= {100 * args.min_sep:.0f} cm away: "
              f"hand to the SHEET first {100 * float(sheet_first):.1f}%, to the GOAL first {100 * float(goal_first):.1f}%, "
              f"neither {100 * float(neither):.1f}%; median first-touch step sheet "
              f"{float(fs[fs >= 0].float().median()) if bool((fs >= 0).any()) else float('nan'):.0f}", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
