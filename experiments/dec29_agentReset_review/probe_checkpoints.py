"""Many checkpoints of one run on the same starts (half from home, the rest from the reset bank: on the way / lifted), 4096 envs, one episode each, at the
slide limit given on the command line. Per env: did it fold in place, did it fold at any slide (180 deg held 30 steps), largest crease angle, slide,
direction. -> <out>/ep_<epoch>.npz. Based on probe_four.py; nothing is trained."""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", required=True)
parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--policy_config", default="pretrained_policy/config.yaml")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import random  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec27_agentReset"))
from fold_direction import fold_direction  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs, env_cfg.seed, env_cfg.reset.bank.home_share = args.num_envs, args.seed, 0.5
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    task, n, dev, bank = inner.task, inner.num_envs, inner.device, inner.reset_bank
    rates = {k: getattr(bank, k).clone() for k in ("fold_rate", "recent_folds", "num_recent_folds", "num_outcomes")}
    hold_steps, limit = int(env_cfg.termination.success_steps), task.gate()[0]
    print(f"[probe] slide limit {limit} m, held {hold_steps} steps, {len(args.checkpoints)} checkpoints", flush=True)
    hold = torch.zeros(n, dtype=torch.long, device=dev)

    def is_folded(view):                                                        # task.is_folded, and the same without the slide limit
        shape_ok = task.geometry.moving_half_error(view) < task.goal_angle_tolerance()
        hold.copy_(torch.where(shape_ok & task.finger_count.enough_to_hold(), hold + 1, 0))
        return shape_ok & (task.drift < limit)

    task.is_folded = is_folded
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoints:
        epoch = int(checkpoint.split("_ep_")[-1].split(".")[0])
        player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=checkpoint, num_envs=n, device=str(dev),
                                  num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=0.0)
        for k, v in rates.items():
            getattr(bank, k).copy_(v)
        random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
        obs = env.reset(seed=args.seed)[0]["policy"]
        player.reset_rnn()
        hold.zero_()
        kind, state = bank.start_kind(torch.arange(n, device=dev)).clone(), bank.state.clone()
        ended, folded, free = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(3))
        best, slide, length = (torch.zeros(n, device=dev) for _ in range(3))
        for t in range(int(inner.max_episode_length)):
            with torch.no_grad():
                action = player.get_action(obs, deterministic=True)
            obs_d, _, term, trunc, _ = env.step(action.to(dev))
            obs = obs_d["policy"]
            free |= (hold >= hold_steps) & ~ended
            if t == 0:
                direction, start = fold_direction(task, inner._step_state[1]).clone(), inner._step_state[1].points_w.mean(1) - inner.scene.env_origins
            done = (term | trunc) & ~ended
            if bool(done.any()):
                folded |= task.termination_reasons["fold"] & done
            if bool((term | trunc).any()):
                player.reset_rnn(torch.nonzero(term | trunc).flatten())
                hold[term | trunc] = 0
            ended |= done
            live = ~ended
            best = torch.where(live, torch.maximum(best, torch.rad2deg(inner.backend.crease_angle())), best)
            slide = torch.where(live, task.drift, slide)
            length += live
        np.savez_compressed(out / f"ep_{epoch:05d}.npz", **{k: v.cpu().numpy() for k, v in dict(
            kind=kind, state=state, direction=direction, start=start, fold=folded, fold_any_slide=free, best_deg=best, slide=slide, steps=length).items()})
        rate = lambda x, k: 100 * float(x[kind == k].float().mean())  # noqa: E731
        print(f"[probe] ep {epoch}: " + ", ".join(f"{name} {int((kind == k).sum())} envs {rate(folded, k):.1f} % (any slide {rate(free, k):.1f} %)"
                                                  for k, name in enumerate(("home", "on the way", "lifted"))), flush=True)
    env.close()


main()
app.close()
