"""Do the bank's states survive a reset in the TRAINING world (train/bank_keypoint.yaml: every DR on, the contact shell drawn
0-10 mm)? Every env resets as the training does (reset.bank), then the joint targets are held --steps policy steps. Per family:
episodes that ended, and of the lifted ones how many still hold the moving part up; of the flat ones how many are still flat.

    cluster/submit.sh --time=00:30:00 --job-name=bank_restore_probe experiments/dec22_reset_bank/train/run_probe.sh [--no_dr] [overrides]
"""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/bank_keypoint.yaml")
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--steps", type=int, default=45)
parser.add_argument("--no_dr", action="store_true", help="observation / action / robot DR off (the sheet's physics DR stays)")
parser.add_argument("--out", default="experiments/dec22_reset_bank/results/restore_training_world")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    if args.no_dr:
        disable_randomization(env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    bank, n = inner.reset_bank, inner.num_envs
    inner.controller.process = lambda actions, start: None            # the stored targets are held
    zero = torch.zeros(n, inner.cfg.action_space, device=inner.device)
    env.reset()
    family = bank.family.clone()
    ended = torch.zeros(n, dtype=torch.bool, device=inner.device)
    reasons = {}
    angle = []
    for k in range(args.steps):
        _, _, term, trunc, _ = env.step(zero)
        for name, value in inner.task.termination_reasons.items():
            reasons[name] = reasons.get(name, torch.zeros_like(ended)) | (value & ~ended)
        ended |= term | trunc
        angle.append(torch.rad2deg(inner.backend.crease_angle()))
    first, last = angle[1], angle[-1]
    touch = inner.backend.finger_contact_force()
    rows = []
    for f, name in enumerate(bank.names):
        on = family == f
        m = int(on.sum())
        if m == 0:
            continue
        alive = on & ~ended
        row = dict(family=name, envs=m, ended=int((on & ended).sum()), angle_first=float(first[on].median()), angle_last=float(last[alive].median()) if bool(alive.any()) else None,
                   reasons={r: int((v & on).sum()) for r, v in reasons.items() if bool((v & on).any())})
        if name.endswith("low"):
            row["good"] = int((alive & (last > 0.5) & ((last - first).abs() < 3.0)).sum())
        elif name.endswith("lifted"):
            row["good"] = int((alive & (last > 8.0) & ((last - first).abs() < 5.0)).sum())
        else:
            row["good"] = int((alive & (last < 3.0)).sum())
        rows.append(row)
        print(f"[probe] {name:42s} envs {m:5d} good {row['good'] / m:5.1%} ended {row['ended'] / m:5.1%} angle {row['angle_first']:5.1f} -> "
              f"{row['angle_last'] if row['angle_last'] is None else round(row['angle_last'], 1)} {row['reasons']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "restore.json").write_text(json.dumps(dict(no_dr=args.no_dr, steps=args.steps, rows=rows)))
    env.close()


main()
app.close()
