"""One checkpoint from fixed starts, for a paired comparison: with the same --seed two checkpoints get the same sheets, sizes and
starts, env by env. Home starts that fold top to bottom: every env's outcome (outcomes.json, also slide and largest angle) and the
whole episode, timeouts too, of the --record envs whose sheet side is nearest --side. --stills also saves the first frames of bank
starts of that direction. Episodes are in the format of experiments/dec21_progress_goal/render_episode.py.
Based on experiments/dec27_agentReset/probe_policy.py; nothing is trained."""
import argparse
import json
import pickle
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--policy_config", default="pretrained_policy/config.yaml")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--side", type=float, default=0.17)
parser.add_argument("--record", type=int, default=40)
parser.add_argument("--stills", type=int, default=0, help="bank starts per kind (flat / lifted) to save for pictures")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if not Path(args.checkpoint).is_file():
    sys.exit(f"[probe] no checkpoint at {args.checkpoint}")
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec27_agentReset"))
from fold_direction import fold_direction  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer  # noqa: E402
from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.reset.bank.home_share = 0.5
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    task, n, dev = inner.task, inner.num_envs, inner.device
    player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=args.checkpoint, num_envs=n, device=str(dev),
                              num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=0.0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    obs = env.reset()[0]["policy"]
    player.reset_rnn()
    kind = inner.reset_bank.start_kind(torch.arange(n, device=dev)).clone()          # 0 home, 1 flat, 2 lifted
    names, family = inner.reset_bank.names, inner.reset_bank.family.clone()
    side = task.sheet_size().clone()
    scene = PhysxScene(inner)
    org = inner.scene.env_origins.cpu().numpy()
    active = inner.backend.pool.active.cpu().numpy()
    moving = torch.as_tensor(task.geometry.moving_idx).cpu().numpy()
    steps = int(inner.max_episode_length)
    ended = torch.zeros(n, dtype=torch.bool, device=dev)
    folded, reason = torch.zeros_like(ended), ["timeout"] * n
    best, drift, angle_end = (torch.zeros(n, device=dev) for _ in range(3))
    length = torch.zeros(n, device=dev)
    frames, meta, chosen, stills = {}, {}, [], []

    def grab(w):
        f = {}
        for k, (asset, root, inst, _b) in enumerate(scene.assets):
            if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in inst:
                continue
            p = torch.cat([asset.data.body_pos_w[inst[w]], asset.data.body_quat_w[inst[w]]], dim=-1).cpu().numpy().astype(np.float32)
            p[:, :3] -= org[w]
            f[k] = p
        return f

    for t in range(steps):
        with torch.no_grad():
            action = player.get_action(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action.to(dev))
        obs = obs_d["policy"]
        done = (term | trunc) & ~ended
        if t == 0:
            t2b = fold_direction(task, inner._step_state[1]) == 1                     # towards 90 deg: top to bottom
            order = torch.argsort((side - args.side).abs())
            chosen = [int(w) for w in order.tolist() if bool(t2b[w]) and int(kind[w]) == 0][: args.record]
            for k in (1, 2):
                of_kind = [int(w) for w in order.tolist() if bool(t2b[w]) and int(kind[w]) == k]
                seen = set()
                for w in of_kind:                                                      # one per pose first
                    if int(family[w]) not in seen and len(seen) < args.stills:
                        seen.add(int(family[w]))
                        stills.append(w)
            pts, goal = inner._step_state[1].points_w, inner.folded_half_w()
            for w in chosen + stills:
                start = pts[w].cpu().numpy() - org[w]
                to = start.copy()
                to[moving] = goal[w].cpu().numpy() - org[w]
                meta[w], frames[w] = (start, to), []
        if bool(done.any()):
            for name, value in task.termination_reasons.items():
                if not name.startswith("shape_") and not name.startswith("fold_"):
                    for w in torch.nonzero(value & done).flatten().tolist():
                        reason[w] = name
            folded |= task.termination_reasons["fold"] & done
            player.reset_rnn(torch.nonzero(done).flatten())
        ended |= done
        live = ~ended                                                                  # (an env that ended was reset already)
        angle = torch.rad2deg(inner.backend.crease_angle())
        best = torch.where(live, torch.maximum(best, angle), best)
        angle_end = torch.where(live, angle, angle_end)
        drift = torch.where(live, task.drift, drift)
        length += live.float()
        if t % 2 == 0:
            for w in chosen + (stills if t == 0 else []):
                if bool(live[w]):
                    frames[w].append(grab(w))
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    row = lambda w: dict(env=w, side=float(side[w]), fold=bool(folded[w]), reason=reason[w], best_deg=float(best[w]),  # noqa: E731
                         end_deg=float(angle_end[w]), slide_cm=100 * float(drift[w]), steps=int(length[w]))
    rows = [row(w) for w in torch.nonzero(t2b & (kind == 0)).flatten().tolist()]
    (out / "outcomes.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, seed=args.seed, episode_steps=steps, recorded=chosen, rows=rows)))
    print(f"[paired] top to bottom from home: {len(rows)} envs, fold {np.mean([r['fold'] for r in rows]):.1%}, episode {steps} steps", flush=True)
    for w in chosen + stills:
        root = f"FoldPool{int(active[w])}/"
        shapes = [s for s in scene.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(root)]
        pickle.dump(dict(shapes=[(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], frames=frames[w], start=meta[w][0], goal=meta[w][1],
                         stride=2, shape=names[int(family[w])], kind=("home", "flat", "lifted")[int(kind[w])], **{k: v for k, v in row(w).items() if k != "reason"},
                         reason=[reason[w]]),
                    open(out / "episodes" / f"{('home', 'start_flat', 'start_lifted')[int(kind[w])]}_{w:04d}.pkl", "wb"))
    env.close()


main()
app.close()
