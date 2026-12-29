"""Do the reset bank's states hold when the training restores them? Every env resets as the training does, then holds its own
joint targets (no policy; the action's delay and noise as in training). Per kind of start: the share whose moving half is
pinched (task.pinched), touched, the crease angle and the episodes that end, over --steps policy steps. Also the approach
targets of the flat states, and a few recorded starts for render_episode.py (the approach targets as small balls).

    cluster/submit.sh --time=00:30:00 --job-name=start_hold experiments/dec27_agentReset/run_start_hold.sh <strips|diag> <fixed|free> <out dir>
"""

import argparse
import json
import pickle
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/strips_diag_keypoint.yaml")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--steps", type=int, default=90)
parser.add_argument("--record", type=int, default=3)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
import sys  # noqa: E402

sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

BALL = 0.004 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
BALL_FACES = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    env.reset()
    task, bank, layout, n, dev = inner.task, inner.reset_bank, inner.controller.layout, inner.num_envs, inner.device
    kind = bank.start_kind(torch.arange(n, device=dev))
    names = ("home", "flat", "lifted")
    n_arm = len(layout.arm_joint_ids)
    tgt = inner.controller.prev_targets
    lab = torch.zeros_like(tgt)                                              # arm: no velocity; hand: the target it has
    lab[:, n_arm:] = 2.0 * (tgt[:, n_arm:] - layout.hand_lower) / (layout.hand_upper - layout.hand_lower) - 1.0
    action = lab[:, layout.perm_lab_to_canon].clamp(-1.0, 1.0)
    ended = torch.zeros(n, dtype=torch.bool, device=dev)
    scene, org = PhysxScene(inner), inner.scene.env_origins.cpu().numpy()
    active = inner.backend.pool.active.cpu().numpy()
    chosen = [int(w) for k in range(3) for w in torch.nonzero(kind == k).flatten()[: args.record]]
    frames, start, goal, marks = {w: [] for w in chosen}, {}, {}, {}
    curve, why = [], {}
    for t in range(args.steps):
        _, _, term, trunc, _ = env.step(action)
        done = term | trunc
        live = ~ended & ~done
        view = inner._step_state[1]
        force = task.finger_force_vector.norm(dim=-1)
        angle = torch.rad2deg(inner.backend.crease_angle())
        pinched = task.pinched()
        row = {"t": t}
        for k, nm in enumerate(names):
            on = (kind == k) & live
            m = max(int(on.sum()), 1)
            row[nm] = dict(live=int(on.sum()) / max(int((kind == k).sum()), 1), pinched=float(pinched[on].sum()) / m,
                           touched=float((force[on] > 0.1).any(-1).sum()) / m, thumb=float((force[on][:, task.thumb] > 0.1).sum()) / m,
                           force=float(force[on].max(-1).values.median()) if int(on.sum()) else 0.0,
                           angle=[float(q) for q in torch.quantile(angle[on], torch.tensor([.1, .5, .9], device=dev))] if int(on.sum()) else None)
        curve.append(row)
        if t == 0:
            target = task.approach_targets(view)
            far, near = (view.keypoints_w[:, 2:4].mean(1) - task.env_origins), (view.keypoints_w[:, 0:2].mean(1) - task.env_origins)
            flat = kind == 1
            beyond = ((target[:, 0] if task.thumb != 0 else target[:, 1]) - far)[flat]
            half = (far - near)[flat]
            thumb = (target[:, min(task.thumb, target.shape[1] - 1)] - far)[flat]
            along = (beyond[:, :2] * half[:, :2]).sum(-1) / half[:, :2].norm(dim=-1)
            tips = task.fingertip_pads_w(inner._step_state[0])[flat] - task.env_origins[flat].unsqueeze(1)
            gap = (tips - target[flat]).norm(dim=-1).median(0).values
            print(f"[targets] flat starts: fingers' target beyond the far edge {along.median():.4f} m (sideways {(beyond[:, :2].norm(dim=-1)**2 - along**2).clamp(min=0).sqrt().max():.4f}), "
                  f"height over the edge {beyond[:, 2].median():.4f} m, thumb's to the edge {thumb.norm(dim=-1).max():.4f} m; fingertip-to-target medians {[round(float(g), 3) for g in gap]}", flush=True)
            for w in chosen:
                start[w] = view.points_w[w].cpu().numpy() - org[w]
                goal[w] = start[w].copy()
                goal[w][torch.as_tensor(task.geometry.moving_idx).cpu().numpy()] = inner.folded_half_w()[w].cpu().numpy() - org[w]
        target = task.approach_targets(view)
        for w in chosen:
            if not bool(live[w]):
                continue
            f = {}
            for k, (asset, root, inst, _b) in enumerate(scene.assets):
                if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in inst:
                    continue
                p = torch.cat([asset.data.body_pos_w[inst[w]], asset.data.body_quat_w[inst[w]]], dim=-1).cpu().numpy().astype(np.float32)
                p[:, :3] -= org[w]
                f[k] = p
            mark = np.zeros((target.shape[1], 7), np.float32)
            mark[:, :3], mark[:, 3] = target[w].cpu().numpy(), 1.0
            f["mark"] = mark
            frames[w].append(f)
        for nm, v in task.termination_reasons.items():
            if not nm.startswith("shape_"):
                for k, kn in enumerate(names):
                    why[(kn, nm)] = why.get((kn, nm), 0) + int((v & done & ~ended & (kind == k)).sum())
        still = view.points_w[:, task.geometry.stationary_idx]
        if t == 2:
            still0 = still.clone()
        if t in (29, args.steps - 1):                                        # how far the stationary half has moved since step 3
            for k, nm in enumerate(names):
                on = (kind == k) & live
                xy, z = (still - still0)[on][..., :2].norm(dim=-1).max(-1).values * 1e3, (still - still0)[on][..., 2].max(-1).values * 1e3
                q = torch.tensor([.5, .9], device=dev)
                print(f"[still] step {t + 1} {nm}: farthest point of the stationary half moved {' / '.join(f'{x:.1f}' for x in torch.quantile(xy, q).tolist())} mm, "
                      f"rose {' / '.join(f'{x:.1f}' for x in torch.quantile(z, q).tolist())} mm (median / 90 %)", flush=True)
        ended |= done
        if t in (0, 1, 2, 4, 9, 19, 29, 44, 59, args.steps - 1):
            print(f"[hold] step {t + 1:3d} " + "; ".join(
                f"{nm}: live {row[nm]['live']:.0%} pinched {row[nm]['pinched']:.0%} touched {row[nm]['touched']:.0%} thumb {row[nm]['thumb']:.0%} "
                f"force {row[nm]['force']:.2f} N angle {'-' if row[nm]['angle'] is None else ' / '.join(f'{x:.0f}' for x in row[nm]['angle'])}" for nm in names), flush=True)
    print('[ends] ' + ', '.join(f'{k} {nm} {v}' for (k, nm), v in why.items() if v) + f'; starts {[int((kind == k).sum()) for k in range(3)]}', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hold.json").write_text(json.dumps(curve))
    for w in chosen:
        if not frames[w]:
            continue
        nm = names[int(kind[w])]
        root = f"FoldPool{int(active[w])}/"
        shapes = [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in scene.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(root)]
        shapes += [(("mark", j), f"mark{j}", BALL, BALL_FACES, "thumb_target" if j == task.thumb else "finger_target", None) for j in range(frames[w][0]["mark"].shape[0])]
        with open(out / f"{nm}_{w}.pkl", "wb") as h:
            pickle.dump({"shapes": shapes, "frames": frames[w], "start": start[w], "goal": goal[w], "stride": 1,
                         "shape": bank.names[int(bank.family[w])], "kind": nm, "reason": []}, h)
    env.close()


main()
app.close()
