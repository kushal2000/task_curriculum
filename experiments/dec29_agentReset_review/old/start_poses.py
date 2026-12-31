"""Strips' reset-bank starts for one picture: 4 fold directions x 5 kinds of start (home, hand half way, hand at the edge, lifted by the
fingers, lifted by the thumb). Resets as the training does, holds the joint targets, and saves for every cell the --per_cell envs whose fold
is best aligned with the direction, on sheets near --side. No policy, nothing is trained."""
import argparse
import pickle
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/strips_diag_keypoint.yaml")
parser.add_argument("--num_envs", type=int, default=12288)
parser.add_argument("--side", type=float, default=0.17)
parser.add_argument("--per_cell", type=int, default=3)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

KINDS = ("home", "halfway", "edge", "fingers_under", "thumb_under")


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    env.reset()
    task, bank, layout, n, dev = inner.task, inner.reset_bank, inner.controller.layout, inner.num_envs, inner.device
    raw = torch.load(env_cfg.reset.bank.path, weights_only=False)
    row_of = {q.tobytes(): i for i, q in enumerate(raw["joint_pos"].numpy())}
    state, family = bank.state.cpu().tolist(), bank.family.cpu().tolist()
    row = [-1 if s < 0 else row_of[bank.joint_pos[s].cpu().numpy().tobytes()] for s in state]
    home_q = inner.robot.data.default_joint_pos
    off_home = (inner.robot.data.joint_pos - home_q).abs().mean(-1)
    n_arm = len(layout.arm_joint_ids)
    target = inner.controller.prev_targets
    lab = torch.zeros_like(target)                                            # arm: no velocity; hand: the target it has
    lab[:, n_arm:] = 2.0 * (target[:, n_arm:] - layout.hand_lower) / (layout.hand_upper - layout.hand_lower) - 1.0
    action = lab[:, layout.perm_lab_to_canon].clamp(-1.0, 1.0)
    env.step(action)
    pts = inner._step_state[1].points_w
    mov, sta = task.geometry.moving_idx, task.geometry.stationary_idx
    travel = (pts[:, sta, :2].mean(1) - pts[:, mov, :2].mean(1))
    deg = torch.rad2deg(torch.atan2(travel[:, 1], travel[:, 0])).cpu().numpy()
    side = task.sheet_size().cpu().numpy()
    chosen = {}
    for d in range(4):
        dev_deg = np.abs((deg - 90 * d + 180) % 360 - 180)
        for k in KINDS:
            score = []
            for w in range(n):
                if dev_deg[w] > 40:
                    continue
                name, r = bank.names[family[w]], row[w]
                stage = None if r < 0 else float(raw["stage"][r])
                under = name.split("|")[0]
                if k == "home":
                    ok = family[w] == 0
                elif k == "halfway":
                    ok = stage == -2.0 and "thumb" not in under
                elif k == "edge":
                    ok = stage == -1.0 and "thumb" not in under
                else:
                    ok = stage is not None and stage > 0 and ("thumb" in under) == (k == "thumb_under")
                if not ok:
                    continue
                s = dev_deg[w] / 10 + abs(side[w] - args.side) * 100
                if k == "home":
                    s += 20 * float(off_home[w])
                elif stage > 0:
                    s += abs(float(raw["angle"][r]) - 45) / 10
                score.append((s, w))
            chosen[d, k] = [w for _s, w in sorted(score)[: args.per_cell]]
            print(f"[cell] {90 * d:3d} deg {k:14s} candidates {len(score):4d}: " + "; ".join(
                f"env {w} off {dev_deg[w]:.0f} deg, {100 * side[w]:.0f} cm, {bank.names[family[w]]}" for w in chosen[d, k]), flush=True)
    scene, org = PhysxScene(inner), inner.scene.env_origins.cpu().numpy()
    active = inner.backend.pool.active.cpu().numpy()

    def grab(w):
        f = {}
        for k, (asset, root, inst, _b) in enumerate(scene.assets):
            if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in inst:
                continue
            p = torch.cat([asset.data.body_pos_w[inst[w]], asset.data.body_quat_w[inst[w]]], dim=-1).cpu().numpy()
            p[:, :3] -= org[w]
            f[k] = p
        return f

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = {(d, k, w): grab(w) for (d, k), envs in chosen.items() for w in envs if k != "home"}
    for _ in range(20):                                                       # a home start's sheet is dropped from ~4 cm: let it land
        env.step(action)
    frames |= {(d, k, w): grab(w) for (d, k), envs in chosen.items() for w in envs if k == "home"}
    for (d, k, w), f in frames.items():
        shapes = [s for s in scene.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(f"FoldPool{int(active[w])}/")]
        pickle.dump(dict(shapes=[(s.key, s.label, s.verts, s.faces, s.kind) for s in shapes], frame=f, points=pts[w].cpu().numpy() - org[w],
                         moving=torch.as_tensor(mov).cpu().numpy(), travel=travel[w].cpu().numpy(), family=bank.names[family[w]],
                         side=float(side[w]), deg=float(deg[w])), open(out / f"{90 * d:03d}_{k}_{chosen[d, k].index(w)}.pkl", "wb"))
    env.close()


main()
app.close()
