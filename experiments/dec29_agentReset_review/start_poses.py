"""Put pick_chain.py's bank states (and the home pose over the same flat sheet) into the simulation on one 17 cm strips sheet and save the body
poses for render_starts.py. No policy, nothing is trained. -> results/start_poses/{t2b,b2t,l2r,r2l}_{1..6}.pkl"""
import argparse, json, pickle, sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/strips_diag_keypoint.yaml")
parser.add_argument("--gestures", action="store_true", help="results/gestures.json instead: every finger grouping, top to bottom, ~40 deg -> results/gestures/")
parser.add_argument("--set_angles", action="store_true", help="results/chain_set_used.json instead (pick_set_angle.py): typical states, lifted ones set at 15 / 40 / 70 deg -> results/start_poses_set/")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene  # noqa: E402
from isaacsimenvs.tasks.cloth.mdp.reset_bank import BankStates  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
USE = dict(t2b="index+middle+ring|thumb|", b2t="thumb|index+middle+ring|", l2r="index+middle|thumb|", r2l="index+middle+ring|thumb|")


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    chain = json.loads((HERE / "results/chain.json").read_text())
    raw = torch.load(env_cfg.reset.bank.path, weights_only=False)
    cells = [(d, c, chain[d][lab][max(c - 2, 0)]) for d, lab in USE.items() for c in range(1, 7)]      # column 1 (home): the flat sheet of column 2
    if args.set_angles:
        chosen = json.loads((HERE / "results/chain_set_used.json").read_text())
        USE.update({d: v["label"] for d, v in chosen.items()})
        cells = [(d, c, v["rows"][max(c - 2, 0)]) for d, v in chosen.items() for c in range(1, 7)]
    if args.gestures:
        chosen = json.loads((HERE / "results/gestures.json").read_text())
        USE.update({name: g["label"] for name, g in chosen.items()})
        cells = [(name, 5, g["row"]) for name, g in chosen.items()]
    env_cfg.scene.num_envs = len(cells)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    bank, dev = inner.reset_bank, inner.device
    rows = torch.tensor([r for _d, _c, r in cells])
    pick = lambda k: raw[k][rows].to(dev).clone()  # noqa: E731
    states = BankStates(torch.arange(len(cells), device=dev), pick("joint_pos"), pick("joint_targets"), pick("sheet_root"), pick("hinge_pos"))
    home = torch.tensor([c == 1 for _d, c, _r in cells], device=dev)
    states.joint_pos[home] = states.joint_targets[home] = inner.robot.data.default_joint_pos[home]
    bank.family[:] = 1

    def draw(env_ids):
        assert env_ids.numel() == len(cells), "an episode ended"
        return states

    bank.draw = draw
    env.reset()
    layout, n_arm = inner.controller.layout, len(inner.controller.layout.arm_joint_ids)
    target = inner.controller.prev_targets
    lab = torch.zeros_like(target)                                            # arm: no velocity; hand: the target it has
    lab[:, n_arm:] = 2.0 * (target[:, n_arm:] - layout.hand_lower) / (layout.hand_upper - layout.hand_lower) - 1.0
    env.step(lab[:, layout.perm_lab_to_canon].clamp(-1.0, 1.0))
    scene, org, active = PhysxScene(inner), inner.scene.env_origins.cpu().numpy(), inner.backend.pool.active.cpu().numpy()
    angle, side = torch.rad2deg(inner.backend.crease_angle()).cpu(), inner.task.sheet_size().cpu()
    pts, geo = inner._step_state[1].points_w, inner.task.geometry
    travel = (pts[:, geo.stationary_idx, :2].mean(1) - pts[:, geo.moving_idx, :2].mean(1)).cpu().numpy()
    force = inner.task.finger_force_vector.norm(dim=-1).cpu()
    out = HERE / ("results/gestures" if args.gestures else "results/start_poses_set" if args.set_angles else "results/start_poses")
    out.mkdir(parents=True, exist_ok=True)
    for w, (d, c, r) in enumerate(cells):
        frame = {}
        for k, (asset, root, inst, _b) in enumerate(scene.assets):
            if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in inst:
                continue
            p = torch.cat([asset.data.body_pos_w[inst[w]], asset.data.body_quat_w[inst[w]]], dim=-1).cpu().numpy()
            p[:, :3] -= org[w]
            frame[k] = p
        shapes = [s for s in scene.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(f"FoldPool{int(active[w])}/")]
        print(f"[start] {d}_{c} {'home' if c == 1 else USE[d]} bank row {r} stored angle {float(raw['angle'][r]):.1f} now {float(angle[w]):.1f} deg, side {100 * float(side[w]):.1f} "
              f"(state made at {100 * float(raw['size'][r]):.1f}) cm, finger forces {[round(float(x), 2) for x in force[w]]}, centre {(pts[w].mean(0).cpu().numpy() - org[w]).round(3)}", flush=True)
        pickle.dump(dict(shapes=[(s.key, s.label, s.verts, s.faces, s.kind) for s in shapes], frame=frame, travel=travel[w]), open(out / (f"{d}.pkl" if args.gestures else f"{d}_{c}.pkl"), "wb"))
    env.close()


main()
app.close()
