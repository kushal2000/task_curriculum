"""Probe a Play-family task's hand joint by joint in Isaac Sim, to check the joint mapping.

For every hand joint in canonical (policy action / observation) order, from the reset pose with
randomization off: command that one joint +0.5 rad (clipped to its upper limit) through the
policy's own action pipeline, let it settle, and record the joint angles the sim reached
(canonical order) and the palm and fingertip pad positions (env frame, plus the link7 frame).

    OMNI_KIT_ACCEPT_EULA=YES .venv_isaacsim/bin/python scripts/flexiv_wuji/check_joint_mapping.py \
        --task Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0 --headless --out left.json

compare_joint_mapping.py then checks left against right (same canonical index = mirror-image
motion of the same finger) and the sim against the deploy code's URDF forward kinematics.
"""

from __future__ import annotations

import argparse
import json
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", required=True)
parser.add_argument("--settle_steps", type=int, default=90)
parser.add_argument("--delta", type=float, default=0.5, help="rad, per probed joint")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402, F401
from isaacsimenvs.eval.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402


def _l(t):
    return [float(v) for v in t.flatten()]


@hydra_task_config_with_yaml(args_cli.task, "")
def run(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = 1
    env_cfg.assets.num_assets_per_type = 1
    disable_randomization(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg)
    inner = env.unwrapped
    spec, robot, device = inner.robot_spec, inner.robot, inner.device
    n_act = int(inner.cfg.action_space)
    perm = inner._perm_canon_to_lab  # Lab joint j <- canonical column perm[j]
    lab_names = list(robot.data.joint_names)
    canon_names = [None] * len(lab_names)
    for j, name in enumerate(lab_names):
        canon_names[int(perm[j])] = name
    hand_ids = [int(j) for j in inner._hand_joint_ids]   # a list in this env, a tensor elsewhere
    lo, hi = inner._hand_lower[0], inner._hand_upper[0]
    origin = inner.scene.env_origins[0]

    env.reset()

    def q_canon():
        q = robot.data.joint_pos[0]
        out = torch.empty_like(q)
        out[perm] = q
        return out

    def hand_action(q_hand_lab):
        a = torch.zeros((1, n_act), device=device)
        a[:, perm[hand_ids]] = 2.0 * (q_hand_lab - lo) / (hi - lo) - 1.0
        return a

    def frames():
        b = robot.data.body_state_w[0, inner._palm_body_id]
        tips = robot.data.body_state_w[0, inner._fingertip_body_ids]
        off = torch.tensor(spec.fingertip_offsets, device=device)
        tips_w = tips[:, :3] + quat_apply(tips[:, 3:7], off)
        palm = b[:3] + quat_apply(b[3:7], torch.tensor(spec.palm_center_offset, device=device))
        tips_l7 = quat_apply_inverse(b[3:7].expand(len(tips_w), 4), tips_w - b[:3])
        return {
            "link7_pos": _l(b[:3] - origin), "link7_quat_wxyz": _l(b[3:7]),
            "palm": _l(palm - origin),
            "tips": [_l(p - origin) for p in tips_w],
            "tips_link7": [_l(p) for p in tips_l7],
        }

    q0_hand = robot.data.joint_pos[0, hand_ids].clone()

    def settle(q_hand_lab):
        for _ in range(args_cli.settle_steps):
            env.step(hand_action(q_hand_lab))

    settle(q0_hand)
    base = {"q_canon": _l(q_canon()), **frames()}
    probes = []
    for k, lab_j in enumerate(hand_ids):
        target = q0_hand.clone()
        target[k] = torch.clamp(q0_hand[k] + args_cli.delta, lo[k], hi[k])
        settle(target)
        probes.append({
            "joint": lab_names[lab_j], "canon_index": int(perm[lab_j]),
            "commanded_delta": float(target[k] - q0_hand[k]),
            "q_canon": _l(q_canon()), **frames(),
        })
        settle(q0_hand)

    report = {
        "task": args_cli.task, "robot": spec.name,
        "urdf": str(inner.cfg.assets.robot_urdf),
        "joint_names_lab": lab_names, "joint_names_canonical_sim": canon_names,
        "joint_names_canonical_spec": list(spec.joint_names_canonical),
        "hand_limits_lab": [[float(a), float(b)] for a, b in zip(lo, hi)],
        "fingertip_bodies": [robot.data.body_names[i] for i in inner._fingertip_body_ids],
        "fingertip_offsets": [list(o) for o in spec.fingertip_offsets],
        "palm_center_offset": list(spec.palm_center_offset),
        "robot_root_pos_env": _l(robot.data.root_pos_w[0] - origin),
        "robot_root_quat_wxyz": _l(robot.data.root_quat_w[0]),
        "base": base, "probes": probes,
    }
    with open(args_cli.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[check_joint_mapping] wrote {args_cli.out}: {len(probes)} probes", flush=True)
    env.close()


if __name__ == "__main__":
    run()
    app.close()
