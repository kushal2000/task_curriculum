"""The point-cloud policy: proprio + a point cloud -> 27 actions. Needs torch.

Distilled students of the point-cloud fold: DAgger from the keypoint fold policy, inputs = the robot's
own fields of the observation + a labelled point cloud. The network is the training code's StudentNet
(isaacsimenvs/scripts/distillation/student.py, torch only), loaded by path through
policy_net.training_module; this file only loads a checkpoint into it and steps it one robot at a time.
rigid2deform/checks/check_pointcloud_net.py checks it against golden files the training code made. Load
it through policy_net.load_policy_net (it tells the two kinds of checkpoint apart). What goes into the
cloud and how it becomes the network's input is the task's: rigid2deform/pc_obs.py.

    proprio (P) -> (p - mean) / sqrt(var + 1e-5) -> clamp(-5, 5) -------------------+
    points (M, D), mask (M) -> PointNet -> feature (64) ------------------------------+
                                                                                     v
        concat -> LSTM(1024) -> LayerNorm -> MLP 1024, 1024, 512, 512 (ELU) -> mu (27)
        -> nan_to_num -> clamp(-1, 1) = the action                (policy.stochastic: false)
        -> nan_to_num -> + exp(logstd) * N(0, I) -> clamp(-1, 1)  (true: as training's rollouts; RL-tuned only)

A checkpoint is {model (state dict), env (the env settings it was trained with, training's
student_env: obs.pointcloud = the cloud's goal, n_points, ref_step, fk_points; the DR groups), net_args, ...};
one saved before 2026-11-19 has pc_args instead of env, converted on load by training's own
legacy_env_overrides (old goal names first / scene / shape = label / goal_fixed / goal_any). The SAPG
block embedding is already folded into rnn.bias_ih_l0. The auxiliary head (training only) may be missing
from the file (the pc_deploy_handoff copies have it stripped). net_args with n_live: training's
SplitStudentNet (the live cloud and the goal cloud, one PointNet each).

An RL-tuned one (rl_games SAPG, training's pc_rl.py pc_actor_critic: {0: {model: a2c_network.*, epoch, ...}})
is converted by training's own pc_rl.student_from_rl / net_args_from_layout (from_rl, as pc_rl.load_student_any
does); its env settings come from <checkpoint>.json beside it, a copy of the run's student_env.json
({"env": ..., "layout": ...}; a pc_args.json, {"pc_args": ...}, works too), since rl_games saves none.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .policy_net import training_module

STUDENT_PY = "isaacsimenvs/scripts/distillation/student.py"
PC_RL_PY = "isaacsimenvs/scripts/distillation/pc_rl.py"
_STUDENT_PACKAGE_NAME = "isaacsimenvs.scripts.distillation.student"   # how pc_rl.py imports student.py


@lru_cache(maxsize=None)
def _student():
    return training_module(STUDENT_PY, "_pc_student")


def _pc_rl():
    """training's pc_rl.py, loaded by path. It imports student.py by its package name, which would import
    the isaacsimenvs package (Isaac Lab): while it loads, that name is the student.py loaded by path. Its
    rl_games imports are inside the functions the conversion does not call."""
    saved = sys.modules.get(_STUDENT_PACKAGE_NAME)
    sys.modules[_STUDENT_PACKAGE_NAME] = _student()
    try:
        return training_module(PC_RL_PY, "_pc_rl")
    finally:
        if saved is None:
            sys.modules.pop(_STUDENT_PACKAGE_NAME, None)
        else:
            sys.modules[_STUDENT_PACKAGE_NAME] = saved


def is_rl_checkpoint(ckpt) -> bool:
    """An rl_games checkpoint of training's point-cloud actor (pc_rl.py), not a distilled student."""
    inner = ckpt.get(0, ckpt) if isinstance(ckpt, dict) else {}
    return isinstance(inner, dict) and "a2c_network.pointnet.out.0.weight" in inner.get("model", {})


def from_rl(ckpt: dict, path: Path) -> dict:
    """An RL-tuned checkpoint as a student's {model, env | pc_args, net_args, ...}, as training's
    pc_rl.load_student_any makes it, its env settings from <path>.json (the run's student_env.json or
    pc_args.json, copied: the deploy PC has the checkpoint without its run directory)."""
    side = Path(path).with_suffix(".json")
    if not side.exists():
        raise SystemExit(f"[policy_net] {Path(path).name} is an RL-tuned point-cloud policy (rl_games): it needs the "
                         f"env settings it was trained with, {side.name} beside it = a copy of student_env.json "
                         f"(or pc_args.json) from its training run's directory")
    meta = json.loads(side.read_text())
    if "env" not in meta and "pc_args" not in meta:
        raise SystemExit(f"[policy_net] {side}: neither env (student_env.json) nor pc_args (pc_args.json)")
    pc_rl = _pc_rl()
    inner = ckpt.get(0, ckpt)
    settings = {"env": meta["env"]} if "env" in meta else {"pc_args": meta["pc_args"]}
    sigma = inner["model"]["a2c_network.sigma"].float()   # log std: (blocks, A) for coef_cond, (A,) fixed
    return {"model": pc_rl.student_from_rl(inner["model"]), **settings,
            "net_args": pc_rl.net_args_from_layout(meta.get("layout", {})), "iter": inner.get("epoch"),
            "from_rl": True, "logstd": sigma[-1] if sigma.dim() == 2 else sigma}   # [-1]: student_from_rl's block


class PointCloudNet:
    """A loaded point-cloud policy with its LSTM memory, for policy_net.load_policy_net.

    net.act((proprio, points, mask)) -> (27,) action, once per step, in order; net.reset() forgets.
    stochastic: sample it as training's rollouts do (rl_games continuous_a2c_logstd, clip_actions 1.0):
    clamp(mu + exp(logstd) * N(0, I), -1, 1), logstd the checkpoint's (ckpt["logstd"], from_rl).
    net.cloud: the cloud the checkpoint was trained on, its env's obs.pointcloud (rigid2deform/pc_obs.py
    builds it); net.env: the whole env settings (student_env's format);
    net.n_proprio, net.point_dim: the input sizes.
    """

    kind = "pointcloud"

    def __init__(self, ckpt: dict, num_actions: int, stochastic: bool = False) -> None:
        if "env" not in ckpt and "pc_args" not in ckpt:
            raise SystemExit("[policy_net] a point-cloud checkpoint with no env / pc_args (an RL-tuned one goes "
                             "through from_rl first)")
        student = _student()
        if "env" in ckpt:
            self.env = ckpt["env"]
        else:
            try:
                self.env = student.legacy_env_overrides(ckpt["pc_args"])
            except ValueError as e:   # a cloud deleted on 2026-11-19 (not the scene cloud)
                raise SystemExit(f"[policy_net] {e}") from None
        if self.env["obs"]["object"] != "pointcloud":
            raise SystemExit(f"[policy_net] the checkpoint's obs.object is {self.env['obs']['object']}, not pointcloud")
        self.cloud = dict(self.env["obs"]["pointcloud"])
        state = ckpt["model"]
        self.n_proprio = int(state["mean"].numel())
        self.point_dim = int(state["pointnet.point_mlp.0.weight"].shape[1])
        n_out = int(state["mu.weight"].shape[0])
        if n_out != num_actions:
            raise SystemExit(f"[policy_net] the checkpoint has {n_out} actions, the robot {num_actions}")
        aux_dim = int(state["aux.2.weight"].shape[0]) if "aux.2.weight" in state else 1   # 1: unused
        net_args = dict(ckpt.get("net_args", {}))
        if "n_live" in net_args and int(net_args["n_live"]) != int(self.cloud.get("n_points", 1024)):
            raise SystemExit(f"[policy_net] a split network of {net_args['n_live']} live points, its cloud has "
                             f"{self.cloud.get('n_points')}")
        cls = student.SplitStudentNet if "n_live" in net_args else student.StudentNet   # as student_player.py
        self.model = cls(self.n_proprio, n_out, self.point_dim, aux_dim, **net_args)
        missing, unexpected = self.model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
        missing = [k for k in missing if not k.startswith("aux.")]
        if missing or unexpected:
            raise SystemExit(f"[policy_net] checkpoint vs network: missing {missing}, unexpected {unexpected}")
        self.model.eval()
        self.std = None
        if stochastic:
            if "logstd" not in ckpt:
                raise SystemExit("[policy_net] policy.stochastic=true, but a distilled student has no learned std "
                                 "(only an RL-tuned checkpoint, rl_games + <name>.json, has)")
            self.std = ckpt["logstd"].float().exp()[None]
            if self.std.shape[-1] != n_out:
                raise SystemExit(f"[policy_net] logstd of {self.std.shape[-1]} actions, the network {n_out}")
            s = self.std[0]
            print(f"[policy_net] stochastic: a = clamp(mu + std * N(0, I), -1, 1), std median arm "
                  f"{s[:7].median():.2f}, hand {s[7:].median():.2f}", flush=True)
        self.reset()

    def reset(self) -> None:
        self.state = self.model.initial_state(1, "cpu")

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        proprio, points, mask = obs
        p = torch.as_tensor(np.asarray(proprio), dtype=torch.float32)[None]
        x = torch.as_tensor(np.asarray(points), dtype=torch.float32)[None]
        m = torch.as_tensor(np.asarray(mask), dtype=torch.bool)[None]
        mu, _, self.state = self.model.step(p, x, m, self.state)
        a = torch.nan_to_num(mu, nan=0.0, posinf=1.0, neginf=-1.0)
        if self.std is not None:   # the raw mu + noise, then one clamp: rl_games' preprocess_actions
            a = a + self.std * torch.randn_like(a)
        a = a.clamp(-1.0, 1.0)
        return a[0].numpy().astype(np.float64)

    def warm_up(self) -> None:
        """One call on an all-masked cloud of the network's size (the first call is slow; a split network
        needs both of its clouds), then forget it."""
        n = int(self.cloud.get("n_points", 1024))
        if self.cloud.get("goal", "none") != "none":
            n += int(self.cloud.get("n_ref", 192))
        self.act((np.zeros(self.n_proprio, np.float32), np.zeros((n, self.point_dim), np.float32), np.zeros(n, bool)))
        self.reset()
