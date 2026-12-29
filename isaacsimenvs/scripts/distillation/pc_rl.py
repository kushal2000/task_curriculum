"""Reinforcement learning with the point-cloud student as the actor (rl_games SAPG).

Used by ``isaacsimenvs/scripts/training/train.py`` when the recipe sets ``obs.object: pointcloud``:
the env's ``policy`` observation is then the student's input, ``[proprio | points (M x D) | mask (M)]``
(``mdp/observations.py``, with the cloud's and the proprioception's DR); the ``critic`` observation
is the privileged state as for every run.

* ``PCA2CBuilder`` (network name ``pc_actor_critic``) -- the rl_games actor with the student's
  front end: proprio normaliser + PointNet, then the usual [.., SAPG embedding] -> LSTM ->
  LayerNorm -> MLP -> mu. ``network.pc.init_student`` starts it from a distilled student
  (the embedding's input weights start at zero, so every SAPG block is the student at first) and
  ``network.pc.init_sigma`` takes the exploration noise of a state-policy checkpoint
  (times ``init_sigma_scale``).
* ``student_from_rl`` -- an rl_games checkpoint of that actor as a ``StudentNet`` state dict (one
  SAPG block, embedding folded into the LSTM bias), so ``experiments/eval.sh`` runs it;
  ``write_student_env`` puts the env settings it needs next to the checkpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

from isaacsimenvs.scripts.distillation.student import legacy_env_overrides

__all__ = ["register_network", "student_from_rl", "load_student_any", "write_student_env", "patch_gradient_step",
           "patch_actor_freeze", "patch_epoch_summary", "net_args_from_layout"]

FEAT_DIM = 64


def flat_dim(n_proprio: int, num_points: int, point_dim: int) -> int:
    return int(n_proprio) + int(num_points) * int(point_dim) + int(num_points)


def write_student_env(run_dir, env: dict, layout: dict, teacher: str | None) -> None:
    """Next to the checkpoints: the env settings the actor reads through (``student.student_env``),
    for the VBD evaluation (``scripts/evaluation/eval.py``) and the viewer."""
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "student_env.json").write_text(json.dumps({"env": env, "layout": layout, "teacher": teacher}, indent=1))


def param_average() -> bool:
    """``PC_PARAM_AVERAGE=1`` (multi-node runs, ``cluster/multinode_train.sh``): every rank takes its own
    optimizer steps on its own rollouts and the ranks' networks are AVERAGED once per epoch
    (``_average_ranks``), instead of rl_games' gradient all-reduce at every minibatch. Over ethernet
    (one GPU per node) the per-minibatch all-reduce made an epoch 25-60x slower (2026-12-01)."""
    import os

    return os.environ.get("PC_PARAM_AVERAGE", "0") == "1"


def _average_ranks(agent) -> float:
    """Replace every rank's actor and central-value weights (and float buffers: the input / value
    normalisers) by their mean over the ranks. The optimizers' moments stay per rank. Returns seconds."""
    import time

    import torch.distributed as dist

    t0 = time.perf_counter()
    mods = [agent.model]
    cv = getattr(agent, "central_value_net", None)
    if getattr(agent, "has_central_value", False) and cv is not None:
        mods.append(cv.model)
    params = [p.data for m in mods for p in m.parameters()]
    buffers = [b for m in mods for b in m.buffers() if b.dtype.is_floating_point]
    # Two vectors: the weights in their own float32 (the bulk of the bytes on the wire), the
    # normalisers' statistics in float64 (rl_games keeps them so).
    for tensors, dtype in ((params, torch.float32), (buffers, torch.float64)):
        if not tensors:
            continue
        flat = torch.cat([t.reshape(-1).to("cpu", dtype) for t in tensors])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= float(agent.world_size)
        offset = 0
        for t in tensors:
            n = t.numel()
            t.copy_(flat[offset : offset + n].view_as(t).to(t.device, t.dtype))
            offset += n
    return time.perf_counter() - t0


def patch_gradient_step() -> None:
    """rl_games' SAPG returns every minibatch's flat gradient from the optimizer step and keeps a
    host copy of it (and of a zero vector the same size) for one TensorBoard scalar: a few seconds
    and ~10 GB of RAM per epoch with 128 minibatches. Here the step returns one element instead, and
    a single-rank ``--distributed`` run skips the all-reduce (its sum is the gradient itself). The
    gradients, clipping and optimizer step are unchanged; only that scalar loses its meaning."""
    from rl_games.common.a2c_common import A2CBase

    original = A2CBase.trancate_gradients_and_step
    if getattr(original, "_pc_patched", False):
        return

    def step(self):
        if self.multi_gpu and int(getattr(self, "world_size", 1)) > 1 and not param_average():
            return original(self)[:1]
        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return torch.ones(1, device=self.ppo_device)

    step._pc_patched = True
    A2CBase.trancate_gradients_and_step = step


def patch_actor_freeze(epochs: int) -> None:
    """Critic warm-up for a finetune from a distilled actor: for the first ``epochs`` epochs the actor's
    optimizer step is skipped (its gradients computed and dropped: the policy stays the student) while
    the central value network trains as usual; its learning rate is held at the configured one (the
    adaptive schedule would raise it every minibatch on the zero KL). Without it the first PPO update,
    with a fresh critic's advantages, moved a DAgger student by KL 67 at lr 1e-4 (2026-11-23).
    Call after ``patch_gradient_step``."""
    from rl_games.common.a2c_common import A2CBase

    n = int(epochs)
    if n <= 0 or getattr(A2CBase.trancate_gradients_and_step, "_freeze_patched", False):
        return
    step0, update_lr0 = A2CBase.trancate_gradients_and_step, A2CBase.update_lr

    def frozen(self) -> bool:
        if not hasattr(self, "_freeze_lr0"):
            self._freeze_lr0 = float(self.last_lr)
            print(f"[pc_rl] actor frozen for {n} epochs (critic warm-up), lr held at {self._freeze_lr0:g}", flush=True)
        return int(self.epoch_num) <= n

    def step(self):
        if frozen(self):
            self.optimizer.zero_grad(set_to_none=True)
            return torch.ones(1, device=self.ppo_device)
        return step0(self)

    def update_lr(self, lr):
        if frozen(self):
            self.last_lr = self._freeze_lr0
            lr = self._freeze_lr0
        return update_lr0(self, lr)

    step._pc_patched = getattr(step0, "_pc_patched", False)
    step._freeze_patched = True
    A2CBase.trancate_gradients_and_step = step
    A2CBase.update_lr = update_lr


def patch_epoch_summary() -> None:
    """One stdout line per epoch: the actor's mean KL and loss and the central value network's loss
    (``[pc_rl] epoch ...``). Tensorboard holds them too, but flushes only every 120 s: a short run (a
    smoke test) ends with an empty event file."""
    from rl_games.common.a2c_common import A2CBase, ContinuousA2CBase

    if getattr(ContinuousA2CBase.train_epoch, "_summary_patched", False):
        return
    train_epoch0, train_cv0 = ContinuousA2CBase.train_epoch, A2CBase.train_central_value

    def train_central_value(self):
        self._last_cval_loss = train_cv0(self)
        return self._last_cval_loss

    if param_average():
        # rl_games gathers EVERY rank's full state (weights, optimizer, buffers) on rank 0 after every
        # epoch, for the checkpoint; torch pads each rank's pickle to the largest one, so even an empty
        # state costs a full-size transfer (~7 s per epoch over ethernet with 4 ranks). With averaged
        # ranks the weights are rank 0's: no gather, the other ranks' entries are empty (their
        # optimizer moments are not saved).
        import types

        from rl_games.common import a2c_common

        real = a2c_common.dist

        def gather_object(obj, object_gather_list=None, dst=0, group=None):
            if object_gather_list is not None:
                object_gather_list[:] = [obj] + [{} for _ in range(len(object_gather_list) - 1)]

        shim = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
        shim.gather_object = gather_object
        a2c_common.dist = shim

    def train_epoch(self):
        averaging = param_average() and self.multi_gpu and int(getattr(self, "world_size", 1)) > 1
        cv = getattr(self, "central_value_net", None)
        if averaging and cv is not None and cv.multi_gpu:
            cv.multi_gpu = False  # its own steps too: no gradient all-reduce per minibatch
            print(f"[pc_rl] rank {self.global_rank}/{self.world_size}: local optimizer steps, networks averaged once per epoch", flush=True)
        out = train_epoch0(self)
        if averaging:
            sync_s = _average_ranks(self)
            if self.global_rank == 0:
                print(f"[pc_rl] ranks averaged in {sync_s:.2f} s", flush=True)
        if isinstance(out, tuple) and len(out) >= 9:
            a_losses, kls = out[4], out[8]
            mean = lambda xs: float(torch.stack([torch.as_tensor(x, dtype=torch.float32).mean() for x in xs]).mean()) if xs else float("nan")  # noqa: E731
            cval = getattr(self, "_last_cval_loss", None)
            print(f"[pc_rl] epoch {int(self.epoch_num)} kl {mean(kls):.5f} a_loss {mean(a_losses):.5f} "
                  f"cval_loss {float(cval) if cval is not None else float('nan'):.5f} lr {float(self.last_lr):.3g}", flush=True)
        return out

    train_epoch._summary_patched = True
    ContinuousA2CBase.train_epoch = train_epoch
    A2CBase.train_central_value = train_central_value


def register_network() -> None:
    from rl_games.algos_torch import model_builder
    from rl_games.algos_torch.network_builder import A2CBuilder
    from rl_games.algos_torch.running_mean_std import RunningMeanStd

    from isaacsimenvs.scripts.distillation.student import PointNet

    class PCA2CBuilder(A2CBuilder):
        class Network(A2CBuilder.Network):
            def __init__(self, params, **kwargs):
                pc = dict(params["pc"])
                self_np, self_m, self_d = int(pc["n_proprio"]), int(pc["num_points"]), int(pc["point_dim"])
                feat_one = int(pc.get("feat_dim", FEAT_DIM))
                # ``n_live``: the cloud is two clouds (live | goal), each with its own PointNet
                # (student.SplitStudentNet); the encoded feature is then [f_live | f_goal].
                n_live = int(pc["n_live"]) if pc.get("split_goal") else 0
                feat = 2 * feat_one if n_live else feat_one
                full = flat_dim(self_np, self_m, self_d)
                if int(kwargs["coef_id_idx"]) != full:
                    raise ValueError(f"obs has {kwargs['coef_id_idx']} columns, the point-cloud layout needs {full}")
                kwargs = dict(kwargs)
                kwargs["coef_id_idx"] = self_np + feat            # the encoded obs: [proprio | feature | coef id]
                kwargs["input_shape"] = (self_np + feat + 1,)
                super().__init__(params, **kwargs)
                self.n_proprio, self.n_pts, self.point_dim, self.feat_dim = self_np, self_m, self_d, feat
                self.n_live = n_live
                widths = tuple(int(w) for w in pc.get("widths", (64, 128, 256)))
                comp = bool(pc.get("compile", False))
                self.pointnet = PointNet(self_d, widths=widths, out_dim=feat_one, compile=comp)
                self.goal_pointnet = PointNet(self_d, widths=widths, out_dim=feat_one, compile=comp) if n_live else None
                self.proprio_rms = RunningMeanStd((self_np,))
                self.freeze_norm = bool(pc.get("freeze_norm", False))
                if pc.get("init_student"):
                    self._init_from_student(str(pc["init_student"]))
                if pc.get("init_sigma"):
                    ckpt = torch.load(str(pc["init_sigma"]), map_location="cpu", weights_only=False)
                    ckpt = ckpt[0] if 0 in ckpt else ckpt
                    with torch.no_grad():
                        scale = float(pc.get("init_sigma_scale", 1.0))
                        self.sigma.copy_(ckpt["model"]["a2c_network.sigma"].float() + math.log(scale))  # a log std
                    print(f"[pc_rl] sigma <- {scale:g} x {pc['init_sigma']}", flush=True)

            def _init_from_student(self, path: str) -> None:
                state = load_student_any(path)["model"]
                with torch.no_grad():
                    self.proprio_rms.running_mean.copy_(state["mean"].double())
                    self.proprio_rms.running_var.copy_(state["var"].double())
                    self.proprio_rms.count.fill_(1e8)             # a settled normaliser, not a fresh one
                    k = self.n_proprio + self.feat_dim
                    w = self.rnn.rnn.weight_ih_l0
                    w[:, :k].copy_(state["rnn.weight_ih_l0"])
                    w[:, k:].zero_()
                    self.rnn.rnn.bias_ih_l0.copy_(state["rnn.bias_ih_l0"])
                    self.rnn.rnn.weight_hh_l0.copy_(state["rnn.weight_hh_l0"])
                    self.rnn.rnn.bias_hh_l0.copy_(state["rnn.bias_hh_l0"])
                    self.layer_norm.load_state_dict({k2[len("layer_norm."):]: v for k2, v in state.items() if k2.startswith("layer_norm.")})
                    self.actor_mlp.load_state_dict({k2[len("actor_mlp."):]: v for k2, v in state.items() if k2.startswith("actor_mlp.")})
                    self.mu.load_state_dict({k2[len("mu."):]: v for k2, v in state.items() if k2.startswith("mu.")})
                    self.pointnet.load_state_dict({k2[len("pointnet."):]: v for k2, v in state.items() if k2.startswith("pointnet.")})
                    if self.goal_pointnet is not None:
                        self.goal_pointnet.load_state_dict(
                            {k2[len("goal_pointnet."):]: v for k2, v in state.items() if k2.startswith("goal_pointnet.")})
                print(f"[pc_rl] actor <- student {path}", flush=True)

            def forward(self, obs_dict):
                obs = obs_dict["obs"]
                n_p, m, d = self.n_proprio, self.n_pts, self.point_dim
                proprio = obs[:, :n_p]
                points = obs[:, n_p:n_p + m * d].reshape(-1, m, d)
                mask = obs[:, n_p + m * d:n_p + m * d + m] > 0.5
                if self.freeze_norm:
                    self.proprio_rms.eval()
                proprio = self.proprio_rms(proprio)
                # Half precision for the per-point MLP in the rollout too (training already runs
                # under autocast, and so do the evaluations).
                with torch.autocast("cuda", dtype=torch.float16, enabled=obs.is_cuda):
                    if self.n_live:
                        k = self.n_live
                        feat = torch.cat((self.pointnet(points[:, :k], mask[:, :k]),
                                          self.goal_pointnet(points[:, k:], mask[:, k:])), dim=1)
                    else:
                        feat = self.pointnet(points, mask)
                feat = feat.to(proprio.dtype)
                encoded = dict(obs_dict)
                encoded["obs"] = torch.cat((proprio, feat, obs[:, n_p + m * d + m:]), dim=1)
                return super().forward(encoded)

        def build(self, name, **kwargs):
            return PCA2CBuilder.Network(self.params, **kwargs)

    model_builder.register_network("pc_actor_critic", lambda **kwargs: PCA2CBuilder())


def student_from_rl(model_state: dict, block: int = -1) -> dict:
    """A ``StudentNet`` state dict from an rl_games ``pc_actor_critic`` model state (the SAPG
    ``block``'s embedding folded into the LSTM input bias). The auxiliary head is not there."""
    pre = "a2c_network."
    emb = model_state[pre + "extra_params"][block].float()
    w = model_state[pre + "rnn.rnn.weight_ih_l0"].float()
    k = w.shape[1] - emb.shape[0]
    out = {
        "mean": model_state[pre + "proprio_rms.running_mean"].float(),
        "var": model_state[pre + "proprio_rms.running_var"].float(),
        "rnn.weight_ih_l0": w[:, :k].clone(),
        "rnn.bias_ih_l0": model_state[pre + "rnn.rnn.bias_ih_l0"].float() + w[:, k:] @ emb,
        "rnn.weight_hh_l0": model_state[pre + "rnn.rnn.weight_hh_l0"].float(),
        "rnn.bias_hh_l0": model_state[pre + "rnn.rnn.bias_hh_l0"].float(),
    }
    for key, value in model_state.items():
        name = key[len(pre):] if key.startswith(pre) else ""
        if name.startswith(("layer_norm.", "actor_mlp.", "mu.", "pointnet.", "goal_pointnet.")):
            out[name] = value.float()
    return out


def net_args_from_layout(layout: dict) -> dict:
    """The ``StudentNet`` / ``SplitStudentNet`` arguments of the actor ``pointcloud_layout`` describes
    (empty for the default network: one PointNet of widths 64-128-256)."""
    out = {}
    if layout.get("widths"):
        out["widths"] = [int(w) for w in layout["widths"]]
    if layout.get("split_goal"):
        out["n_live"] = int(layout["n_live"])
    return out


def load_student_any(path: str) -> dict:
    """A student checkpoint ``{model, env, net_args, ...}`` from either a ``distill_pc`` file or an
    rl_games checkpoint of the point-cloud actor (``student_env.json`` in its run directory). ``env``:
    the env settings it was trained with (``student.student_env``'s format); students saved before
    2026-11-19 carry ``pc_args`` instead (``student.legacy_env_overrides`` translates)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "env" in ckpt:
        return ckpt
    if "pc_args" in ckpt:
        return {**ckpt, "env": legacy_env_overrides(ckpt["pc_args"])}
    ckpt = ckpt[0] if 0 in ckpt else ckpt
    if "a2c_network.pointnet.out.0.weight" not in ckpt.get("model", {}):
        raise ValueError(f"{path} is neither a distilled student nor a point-cloud RL checkpoint")
    for folder in Path(path).resolve().parents[:3]:
        for name in ("student_env.json", "pc_args.json"):
            side = folder / name
            if side.exists():
                meta = json.loads(side.read_text())
                env = meta["env"] if "env" in meta else legacy_env_overrides(meta["pc_args"])
                return {"model": student_from_rl(ckpt["model"]), "env": env, "net_args": net_args_from_layout(meta.get("layout", {})),
                        "iter": ckpt.get("epoch"), "teacher": meta.get("teacher"), "from_rl": True}
    raise FileNotFoundError(f"no student_env.json (or pc_args.json) next to {path}")
