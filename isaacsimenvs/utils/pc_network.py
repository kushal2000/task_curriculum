"""The rl_games actor for ``obs.mode: pointcloud``: PointNets in front of the usual SAPG LSTM actor.

The env's ``policy`` observation is ``[proprio | live (n_live x 3) | goal (n_goal x goal_dim) | mask]``
(``tasks/play/perception/pointcloud_obs.py``). ``PCA2CBuilder`` (network name ``pc_actor_critic``)
encodes it as ``[normalised proprio | PointNet(live) | PointNet(goal)]``, one PointNet per cloud
(they differ in kind: the live cloud is partial, noisy and delayed; the goal is the snapshot's (p, g)
pairs, goal_dim 6, or a clean whole surface, goal_dim 3), then runs
rl_games' own ``[.., SAPG embedding] -> LSTM -> LayerNorm -> MLP -> mu``. The critic is rl_games'
central value network on the privileged state, unchanged.

``configure_agent(agent_cfg, env_cfg)`` switches an rl_games config to it: train.py calls it, and so
does ``eval/player.py`` for a checkpoint of a point-cloud run.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["PointNet", "register_network", "configure_agent", "patch_gradient_step"]


def _mlp(sizes) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*layers)


class PointNet(nn.Module):
    """Per-point MLP -> masked max-pool -> linear + LayerNorm. An env with no valid point gets a zero feature."""

    def __init__(self, point_dim: int, widths=(32, 64, 128), out_dim: int = 64, compile: bool = False) -> None:
        super().__init__()
        self.point_mlp = _mlp((point_dim, *widths))
        self.out = nn.Sequential(nn.Linear(widths[-1], out_dim), nn.LayerNorm(out_dim))
        # ``compile`` fuses the per-point MLP's elementwise work (memory-bound eager): ~1.5x faster
        # training. The pool is ``max(dim).values``, not ``amax``: torch 2.7's compiled amax backward is
        # non-finite under fp16 autocast.
        self._pooled_fn = torch.compile(self._pooled) if compile else self._pooled

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_mlp(x).max(dim=1).values

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # An invalid slot is given a valid point of the same cloud: a duplicate does not change the
        # max-pool, and the (B, M, 3) input is far cheaper to mask than the (B, M, W) features.
        first = mask.to(torch.uint8).argmax(dim=1)
        fill = points[torch.arange(points.shape[0], device=points.device), first].unsqueeze(1)
        x = torch.where(mask.unsqueeze(-1), points, fill)
        # The (B, M, W) activations are the whole memory cost: run ~2M points at a time, and with
        # gradients checkpoint each chunk (only its pooled output is kept).
        chunk = max(1, (1 << 21) // max(int(x.shape[1]), 1))
        if x.shape[0] <= chunk:
            f = self._pooled_fn(x)
        elif torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            f = torch.cat([checkpoint(self._pooled_fn, c, use_reentrant=False) for c in x.split(chunk)])
        else:
            f = torch.cat([self._pooled_fn(c) for c in x.split(chunk)])
        f = torch.where(mask.any(dim=1, keepdim=True), f, torch.zeros_like(f))
        return self.out(f)


def register_network() -> None:
    """Register ``pc_actor_critic`` with rl_games' model builder (idempotent)."""
    from rl_games.algos_torch import model_builder
    from rl_games.algos_torch.network_builder import A2CBuilder
    from rl_games.algos_torch.running_mean_std import RunningMeanStd

    class PCA2CBuilder(A2CBuilder):
        class Network(A2CBuilder.Network):
            def __init__(self, params, **kwargs):
                pc = dict(params["pc"])
                n_p, n_live, n_goal, d = int(pc["n_proprio"]), int(pc["n_live"]), int(pc["n_goal"]), int(pc["point_dim"])
                gd = int(pc.get("goal_dim", d))
                m, feat_one = n_live + n_goal, int(pc["feat_dim"])
                full = n_p + n_live * d + n_goal * gd + m
                if int(kwargs["coef_id_idx"]) != full:
                    raise ValueError(f"obs has {kwargs['coef_id_idx']} columns, the point-cloud layout needs {full}")
                kwargs = dict(kwargs)
                kwargs["coef_id_idx"] = n_p + 2 * feat_one           # the encoded obs: [proprio | f_live | f_goal | coef id]
                kwargs["input_shape"] = (n_p + 2 * feat_one + 1,)
                super().__init__(params, **kwargs)
                self.n_proprio, self.n_live, self.n_goal, self.n_pts, self.point_dim, self.goal_dim = n_p, n_live, n_goal, m, d, gd
                widths = tuple(int(w) for w in pc["widths"])
                comp = bool(pc.get("compile", False))
                self.pointnet = PointNet(d, widths=widths, out_dim=feat_one, compile=comp)
                self.goal_pointnet = PointNet(gd, widths=widths, out_dim=feat_one, compile=comp)
                self.proprio_rms = RunningMeanStd((n_p,))

            def forward(self, obs_dict):
                obs = obs_dict["obs"]
                n_p, m, d, gd, k, g = self.n_proprio, self.n_pts, self.point_dim, self.goal_dim, self.n_live, self.n_goal
                proprio = self.proprio_rms(obs[:, :n_p])
                live = obs[:, n_p:n_p + k * d].reshape(-1, k, d)
                end = n_p + k * d + g * gd
                goal = obs[:, n_p + k * d:end].reshape(-1, g, gd)
                mask = obs[:, end:end + m] > 0.5
                with torch.autocast("cuda", dtype=torch.float16, enabled=obs.is_cuda):
                    feat = torch.cat((self.pointnet(live, mask[:, :k]), self.goal_pointnet(goal, mask[:, k:])), dim=1)
                encoded = dict(obs_dict)
                encoded["obs"] = torch.cat((proprio, feat.to(proprio.dtype), obs[:, end + m:]), dim=1)
                return super().forward(encoded)

        def build(self, name, **kwargs):
            return PCA2CBuilder.Network(self.params, **kwargs)

    model_builder.register_network("pc_actor_critic", lambda **kwargs: PCA2CBuilder())


def configure_agent(agent_cfg: dict, env_cfg) -> dict | None:
    """For ``env_cfg.obs.mode == "pointcloud"``: switch ``agent_cfg`` (the rl_games config, its
    ``params`` at the top) to ``pc_actor_critic`` with the env's layout and register the network.
    Returns the layout, or None (keypoints: ``agent_cfg`` untouched)."""
    if env_cfg.obs.mode != "pointcloud":
        return None
    from isaacsimenvs.tasks.play.perception.pointcloud_obs import pc_layout

    pc = env_cfg.obs.pointcloud
    layout = {k: v for k, v in pc_layout(env_cfg).items() if not k.endswith("_fields")}
    register_network()
    net = agent_cfg["params"]["network"]
    net["name"] = "pc_actor_critic"
    net["pc"] = {**layout, "widths": [int(w) for w in pc.pointnet_widths], "feat_dim": int(pc.pointnet_feat_dim),
                 "compile": bool(pc.compile_pointnet)}
    # The network normalises the proprio part itself; points and mask are not normalised.
    agent_cfg["params"]["config"]["normalize_input"] = False
    return layout


def patch_gradient_step() -> None:
    """rl_games' SAPG returns every minibatch's flat gradient from the optimizer step and keeps a host
    copy of it for one TensorBoard scalar: seconds and ~10 GB of RAM per epoch with many minibatches.
    Here the step returns one element instead (a single-rank run skips the all-reduce). The gradients,
    clipping and optimizer step are unchanged; only that scalar loses its meaning."""
    from rl_games.common.a2c_common import A2CBase

    original = A2CBase.trancate_gradients_and_step
    if getattr(original, "_pc_patched", False):
        return

    def step(self):
        if self.multi_gpu and int(getattr(self, "world_size", 1)) > 1:
            return original(self)[:1]
        if self.truncate_grads:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return torch.ones(1, device=self.ppo_device)

    step._pc_patched = True
    A2CBase.trancate_gradients_and_step = step
