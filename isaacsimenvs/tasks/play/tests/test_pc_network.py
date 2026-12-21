"""The point-cloud actor: the layout the env gives, and the rl_games network built on it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from isaacsimenvs.tasks.play.perception.pointcloud_obs import OBJECT_FIELDS, pc_layout
from isaacsimenvs.tasks.play.perception.config import PointCloudCfg
from isaacsimenvs.utils.pc_network import PointNet

REPO = Path(__file__).resolve().parents[4]


def _cfg():
    """The obs section of cfg/task/Play.yaml in point-cloud mode (PlayEnvCfg itself needs Kit)."""
    obs = yaml.safe_load((REPO / "isaacsimenvs/cfg/task/Play.yaml").read_text())["obs"]
    return SimpleNamespace(obs=SimpleNamespace(mode="pointcloud", obs_list=obs["obs_list"], state_list=obs["state_list"],
                                               pointcloud=PointCloudCfg()))


def test_layout():
    cfg = _cfg()
    lay = pc_layout(cfg)
    assert not set(lay["proprio_fields"]) & set(OBJECT_FIELDS)
    pc = cfg.obs.pointcloud
    m = pc.n_points + pc.n_goal
    assert lay["policy_dim"] == lay["n_proprio"] + 4 * m
    assert "keypoints_rel_goal" not in lay["critic_fields"]


def test_pointnet_ignores_masked_slots_and_order():
    torch.manual_seed(0)
    net = PointNet(3, widths=(16, 32), out_dim=8)
    pts = torch.randn(4, 10, 3)
    mask = torch.ones(4, 10, dtype=torch.bool)
    mask[:, 6:] = False
    garbage = pts.clone()
    garbage[:, 6:] = 100.0
    a = net(pts, mask)
    assert torch.allclose(a, net(garbage, mask))                 # what sits in a masked slot does not matter
    assert torch.allclose(a, net(pts[:, torch.randperm(6).tolist() + list(range(6, 10))], mask), atol=1e-6)
    none = net(pts, torch.zeros_like(mask))                      # no point: the zero feature
    assert torch.allclose(none, net.out(torch.zeros(4, 32)))


def test_rl_games_network_builds():
    """configure_agent switches PlaySAPG.yaml to pc_actor_critic, and rl_games builds it with the
    build config its SAPG agent passes (a2c_continuous.py)."""
    from rl_games.algos_torch import model_builder

    from isaacsimenvs.utils.pc_network import configure_agent

    agent = yaml.safe_load((REPO / "isaacsimenvs/cfg/train/PlaySAPG.yaml").read_text())
    cfg = _cfg()
    cfg.obs.pointcloud.compile_pointnet = False
    lay = configure_agent(agent, cfg)
    assert agent["params"]["network"]["name"] == "pc_actor_critic"
    assert agent["params"]["config"]["normalize_input"] is False
    model = model_builder.ModelBuilder().load(agent["params"])
    n_obs = lay["policy_dim"]
    built = model.build({"actions_num": 27, "input_shape": (n_obs,), "num_seqs": 6, "value_size": 1,
                         "normalize_value": False, "normalize_input": False, "type": "extra_param",
                         "coef_ids": torch.linspace(50.0, 0.0, 6), "coef_id_idx": n_obs})
    net = built.a2c_network
    assert isinstance(net.pointnet, PointNet) and isinstance(net.goal_pointnet, PointNet)
    # The LSTM reads [proprio | f_live | f_goal | SAPG embedding], not the raw cloud.
    feat = cfg.obs.pointcloud.pointnet_feat_dim
    assert net.rnn.rnn.weight_ih_l0.shape[1] == lay["n_proprio"] + 2 * feat + net.extra_params.shape[1]
