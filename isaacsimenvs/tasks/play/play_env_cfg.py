"""The Play env config: ``cfg/task/Play.yaml``, as the object Isaac Lab's ``DirectRLEnv`` takes.

Every setting lives in the YAML. Here it becomes a ``PlayEnvCfg``: the keys Isaac Lab knows (``sim``,
``scene``, ``viewer``, ``decimation``, ...) go into Isaac Lab's own config classes, and the task's
sections (``assets``, ``obs``, ``action``, ``reward``, ``reset``, ``termination``,
``domain_randomization``) into plain attribute sections, so ``cfg.reward.keypoint_scale`` reads the
YAML's value. The robot comes from the task id.
"""

from __future__ import annotations

import copy
from typing import Any

import yaml
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from .task_yaml import TASK_YAML, Section, as_value

__all__ = ["TASK_YAML", "PlayEnvCfg", "Section", "left_cfg", "load_cfg", "make_cfg", "right_cfg"]


@configclass
class PlayEnvCfg(DirectRLEnvCfg):
    """Isaac Lab's env config plus Play.yaml's sections (set by ``make_cfg``)."""

    robot: str = ""
    """One of robots.ROBOTS, from the task id."""
    observation_space: int = 0
    state_space: int = 0
    """Computed by PlayEnv from the observation layout."""


def make_cfg(env: dict[str, Any], robot: str | None = None) -> PlayEnvCfg:
    """A ``PlayEnvCfg`` from an ``env`` mapping (Play.yaml's, or a saved run's ``env`` config)."""
    env = copy.deepcopy(env)
    cfg = PlayEnvCfg()
    cfg.sim, cfg.viewer = SimulationCfg(), ViewerCfg()
    cfg.scene = InteractiveSceneCfg(**env.pop("scene"))
    for key, value in env.items():
        if isinstance(value, dict) and key in ("sim", "viewer"):
            getattr(cfg, key).from_dict(value)   # Isaac Lab's: type-checked, callables restored
        else:
            setattr(cfg, key, as_value(value))   # a task section, or a plain field
    if robot is not None:
        cfg.robot = robot
    return cfg


def load_cfg(robot: str) -> PlayEnvCfg:
    """Play.yaml for ``robot``."""
    return make_cfg(yaml.safe_load(TASK_YAML.read_text()), robot)


def left_cfg() -> PlayEnvCfg:
    return load_cfg("flexiv_left_wuji")


def right_cfg() -> PlayEnvCfg:
    return load_cfg("flexiv_right_wuji")
