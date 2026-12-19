"""Play task registration.

Registers ``Isaacsimenvs-Play-Direct-v0`` (SimToolReal's Kuka iiwa14 + Sharpa) and
``Isaacsimenvs-PlayFlexivWuji-Direct-v0`` (Flexiv Rizon 4s + Wuji Hand 2) with the gymnasium
registry for the DirectRLEnv training path, ``Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0`` (that
robot with human-like joint limits), ``Isaacsimenvs-PlayFlexivSharpa-Direct-v0`` (the Rizon with
the Kuka's Sharpa), and ``Isaacsimenvs-PlaySelfCollision-Direct-v0`` (the Kuka with
robot self-collision on). Same env class; the cfg picks the robot and self-collision.

Entry points:
- ``env_cfg_entry_point``           → PlayEnvCfg (typed defaults in code)
- ``env_cfg_yaml_entry_point``      → cfg/task/Play.yaml overlay
- ``rl_games_cfg_entry_point``      → cfg/train/PlayPPO.yaml (baseline)
- ``rl_games_sapg_cfg_entry_point`` → cfg/train/PlaySAPG.yaml (default)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym

if TYPE_CHECKING:
    from .play_env import PlayEnv
    from .play_env_cfg import PlayEnvCfg

__all__ = ["PlayEnv", "PlayEnvCfg"]


def __getattr__(name: str):
    """Resolve ``PlayEnv`` / ``PlayEnvCfg`` on first access rather than at import.

    ``gym.register`` below takes *entry-point strings*, so registration never needed the classes
    imported -- but importing them here pulled ``isaaclab.envs`` into every ``import
    isaacsimenvs``, and through it the Kit-backed PhysX stack. The Newton backend runs kit-less,
    where that import chain is not merely slow but unavailable, so a process that only wants the
    task ids must be able to get them without it. Deferring also keeps ``check_registration.py``
    and the Kit-free tests from booting Isaac.
    """
    if name == "PlayEnv":
        from .play_env import PlayEnv

        return PlayEnv
    if name == "PlayEnvCfg":
        from .play_env_cfg import PlayEnvCfg

        return PlayEnvCfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_CFG_DIR = Path(__file__).resolve().parents[2] / "cfg"

gym.register(
    id="Isaacsimenvs-Play-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "Play.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

gym.register(
    id="Isaacsimenvs-PlayFlexivWuji-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayFlexivWujiEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "PlayFlexivWuji.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

# Kuka + Sharpa with robot self-collision on: SimToolReal's Isaac Gym setup, and the control for
# the Flexiv + Wuji (which has it on). Same Play.yaml; the cfg class sets the one field.
gym.register(
    id="Isaacsimenvs-PlaySelfCollision-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlaySelfCollisionEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "Play.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

# Flexiv + Wuji with human-like joint limits (flexiv_wuji.py HUMAN_LIKE_LIMITS_DEG).
gym.register(
    id="Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayFlexivWujiHumanLikeEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "PlayFlexivWujiHumanLike.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

# The same left robot on the real lab table and its foam pad (measured 2026-12-11), env spacing 2.0.
gym.register(
    id="Isaacsimenvs-PlayFlexivWujiHumanLikeRealTable-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayFlexivWujiHumanLikeEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "PlayFlexivWujiHumanLikeRealTable.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

# Flexiv + right Wuji with human-like joint limits (flexiv_wuji.py RIGHT_HUMAN_LIKE_URDF).
gym.register(
    id="Isaacsimenvs-PlayFlexivWujiRightHumanLike-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayFlexivWujiRightHumanLikeEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "PlayFlexivWujiRightHumanLike.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)

# Flexiv Rizon 4s carrying the Kuka's left Sharpa hand.
gym.register(
    id="Isaacsimenvs-PlayFlexivSharpa-Direct-v0",
    entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.play.play_env_cfg:PlayFlexivSharpaEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "PlayFlexivSharpa.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
    },
)
