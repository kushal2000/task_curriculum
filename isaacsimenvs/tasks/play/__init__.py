"""Play task registration.

Registers ``Isaacsimenvs-PlayFlexivLeftWuji-Direct-v0`` and
``Isaacsimenvs-PlayFlexivRightWuji-Direct-v0``: one task (Play.yaml), one env class, two robots.

Entry points:
- ``env_cfg_entry_point``           → cfg/task/Play.yaml for the task's robot (play_env_cfg.load_cfg)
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

    ``gym.register`` below takes entry-point strings, so listing the task ids does not need Isaac
    Lab; importing the classes here would pull it in (and need a booted Kit).
    """
    if name == "PlayEnv":
        from .play_env import PlayEnv

        return PlayEnv
    if name == "PlayEnvCfg":
        from .play_env_cfg import PlayEnvCfg

        return PlayEnvCfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_CFG_DIR = Path(__file__).resolve().parents[2] / "cfg"

for _side in ("Left", "Right"):
    gym.register(
        id=f"Isaacsimenvs-PlayFlexiv{_side}Wuji-Direct-v0",
        entry_point="isaacsimenvs.tasks.play.play_env:PlayEnv",
        order_enforce=False,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaacsimenvs.tasks.play.play_env_cfg:{_side.lower()}_cfg",
            "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "PlayPPO.yaml"),
            "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "PlaySAPG.yaml"),
        },
    )
