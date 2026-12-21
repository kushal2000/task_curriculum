"""Hydra for the Play tasks: cfg/task/Play.yaml + command-line overrides, and the run directory.

The env config comes from the task's ``env_cfg_entry_point`` (Play.yaml for its robot,
``play_env_cfg.load_cfg``), the agent config from the rl_games YAML. Hydra merges command-line
overrides into both (``env.scene.num_envs=4096``; a key that is not in the YAML is refused), and the
env config is rebuilt from the merged mapping (``play_env_cfg.make_cfg``). The wrapped function
receives ``(env_cfg, agent_cfg)`` as Isaac Lab's own ``hydra_task_config`` gives them.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from isaaclab.envs.utils.spaces import (
    replace_env_cfg_spaces_with_strings,
    replace_strings_with_env_cfg_spaces,
)
from isaaclab.utils import replace_slices_with_strings, replace_strings_with_slices
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from omegaconf import DictConfig, OmegaConf

from isaacsimenvs.tasks.play.play_env_cfg import make_cfg
from isaacsimenvs.utils.run_config import register_resolvers

#: Every log, checkpoint and eval result goes under here, in one folder per group:
#: ``rl_training`` and ``tests`` (train.py --log_group) and ``eval/<tool>``.
TRAIN_DIR = Path(__file__).resolve().parents[2] / "train_dir"


def run_dir(group: str, exp_name: str | None = None) -> str:
    """This process's Hydra run dir: ``train_dir/<group>/<date>[_<exp_name>]/<time>``."""
    day = "${now:%Y-%m-%d}" + (f"_{exp_name}" if exp_name else "")
    return str(TRAIN_DIR / group / day / "${now:%H-%M-%S}")


def hydra_task_config_with_yaml(
    task_name: str,
    agent_cfg_entry_point: str,
    log_group: str = "rl_training",
    exp_name: str | None = None,
) -> Callable:
    """Like ``isaaclab_tasks.utils.hydra.hydra_task_config``, for a task configured by Play.yaml.

    Args:
        task_name: Gym task id (e.g. ``"Isaacsimenvs-PlayFlexivRightWuji-Direct-v0"``). A colon-separated
            prefix is stripped to match Isaac Lab's convention.
        agent_cfg_entry_point: Key in the task's ``gym.register`` kwargs of the rl_games config
            (``"rl_games_cfg_entry_point"`` or ``"rl_games_sapg_cfg_entry_point"``); empty for none.
        log_group: Folder under ``train_dir/`` for this run's Hydra dir (``run_dir``), unless the
            command line sets ``hydra.run.dir``.
        exp_name: Goes in that dir's name, after the date.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            short_name = task_name.split(":")[-1]

            env_cfg = load_cfg_from_registry(short_name, "env_cfg_entry_point")
            agent_cfg = (
                load_cfg_from_registry(short_name, agent_cfg_entry_point)
                if agent_cfg_entry_point
                else None
            )
            env_cfg = replace_env_cfg_spaces_with_strings(env_cfg)
            env_cfg_dict = env_cfg.to_dict()
            if isinstance(agent_cfg, dict) or agent_cfg is None:
                agent_cfg_dict = agent_cfg
            else:
                agent_cfg_dict = agent_cfg.to_dict()
            cfg_dict = {"env": env_cfg_dict, "agent": agent_cfg_dict}
            cfg_dict = replace_slices_with_strings(cfg_dict)
            ConfigStore.instance().store(name=short_name, node=cfg_dict)

            if not any(a.startswith("hydra.run.dir=") for a in sys.argv[1:]):
                sys.argv.append(f"hydra.run.dir={run_dir(log_group, exp_name)}")

            @hydra.main(config_path=None, config_name=short_name, version_base="1.3")
            def hydra_main(
                hydra_cfg: DictConfig,
                env_cfg=env_cfg,
                agent_cfg=agent_cfg,
            ):
                register_resolvers()
                resolved = OmegaConf.to_container(hydra_cfg, resolve=True)
                resolved = replace_strings_with_slices(resolved)
                env_cfg_restored = replace_strings_with_env_cfg_spaces(make_cfg(resolved["env"]))
                if isinstance(agent_cfg, dict) or agent_cfg is None:
                    merged_agent = resolved["agent"]
                else:
                    agent_cfg.from_dict(resolved["agent"])
                    merged_agent = agent_cfg
                func(env_cfg_restored, merged_agent, *args, **kwargs)

            hydra_main()

        return wrapper

    return decorator
