"""A run's saved config (``<run>/.hydra/config.yaml``), and the OmegaConf resolvers it needs.

The rl_games YAMLs size the batch from the env count (``${mul:${.num_actors},4}``), so anything that
resolves a saved config registers these first: Hydra at train time, and every eval reader.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf


def _div(a, b) -> int:
    a, b = int(a), int(b)
    if a % b:
        raise ValueError(f"{a} is not a multiple of {b} (SAPG needs num_envs divisible by its block count)")
    return a // b


RESOLVERS = {"mul": lambda a, b: int(a) * int(b), "div": _div}


def register_resolvers() -> None:
    for name, fn in RESOLVERS.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)


def load_run_config(path: str | Path) -> dict:
    """``.hydra/config.yaml`` resolved to plain containers: ``{"env": ..., "agent": ...}``."""
    register_resolvers()
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)
