"""cfg/task/Play.yaml as attribute sections, without Isaac Lab (``play_env_cfg`` builds the env
config from these; the tests read them directly)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

TASK_YAML = Path(__file__).resolve().parents[2] / "cfg" / "task" / "Play.yaml"


class Section:
    """A YAML mapping as attributes: ``section.key``. Nested mappings are sections, lists tuples."""

    def __init__(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            setattr(self, key, as_value(value))

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() if isinstance(v, Section) else v for k, v in vars(self).items()}

    def __repr__(self) -> str:
        return f"Section({self.to_dict()})"


def as_value(value: Any) -> Any:
    """A YAML value as a section value: mappings become sections, lists tuples."""
    if isinstance(value, dict):
        return Section(value)
    if isinstance(value, list):
        return tuple(as_value(v) for v in value)
    return value


def read_task_yaml() -> Section:
    """Play.yaml as one section: ``read_task_yaml().obs.pointcloud.n_points``."""
    return Section(yaml.safe_load(TASK_YAML.read_text()))
