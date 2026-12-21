"""cfg/task/Play.yaml is the only source of the task's settings: every key it holds is read by the code."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from isaacsimenvs.tasks.play.task_yaml import TASK_YAML, Section, read_task_yaml

CODE = Path(__file__).resolve().parents[3]          # isaacsimenvs/
ISAACLAB_KEYS = ("sim", "scene", "viewer", "decimation", "episode_length_s")   # DirectRLEnv reads these


def _leaf_keys(data: dict, prefix: str = "") -> list[str]:
    keys = []
    for key, value in data.items():
        if isinstance(value, dict):
            keys += _leaf_keys(value, f"{prefix}{key}.")
        else:
            keys.append(prefix + key)
    return keys


def test_every_key_is_read():
    source = "\n".join(p.read_text() for p in CODE.rglob("*.py") if "tests" not in p.parts)
    data = yaml.safe_load(TASK_YAML.read_text())
    unread = [
        key for key in _leaf_keys({k: v for k, v in data.items() if k not in ISAACLAB_KEYS})
        if not re.search(rf"[.\"']{re.escape(key.rsplit('.', 1)[-1])}\b", source)
    ]
    assert not unread, f"Play.yaml keys no code reads: {unread}"


def test_sections():
    cfg = read_task_yaml()
    assert isinstance(cfg.obs.pointcloud, Section)
    assert cfg.obs.pointcloud.cameras == ("left_camera_nov7", "right_camera_nov30")   # lists become tuples
    assert cfg.to_dict()["reward"]["keypoint_scale"] == 1.5
