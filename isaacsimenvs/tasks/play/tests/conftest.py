"""Shared fixtures for the Play tests. Kit-free: nothing here boots Isaac Sim.

    .venv_isaacsim/bin/python -m pytest isaacsimenvs/tasks/play/tests
"""

from __future__ import annotations

import math

import pytest
import torch

from isaacsimenvs.tasks.play.task_yaml import read_task_yaml

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
TYPES = ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")


def pc_cfg(**overrides):
    """Play.yaml's obs.pointcloud section, with ``overrides`` set on it."""
    pc = read_task_yaml().obs.pointcloud
    for key, value in overrides.items():
        setattr(pc, key, value)
    return pc


def random_quat(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniform random unit quaternions (wxyz)."""
    q = torch.randn(n, 4, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[:, :1] < 0, -q, q)


def quat_about(axis: torch.Tensor, angle: float) -> torch.Tensor:
    """wxyz quaternions of ``angle`` [rad] about unit ``axis`` (n, 3)."""
    half = 0.5 * angle
    return torch.cat((torch.full((axis.shape[0], 1), math.cos(half)), axis * math.sin(half)), dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), dim=-1)


@pytest.fixture(scope="session")
def tool_urdfs(tmp_path_factory) -> list[str]:
    """Four procedural tools of every type."""
    from isaacsimenvs.tasks.play.utils.generate_objects import (
        generate_handle_head_urdfs,
    )

    paths, _ = generate_handle_head_urdfs(TYPES, 4, out_dir=tmp_path_factory.mktemp("tools"))
    return [str(p) for p in paths]
