"""``reward.progress_max_tilt_deg`` with ``fold_progress: angle`` on ``ClothTask``: what a fold from the designated
side, one from the wrong side, a tipped flat sheet and a half drooping over the table's edge earn. Simulator-free: a
nominal 7x7 sheet turned about its crease by hand."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from isaacsimenvs.tasks.cloth.tests.test_angle_progress import N, SIZE, Z, _sheet, _task
from isaacsimenvs.tasks.cloth.tests.test_angle_progress import cfg  # noqa: F401  (fixture)


def _wrong_side(deg: float) -> torch.Tensor:
    """The -x (stationary) half turned ``deg`` up over the flat +x (moving) one."""
    a, p = math.radians(deg), _sheet(0.0)
    x = p[..., 0]
    turned = torch.stack((x * math.cos(a), p[..., 1], Z - x * math.sin(a)), dim=-1)
    return torch.where((x < 0).unsqueeze(-1), turned, p)


def _yawed(points: torch.Tensor, deg: float, shift: float) -> torch.Tensor:
    a = math.radians(deg)
    x, y = points[..., 0], points[..., 1]
    return torch.stack((math.cos(a) * x - math.sin(a) * y + shift, math.sin(a) * x + math.cos(a) * y, points[..., 2]), dim=-1)


ANGLES = range(0, 181, 5)


def test_wrong_side_helper():
    assert torch.allclose(_wrong_side(0.0), _sheet(0.0), atol=1e-6)          # same particles, flat
    closed = _wrong_side(180.0)
    assert float(closed[..., 0].min()) > -1e-6                              # both halves on +x


def _rolled(points: torch.Tensor, deg: float) -> torch.Tensor:
    """The sheet turned rigidly by ``deg`` about the crease (the y axis)."""
    a = math.radians(deg)
    x, z = points[..., 0], points[..., 2] - Z
    return torch.stack((x * math.cos(a) - z * math.sin(a), points[..., 1], x * math.sin(a) + z * math.cos(a) + Z), dim=-1)


def _paid_angle(cfg, steps, tilt: float, yaw: float = 0.0) -> float:  # noqa: F811
    """The angle progress reward summed over ``steps`` [(sheet, crease angle in deg)], as a share of the whole fold's."""
    c = copy.deepcopy(cfg)
    c.termination.success = "surface_ordered"
    c.reward.fold_progress, c.reward.angle_rew, c.reward.progress_max_tilt_deg = "angle", 1.0, tilt
    c.reward.check()
    task = _task(c)
    total = torch.zeros(N)
    for points, deg in steps:
        points = _yawed(points, yaw, 0.03)
        body = torch.zeros(N, 5, 13)
        body[..., 3] = 1.0
        body[..., 2] = Z + 0.3
        state = SimpleNamespace(points_w=points, points_vel_w=torch.zeros_like(points), body_state_w=body, joint_vel=torch.zeros(N, 2))
        view = task.derive(state)
        task.update_goal(view)
        task.compute_dones(state, view, torch.full((N,), 12), 600, crease_angle=torch.full((N,), math.radians(abs(deg))))
        task.compute_reward(state, view)
        total += task.reward_terms["keypoint_rew"]
    return float(total[0])


def test_angle_with_a_tilt_limit(cfg):  # noqa: F811
    for yaw in (0.0, 70.0):
        right = [(_sheet(a), a) for a in ANGLES]
        assert _paid_angle(cfg, right, 30.0, yaw) == pytest.approx(1.0, abs=1e-3)
        tilted = [(_rolled(_sheet(a), -10.0), a) for a in ANGLES]                       # stationary half 10 deg off level
        assert _paid_angle(cfg, tilted, 30.0, yaw) == pytest.approx(1.0, abs=1e-3)
        wrong = [(_wrong_side(a), a) for a in ANGLES]
        assert _paid_angle(cfg, wrong, 0.0, yaw) == pytest.approx(1.0, abs=1e-3)
        assert _paid_angle(cfg, wrong, 30.0, yaw) <= 30.0 / 180.0 + 1e-3
        rolled = [(_rolled(_sheet(0.0), a), 0.0) for a in ANGLES]                       # the flat sheet tipped off the table
        assert _paid_angle(cfg, rolled, 30.0, yaw) == pytest.approx(0.0, abs=1e-6)
        droop = [(_sheet(-a), a) for a in range(0, 91, 5)]                              # hanging over the table's edge
        assert _paid_angle(cfg, droop, 0.0, yaw) == pytest.approx(0.5, abs=1e-3)
        assert _paid_angle(cfg, droop, 30.0, yaw) == pytest.approx(0.0, abs=1e-6)


def test_config_checks(cfg):  # noqa: F811
    for field, value in (("progress_max_tilt_deg", -1.0), ("progress_max_tilt_deg", 30.0)):
        bad = copy.deepcopy(cfg)
        setattr(bad.reward, field, value)
        with pytest.raises(ValueError, match="progress_"):
            bad.reward.check()


def test_sector_without_goal_tasks():
    from types import SimpleNamespace

    from isaacsimenvs.tasks.cloth.backends.rigid.scene import goal_task_yaw

    drawn, ids = torch.zeros(4096), torch.arange(4096)
    b = lambda width: SimpleNamespace(goal_tasks=None, cfg=SimpleNamespace(fold_pool=SimpleNamespace(  # noqa: E731
        goal_task=SimpleNamespace(sector_deg=width, sector_centre_deg=50.0, sector_margin_deg=0.0))))
    assert goal_task_yaw(b(360.0), ids, drawn) is drawn
    travel = torch.rad2deg(goal_task_yaw(b(180.0), ids, drawn)) + 180.0                 # -x at yaw 0
    off = (travel - 50.0 + 180.0) % 360.0 - 180.0
    assert off.abs().max() <= 90.0 + 1e-3 and off.min() < -85.0 and off.max() > 85.0
