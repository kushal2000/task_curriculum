"""The fold criterion with a goal angle (``cloth.goal_angle_deg``): every piece of the moving half must be folded, not
only the ones that hold its four corners. Simulator-free: a 7x7 sheet folded by hand."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from isaacsimenvs.tasks.cloth.tests.test_angle_progress import N, SIZE, _sheet, _task
from isaacsimenvs.tasks.cloth.tests.test_angle_progress import cfg  # noqa: F401  (fixture)


@pytest.fixture
def task(cfg):  # noqa: F811
    c = copy.deepcopy(cfg)
    c.cloth.goal_angle_deg, c.cloth.keypoint_tolerance, c.cloth.keypoint_tolerance_deg = [180.0, 180.0], 0.004, 5.0
    task = _task(c)
    task.draw_goal_angle(torch.arange(N), None)
    return task


def _view(task, points):
    return task.geometry.derive(points, torch.zeros_like(points))


def _split_sheet(outer_deg: float, middle_deg: float) -> torch.Tensor:
    """Three moving pieces side by side along the crease (as split_d2): the outer two at one angle, the middle at another."""
    outer, middle = _sheet(outer_deg), _sheet(middle_deg)
    in_middle = outer[..., 1].abs() < 0.2 * SIZE
    return torch.where(in_middle.unsqueeze(-1), middle, outer)


def test_a_flat_middle_piece_is_not_a_fold(task):
    view = _view(task, _split_sheet(180.0, 0.0))
    assert float(view.fold_error.max()) < 1e-6                       # all four corners are at their goal
    assert not bool(task.is_folded(view).any())
    assert bool(task.is_folded(_view(task, _split_sheet(180.0, 180.0))).all())


@pytest.mark.parametrize("middle_deg, folded", [(174.0, False), (176.0, True)])
def test_every_piece_needs_175_deg(task, middle_deg, folded):
    assert task.is_folded(_view(task, _split_sheet(180.0, middle_deg))).tolist() == [folded] * N


def test_a_fold_that_is_round_at_the_crease_counts(task):
    """The strip beside the crease at 150 deg and the rest lying parallel to the stationary half."""
    points = _sheet(180.0)
    x = -(points[..., 0])                                            # distance from the crease, on the moving half
    moving = torch.zeros(points.shape[1], dtype=torch.bool)
    moving[task.geometry.moving_idx] = True
    width, bend = 0.1 * SIZE / 2, math.radians(30.0)                 # the strip's width; 180 - its angle
    x_round = torch.where(x < width, x * math.cos(bend), x - width * (1.0 - math.cos(bend)))
    height = x.clamp(max=width) * math.sin(bend)
    rounded = torch.stack((-x_round, points[..., 1], points[..., 2] + height), dim=-1)
    points = torch.where(moving.view(1, -1, 1), rounded, points)
    assert bool(task.is_folded(_view(task, points)).all())
