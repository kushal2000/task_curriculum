"""``termination.surface.skip_far``: the distance lower bound never exceeds the aligned / layered distance,
and the task counts the same folds with the alignment skipped for far sheets as without. CPU."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from isaacsimenvs.tasks.cloth.mdp import surface_match
from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh, keypoint_indices
from isaacsimenvs.tasks.cloth.mdp.state import SheetLayout
from isaacsimenvs.tasks.cloth.mdp.surface_layered import layered_aligned_distance
from isaacsimenvs.tasks.cloth.mdp.task import SKIP_FAR_MARGIN, ClothTask

RES, PLY_GAP, TABLE_Z = 7, 0.002, 0.40


def _sheets(n: int, size: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(sheets, goals)`` ``(n, R*R, 3)``: the +x half of a flat sheet turned about the middle line by an
    angle from flat to laid over (a third of them within 12 deg of laid over, a tenth exactly), some
    lifted, some jittered by up to 3 mm a particle; every sheet turned and shifted on the table. The goal
    is the half fold (the +x half laid on the rest, a ply gap above it)."""
    gen = torch.Generator().manual_seed(seed)
    verts, _ = grid_mesh(size, RES)
    flat = torch.tensor(verts, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    flat[..., 2] = 0.0

    def fold(angle: torch.Tensor) -> torch.Tensor:
        x, moved = flat[..., 0], flat[..., 0] > 1e-6
        cos, sin = torch.cos(angle).view(-1, 1), torch.sin(angle).view(-1, 1)
        gap = PLY_GAP * (angle.view(-1, 1) / math.pi)
        return torch.stack((torch.where(moved, x * cos, x), flat[..., 1], torch.where(moved, x * sin + gap, 0.0 * x)), dim=-1)

    kind = torch.rand(n, generator=gen)
    angle = torch.rand(n, generator=gen) * math.pi
    angle = torch.where(kind < 0.33, math.pi - torch.rand(n, generator=gen) * math.radians(12.0), angle)
    angle = torch.where(kind < 0.10, torch.full_like(angle, math.pi), angle)
    sheet = fold(angle)
    sheet = sheet + torch.randn(sheet.shape, generator=gen) * (torch.rand(n, 1, 1, generator=gen) < 0.3) * 0.003 * torch.rand(n, 1, 1, generator=gen)
    sheet[..., 2] += (torch.rand(n, 1, generator=gen) < 0.2) * 0.05 * torch.rand(n, 1, generator=gen)
    yaw = torch.rand(n, generator=gen) * 2.0 * math.pi
    shift = (torch.rand(n, 2, generator=gen) - 0.5) * 0.4
    sheet = surface_match._place(sheet, yaw, shift)
    lift = torch.tensor([0.0, 0.0, TABLE_Z])
    return sheet + lift, fold(torch.full((n,), math.pi)) + lift


def _bound(sheet, goal):
    return surface_match.distance_lower_bound(surface_match.cloud_extent(sheet), surface_match.cloud_extent(goal))


def test_cloud_extent_is_the_exact_diameter_and_heights():
    sheet, _ = _sheets(64, 0.2, seed=3)
    extent = surface_match.cloud_extent(sheet, env_chunk=10)
    assert torch.allclose(extent[:, 0], torch.cdist(sheet.double(), sheet.double()).flatten(1).amax(dim=1).float(), atol=1e-7)
    assert torch.equal(extent[:, 1], sheet[..., 2].amax(dim=1)) and torch.equal(extent[:, 2], sheet[..., 2].amin(dim=1))


@pytest.mark.parametrize("size", [0.10, 0.20, 0.30])
def test_the_bound_is_below_both_distances(size):
    sheet, goal = _sheets(1500, size, seed=int(size * 100))
    assert surface_match.samples_nest(RES, 13)
    bound = _bound(sheet, goal)
    out = layered_aligned_distance(sheet, goal, RES)
    assert torch.all(bound <= out["aligned_max"] + 1e-5)
    assert torch.all(bound <= out["max"] + 1e-5)
    # The bound does its job: a flat sheet is 0.148 x the side from the half fold.
    flat_bound = _bound(_flat(size, 4), goal[:4])
    assert torch.allclose(flat_bound, torch.full((4,), 0.5 * (math.sqrt(2.0) - math.sqrt(1.25)) * size), atol=2e-3)


def _flat(size: float, n: int) -> torch.Tensor:
    verts, _ = grid_mesh(size, RES)
    flat = torch.tensor(verts, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    flat[..., 2] = TABLE_Z
    return flat


def test_samples_nest_only_on_matching_grids():
    assert surface_match.samples_nest(7, 13) and surface_match.samples_nest(7, 7) and surface_match.samples_nest(13, 13)
    assert not surface_match.samples_nest(7, 12) and not surface_match.samples_nest(13, 19)


@pytest.fixture(scope="module")
def cfg():
    from isaacsimenvs.tasks.cloth.config import vbd_cloth_env_cfg

    c = vbd_cloth_env_cfg()
    c.termination.success = "surface"
    return c


def _task(cfg, goal, size: float) -> ClothTask:
    n = goal.shape[0]
    verts, _ = grid_mesh(size, RES)
    layout = SheetLayout(
        rest_local=verts, keypoint_idx=keypoint_indices(RES, "x", 4), resolution=RES, fold_axis="x",
        size=size, fold_lift=0.002, object_scale=torch.ones(n, 3),
    )
    task = ClothTask(
        cfg, layout, SimpleNamespace(), num_envs=n, device="cpu", env_origins=torch.zeros(n, 3), extras={},
        observed_goal_quat=lambda r: torch.zeros(r.shape[0], 4),
    )
    task.goal_now_w = lambda view: goal.clone()
    return task


@pytest.mark.parametrize("layered", [True, False])
@pytest.mark.parametrize("size,tolerance_m", [(0.10, 0.01), (0.30, 0.01), (0.20, 0.0)])
def test_skipping_far_sheets_counts_the_same_folds(cfg, size, tolerance_m, layered):
    n = 1200
    sheet, goal = _sheets(n, size, seed=7)
    sheet[0] = float("nan")                                        # a diverged sheet: no distance either way
    tasks = {}
    for skip in (True, False):
        c = copy.deepcopy(cfg)
        c.termination.surface.skip_far, c.termination.surface.layered = skip, layered
        c.termination.surface.tolerance_m = tolerance_m
        task = _task(c, goal, size)
        ref = int(c.termination.surface.ref_step)
        steps = torch.full((n,), ref)
        steps[1] = ref - 1                                         # a goal not frozen yet
        view = SimpleNamespace(points_w=sheet)
        task._update_surface(view, steps)
        tasks[skip] = (task, task.is_folded(view))
    (fast, fast_folded), (exact, exact_folded) = tasks[True], tasks[False]
    assert torch.equal(fast_folded, exact_folded)
    assert 50 < int(exact_folded.sum()) < n - 50                   # both outcomes are in the batch
    tolerance = exact.surface_tolerance()
    bound = _bound(torch.nan_to_num(sheet), goal)
    far = (bound > tolerance + SKIP_FAR_MARGIN) & torch.isfinite(exact.surface_dist)
    measured = ~far & torch.isfinite(exact.surface_dist)
    assert 100 < int(far.sum()) and 100 < int(measured.sum())      # sheets were skipped, and not all
    assert torch.all(exact.surface_dist[far] > tolerance[far] + SKIP_FAR_MARGIN - 1e-6)     # none of them a fold
    assert torch.equal(fast.surface_dist[far], bound[far])                                 # theirs is the lower bound
    assert torch.all(fast.surface_dist[far] <= exact.surface_dist[far] + 1e-5)
    assert torch.equal(fast.in_place_dist, exact.in_place_dist)
    # A measured sheet's distance is the same number (a different batch: float rounding only).
    worst = (fast.surface_dist[measured] - exact.surface_dist[measured]).abs().max()
    print(f"measured {int(measured.sum())}, skipped {int(far.sum())}, worst difference {float(worst):.2e} m")
    assert worst < 1e-6
    assert (fast.aligned_dist[measured] - exact.aligned_dist[measured]).abs().max() < 1e-6
    assert torch.isinf(fast.surface_dist[:2]).all() and torch.isinf(exact.surface_dist[:2]).all()
