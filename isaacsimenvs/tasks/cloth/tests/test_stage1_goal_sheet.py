"""The goal sheet without goal tasks (``FoldGeometry.goal_sheet``'s stage-1 half fold, the VBD goal)
against the one ``half_fold`` goal tasks give the rigid pool: CPU."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from isaacsimenvs.tasks.cloth.mdp.fold import FoldGeometry
from isaacsimenvs.tasks.cloth.mdp.task import ClothTask
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
from isaacsimenvs.tasks.cloth.mdp.geometry.grid import corner_indices, grid_mesh
from isaacsimenvs.tasks.cloth.mdp.state import SheetLayout
from isaacsimenvs.tasks.cloth.tests.test_goal_tasks import RES, SHAPES, _geometry, _tables, _yaw_rot

TABLE_Z = 0.4


def _stage1_geometry(num_envs: int, xy_scale: torch.Tensor | None, fold_lift: float = 0.0) -> FoldGeometry:
    """FoldGeometry without goal tasks; ``xy_scale`` ``None``: one sheet size (as VBD lays it out)."""
    size = fs.shape(SHAPES[0]).size
    verts, _ = grid_mesh(size, RES)
    layout = SheetLayout(
        rest_local=verts, keypoint_idx=corner_indices(RES, "x"), resolution=RES, fold_axis="x", size=size,
        fold_lift=fold_lift, object_scale=torch.ones(num_envs, 3), xy_scale=xy_scale,
        env_size=None if xy_scale is None else xy_scale * size,
    )
    return FoldGeometry(layout, num_envs=num_envs, device="cpu", observed_goal_quat=lambda r: r)


def _centred(points: torch.Tensor) -> torch.Tensor:
    return points - points.mean(dim=1, keepdim=True)


def test_stage1_goal_is_the_half_fold_goal():
    goal_tasks = _tables("half_fold")
    num_tasks = goal_tasks.num_tasks
    xy_scale = torch.rand(num_tasks) * 0.8 + 0.7
    pool_geometry = _geometry(goal_tasks, xy_scale)
    goal_tasks.task = torch.arange(num_tasks)
    stage1_geometry = _stage1_geometry(num_tasks, xy_scale)

    scale3 = pool_geometry._scale3()
    yaw_rot = _yaw_rot(torch.rand(num_tasks) * 2.0 * math.pi)
    flat_sheet_w = torch.einsum("nij,npj->npi", yaw_rot, goal_tasks.p_start * scale3) + torch.tensor([0.3, -0.2, TABLE_Z])

    goal_tasks_goal_w, _ = pool_geometry.goal_sheet(flat_sheet_w)
    stage1_goal_w, stage1_goal_own_frame = stage1_geometry.goal_sheet(flat_sheet_w)
    assert float((goal_tasks_goal_w - stage1_goal_w).norm(dim=-1).max()) < 1e-4
    # In its own frame: the same folded state, up to where the frame's origin is.
    goal_tasks_goal_own_frame = goal_tasks.p_goal[goal_tasks.task] * scale3
    assert float((_centred(goal_tasks_goal_own_frame) - _centred(stage1_goal_own_frame)).norm(dim=-1).max()) < 1e-4


def test_stage1_goal_follows_the_sheet_and_lift():
    num_envs, fold_lift = 8, 0.002
    geometry = _stage1_geometry(num_envs, None, fold_lift)
    yaw_rot = _yaw_rot(torch.rand(num_envs) * 2.0 * math.pi)
    flat_sheet_w = torch.einsum("nij,pj->npi", yaw_rot, geometry.rest_local) + torch.tensor([0.1, 0.2, TABLE_Z])

    goal_w, goal_own_frame = geometry.goal_sheet(flat_sheet_w)
    assert goal_w.shape == (num_envs, RES * RES, 3) and goal_own_frame.shape == (num_envs, RES * RES, 3)
    # The stationary half and the crease stay where they lie; the moving half lands on the stationary
    # one, ``fold_lift`` above it.
    not_moving = torch.ones(RES * RES, dtype=torch.bool)
    not_moving[geometry.moving_idx] = False
    assert float((goal_w[:, not_moving] - flat_sheet_w[:, not_moving]).norm(dim=-1).max()) < 1e-5
    moving_height = goal_w[:, geometry.moving_idx, 2] - TABLE_Z
    assert float((moving_height - fold_lift).abs().max()) < 1e-5
    # A sheet folded exactly onto its goal meets the fold criterion's targets: zero fold error.
    folded_view = geometry.derive(goal_w, torch.zeros_like(goal_w))
    assert float(folded_view.fold_error.max()) < 1e-5


def test_goal_angle_targets():
    """``enable_goal_angle``: at 180 deg the targets are the full fold's; at any angle a sheet whose
    moving half is turned that angle about the crease has no fold error, and one left flat is off by
    the chord of the angle at its far corners."""
    num_envs, fold_lift = 6, 0.002
    xy_scale = torch.rand(num_envs) * 0.8 + 0.7
    fixed = _stage1_geometry(num_envs, xy_scale, fold_lift)
    geometry = _stage1_geometry(num_envs, xy_scale, fold_lift)
    geometry.enable_goal_angle()
    for name in ("mv_folded_rest", "kp_folded_rest", "sheet_folded_rest"):
        assert float((getattr(geometry, name) - getattr(fixed, name)).abs().max()) < 1e-6
    flip = fixed.goal_rotation(torch.eye(3).repeat(num_envs, 1, 1))
    assert float((geometry.goal_rotation(torch.eye(3).repeat(num_envs, 1, 1)) - flip).abs().max()) < 1e-6

    angle = torch.rand(num_envs) * (math.pi - 0.5) + 0.5
    geometry.goal_angle[:] = angle
    rest = geometry.rest_local.unsqueeze(0) * geometry.scale3                       # (N, P, 3), crease on x = 0
    turned = rest.clone()
    d = rest[:, geometry.moving_idx, 0]
    turned[:, geometry.moving_idx, 0] = d * torch.cos(angle).unsqueeze(1)
    turned[:, geometry.moving_idx, 2] = d * torch.sin(angle).unsqueeze(1)
    yaw_rot = _yaw_rot(torch.rand(num_envs) * 2.0 * math.pi)
    to_world = lambda p: torch.einsum("nij,npj->npi", yaw_rot, p) + torch.tensor([0.3, -0.2, TABLE_Z])
    zero = torch.zeros(num_envs, rest.shape[1], 3)
    lift = 0.5 * (1.0 - torch.cos(angle)) * fold_lift
    assert float((geometry.derive(to_world(turned), zero).fold_error - lift).abs().max()) < 1e-5
    half = 0.5 * xy_scale * fixed.layout.size
    chord = 2.0 * half * torch.sin(0.5 * angle)
    assert float((geometry.derive(to_world(rest), zero).fold_error - chord).abs().max()) < fold_lift + 1e-5
    # The goal's orientation is the turned half's: its rest x axis points along (cos, 0, sin) in the sheet frame.
    x_axis = geometry.goal_rotation(torch.eye(3).repeat(num_envs, 1, 1))[:, :, 0]
    want = torch.stack((torch.cos(angle), torch.zeros(num_envs), torch.sin(angle)), dim=-1)
    assert float((x_axis - want).abs().max()) < 1e-6


def test_moving_half_fold_error():
    """``score_moving_half``: a folded half with its middle rows (no keypoint on them) left flat has no
    error on the four keypoints, and the chord of the fold at its far edge on the moving half."""
    num_envs = 4
    xy_scale = torch.rand(num_envs) * 0.8 + 0.7
    corners, moving_half = _stage1_geometry(num_envs, xy_scale), _stage1_geometry(num_envs, xy_scale)
    moving_half.score_moving_half()
    rest = corners.rest_local.unsqueeze(0) * corners.scale3
    zero = torch.zeros(num_envs, rest.shape[1], 3)
    folded = corners.sheet_folded_rest.clone()
    assert float(moving_half.derive(folded, zero).fold_error.max()) < 1e-6
    middle = corners.moving_idx[rest[0, corners.moving_idx, 1].abs() < 0.5 * rest[0, :, 1].max()]
    folded[:, middle] = rest[:, middle]
    assert float(corners.derive(folded, zero).fold_error.max()) < 1e-6
    side = xy_scale * corners.layout.size
    assert float((moving_half.derive(folded, zero).fold_error - side).abs().max()) < 1e-5


def test_count_fingers():
    """multiFinger count: fingers pressing on the moving half, plus the thumb on the stationary half."""
    multi_finger = SimpleNamespace(on=True, contact_force=0.1, progress_thumb=True, lift_max_height=0.003)
    task = SimpleNamespace(thumb=4, cfg=SimpleNamespace(multi_finger=multi_finger))
    force = torch.zeros(4, 5, 2)
    force[0, [0, 1], 0] = 0.5     # two fingers on the moving half, the thumb on the stationary half: 3
    force[0, 4, 1] = 0.5
    force[1, [0, 1, 2, 3], 1] = 0.5   # four fingers on the stationary half only: 0
    force[2, [0, 1, 4], 0] = 0.5      # two fingers and the thumb on the moving half, the thumb on both: 3
    force[2, 4, 1] = 0.5
    force[3, [0, 1, 2], 0] = 0.05     # below the contact force: 0
    ClothTask.count_fingers(task, force)
    assert task.fingers_on_sheet.tolist() == [3, 0, 3, 0]
    assert task.progress_fingers.tolist() == [3, 0, 3, 0] and task.lift_fingers.tolist() == [0, 0, 0, 0]
    # Without the thumb: the other fingers on the moving half. Lifting: those not on top of the plate.
    multi_finger.progress_thumb = False
    height = torch.full((4, 5), 0.010)
    height[0, 0], height[2, [0, 1, 4]] = 0.001, -0.004    # env 0: the index at the edge; env 2: three under the plate
    ClothTask.count_fingers(task, force, height)
    assert task.fingers_on_sheet.tolist() == [3, 0, 3, 0]
    assert task.progress_fingers.tolist() == [2, 0, 2, 0] and task.lift_fingers.tolist() == [1, 0, 2, 0]


def test_fold_angle():
    """The fold angle read back from the fold error of a keypoint at radius r, goal angle G."""
    r, goal = 0.08, torch.tensor([math.pi, math.radians(160.0), math.pi])
    angle = torch.tensor([math.radians(20.0), math.radians(90.0), 0.0])
    task = SimpleNamespace(geometry=SimpleNamespace(goal_angle=goal), start_fold_err=2 * r * torch.sin(0.5 * goal))
    got = ClothTask.fold_angle(task, 2 * r * torch.sin(0.5 * (goal - angle)))
    assert torch.allclose(got, angle, atol=1e-5)


def test_draw_goal_angle():
    """Uniform in the range, and not past the angle the sheet can close to."""
    n, lo, hi = 4000, math.radians(30), math.pi
    task = SimpleNamespace(goal_angle_range=(lo, hi), device="cpu", geometry=SimpleNamespace(goal_angle=torch.zeros(n)))
    ClothTask.draw_goal_angle(task, torch.arange(n), None)
    angle = task.geometry.goal_angle
    assert lo <= float(angle.min()) and float(angle.max()) <= hi and float(angle.mean()) > math.radians(100)
    closable = torch.full((n,), math.radians(160))
    ClothTask.draw_goal_angle(task, torch.arange(n), closable)
    assert lo <= float(task.geometry.goal_angle.min()) and float(task.geometry.goal_angle.max()) <= math.radians(160)
    # A range the sheet cannot reach: the angle it closes to (the full fold).
    task.goal_angle_range = (math.pi, math.pi)
    ClothTask.draw_goal_angle(task, torch.arange(n), closable)
    assert torch.allclose(task.geometry.goal_angle, closable)
