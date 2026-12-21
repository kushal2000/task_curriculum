"""The tools' surface samples, SDF and the two-sided (Hausdorff) goal distance of obs.mode=pointcloud."""

from __future__ import annotations

import math

import pytest
import torch

from isaacsimenvs.tasks.play.perception.object_surface import (
    BOX,
    EnvShapes,
    ShapeBank,
    matrix_from_quat,
    parse_primitives,
)

from .conftest import DEVICE, quat_about, quat_mul, random_quat


@pytest.fixture(scope="module")
def shapes(tool_urdfs):
    bank = ShapeBank(tool_urdfs, DEVICE, k_fixed=256)
    return EnvShapes(bank, torch.arange(len(tool_urdfs), device=DEVICE))


@pytest.fixture(scope="module")
def poses(tool_urdfs):
    g = torch.Generator().manual_seed(0)
    n = len(tool_urdfs)
    return torch.rand(n, 3, generator=g).to(DEVICE), random_quat(n, g).to(DEVICE)


def test_every_tool_parses(tool_urdfs):
    for path in tool_urdfs:
        assert 1 <= len(parse_primitives(path)) <= 2


def test_matrix_from_quat_is_a_rotation():
    q = random_quat(64, torch.Generator().manual_seed(1))
    r = matrix_from_quat(q)
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(64, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(r), torch.ones(64), atol=1e-5)
    # 90 deg about z takes x to y
    qz = quat_about(torch.tensor([[0.0, 0.0, 1.0]]), math.pi / 2)
    assert torch.allclose(matrix_from_quat(qz)[0] @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_samples_lie_on_the_surface(shapes):
    assert shapes.sdf(shapes.fixed).abs().max().item() < 1e-4


def test_sdf_sign(shapes):
    # A point well outside every tool is positive; each primitive's centre is inside (negative).
    far = torch.full((shapes.fixed.shape[0], 1, 3), 5.0, device=DEVICE)
    assert (shapes.sdf(far) > 4.0).all()
    assert (shapes.sdf(shapes.pos[:, :1]) < 0).all()


def test_same_pose_is_zero(shapes, poses):
    pos, q = poses
    d_max, d_mean = shapes.surface_distance(pos, q, pos, q)
    assert d_max.max().item() < 1e-5 and d_mean.max().item() < 1e-5


@pytest.mark.parametrize("shift", [0.005, 0.03, 0.1])
def test_translation_distance(shapes, poses, shift):
    """Shifted by s, the max distance is at most s, and at least the shift across the tool's thinnest
    extent allows (> 0.3 s for these tools)."""
    pos, q = poses
    d_max, _ = shapes.surface_distance(pos, q, pos + torch.tensor([shift, 0.0, 0.0], device=DEVICE), q)
    assert (d_max <= shift + 1e-4).all()
    assert (d_max > 0.3 * shift).all()


def test_symmetric_box_is_zero_and_a_turn_is_not(tool_urdfs, shapes, poses):
    """A single-box tool centred on its link origin is its own image under a 180 deg turn about any
    local axis: distance 0. A 90 deg turn about the long axis is not a symmetry of a non-square box."""
    pos, q = poses
    n = len(tool_urdfs)
    boxes = [i for i, p in enumerate(tool_urdfs)
             if (prims := parse_primitives(p)) and len(prims) == 1 and prims[0].kind == BOX and abs(prims[0].pos).max() < 1e-9]
    if not boxes:
        pytest.skip("no single centred box among the generated tools")
    for axis in range(3):
        flip = quat_about(torch.eye(3)[axis].expand(n, 3), math.pi).to(DEVICE)
        d, _ = shapes.surface_distance(pos, q, pos, quat_mul(q, flip))
        assert d[boxes].max().item() < 1e-4, f"180 deg about local {'xyz'[axis]}"
    quarter = quat_about(torch.eye(3)[0].expand(n, 3), math.pi / 2).to(DEVICE)
    d, _ = shapes.surface_distance(pos, q, pos, quat_mul(q, quarter))
    half = shapes.half[boxes, 0]                                   # (B, 3)
    non_square = (half[:, 1] - half[:, 2]).abs() > 2e-3
    assert (d[boxes][non_square] > 1e-3).all()


def test_distance_is_symmetric_in_its_arguments(shapes, poses):
    pos, q = poses
    g = torch.Generator().manual_seed(2)
    pos2 = pos + 0.05 * torch.randn(pos.shape, generator=g).to(DEVICE)
    q2 = random_quat(pos.shape[0], g).to(DEVICE)
    a, _ = shapes.surface_distance(pos, q, pos2, q2)
    b, _ = shapes.surface_distance(pos2, q2, pos, q)
    assert torch.allclose(a, b, atol=1e-5)


def test_pool_points_follow_the_pose(shapes, poses):
    pos, q = poses
    pts = shapes.points_w(pos, q, "pool", 128)
    local = torch.matmul(pts - pos.unsqueeze(1), matrix_from_quat(q))
    assert shapes.sdf(local).abs().max().item() < 1e-4
