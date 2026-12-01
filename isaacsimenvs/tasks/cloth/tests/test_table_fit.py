"""``table_fit``: the start keeps the whole sheet on the table; ``off_table`` flags a sheet past an edge."""

from __future__ import annotations

import math

import pytest
from isaacsimenvs.conftest import load_module

torch = pytest.importorskip("torch")
tf = load_module("isaacsimenvs/tasks/cloth/mdp/geometry/table_fit.py", "table_fit")

HALF_X, HALF_Y, MARGIN = 0.30, 0.20, 0.01  # table_fold_pool.urdf


def _corners(centre, yaw, size):
    """``(n, 4, 2)`` corners of squares."""
    local = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=torch.float32) * 0.5
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    x = local[None, :, 0] * size[:, None]
    y = local[None, :, 1] * size[:, None]
    return torch.stack((centre[:, None, 0] + c * x - s * y, centre[:, None, 1] + s * x + c * y), dim=-1)


def _draw(n, size, reach_shift_y, noise=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    shift = torch.tensor([0.0, reach_shift_y])
    lo, hi = (-noise + shift).expand(n, 2), (noise + shift).expand(n, 2)
    centre = lo + torch.rand(n, 2, generator=g) * (hi - lo)
    yaw = torch.rand(n, generator=g) * 2 * math.pi
    u = torch.rand(n, generator=g)
    sizes = torch.full((n,), size)
    return centre, lo, hi, yaw, sizes, u


@pytest.mark.parametrize("size", [0.10, 0.20, 0.25, 0.30, 0.37])
def test_every_corner_starts_margin_inside_the_table(size):
    reach = (size - 0.10) * math.sqrt(2) / 2  # the pool's reach shift, toward the robot (+y)
    centre, lo, hi, yaw, sizes, u = _draw(20000, size, reach)
    centre, yaw = tf.fit_start(centre, lo, hi, yaw, sizes, half_x=HALF_X, half_y=HALF_Y, margin=MARGIN, u=u)
    corners = _corners(centre, yaw, sizes)
    assert corners[..., 0].abs().max() <= HALF_X - MARGIN + 1e-6
    assert corners[..., 1].abs().max() <= HALF_Y - MARGIN + 1e-6


def test_a_start_that_already_fits_is_unchanged():
    centre, lo, hi, yaw, sizes, u = _draw(5000, 0.10, 0.0)
    got_centre, got_yaw = tf.fit_start(centre, lo, hi, yaw, sizes, half_x=HALF_X, half_y=HALF_Y, margin=MARGIN, u=u)
    torch.testing.assert_close(got_centre, centre)
    torch.testing.assert_close(got_yaw, yaw)


def test_redrawn_headings_stay_uniform_over_those_that_fit():
    """A 30 cm square on the 40 cm table fits within delta of a quarter turn; the redraw fills
    that set evenly instead of piling at its edges."""
    n = 200000
    centre, lo, hi, yaw, sizes, u = _draw(n, 0.30, 0.0)
    _, yaw = tf.fit_start(centre, lo, hi, yaw, sizes, half_x=HALF_X, half_y=HALF_Y, margin=MARGIN, u=u)
    phi = torch.remainder(yaw, math.pi / 2)
    delta = math.acos(2 * (HALF_Y - MARGIN) / 0.30 / math.sqrt(2))
    edge = math.pi / 4 - delta
    assert bool(((phi <= edge + 1e-6) | (phi >= math.pi / 2 - edge - 1e-6)).all())
    # Two equal halves of the feasible set, each uniform: compare the halves' inner and outer bins.
    folded = torch.where(phi > math.pi / 4, math.pi / 2 - phi, phi)
    hist = torch.histc(folded, bins=4, min=0.0, max=edge)
    assert float(hist.min() / hist.max()) > 0.95


def test_a_pinned_start_moves_only_as_far_as_it_must():
    """The pinned point pushed past the robot-side edge lands on the nearest point that fits."""
    n, size = 1, 0.30
    shift = (size - 0.10) * math.sqrt(2) / 2
    point = torch.tensor([[0.0, shift]])
    centre, yaw = tf.fit_start(
        point, point, point, torch.tensor([math.pi]), torch.tensor([size]),
        half_x=HALF_X, half_y=HALF_Y, margin=MARGIN, u=torch.zeros(n),
    )
    torch.testing.assert_close(centre, torch.tensor([[0.0, HALF_Y - MARGIN - size / 2]]))
    torch.testing.assert_close(yaw, torch.tensor([math.pi]))


def test_off_table_flags_any_point_past_an_edge():
    pts = torch.tensor(
        [
            [[0.0, 0.0], [0.29, 0.19]],    # on
            [[0.0, 0.0], [0.0, 0.201]],    # past +y
            [[-0.301, 0.0], [0.0, 0.0]],   # past -x
        ]
    )
    assert tf.off_table(pts, half_x=HALF_X, half_y=HALF_Y).tolist() == [False, True, True]
