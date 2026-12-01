"""The sheet and the table top: a start that keeps the whole sheet on the table, and the test for a
sheet that has left it. Simulator-free (torch only).

The table top is the rectangle ``|x| <= half_x, |y| <= half_y`` in the env frame (the table stands at
the env origin, ``ClothTask.sample_table``). The sheet is a square of side ``size``; at heading
``yaw`` its xy footprint reaches ``size / 2 * (|cos yaw| + |sin yaw|)`` from its centre on both axes.

**Start** (:func:`fit_start`). A heading at which the square cannot fit inside the table (less
``margin``) on the tighter axis is redrawn uniformly from the headings at which it can -- the same
distribution as rejection sampling, and headings that already fit are kept. The centre is then
drawn inside the part of its noise window (``window_lo .. window_hi``, the reach shift included)
where the whole footprint stays ``margin`` inside both edges, at the same relative place in that
window it was drawn at; when the window and that region do not overlap at all, the centre takes the
region's point nearest the window (a large sheet pushed toward the robot ends up against the
robot-side limit, not anywhere on the table).

**Left the table** (:func:`off_table`): any point's xy outside the table top. Given the plates'
polygon vertices it is exact for the mid-plane, since each plate is convex and so is the table top.
"""

from __future__ import annotations

import math

import torch

__all__ = ["fit_start", "max_fit_size", "off_table", "square_half_extent"]


def square_half_extent(size: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """``(n,)``: how far a square of side ``size`` at heading ``yaw`` reaches from its centre along
    x (and, the same, along y)."""
    return 0.5 * size * (torch.cos(yaw).abs() + torch.sin(yaw).abs())


def max_fit_size(half_x: float, half_y: float, margin: float) -> float:
    """The largest square that fits on the table, ``margin`` inside the edges, at heading 0."""
    return 2.0 * (min(half_x, half_y) - margin)


def _fit_yaw(size: torch.Tensor, yaw: torch.Tensor, room: float, u: torch.Tensor) -> torch.Tensor:
    """``yaw`` where the square fits in ``|.| <= room`` on both axes; elsewhere a heading drawn
    uniformly (from ``u`` in [0, 1)) among those that fit, in the same quarter turn."""
    # Square symmetry: the footprint depends on phi = yaw mod 90 deg only, and
    # |cos| + |sin| = sqrt(2) cos(phi - 45 deg); it fits for |phi - 45 deg| >= delta.
    ratio = (2.0 * room / size / math.sqrt(2.0)).clamp(max=1.0)
    delta = torch.acos(ratio)
    quarter = 0.5 * math.pi
    phi = torch.remainder(yaw, quarter)
    fits = (phi - 0.25 * math.pi).abs() >= delta
    v = u * (quarter - 2.0 * delta)  # uniform over the feasible length
    new_phi = torch.where(v <= 0.25 * math.pi - delta, v, v + 2.0 * delta)
    return torch.where(fits, yaw, yaw - phi + new_phi)


def _fit_axis(p: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, room: torch.Tensor) -> torch.Tensor:
    """The centre on one axis: ``p`` drawn in ``[lo, hi]``, moved to the same relative place in
    ``[lo, hi]`` intersected with ``[-room, room]``; the nearest point of ``[-room, room]`` when they
    do not overlap."""
    width = hi - lo
    frac = torch.where(width > 0.0, (p - lo) / width.clamp(min=1e-12), torch.full_like(p, 0.5)).clamp(0.0, 1.0)
    a = torch.maximum(lo, -room)
    b = torch.minimum(hi, room)
    inside = a + frac * (b - a)
    nearest = torch.where(lo > room, room, -room)
    return torch.where(a <= b, inside, nearest)


def fit_start(
    centre_xy: torch.Tensor,
    window_lo: torch.Tensor,
    window_hi: torch.Tensor,
    yaw: torch.Tensor,
    size: torch.Tensor,
    *,
    half_x: float,
    half_y: float,
    margin: float,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The start ``(centre_xy, yaw)`` of ``n`` sheets, with every point of each ``margin`` inside the
    table top (module doc).

    ``centre_xy`` (n, 2) env frame, drawn in its window ``window_lo .. window_hi`` (n, 2);
    ``yaw`` (n,); ``size`` (n,) the square's side; ``u`` (n,) uniform in [0, 1), used only where the
    heading has to be redrawn. Every sheet must fit at heading 0 (``max_fit_size``; the caller
    checks once, at startup).
    """
    room_x, room_y = half_x - margin, half_y - margin
    yaw = _fit_yaw(size, yaw, min(room_x, room_y), u)
    reach = square_half_extent(size, yaw)
    x = _fit_axis(centre_xy[:, 0], window_lo[:, 0], window_hi[:, 0], room_x - reach)
    y = _fit_axis(centre_xy[:, 1], window_lo[:, 1], window_hi[:, 1], room_y - reach)
    return torch.stack((x, y), dim=-1), yaw


def off_table(points_xy: torch.Tensor, *, half_x: float, half_y: float) -> torch.Tensor:
    """``(N,)`` bool: any of an env's points ``(N, P, 2)`` (env frame) outside the table top."""
    out = (points_xy[..., 0].abs() > half_x) | (points_xy[..., 1].abs() > half_y)
    return out.any(dim=-1)
