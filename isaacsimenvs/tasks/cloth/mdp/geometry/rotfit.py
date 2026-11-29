"""The least-squares rotation of a 3x3 cross-covariance without an SVD: Horn's quaternion method.

Kabsch fits ``R = V diag(1, 1, det(V U^T)) U^T`` from ``H = U S V^T``; a batched 3x3 SVD is a cuSOLVER call
that cannot be fused (and dominated the eager fold fit). The same proper rotation -- reflection-corrected by
construction -- is the dominant eigenvector of Horn's symmetric 4x4 matrix ``N(H)`` (a unit quaternion).
Here it is found with fused elementwise math only:

* shift ``N`` by ``2 ||H||_F`` (>= its spectral radius) so the wanted eigenvalue is the largest in magnitude;
* square the shifted matrix ``SQUARINGS`` times, renormalising (``M^(2^k)`` -> the projector on that
  eigenvector; for a planar patch the gap is still wide, relative gap ~1e-2 for a
  10:1 rectangle, 2^20 powers resolve gaps down to ~1e-5);
* take the projector's largest column and refine it with ``POWER_STEPS`` power steps on ``M``.

A degenerate ``H`` (collinear or coincident points: the eigenvalue tie leaves the SVD's answer arbitrary
too) gives some unit quaternion; a non-finite one is left to the callers' identity fallback.
Measured against the SVD fit on real env states: ``compile_equivalence.py``.
"""

from __future__ import annotations

import os

import torch

__all__ = ["horn_quat_wxyz", "quat_to_matrix", "fit_rotation", "svd_fit_rotation", "best_rotation", "USE_SVD"]

#: The reference: the batched SVD (``V diag(1, 1, det) U^T``) every fit used before (the equivalence check).
USE_SVD = os.environ.get("CLOTH_ROTFIT_SVD", "0") == "1"  # CLOTH_ROTFIT_SVD=1: the reference (benchmarks, checks)

SQUARINGS = 20
POWER_STEPS = 3


def _horn_matrix(h: torch.Tensor) -> torch.Tensor:
    """``(N, 4, 4)`` Horn's matrix of ``h = sum_k p_k q_k^T`` (``R p ~ q``)."""
    sxx, sxy, sxz = h[:, 0, 0], h[:, 0, 1], h[:, 0, 2]
    syx, syy, syz = h[:, 1, 0], h[:, 1, 1], h[:, 1, 2]
    szx, szy, szz = h[:, 2, 0], h[:, 2, 1], h[:, 2, 2]
    rows = (
        (sxx + syy + szz, syz - szy, szx - sxz, sxy - syx),
        (syz - szy, sxx - syy - szz, sxy + syx, szx + sxz),
        (szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy),
        (sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz),
    )
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _sym_square(a: dict) -> dict:
    """The square of a symmetric 4x4 matrix given as its 10 upper entries (each ``(N,)``)."""
    def e(i, j):
        return a[(i, j) if i <= j else (j, i)]
    return {(i, j): e(i, 0) * e(0, j) + e(i, 1) * e(1, j) + e(i, 2) * e(2, j) + e(i, 3) * e(3, j)
            for i in range(4) for j in range(i, 4)}


def horn_quat_wxyz(h: torch.Tensor) -> torch.Tensor:
    """``(N, 4)`` unit wxyz quaternion of the proper rotation ``R`` maximising ``tr(R^T ...)``, i.e. Kabsch's
    determinant-corrected fit of ``h`` ``(N, 3, 3)``. Sign arbitrary.

    Written entry by entry on ``(N,)`` tensors (the 10 entries of the symmetric 4x4): no batched 4x4 matmul, so
    the whole iteration is elementwise and Inductor fuses it into one kernel."""
    n = _horn_matrix(h)
    scale = 2.0 * h.flatten(1).norm(dim=1).clamp(min=1e-30)
    m = {(i, j): n[:, i, j] / scale + (1.0 if i == j else 0.0) for i in range(4) for j in range(i, 4)}  # PSD, in [0, 2]
    p = m
    for _ in range(SQUARINGS):
        p = _sym_square(p)
        vals = [v.abs() for v in p.values()]
        top = vals[0]
        for v in vals[1:]:
            top = torch.maximum(top, v)     # chained, not stack + amax: stays elementwise (one fused kernel)
        top = top.clamp(min=1e-30)
        p = {k: v / top for k, v in p.items()}

    def entry(d, i, j):
        return d[(i, j) if i <= j else (j, i)]

    # The projector's largest column (ties: the first, as argmax), then power steps on m.
    cols = [[entry(p, i, j) for i in range(4)] for j in range(4)]
    norm2 = [c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3] for c in cols]
    v, best = list(cols[0]), norm2[0]
    for j in range(1, 4):
        take = norm2[j] > best             # ties: the first, as argmax
        v = [torch.where(take, cols[j][i], v[i]) for i in range(4)]
        best = torch.where(take, norm2[j], best)

    def normalised(v):
        inv = 1.0 / torch.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).clamp(min=1e-30)
        return [x * inv for x in v]

    for _ in range(POWER_STEPS):
        v = normalised(v)
        v = [entry(m, i, 0) * v[0] + entry(m, i, 1) * v[1] + entry(m, i, 2) * v[2] + entry(m, i, 3) * v[3] for i in range(4)]
    return torch.stack(normalised(v), dim=-1)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """``(N, 3, 3)`` rotation matrix of the unit wxyz quaternion ``q`` ``(N, 4)``."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), dim=-1).view(-1, 3, 3)


def fit_rotation(h: torch.Tensor) -> torch.Tensor:
    """``(N, 3, 3)``: Kabsch's ``V diag(1, 1, det(V U^T)) U^T`` of ``h``, SVD-free."""
    return quat_to_matrix(horn_quat_wxyz(h))


def svd_fit_rotation(h: torch.Tensor) -> torch.Tensor:
    """The SVD reference of :func:`fit_rotation` (the fits' former arithmetic)."""
    u, _, vh = torch.linalg.svd(h)
    v = vh.transpose(-2, -1)
    d = torch.ones((h.shape[0], 3), device=h.device, dtype=h.dtype)
    d[:, 2] = torch.linalg.det(v @ u.transpose(-2, -1))
    return v @ torch.diag_embed(d) @ u.transpose(-2, -1)


def best_rotation(h: torch.Tensor) -> torch.Tensor:
    """``fit_rotation`` (or the SVD reference with ``USE_SVD``)."""
    return svd_fit_rotation(h) if USE_SVD else fit_rotation(h)
