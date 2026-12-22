"""The Play tools' surfaces: point samples and an exact signed distance function.

A procedural tool (``utils/generate_objects.py``) is one link of 1-2 collision primitives: boxes, and
cylinders the URDF importer turns into capsules (the capsule's cylinder part is the URDF ``length``,
its caps the URDF ``radius``, axis local z). This module reads those primitives and gives, in the
tool's root-link frame:

* ``sample_surface`` -- points uniform by area over the tool's OUTER surface: every face of every
  primitive, minus the parts inside another primitive (the handle-head junction);
* ``EnvShapes.sdf``  -- the exact signed distance to the tool (the union of its primitives: the min),
  batched over envs whose tools differ.

The goal distance of the point-cloud mode (``EnvShapes.surface_distance``) is the two-sided
(Hausdorff) distance between the tool's surface where it is and where the goal puts it:

    d = max( max_k |sdf_cur(goal_pts_k)|, max_k |sdf_goal(cur_pts_k)| )

It is 0 exactly when the two surfaces coincide, so a goal the tool reaches through any of its
symmetries (a box turned 180 deg about an axis, a capsule handle turned about its own) counts, and
it has no sampling floor (a point-to-point Chamfer distance has one at the sample spacing, ~1 cm here).

numpy for the per-asset preprocessing, torch for the per-step batched parts. No simulator.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

__all__ = ["Primitive", "parse_primitives", "sample_surface", "surface_area", "ShapeBank", "EnvShapes",
           "matrix_from_quat"]

BOX, CAPSULE = 0, 1
MAX_PRIMS = 2
"""Primitives per tool: handle + head (generate_objects.py)."""


@dataclass
class Primitive:
    kind: int                 # BOX | CAPSULE
    rot: np.ndarray           # (3, 3) primitive frame -> link frame
    pos: np.ndarray           # (3,)
    half: np.ndarray          # (3,) box half extents; capsule: (radius, radius, half cylinder length)

    @property
    def radius(self) -> float:
        return float(self.half[0])

    @property
    def half_len(self) -> float:
        return float(self.half[2])


def _rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def parse_primitives(urdf_path: str | Path) -> list[Primitive]:
    """The collision primitives of a single-link procedural tool, in its link frame."""
    root = ET.parse(urdf_path).getroot()
    links = root.findall("link")
    if len(links) != 1:
        raise ValueError(f"{urdf_path}: expected a single-link object, got {len(links)} links")
    prims = []
    for col in links[0].findall("collision"):
        origin = col.find("origin")
        xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()]) if origin is not None else np.zeros(3)
        rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split()) if origin is not None else (0.0, 0.0, 0.0)
        geom = col.find("geometry")
        box, cyl = geom.find("box"), geom.find("cylinder")
        if box is not None:
            half = np.array([float(v) for v in box.get("size").split()]) / 2.0
            prims.append(Primitive(BOX, _rpy_matrix(rpy), xyz, half))
        elif cyl is not None:
            r, length = float(cyl.get("radius")), float(cyl.get("length"))
            prims.append(Primitive(CAPSULE, _rpy_matrix(rpy), xyz, np.array([r, r, length / 2.0])))
        else:
            raise ValueError(f"{urdf_path}: unsupported collision geometry {[c.tag for c in geom]} "
                             "(the point-cloud mode needs a procedural box / cylinder tool)")
    if not 1 <= len(prims) <= MAX_PRIMS:
        raise ValueError(f"{urdf_path}: expected 1-{MAX_PRIMS} collision primitives, got {len(prims)}")
    return prims


# ----------------------------------------------------------------------------
# numpy: per-primitive SDF and surface samples (asset preprocessing)
# ----------------------------------------------------------------------------


def _sdf_prim_np(p: Primitive, x: np.ndarray) -> np.ndarray:
    local = (x - p.pos) @ p.rot                                  # R^T (x - t), row vectors
    if p.kind == BOX:
        q = np.abs(local) - p.half
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    z = np.clip(local[..., 2], -p.half_len, p.half_len)
    d = local.copy()
    d[..., 2] -= z
    return np.linalg.norm(d, axis=-1) - p.radius


def _prim_area(p: Primitive) -> float:
    if p.kind == BOX:
        a, b, c = 2.0 * p.half
        return 2.0 * (a * b + b * c + a * c)
    r, h = p.radius, 2.0 * p.half_len
    return 2.0 * math.pi * r * h + 4.0 * math.pi * r * r


def _sample_prim(p: Primitive, n: int, rng: np.random.Generator) -> np.ndarray:
    if p.kind == BOX:
        h = p.half
        areas = np.array([h[1] * h[2], h[1] * h[2], h[0] * h[2], h[0] * h[2], h[0] * h[1], h[0] * h[1]])
        face = rng.choice(6, size=n, p=areas / areas.sum())
        local = (2.0 * rng.random((n, 3)) - 1.0) * h
        axis, sign = face // 2, np.where(face % 2 == 0, 1.0, -1.0)
        local[np.arange(n), axis] = sign * h[axis]
    else:
        r, hl = p.radius, p.half_len
        side, caps = 2.0 * math.pi * r * 2.0 * hl, 4.0 * math.pi * r * r
        on_side = rng.random(n) < side / (side + caps)
        local = np.zeros((n, 3))
        th = 2.0 * math.pi * rng.random(n)
        local[:, 0], local[:, 1] = r * np.cos(th), r * np.sin(th)
        local[:, 2] = (2.0 * rng.random(n) - 1.0) * hl
        # caps: uniform on a sphere of radius r, shifted to the end it lies on
        m = int((~on_side).sum())
        v = rng.normal(size=(m, 3))
        v = r * v / np.linalg.norm(v, axis=1, keepdims=True)
        v[:, 2] += np.where(v[:, 2] >= 0.0, hl, -hl)
        local[~on_side] = v
    return local @ p.rot.T + p.pos


def surface_area(prims: list[Primitive]) -> float:
    """Sum of the primitives' areas (an upper bound on the outer surface; the overlap is small)."""
    return float(sum(_prim_area(p) for p in prims))


def sample_surface(prims: list[Primitive], k: int, rng: np.random.Generator, tol: float = 1e-5) -> np.ndarray:
    """``(k, 3)`` points uniform by area on the tool's outer surface (link frame)."""
    areas = np.array([_prim_area(p) for p in prims])
    out, have = [], 0
    while have < k:
        m = 4 * k
        which = rng.choice(len(prims), size=m, p=areas / areas.sum())
        pts = np.concatenate([_sample_prim(p, int((which == i).sum()), rng) for i, p in enumerate(prims)])
        own = np.concatenate([np.full(int((which == i).sum()), i) for i in range(len(prims))])
        keep = np.ones(len(pts), dtype=bool)
        for i, p in enumerate(prims):          # drop what lies inside ANOTHER primitive
            other = own != i
            keep[other] &= _sdf_prim_np(p, pts[other]) > -tol
        pts = pts[keep]
        out.append(pts)
        have += len(pts)
    pts = np.concatenate(out)
    return pts[rng.permutation(len(pts))[:k]].astype(np.float32)


# ----------------------------------------------------------------------------
# torch
# ----------------------------------------------------------------------------


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of unit wxyz quaternions ``(..., 4)`` -> ``(..., 3, 3)``: each basis vector
    rotated as ``e + w t + v x t``, ``t = 2 v x e``."""
    e = torch.eye(3, device=q.device, dtype=q.dtype)
    v = q[..., None, 1:].expand(*q.shape[:-1], 3, 3)                   # (..., 3 basis vectors, xyz)
    t = 2.0 * torch.linalg.cross(v, e.expand_as(v))
    return (e + q[..., :1, None] * t + torch.linalg.cross(v, t)).transpose(-1, -2)


class ShapeBank:
    """Every pool tool's primitives and surface samples as padded tensors, indexed by asset.

    Surface samples are drawn once per tool: ``k_fixed`` (the scored set, in random order, so any
    prefix is a uniform subset) and ``k_pool`` (the observed clouds are redrawn from it every step).
    """

    def __init__(self, urdf_paths, device, k_fixed: int = 256, k_pool: int = 4096, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        a = len(urdf_paths)
        kind = np.zeros((a, MAX_PRIMS), dtype=np.int64)
        valid = np.zeros((a, MAX_PRIMS), dtype=bool)
        rot = np.tile(np.eye(3), (a, MAX_PRIMS, 1, 1))
        pos = np.zeros((a, MAX_PRIMS, 3))
        half = np.ones((a, MAX_PRIMS, 3))
        fixed = np.zeros((a, k_fixed, 3), dtype=np.float32)
        pool = np.zeros((a, k_pool, 3), dtype=np.float32)
        area = np.zeros(a, dtype=np.float32)
        for i, path in enumerate(urdf_paths):
            prims = parse_primitives(path)
            for j, p in enumerate(prims):
                kind[i, j], valid[i, j], rot[i, j], pos[i, j], half[i, j] = p.kind, True, p.rot, p.pos, p.half
            fixed[i] = sample_surface(prims, k_fixed, rng)
            pool[i] = sample_surface(prims, k_pool, rng)
            area[i] = surface_area(prims)
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
        self.kind, self.valid = t(kind, torch.long), t(valid, torch.bool)
        self.rot, self.pos, self.half = t(rot), t(pos), t(half)
        self.fixed, self.pool, self.area = t(fixed), t(pool), t(area)


class EnvShapes:
    """The bank bound to the envs' tools. Every env keeps its tool for the whole run, so its primitives
    and scored samples are gathered once here; the pool is indexed in the bank's."""

    def __init__(self, bank: ShapeBank, asset: torch.Tensor) -> None:
        self.bank, self.asset = bank, asset
        self.rot, self.pos, self.half = bank.rot[asset], bank.pos[asset], bank.half[asset]   # (N,P,3,3) (N,P,3) (N,P,3)
        self.is_box = (bank.kind[asset] == BOX).unsqueeze(-1)                                  # (N,P,1)
        # An unused primitive slot never wins the min: +inf added to its distance.
        self.pad = torch.where(bank.valid[asset], 0.0, float("inf")).unsqueeze(-1)             # (N,P,1)
        self.fixed = bank.fixed[asset]                                                         # (N,K,3)
        self.area = bank.area[asset]

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (N, K, 3) in each env's tool frame -> signed distance (N, K)."""
        local = torch.matmul(x.unsqueeze(1) - self.pos.unsqueeze(2), self.rot)                # (N,P,K,3): R^T (x - t)
        h = self.half.unsqueeze(2)                                                             # (N,P,1,3)
        q = local.abs() - h
        box = torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.max(dim=-1).values.clamp(max=0.0)
        hl = h[..., 2]
        dz = local[..., 2] - torch.maximum(torch.minimum(local[..., 2], hl), -hl)
        cap = torch.sqrt(local[..., 0] ** 2 + local[..., 1] ** 2 + dz ** 2) - h[..., 0]
        return (torch.where(self.is_box, box, cap) + self.pad).min(dim=1).values

    def points_w(self, pos, quat, which: str = "fixed", k: int | None = None) -> torch.Tensor:
        """Surface samples at a pose: ``pos`` (N, 3), ``quat`` (N, 4) wxyz -> (N, K, 3).

        ``which="fixed"``: the first ``k`` scored samples (all by default), the same points every
        call; ``"pool"``: ``k`` points drawn afresh from the tool's pool."""
        if which == "fixed":
            local = self.fixed if k is None else self.fixed[:, :k]
        else:
            local = self.pool_local(int(k))
        return self.to_world(local, pos, quat)

    def pool_local(self, k: int) -> torch.Tensor:
        """``k`` points drawn afresh from each env's tool pool, in the tool's frame: (N, k, 3)."""
        idx = torch.randint(0, self.bank.pool.shape[1], (self.asset.shape[0], int(k)), device=self.asset.device)
        return self.bank.pool[self.asset.unsqueeze(1), idx]                                    # one gather

    @staticmethod
    def to_world(local: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        """Tool-frame points (N, K, 3) at a pose: ``pos`` (N, 3), ``quat`` (N, 4) wxyz."""
        return torch.matmul(local, matrix_from_quat(quat).transpose(1, 2)) + pos.unsqueeze(1)

    def surface_distance(self, pos_a, quat_a, pos_b, quat_b) -> tuple[torch.Tensor, torch.Tensor]:
        """Two-sided distance between the tool at pose a and at pose b: ``(max, mean)`` (N,) [m]."""
        ra, rb = matrix_from_quat(quat_a), matrix_from_quat(quat_b)
        s, k = self.fixed, self.fixed.shape[1]
        rel = torch.matmul(ra.transpose(1, 2), rb)                                             # R_a^T R_b
        dt_ab = torch.matmul((pos_b - pos_a).unsqueeze(1), ra)                                 # (N,1,3): R_a^T (t_b - t_a)
        dt_ba = torch.matmul((pos_a - pos_b).unsqueeze(1), rb)
        # b's samples in a's frame, then a's samples in b's frame: one SDF pass
        x = torch.cat((torch.matmul(s, rel.transpose(1, 2)) + dt_ab, torch.matmul(s, rel) + dt_ba), dim=1)
        d = self.sdf(x).abs()
        da, db = d[:, :k], d[:, k:]
        return torch.maximum(da.max(dim=1).values, db.max(dim=1).values), 0.5 * (da.mean(dim=1) + db.mean(dim=1))
