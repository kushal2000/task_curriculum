"""Fold-shape families: an env gets a (design, geometry) pair instead of a pool shape and a drawn size.

A family is a folder under ``fold_shapes.DESIGN_DIR`` with its design YAMLs and a ``family.yaml``
(``fold_shapes.FAMILY_FILE``; written by ``scripts/visualization/rigid_cloth/make_fold_families.py``):

    family: center_precise_vert
    size_bins: [[0.1, 0.11875], ...]   # [lo, hi) m, or null: one shape serves every sheet size
    designs: {d0: "label", ...}
    geometries: [[side m, aspect], ...]  # the family's geometries (100 in every family make_fold_families.py writes)
    shapes: {name: [design, aspect, size bin or null]}

An env's sheet side and aspect come from its geometry row; its pool shape is the one written for (design, the
row's aspect, the size bin holding the row's side). Aspect is part of a pool shape (it turns slanted creases), the
side is not: every env is built at its own side anyway (``FoldPoolCfg.size_range``). A size bin exists for
designs laid out in mm (the center precise decoys): each bin's shape is in units of L at the bin centre.

``assign`` splits the envs over the families by weight (largest remainder, at least one env each) and, inside a
family, cycles through a seeded permutation of every (design, geometry) pair, so each pair gets the same number of
envs (+-1). Only the shapes some env uses become pool shapes.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from . import fold_shapes as fs

__all__ = ["Family", "FamilyAssignment", "assign", "load_family"]


@dataclass(frozen=True)
class Family:
    name: str
    folder: str
    designs: tuple[str, ...]
    geometries: tuple[tuple[float, float], ...]  # (side m, aspect)
    size_bins: tuple[tuple[float, float], ...] | None
    shapes: dict  # (design, aspect, size bin | None) -> pool shape name

    def size_bin(self, side: float) -> int | None:
        if self.size_bins is None:
            return None
        for k, (lo, hi) in enumerate(self.size_bins):
            if lo - 1e-12 <= side < hi - 1e-12:
                return k
        raise ValueError(f"family {self.name}: sheet side {side} m is in none of its size bins {self.size_bins}")

    def shape_for(self, design: str, geometry: int) -> str:
        side, aspect = self.geometries[geometry]
        key = (design, aspect, self.size_bin(side))
        if key not in self.shapes:
            raise ValueError(f"family {self.name}: no shape for design {design}, aspect {aspect}, size bin {key[2]}")
        return self.shapes[key]


@functools.lru_cache(maxsize=None)
def load_family(folder: str) -> Family:
    """The family in ``DESIGN_DIR / folder`` (e.g. ``strips``)."""
    path = fs.DESIGN_DIR / folder / fs.FAMILY_FILE
    if not path.is_file():
        raise ValueError(f"fold family {folder!r}: no {path}")
    d = yaml.safe_load(Path(path).read_text())
    bins = d.get("size_bins")
    shapes = {}
    for name, (design, aspect, b) in d["shapes"].items():
        fs.shape(name)  # unknown names fail with the known list
        if abs(float(fs.shape(name).aspect) - float(aspect)) > 1e-9:
            raise ValueError(f"family {folder}: {name} is listed at aspect {aspect}, its design says {fs.shape(name).aspect}")
        shapes[(str(design), float(aspect), None if b is None else int(b))] = name
    fam = Family(
        name=str(d["family"]),
        folder=folder,
        designs=tuple(str(k) for k in d["designs"]),
        geometries=tuple((float(s), float(a)) for s, a in d["geometries"]),
        size_bins=None if bins is None else tuple((float(lo), float(hi)) for lo, hi in bins),
        shapes=shapes,
    )
    for design in fam.designs:  # every (design, geometry) pair has its shape
        for g in range(len(fam.geometries)):
            fam.shape_for(design, g)
    return fam


@dataclass
class FamilyAssignment:
    shape_names: list[str]  # the pool, family by family in the order given
    env_shape: np.ndarray  # (N,) index into shape_names
    env_size: np.ndarray  # (N,) sheet side [m]
    env_family: np.ndarray  # (N,) index into the families given
    env_design: list[str]  # (N,)
    env_geometry: np.ndarray  # (N,) row of the env's family's geometries
    families: list[Family]


def _largest_remainder(weights, n: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"fold_pool.families weights must be non-negative with a positive sum, got {list(weights)}")
    if n < len(w):
        raise ValueError(f"fold_pool.families: {n} envs cannot carry {len(w)} families (one env each at least)")
    share = w / w.sum() * n
    cnt = np.maximum(1, np.floor(share)).astype(int)
    while cnt.sum() > n:
        cnt[np.argmax(cnt)] -= 1
    order = np.argsort(-(share - np.floor(share)), kind="stable")
    for i in range(n - int(cnt.sum())):
        cnt[order[i % len(w)]] += 1
    return cnt


def assign(families: dict[str, float], num_envs: int, seed: int, designs: list[str] | None = None,
           aspects: list[float] | None = None) -> FamilyAssignment:
    """Every env's family, (design, geometry) pair, pool shape and sheet side. ``designs``: only these
    designs of each family (``fold_pool.family_designs``: ``d2`` in every family, ``strips/d2`` in that one); None: all of them. ``aspects``: only the geometry
    rows with one of these aspects (``fold_pool.family_aspects``); None: all of them."""
    fams = [load_family(f) for f in families]
    counts = _largest_remainder(list(families.values()), num_envs)
    rng = np.random.default_rng(seed)
    rows = []  # (family index, design, geometry, shape name)
    for i, (fam, n_f) in enumerate(zip(fams, counts)):
        kept = [d for d in fam.designs if designs is None or d in designs or f"{fam.name}/{d}" in designs]
        if not kept:
            raise ValueError(f"fold_pool.family_designs {designs}: family {fam.name} has none of them ({list(fam.designs)})")
        rows_kept = [g for g, (_side, aspect) in enumerate(fam.geometries)
                     if aspects is None or any(abs(aspect - float(a)) < 1e-9 for a in aspects)]
        if not rows_kept:
            raise ValueError(f"fold_pool.family_aspects {aspects}: family {fam.name} has no geometry with such an aspect")
        pairs = [(d, g) for d in kept for g in rows_kept]
        perm = rng.permutation(len(pairs))
        for j in range(int(n_f)):
            d, g = pairs[perm[j % len(pairs)]]
            rows.append((i, d, g, fam.shape_for(d, g)))
    order = rng.permutation(num_envs)  # mix the families over the env ids (every SAPG block sees all of them)
    rows = [rows[k] for k in order]
    used = {r[3] for r in rows}
    names = [n for fam in fams for n in fam.shapes.values() if n in used]
    index = {n: k for k, n in enumerate(names)}
    return FamilyAssignment(
        shape_names=names,
        env_shape=np.array([index[r[3]] for r in rows], dtype=np.int64),
        env_size=np.array([fams[r[0]].geometries[r[2]][0] for r in rows], dtype=np.float64),
        env_family=np.array([r[0] for r in rows], dtype=np.int64),
        env_design=[r[1] for r in rows],
        env_geometry=np.array([r[2] for r in rows], dtype=np.int64),
        families=fams,
    )
