"""Write the 2flaps_any fold-shape group: the half fold plus one crease anywhere in each half.

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_2flaps_any.py [--n 32] [--seed 0]

Writes ``tasks/cloth/config/designs/2flaps_any/2flaps_any_NN-top-both.yaml`` and the group diagram
``2flaps_any.png`` beside them, drawn from the written YAMLs through ``fold_shapes.load_design``.

The generalisation of 2flaps+hinge (``make_2flaps_hinge.py``, whose four crease kinds are special cases): each
half gets ONE straight crease whose two ends lie on two DIFFERENT edges of the half's three non-centre edges
(top, bottom, outer). Each end is uniform along its edge, ends included (rounded to 0.01 L), so an end may sit at
an end of the centre crease (0, +-1) -- the old diag / fan kinds -- or at an outer corner. The halves are drawn
independently (no mirroring). A crease is redrawn until its flap -- the piece NOT holding the centre crease --
covers ``--flap_frac`` of the half and it is at least ``--min_len`` L long (its edge pair kept: the three
pairs top-bottom / top-outer / bottom-outer come out equally often).

A crease between two non-centre edges never crosses the centre crease's interior, so the four plates always form
the chain l_out - l_in - r_in - r_out (no seams), every plate a convex piece of a rectangle cut by one line.

Hinges: ``surface`` and bidirectional (-180..180 deg), as the box2 / strips ``-top-both`` designs training uses
(plate-plate contact on; a mid-plane hinge would put a folded ply inside its parent).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
DESIGNS = REPO / "isaacsimenvs/tasks/cloth/config/designs"
OUT_DIR = DESIGNS / "2flaps_any"
GROUP = "2flaps_any"
EDGES = ("top", "bottom", "outer")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


old = _load("make_2flaps_hinge", HERE / "make_2flaps_hinge.py")   # split, grasp, YAML helpers, diagram


def _edge_point(rng, edge: str):
    """A point on one non-centre edge of the LEFT half ([-1, 0] x [-1, 1]), uniform, ends included."""
    t = round(float(rng.uniform(0.0, 1.0)), 2)
    return {"top": (-t + 0.0, 1.0), "bottom": (-t + 0.0, -1.0), "outer": (-1.0, round(2 * t - 1, 2) + 0.0)}[edge]


def sample_half(rng, flap_frac, min_len):
    """``(kind, p, q)``: one crease of the LEFT half (mirror x for the right); kind = '<edge>-<edge>'."""
    a, b = rng.choice(len(EDGES), size=2, replace=False)   # the edge pair, uniform (kept while redrawing the ends,
    ea, eb = EDGES[a], EDGES[b]                            #   so the size checks do not skew it to top-bottom)
    while True:
        p, q = _edge_point(rng, ea), _edge_point(rng, eb)
        if math.dist(p, q) < min_len:
            continue
        try:
            _, flap = old.split(-1, p, q)
        except Exception:
            continue
        if len(flap) >= 3 and flap_frac[0] <= old._signed_area(flap) / 2.0 <= flap_frac[1]:
            return f"{ea}-{eb}", p, q


def design_yaml(i: int, n: int, seed: int, left, right) -> tuple[str, str]:
    (lk, lp, lq), (rk, rp, rq) = left, right
    l_in, l_out = old.split(-1, lp, lq)
    r_in, r_out = old.split(1, rp, rq)
    gp, gxy, gin = old._grasp(r_in, r_out)
    pts = old._pts
    name = f"{GROUP}_{i:0{max(2, len(str(n - 1)))}d}-top-both"
    text = f"""\
# {name}: half fold + one crease anywhere in each half (left {lk}, right {rk})
#
# One of the {n} 2flaps_any variants (diagram: 2flaps_any.png in this folder, numbered row by row), written by
# isaacsimenvs/scripts/visualization/rigid_cloth/make_2flaps_any.py (seed {seed}). Each half has one crease with its
# ends on two different non-centre edges (top / bottom / outer), drawn independently of the other half; it meets
# the centre crease at most at its ends (0, +-1), so the plates form a chain l_out - l_in - r_in - r_out and need
# no seam. Hinges on the top face, bending both ways (as box2-top-both). The target is the half fold; the flap
# folds give folded starts. Sheet size and slab are set per env by the recipe; `size` / `thickness` are nominal.
# Coordinates are in units of L = size / 2 (the sheet frame is [-1, 1]^2, +z up); fold angles in degrees, +180 =
# a full fold up and over onto the parent. Schema: fold_shapes.load_design.
name: {name}
label: 2flaps_any {i:02d}, left {lk} / right {rk} crease (4 plates)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
  l_in:  {pts(l_in)}
  l_out: {pts(l_out)}
  r_in:  {pts(r_in)}
  r_out: {pts(r_out)}
hinges:  # child: [parent, line start, line end]
  l_out: [l_in, {pts([lp, lq])[1:-1]}]
  r_in:  [l_in, [0, -1], [0, 1]]
  r_out: [r_in, {pts([rp, rq])[1:-1]}]
seams: []
folds:  # name: [stage, ...]; a stage turns its hinges together
  "half: right over left": [{{r_in: 180}}]
  "left flap": [{{l_out: 180}}]
  "right flap": [{{r_out: 180}}]
  "both flaps": [{{l_out: 180, r_out: 180}}]
grasp: {{plate: {gp}, xy: [{gxy[0]}, {gxy[1]}], inset: [{gin[0]}, {gin[1]}]}}  # viewer pinch point: xy * L + inset * 6 mm
"""
    return name, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--group", default="2flaps_any", help="output folder and name prefix (e.g. 2flaps_any_1000)")
    ap.add_argument("--no_diagram", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flap_frac", type=float, nargs=2, default=(0.15, 0.60))
    ap.add_argument("--min_len", type=float, default=0.8)
    a = ap.parse_args()
    global OUT_DIR, GROUP
    GROUP, OUT_DIR = a.group, DESIGNS / a.group
    fs = old._fold_shapes()
    rng = np.random.default_rng(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths, kinds = [], []
    for i in range(a.n):
        left = sample_half(rng, a.flap_frac, a.min_len)
        k, p, q = sample_half(rng, a.flap_frac, a.min_len)
        right = (k, (-p[0] + 0.0, p[1]), (-q[0] + 0.0, q[1]))
        name, text = design_yaml(i, a.n, a.seed, left, right)
        path = OUT_DIR / f"{name}.yaml"
        path.write_text(text)
        fs.load_design(path)  # validates: CCW plates, tree, area = sheet
        paths.append(path)
        kinds += [left[0], right[0]]
        print(f"{name}: left {left[0]:13s} right {right[0]}")
    out = OUT_DIR / f"{GROUP}.png"
    if not a.no_diagram:
        old.draw(fs, paths[:32], out)
    print("crease kinds:", {k: kinds.count(k) for k in sorted(set(kinds))})
    print("wrote", out)


if __name__ == "__main__":
    main()
