"""Write an n-mesh fold-shape design: n x n cells, each split into 4 triangles by both diagonals (X).

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_nmesh.py --n 2

Writes ``tasks/cloth/config/designs/nmesh/nmesh{n}-top-both.yaml``. Every shared triangle edge is a crease. The
crease graph has loops, so the articulation takes a spanning tree of them as HINGES (revolute joints with the
material's bending stiffness) and closes every other crease with a SEAM (a revolute loop-closure joint outside the
articulation, ``assets.write_shape_usd``; seams carry no drive). The tree is built half by half (left half from
the root, right half from the plate across the centre crease) and joins the halves by exactly ONE centre-crease
hinge, so the half fold is that hinge at 180 deg with every other joint at 0 (the remaining centre-crease edges are
seams on the same line, consistent with it). Top-face hinges both ways, as box2-top-both. Units of L = size / 2.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "experiments/nov29_cloth_model_unification"
sys.path.insert(0, str(EXP))


def _fold_shapes():
    path = REPO / "isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py"
    spec = importlib.util.spec_from_file_location("fold_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fold_shapes"] = mod
    spec.loader.exec_module(mod)
    return mod


def _num(v):
    v = round(float(v), 6) + 0.0
    return str(int(v)) if v == int(v) else f"{v:g}"


def _pts(poly):
    return "[" + ", ".join(f"[{_num(x)}, {_num(y)}]" for x, y in poly) + "]"


def main():
    import sheet_speed as ss

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    ss.SIDE = 2.0
    tris, joints = ss.mesh_sheet(a.n)
    tris = [t if ss._area(t) > 0 else t[::-1] for t in tris]
    cents = [ss._centroid(t) for t in tris]
    side = ["l" if c[0] < 0 else "r" for c in cents]
    names = [f"{side[i]}{i}" for i in range(len(tris))]
    centre = [j for j in joints if abs(j[2][0]) < 1e-9 and abs(j[3][0]) < 1e-9]
    adj = {i: [] for i in range(len(tris))}
    for j in joints:
        if j not in centre:
            adj[j[0]].append((j[1], j))
            adj[j[1]].append((j[0], j))
    root = min((i for i in range(len(tris)) if side[i] == "l"), key=lambda i: (abs(cents[i][0] + 0.5), abs(cents[i][1])))
    bridge = centre[0]
    right0 = bridge[0] if side[bridge[0]] == "r" else bridge[1]
    left0 = bridge[1] if right0 == bridge[0] else bridge[0]
    parent, used = {}, {id(bridge)}
    for start in (root, right0):
        seen, order = {start}, [start]
        while order:
            u = order.pop(0)
            for v, j in adj[u]:
                if v not in seen and side[v] == side[start]:
                    seen.add(v)
                    parent[v] = (u, j)
                    used.add(id(j))
                    order.append(v)
    parent[right0] = (left0, bridge)
    assert len(parent) == len(tris) - 1, "tree does not span"
    # the left half's tree must reach left0 from root; it does (connected half)
    seams = [j for j in joints if id(j) not in used]
    grasp = next(i for i, t in enumerate(tris) if ss._inside(t, (0.88, -0.88)))
    name = f"nmesh{a.n}-top-both"
    hinge_lines = "\n".join(f"  {names[v]}: [{names[u]}, {_pts([j[2], j[3]])[1:-1]}]" for v, (u, j) in parent.items())
    seam_lines = "\n".join(f"  - [{names[j[0]]}, {names[j[1]]}, {_pts([j[2], j[3]])[1:-1]}]" for j in seams)
    plate_lines = "\n".join(f"  {names[i]}: {_pts(tris[i])}" for i in [root] + [i for i in range(len(tris)) if i != root])
    text = f"""\
# {name}: {a.n} x {a.n} cells, each split into 4 triangles by both diagonals; every shared edge a crease
#
# make_nmesh.py --n {a.n}: {len(tris)} triangles, {len(joints)} creases = {len(parent)} hinges (a spanning tree, one of
# them on the centre crease) + {len(seams)} seams (loop closures, no drive). Units of L = size / 2.
name: {name}
label: {a.n}-mesh ({len(tris)} triangles, {len(joints)} creases)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plate_lines}
hinges:  # child: [parent, line start, line end]
{hinge_lines}
seams:  # [plate1, plate2, line start, line end]
{seam_lines}
folds:
  "half: right over left": [{{{names[right0]}: 180}}]
grasp: {{plate: {names[grasp]}, xy: [1, -1], inset: [-1, 1]}}
"""
    out = REPO / "isaacsimenvs/tasks/cloth/config/designs/nmesh"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.yaml"
    p.write_text(text)
    s = _fold_shapes().load_design(p)
    print(f"wrote {p}: {len(s.plates)} plates, {len(s.hinges)} hinges, {len(s.seams)} seams")


if __name__ == "__main__":
    main()
