"""Write an n-flaps fold-shape group: the centre crease + n/2 non-crossing random creases in each half.

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_nflaps.py --n 4 [--count 32] [--seed 0]

Writes ``tasks/cloth/config/designs/nflaps{n}/nflaps{n}_NN-top-both.yaml`` and the group diagram beside them.
n = 2 is the 2flaps_any family's rule (one crease per half, ends on two different non-centre edges); for n/2 <= 2
creases per half they are drawn as a random non-crossing arrangement (nested or side by side,
``experiments/nov29_cloth_model_unification/illustrate_families.random_creases``), above that as nested creases
(``sheet_speed.nested_creases``: always valid). Creases never cross inside a half, so the plates form a tree:
n + 1 hinges, n + 2 plates. Hinges on the top face, both ways (as box2-top-both); the target is the half fold over
the centre crease. Coordinates in units of L = size / 2.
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
    v = round(float(v), 4) + 0.0
    return str(int(v)) if v == int(v) else f"{v:g}"


def _pts(poly):
    return "[" + ", ".join(f"[{_num(x)}, {_num(y)}]" for x, y in poly) + "]"


def design(i, n, seed, rng):
    import sheet_speed as ss

    ss.SIDE = 2.0                                   # the sheet frame [-1, 1]^2 (units of L)
    # No sliver plates: PhysX cannot cook a GPU convex hull for a very thin wedge (its collisions then fall back to
    # the CPU -- 8-flaps 2026-11-29: 34 plates, 30 min startup). Every plate's width (2 area / longest edge) at least
    # min(0.12, 0.6 / (k + 1)) L and every edge at least 0.05 L; redraw the sheet otherwise.
    k = max(1, n // 2)
    w_min = min(0.12, 0.6 / (k + 1))
    for _ in range(20000):
        pieces, joints = ss.flaps_sheet(n, rng)
        ok = True
        for p in pieces:
            P = np.asarray(p, float)
            e = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
            if e.min() < 0.05 or 2 * abs(ss._area(p)) / e.max() < w_min:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError(f"no {n}-flaps sheet without slivers in 20000 draws")
    pieces = [p if ss._area(p) > 0 else p[::-1] for p in pieces]
    cents = [ss._centroid(p) for p in pieces]
    # root: the left piece on the centre crease (contains (-eps, 0)); tree by BFS over the joints
    root = next(k for k, p in enumerate(pieces) if ss._inside(p, (-1e-4, 0.0)))
    adj = {k: [] for k in range(len(pieces))}
    for i0, i1, a, b in joints:
        adj[i0].append((i1, a, b))
        adj[i1].append((i0, a, b))
    names = {}
    for k in range(len(pieces)):
        names[k] = ("l" if cents[k][0] < 0 else "r") + f"{k}"
    parent, order, seen = {}, [root], {root}
    while order:
        u = order.pop(0)
        for v, a, b in adj[u]:
            if v not in seen:
                seen.add(v)
                parent[v] = (u, a, b)
                order.append(v)
    assert len(seen) == len(pieces), "crease graph is not connected"
    centre_child = next(v for v, (u, a, b) in parent.items() if abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9)
    grasp = next(k for k, p in enumerate(pieces) if ss._inside(p, (0.88, -0.88)))
    name = f"nflaps{n}_{i:02d}-top-both"
    plates = "\n".join(f"  {names[k]}: {_pts(pieces[k])}" for k in [root] + [k for k in range(len(pieces)) if k != root])
    hinges = "\n".join(f"  {names[v]}: [{names[u]}, {_pts([a, b])[1:-1]}]" for v, (u, a, b) in parent.items())
    text = f"""\
# {name}: half fold + {n // 2} non-crossing random creases in each half ({n} flaps), top-face hinges both ways
#
# One of the n-flaps family (make_nflaps.py --n {n}, seed {seed}). The creases never cross inside a half, so the
# plates form a tree: {len(joints)} hinges, {len(pieces)} plates. Coordinates in units of L = size / 2.
name: {name}
label: {n}-flaps {i:02d} ({len(pieces)} plates)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plates}
hinges:  # child: [parent, line start, line end]
{hinges}
seams: []
folds:  # name: [stage, ...]
  "half: right over left": [{{{names[centre_child]}: 180}}]
grasp: {{plate: {names[grasp]}, xy: [1, -1], inset: [-1, 1]}}
"""
    return name, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fs = _fold_shapes()
    out = REPO / f"isaacsimenvs/tasks/cloth/config/designs/nflaps{a.n}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for i in range(a.count):
        name, text = design(i, a.n, a.seed, rng)
        p = out / f"{name}.yaml"
        p.write_text(text)
        s = fs.load_design(p)              # validates: CCW plates, tree, area = sheet
        assert len(s.hinges) == a.n + 1, (name, len(s.hinges))
    print(f"wrote {a.count} nflaps{a.n} designs to {out}")


if __name__ == "__main__":
    main()
