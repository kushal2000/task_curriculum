"""Build locked 1000-sheet design sets with N creases besides the fold: N/2 per half, vertical or random.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov29_cloth_model_unification/build_locked_families.py --n 4 6 8 [--seed 1]

For each N writes ``designs/{N}strips_any_1000_locked/`` (vertical creases, parallel to the fold) and
``designs/{N}flaps_any_1000_locked/`` (random non-crossing creases, ``make_nflaps.design``: the n-flaps rule, no
sliver plates). File i of every set is sheet i of the v18 sets (its length x width x thickness copied from
``box2_1000_locked``), so all locked sets share their sheets file by file. Each file carries the same locked block
as v18's (``lock_designs.block``: geometry, plates, hinges at that size with factor / correction / welded-in-simple,
the simple-hinge crease); ``allowed`` stays null until a hold check runs (``lock_designs.py --refresh``).

Vertical rule (matched to the random family's): the N/2 creases of a half sit at |x| = u_1 < ... < u_k (units of
L = size / 2), drawn uniformly in [0.1, 0.9] with every strip at least 0.1 L wide (no slivers); halves independent.
Plates chain outward from the fold: l0 (root) - l1 - ... and r0 (over the fold) - r1 - ....
Each set is built in a staging folder outside designs/, validated, moved in whole, and the full design registry is
loaded once more before returning (a duplicate name or an unloadable file would stop every job at startup).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
D = REPO / "isaacsimenvs/tasks/cloth/config/designs"
sys.path.insert(0, str(HERE))
import lock_designs as ld  # noqa: E402  (fold_shapes, block)

spec = importlib.util.spec_from_file_location("make_nflaps", REPO / "isaacsimenvs/scripts/visualization/rigid_cloth/make_nflaps.py")
mnf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mnf)


def _n(v):
    v = round(float(v), 4) + 0.0
    return str(int(v)) if v == int(v) else f"{v:g}"


def _pts(poly):
    return "[" + ", ".join(f"[{_n(x)}, {_n(y)}]" for x, y in poly) + "]"


def vertical(i: int, n: int, name: str, rng) -> str:
    k = n // 2

    def cuts():
        for _ in range(10000):
            u = np.sort(rng.uniform(0.1, 0.9, k)).round(2)
            if np.all(np.diff(np.concatenate(([0.0], u, [1.0]))) >= 0.1):
                return u
        raise RuntimeError("no vertical cuts")

    ul, ur = cuts(), cuts()
    xl = [0.0] + [-float(x) for x in ul] + [-1.0]
    xr = [0.0] + [float(x) for x in ur] + [1.0]
    plates, hinges = [], []
    for j in range(k + 1):   # left strip j between x = xl[j+1] and xl[j] (CCW)
        a, b = xl[j + 1], xl[j]
        plates.append((f"l{j}", [(b, 1), (a, 1), (a, -1), (b, -1)]))
        if j:
            hinges.append((f"l{j}", f"l{j - 1}", (a := xl[j], 1.0), (a, -1.0)))
    for j in range(k + 1):
        a, b = xr[j], xr[j + 1]
        plates.append((f"r{j}", [(a, -1), (b, -1), (b, 1), (a, 1)]))
        hinges.append((f"r{j}", "l0" if j == 0 else f"r{j - 1}", (xr[j], -1.0), (xr[j], 1.0)))
    plates_txt = "\n".join(f"  {nm}: {_pts(p)}" for nm, p in plates)
    hinges_txt = "\n".join(f"  {c}: [{p}, {_pts([a, b])[1:-1]}]" for c, p, a, b in hinges)
    return f"""\
# {name}: half fold + {k} random vertical creases in each half ({n} creases), top-face hinges both ways
#
# The vertical counterpart of the {n}flaps_any set (build_locked_families.py): creases parallel to the fold at
# |x| = left {', '.join(_n(x) for x in ul)} / right {', '.join(_n(x) for x in ur)} L, every strip >= 0.1 L. A chain
# outward from the fold: {n + 1} hinges, {n + 2} plates. Coordinates in units of L = size / 2.
name: {name}
label: {n} vertical creases, sheet {i} ({n + 2} plates)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plates_txt}
hinges:  # child: [parent, line start, line end]
{hinges_txt}
seams: []
folds:  # name: [stage, ...]
  "half: right over left": [{{r0: 180}}]
grasp: {{plate: r{k}, xy: [1, -1], inset: [-1, 1]}}
"""


def _area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def _on_boundary(a, b, side):
    """Edge a-b on the sheet's outer boundary (top / bottom / outer side), not the fold line x = 0."""
    if abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9:
        return False
    return (abs(a[1] - b[1]) < 1e-9 and abs(abs(a[1]) - 1) < 1e-9) or \
        (abs(a[0] - b[0]) < 1e-9 and abs(a[0] - side) < 1e-9)


def random_cuts(i: int, n: int, name: str, rng) -> str:
    """N/2 random creases per half by recursive cuts: each splits one plate of the half along a straight line
    between points on two of its sheet-boundary edges (never the fold line, never an earlier crease), so creases
    never cross and the plates stay a tree with one fold hinge. Plate picked by area; points at 10-90 % along their
    edges. A sheet is redrawn while any plate is a sliver (width = 2 area / longest edge < min(0.12, 0.6/(k+1)) L,
    or an edge < 0.05 L), the n-flaps rule."""
    k = n // 2
    w_min = min(0.12, 0.6 / (k + 1))

    def half(side):
        for _ in range(20000):
            x0, x1 = (-1.0, 0.0) if side < 0 else (0.0, 1.0)
            plates = [[(x0, -1.0), (x1, -1.0), (x1, 1.0), (x0, 1.0)]]
            creases = []   # (plate index a, plate index b, p, q)
            ok = True
            for _c in range(k):
                areas = np.array([_area(P) for P in plates])
                j = int(rng.choice(len(plates), p=areas / areas.sum()))
                P = plates[j]
                edges = [e for e in range(len(P)) if _on_boundary(P[e], P[(e + 1) % len(P)], side)]
                if len(edges) < 2:
                    ok = False; break
                e1, e2 = sorted(rng.choice(edges, 2, replace=False).tolist())
                t1, t2 = rng.uniform(0.1, 0.9, 2)
                a0, a1 = np.array(P[e1]), np.array(P[(e1 + 1) % len(P)])
                b0, b1 = np.array(P[e2]), np.array(P[(e2 + 1) % len(P)])
                p = tuple((a0 + t1 * (a1 - a0)).round(4)); q = tuple((b0 + t2 * (b1 - b0)).round(4))
                A = [p] + [P[m] for m in range(e1 + 1, e2 + 1)] + [q]
                B = [q] + [P[m % len(P)] for m in range(e2 + 1, e1 + len(P) + 1)] + [p]
                plates[j] = A; plates.append(B)
                # an earlier crease on plate j now borders whichever piece holds its segment
                for c, (ia, ib, cp, cq) in enumerate(creases):
                    for side_idx in (0, 1):
                        if (ia, ib)[side_idx] == j:
                            mid = (np.array(cp) + np.array(cq)) / 2
                            inB = any(np.allclose(mid, (np.array(B[m]) + np.array(B[(m + 1) % len(B)])) / 2, atol=1e-6)
                                      or _seg_has(B[m], B[(m + 1) % len(B)], cp, cq) for m in range(len(B)))
                            if inB:
                                creases[c] = (len(plates) - 1, ib, cp, cq) if side_idx == 0 else (ia, len(plates) - 1, cp, cq)
                creases.append((j, len(plates) - 1, p, q))
            if not ok:
                continue
            for P in plates:
                Q = np.asarray(P, float)
                e = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1)
                if e.min() < 0.05 or 2 * abs(_area(P)) / e.max() < w_min:
                    ok = False; break
            if not ok:
                continue
            # One articulation topology for the whole set (PhysX batches only identical link trees, 2026-11-30):
            # the half's plates must form a CHAIN from the plate on the fold line (centre - p1 - p2 - ...).
            cen = next(m for m, P in enumerate(plates)
                       if any(_seg_has(P[e], P[(e + 1) % len(P)], (0.0, -1.0), (0.0, 1.0)) for e in range(len(P))))
            nb = {m: [] for m in range(len(plates))}
            for ia, ib, _p, _q in creases:
                nb[ia].append(ib); nb[ib].append(ia)
            chain, prev = [cen], None
            while True:
                nxt = [v for v in nb[chain[-1]] if v != prev]
                if len(nxt) != 1:
                    break
                prev = chain[-1]; chain.append(nxt[0])
            if len(chain) == len(plates) and all(len(v) <= 2 for v in nb.values()):
                return plates, creases, chain
        raise RuntimeError(f"no {n}-crease random half without slivers")

    L, CL, chL = half(-1.0)
    R, CR, chR = half(1.0)
    pieces = L + R
    joints = [(a, b, p, q) for a, b, p, q in CL] + [(a + len(L), b + len(L), p, q) for a, b, p, q in CR]
    lc = next(m for m, P in enumerate(L) if any(_seg_has(P[e], P[(e + 1) % len(P)], (0.0, -1.0), (0.0, 1.0)) for e in range(len(P))))
    rc = len(L) + next(m for m, P in enumerate(R) if any(_seg_has(P[e], P[(e + 1) % len(P)], (0.0, -1.0), (0.0, 1.0)) for e in range(len(P))))
    joints.append((lc, rc, (0.0, -1.0), (0.0, 1.0)))
    # canonical names along each half's chain: l0 (root, on the fold line) - l1 - ...; r0 (hinged to l0) - r1 - ...
    names = {**{m: f"l{j}" for j, m in enumerate(chL)}, **{len(L) + m: f"r{j}" for j, m in enumerate(chR)}}
    adj = {m: [] for m in range(len(pieces))}
    for a, b, p, q in joints:
        adj[a].append((b, p, q)); adj[b].append((a, p, q))
    parent, order, seen = {}, [lc], {lc}
    while order:
        u = order.pop(0)
        for v, p, q in adj[u]:
            if v not in seen:
                seen.add(v); parent[v] = (u, p, q); order.append(v)
    assert len(seen) == len(pieces), "crease graph not connected"
    grasp = next(m for m, P in enumerate(pieces) if _inside(P, (0.88, -0.88)))
    canon = [t[2] for t in sorted((names[m][0] != "l", int(names[m][1:]), m) for m in range(len(pieces)))]  # l0.. r0..
    assert canon[0] == lc
    plates_txt = "\n".join(f"  {names[m]}: {_pts(pieces[m])}" for m in canon)
    hinges_txt = "\n".join(f"  {names[v]}: [{names[parent[v][0]]}, {_pts([parent[v][1], parent[v][2]])[1:-1]}]"
                           for v in canon[1:])
    return f"""\
# {name}: half fold + {k} random creases in each half ({n} creases) by recursive cuts, top-face hinges both ways
#
# build_locked_families.py random_cuts: each crease splits one plate between two of its sheet-boundary edges, so
# creases never cross; a tree of {n + 1} hinges, {n + 2} plates. Coordinates in units of L = size / 2.
name: {name}
label: {n} random creases, sheet {i} ({n + 2} plates)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plates_txt}
hinges:  # child: [parent, line start, line end]
{hinges_txt}
seams: []
folds:  # name: [stage, ...]
  "half: right over left": [{{{names[rc]}: 180}}]
grasp: {{plate: {names[grasp]}, xy: [1, -1], inset: [-1, 1]}}
"""


def _seg_has(a, b, p, q) -> bool:
    """Segment p-q lies on segment a-b."""
    a, b, p, q = (np.asarray(x, float) for x in (a, b, p, q))
    d = b - a
    def on(x):
        return abs(d[0] * (x - a)[1] - d[1] * (x - a)[0]) < 1e-7 and -1e-7 <= np.dot(x - a, d) <= np.dot(d, d) + 1e-7
    return on(p) and on(q)


def _inside(P, x) -> bool:
    P = np.asarray(P, float)
    return all((P[(m + 1) % len(P)][0] - P[m][0]) * (x[1] - P[m][1]) - (P[(m + 1) % len(P)][1] - P[m][1]) * (x[0] - P[m][0]) >= -1e-12
               for m in range(len(P)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--kinds", nargs="+", default=["strips", "flaps"])
    a = ap.parse_args()
    sheets = []
    for i in range(a.count):   # v18's sheet i
        y = yaml.safe_load((D / "box2_1000_locked" / f"box2_1000_locked_{i:04d}-top-both.yaml").read_text())
        G = y["locked"]["geometry"]
        sheets.append((G["length"], G["width"], G["thickness"]))
    built = []
    for n in a.n:
        for kind in a.kinds:
            set_name = f"{n}{kind}_any_1000_locked"
            rng = np.random.default_rng(a.seed * 1000 + n * 10 + (kind == "flaps"))
            stage = D.parent / f".{set_name}.staging"
            shutil.rmtree(stage, ignore_errors=True); stage.mkdir()
            for i in range(a.count):
                name = f"{set_name}_{i:04d}-top-both"
                if kind == "strips":
                    text = vertical(i, n, name, rng)
                else:
                    text = random_cuts(i, n, name, rng)
                p = stage / f"{name}.yaml"
                p.write_text(text)
                shape = ld.FS.load_design(p)
                assert len(shape.hinges) == n + 1, (name, len(shape.hinges))
                body = text.rstrip() + "\n" + ld.block(name, p, sheets[i], [("own", None), ("simple", None)], True)
                p.write_text(body)
                d = yaml.safe_load(body)
                assert d["name"] == name and "locked" in d and len(d["hinges"]) == n + 1, name
                ld.FS.load_design(p)
            dst = D / set_name
            old = D.parent / f".{set_name}.old"
            shutil.rmtree(old, ignore_errors=True)
            if dst.exists():
                dst.rename(old)
            stage.rename(dst)
            shutil.rmtree(old, ignore_errors=True)
            built.append(set_name)
            print(f"{set_name}: {a.count} files", flush=True)
    try:
        reg = ld.FS.design_paths(D)
        print(f"registry ok: {len(reg)} designs")
    except Exception:
        for s in built:
            shutil.rmtree(D / s, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
