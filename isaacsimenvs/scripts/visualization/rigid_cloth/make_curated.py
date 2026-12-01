"""The CURATED design set: subproblems S0-S8 the policy should master, N random designs each (fixed topology per
subproblem, so each is one variant group).

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_curated.py --count 500 --seed 0 [--only s3 s4]

Writes ``tasks/cloth/config/designs/curated/<sub>/<sub>_<i:03d>-top-both.yaml``. Units of L = size / 2: the sheet is
[-1, 1]^2, the centre crease is x = 0, the LEFT half (x < 0, plates ``l*``) is the root, the RIGHT half (``r*``) folds
over it -- under the pinned 90 deg start, the half on the robot's side, which the palm pushes (2026-12-01 probes: the
failures live there). Subproblems (evidence: v18 random flaps at the rw1 denim geometry, 2026-12-01):

  s0_hinge      the centre crease only                                              (98%: keep)
  s1_outerflaps one crease per half between two OUTER edges (2flaps_any)            (84-100%: keep)
  s2_strip      a strip of the folding half beside the crease (0-20 deg, 0.15-0.45 L) (72%)
  s3_tpiece     a line from a point ON the crease into the folding half; the piece on the crease's short side is
                CUT from the root (held only by the line)                            (58-74% for big pieces)
  s4_crosscut   a line crossing the crease (15-60 deg); the folding-half piece on one side is CUT from the root (54%)
  s5_diagend    a diagonal from an END of the crease into the folding half: a big piece touching the crease only
                at its end                                                           (10%, box2diag4)
  s6_corners    both crease-end corners of the folding half cut off by short lines from the crease, CUT from the root
                                                                                     (4%, corners8)
  s7_twotees    two non-crossing lines from the crease into the folding half: top and bottom pieces CUT from the
                root, hinged to the middle one                                       (0-36%, 2lines_any)
  s8_cutstrips  the folding half cut into 3 strips by near-perpendicular cuts, EACH hinged to the root along the
                crease: the fold needs all three carried over (collaborator's idea: whole-width contact)

A cut is a shared edge with no joint: written as a seam, with ``seams_are_cuts: true`` (the asset writes no joint for
it). The sheet stays fully tiled (the 7 x 7 grid and the goals need every point on a plate); cut neighbours stay
filtered from each other's contact, as hinged ones are.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("nla", Path(__file__).with_name("make_nlines_any.py"))
nla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nla)
split, area, shared_edges, _pts, _num = nla.split, nla.area, nla.shared_edges, nla._pts, nla._num

SQ = lambda x0, x1, y0=-1.0, y1=1.0: [np.array(p, float) for p in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]  # noqa: E731
LEFT, RIGHT = SQ(-1.0, 0.0), SQ(0.0, 1.0)
HALF_AREA = 2.0


def cut_poly(P, a, b, keep_point):
    """The part of convex P on keep_point's side of the line a->b."""
    l, r = split(P, a, b)
    d = np.asarray(b, float) - np.asarray(a, float)
    side = d[0] * (keep_point[1] - a[1]) - d[1] * (keep_point[0] - a[0])
    return l if side > 0 else r


def chop(P, a, b):
    """Both parts of convex P cut by the line a->b (left, right); None if the line misses it."""
    return split(P, a, b)


def trim(P, a, b, k):
    """P trimmed back by k from the line a->b, on P's own side (a kerf along a cut)."""
    if k <= 0.0:
        return P
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    c = np.mean(np.asarray(P), axis=0)
    if np.dot(c - a, n) < 0:
        n = -n
    return cut_poly(P, a + k * n, b + k * n, c + 10 * n)


def edge_pt(edge: str, t: float):
    """A point on an outer edge of the RIGHT half: 'top' (y=1), 'bottom' (y=-1), 'outer' (x=1); t in [0, 1]."""
    return {"top": (t, 1.0), "bottom": (t, -1.0), "outer": (1.0, -1.0 + 2.0 * t)}[edge]


def ray_exit(p0, u):
    """Where the ray p0 + s u (s > 0) leaves the square [-1, 1]^2."""
    s = []
    for k in range(2):
        if abs(u[k]) > 1e-12:
            for bnd in (-1.0, 1.0):
                t = (bnd - p0[k]) / u[k]
                if t > 1e-9:
                    q = p0 + t * u
                    if np.all(np.abs(q) <= 1 + 1e-9):
                        s.append(t)
    return np.asarray(p0) + min(s) * np.asarray(u)


# ---------------------------------------------------------------------------------------------- the subproblems
# Each returns (plates {name: polygon}, hinges [(child, parent)], half-fold children) or None (redraw).

def s0(rng):
    return {"l0": LEFT, "r0": RIGHT}, [("r0", "l0")], ["r0"]


def s1(rng):
    out, hinges = {}, []
    for side, P, root in (("l", LEFT, "l0"), ("r", RIGHT, "r0")):
        e0, e1 = rng.choice(["top", "bottom", "outer"], 2, replace=False)
        a, b = np.array(edge_pt(e0, rng.uniform(0.1, 0.9))), np.array(edge_pt(e1, rng.uniform(0.1, 0.9)))
        if side == "l":
            a, b = a * [-1, 1], b * [-1, 1]
        x, y = chop(P, a, b)
        if x is None or y is None:
            return None
        inner, flap = (x, y) if min(abs(p[0]) for p in x) < 1e-9 else (y, x)   # inner touches the crease (x = 0)
        if not 0.08 <= abs(area(flap)) / HALF_AREA <= 0.5:
            return None
        out[f"{side}0"], out[f"{side}1"] = inner, flap
        hinges.append((f"{side}1", f"{side}0"))
    return out, [("r0", "l0")] + hinges, ["r0"]


def s2(rng):
    th = np.radians(rng.uniform(0, 20)) * rng.choice([-1, 1])
    xm = rng.uniform(0.1, 0.3)       # close to the fold (probe1: 72% at 0.25)
    u = np.array([np.sin(th), np.cos(th)])
    a, b = np.array([xm, 0.0]) - 3 * u, np.array([xm, 0.0]) + 3 * u
    x, y = chop(RIGHT, a, b)
    if x is None or y is None:
        return None
    strip, outer = (x, y) if min(abs(p[0]) for p in x) < 1e-9 else (y, x)
    if max(abs(p[0]) for p in strip) > 0.75 or min(p[0] for p in outer) < 0.08:   # clear of the crease's ends
        return None
    return {"l0": LEFT, "r0": strip, "r1": outer}, [("r0", "l0"), ("r1", "r0")], ["r0"]


def s3(rng, kerf):
    yc = rng.uniform(-0.7, 0.7)
    al = np.radians(rng.uniform(15, 75))
    sgn = rng.choice([-1.0, 1.0])
    p0 = np.array([0.0, yc]); u = np.array([np.sin(al), sgn * np.cos(al)])
    q = ray_exit(p0, u)
    x, y = chop(RIGHT, p0, q)
    if x is None or y is None:
        return None
    if min(abs(area(x)), abs(area(y))) / HALF_AREA < 0.12:
        return None
    bridge, free = (x, y) if rng.random() < 0.5 else (y, x)
    if not 0.35 <= abs(area(free)) / HALF_AREA <= 0.65:   # a BIG piece comes loose (probes: small ones are harmless)
        return None
    free = trim(free, (0, -1), (0, 1), kerf)          # its crease segment is cut
    return {"l0": LEFT, "r0": bridge, "r1": free}, [("r0", "l0"), ("r1", "r0")], ["r0"]


def s4(rng, kerf):
    yc = rng.uniform(-0.25, 0.25)    # near the middle: the cut side is ~half (probe1-cut: 6-40% at d = 0)
    ph = np.radians(rng.uniform(15, 75)) * rng.choice([-1, 1])
    u = np.array([np.sin(abs(ph)), np.sign(ph) * np.cos(abs(ph))])   # |ph| from the crease
    p0 = np.array([0.0, yc]); a, b = p0 - 3 * u, p0 + 3 * u
    L1, L2 = chop(LEFT, a, b); R1, R2 = chop(RIGHT, a, b)
    if any(P is None for P in (L1, L2, R1, R2)):
        return None
    if min(abs(area(P)) for P in (L1, L2, R1, R2)) / HALF_AREA < 0.1:
        return None
    above = lambda P: np.mean(np.asarray(P)[:, 1]) > yc  # noqa: E731
    up = rng.random() < 0.5                              # which side keeps the crease hinge
    l0, l1 = (L1, L2) if above(L1) == up else (L2, L1)
    r0, r1 = (R1, R2) if above(R1) == up else (R2, R1)
    l1, r1 = trim(l1, (0, -1), (0, 1), kerf), trim(r1, (0, -1), (0, 1), kerf)   # the other crease segment: cut
    return {"l0": l0, "l1": l1, "r0": r0, "r1": r1}, [("r0", "l0"), ("l1", "l0"), ("r1", "r0")], ["r0"]


def s5(rng, kerf):
    e = rng.choice([-1.0, 1.0])
    if rng.random() < 0.6:
        q = np.array([1.0, rng.uniform(-0.9, 0.9)])
    else:
        q = np.array([rng.uniform(0.3, 0.9), -e])
    p0 = np.array([0.0, e])
    x, y = chop(RIGHT, p0, q)
    if x is None or y is None:
        return None
    main, free = (x, y) if sum(abs(p[0]) < 1e-9 for p in x) >= 2 else (y, x)   # main keeps the whole crease
    if not 0.5 <= abs(area(free)) / HALF_AREA <= 0.8:   # the piece away from the fold is the big one
        return None
    free = trim(free, (0, -1), (0, 1), kerf)             # it touches the crease at a point: keep it clear
    return {"l0": LEFT, "r0": main, "r1": free}, [("r0", "l0"), ("r1", "r0")], ["r0"]


def s6(rng, kerf):
    P = RIGHT
    pieces = {}
    for nm, e in (("r1", 1.0), ("r2", -1.0)):
        y1 = e * rng.uniform(0.0, 0.5); x1 = rng.uniform(0.5, 1.0)   # big corners (20-40% of the half each)
        a, b = np.array([0.0, y1]), np.array([x1, e])
        x, y = chop(P, a, b)
        if x is None or y is None:
            return None
        corner, rest = (x, y) if any(np.allclose(p, [0.0, e]) for p in x) else (y, x)
        if not 0.2 <= abs(area(corner)) / HALF_AREA <= 0.4:
            return None
        pieces[nm] = trim(corner, (0, -1), (0, 1), kerf)
        P = rest
    return {"l0": LEFT, "r0": P, **pieces}, [("r0", "l0"), ("r1", "r0"), ("r2", "r0")], ["r0"]


def s7(rng, kerf):
    y1, y2 = rng.uniform(0.0, 0.5), rng.uniform(-0.5, 0.0)
    if y1 - y2 < 0.15:
        return None
    P = RIGHT
    pieces = {}
    for nm, yy, e in (("r1", y1, 1.0), ("r2", y2, -1.0)):
        q = np.array(edge_pt("outer", rng.uniform(0.0, 1.0))) if rng.random() < 0.6 else np.array([rng.uniform(0.3, 0.95), e])
        if (q[1] - yy) * e < 0.05:      # must run away from the middle piece
            return None
        x, y = chop(P, np.array([0.0, yy]), q)
        if x is None or y is None:
            return None
        part, rest = (x, y) if np.mean(np.asarray(x)[:, 1]) * e > np.mean(np.asarray(y)[:, 1]) * e else (y, x)
        pieces[nm] = part
        P = rest
    if min(abs(area(Q)) for Q in [P, *pieces.values()]) / HALF_AREA < 0.1 or abs(area(P)) / HALF_AREA > 0.35:
        return None                      # the middle (hinged) piece small, the cut pieces big
    pieces = {k: trim(v, (0, -1), (0, 1), kerf) for k, v in pieces.items()}
    return {"l0": LEFT, "r0": P, **pieces}, [("r0", "l0"), ("r1", "r0"), ("r2", "r0")], ["r0"]


def s8(rng, kerf):
    y1, y2 = rng.uniform(0.15, 0.6), rng.uniform(-0.6, -0.15)
    P, strips = RIGHT, []
    for yy in (y1, y2):
        th = np.radians(rng.uniform(-20, 20))
        q = np.array([1.0, yy + np.tan(th)])
        if abs(q[1]) > 0.95:
            return None
        x, y = chop(P, np.array([0.0, yy]), q)
        if x is None or y is None:
            return None
        top, rest = (x, y) if np.mean(np.asarray(x)[:, 1]) > np.mean(np.asarray(y)[:, 1]) else (y, x)
        strips.append((top, np.array([0.0, yy]), q))
        P = rest
    (t0, a0, b0), (t1, a1, b1) = strips
    s_top = trim(t0, a0, b0, kerf)
    s_mid = trim(trim(t1, a0, b0, kerf), a1, b1, kerf)
    s_bot = trim(P, a1, b1, kerf)
    if min(abs(area(Q)) for Q in (s_top, s_mid, s_bot)) / HALF_AREA < 0.12:
        return None
    return ({"l0": LEFT, "r0": s_top, "r1": s_mid, "r2": s_bot},
            [("r0", "l0"), ("r1", "l0"), ("r2", "l0")], ["r0", "r1", "r2"])


SUBS = {"s0_hinge": lambda r, k: s0(r), "s1_outerflaps": lambda r, k: s1(r), "s2_strip": lambda r, k: s2(r),
        "s3_tpiece": s3, "s4_crosscut": s4, "s5_diagend": s5, "s6_corners": s6, "s7_twotees": s7, "s8_cutstrips": s8}


def write(sub: str, name: str, plates: dict, hinges: list, half: list, out: Path, fs):
    plates = {k: (v if area(v) > 0 else v[::-1]) for k, v in plates.items()}
    lines = []
    for child, parent in hinges:
        se = shared_edges(plates[parent], plates[child])
        if len(se) != 1:
            raise ValueError(f"{name}: {child}-{parent} share {len(se)} edges")
        a, b = se[0]
        lines.append(f"  {child}: [{parent}, {_pts([a, b])[1:-1]}]")
    # every other shared edge is a CUT: written as a seam, and the design says seams_are_cuts (no joint)
    hinged = {frozenset(h) for h in hinges}
    names_ = list(plates)
    cuts = []
    for i, p1 in enumerate(names_):
        for p2 in names_[i + 1:]:
            if frozenset((p1, p2)) in hinged:
                continue
            for a, b in shared_edges(plates[p1], plates[p2]):
                cuts.append(f"  - [{p1}, {p2}, {_pts([a, b])[1:-1]}]")
    root = "l0"
    order = [root] + [k for k in plates if k != root]
    plate_lines = "\n".join(f"  {k}: {_pts(plates[k])}" for k in order)
    stage = ", ".join(f"{c}: 180" for c in half)
    grasp = half[0]
    text = f"""\
# {name}: curated subproblem {sub} (make_curated.py). Units of L = size / 2; the right half folds over the left.
name: {name}
label: {sub} {name.split('_')[-1].split('-')[0]}
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plate_lines}
hinges:  # child: [parent, line start, line end]
{chr(10).join(lines)}
seams:{"  # CUTS (seams_are_cuts): [plate1, plate2, line start, line end]" if cuts else " []"}
{chr(10).join(cuts)}
seams_are_cuts: {"true" if cuts else "false"}
folds:
  "half: right over left": [{{{stage}}}]
grasp: {{plate: {grasp}, xy: [1, -1], inset: [-1, 1]}}
"""
    p = out / f"{name}.yaml"
    p.write_text(text)
    return fs.load_design(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kerf", type=float, default=0.0, help="cut gap per side [L] (0: the sheet must stay fully tiled)")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    fs = nla._fold_shapes()
    root = REPO / "isaacsimenvs/tasks/cloth/config/designs/curated"
    for si, (sub, fn) in enumerate(SUBS.items()):
        if a.only and not any(sub.startswith(o) for o in a.only):
            continue
        out = root / sub
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([a.seed, si])
        made, tries, topo = 0, 0, None
        while made < a.count:
            tries += 1
            if tries > 200 * a.count:
                raise RuntimeError(f"{sub}: only {made} designs in {tries} tries")
            got = fn(rng, a.kerf)
            if got is None:
                continue
            plates, hinges, half = got
            name = f"{sub}_{made:03d}-top-both"
            try:
                s = write(sub, name, plates, hinges, half, out, fs)
            except Exception as e:  # noqa: BLE001 - a degenerate draw: redraw
                (out / f"{name}.yaml").unlink(missing_ok=True)
                continue
            t = (tuple(p.name for p in s.plates), tuple((h.child, h.parent) for h in s.hinges))
            topo = topo or t
            if t != topo:
                raise RuntimeError(f"{sub}: topology changed at {name}: {t} vs {topo}")
            made += 1
        print(f"{sub}: {made} designs ({tries} draws), plates {topo[0]}, hinges {topo[1]}")


if __name__ == "__main__":
    main()
