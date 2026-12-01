"""Write random "n lines" fold-shape designs: the centre crease plus ``--lines`` random straight creases, each from a
random point on one of the sheet's 4 edges to a random point on a DIFFERENT edge. They may cross the centre crease and
each other (unlike 2flaps_any, whose flap creases stay inside one half).

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_nlines_any.py --lines 2 --count 16 --seed 0

Writes ``tasks/cloth/config/designs/{lines}lines_any/{lines}lines_any_{k:02d}-top-both.yaml``. The lines cut the square
into convex plates; every shared plate edge is a crease. The crease graph has loops wherever lines cross, so -- as
make_nmesh.py -- the articulation is a spanning tree of HINGES built half by half (left from the root, right from the
plate across ONE centre-crease segment, the bridge) and every other crease is a SEAM (a loop-closure joint, no drive).
The half fold is the bridge at 180 deg with every other joint at 0: the other centre-crease segments are seams on the
same line, consistent with it. Top-face hinges both ways, as box2-top-both. Units of L = size / 2.

Rejected draws (redrawn): a line within ``--min_angle`` deg of the centre crease or of another line while crossing it
near-parallel, an end within ``--corner`` of a corner, or any plate smaller than ``--min_area`` (of the 4 L^2 sheet).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
EPS = 1e-7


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


def area(poly) -> float:
    p = np.asarray(poly, float)
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def split(poly, a, b):
    """A convex CCW polygon cut by the infinite line a->b: (left part, right part); a part is None if empty."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    side = lambda p: d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])  # noqa: E731
    L, R = [], []
    n = len(poly)
    for i in range(n):
        p, q = np.asarray(poly[i], float), np.asarray(poly[(i + 1) % n], float)
        sp, sq = side(p), side(q)
        if sp >= -EPS:
            L.append(p)
        if sp <= EPS:
            R.append(p)
        if (sp > EPS and sq < -EPS) or (sp < -EPS and sq > EPS):
            t = sp / (sp - sq)
            x = p + t * (q - p)
            L.append(x)
            R.append(x)
    clean = lambda P: [p for i, p in enumerate(P) if np.linalg.norm(p - P[i - 1]) > 1e-9]  # noqa: E731
    L, R = clean(L), clean(R)
    return (L if len(L) >= 3 and abs(area(L)) > 1e-9 else None), (R if len(R) >= 3 and abs(area(R)) > 1e-9 else None)


def edge_point(edge: int, t: float):
    """A point on edge 0 bottom (y=-1), 1 right (x=1), 2 top (y=1), 3 left (x=-1); t in [0, 1] along it."""
    s = -1.0 + 2.0 * t
    return [(s, -1.0), (1.0, s), (-s, 1.0), (-1.0, -s)][edge]


def shared_edges(P, Q):
    """Collinear overlapping edge segments of convex polygons P and Q: [(a, b)] with positive length."""
    out = []
    for i in range(len(P)):
        p0, p1 = np.asarray(P[i]), np.asarray(P[(i + 1) % len(P)])
        d = p1 - p0
        Ld = np.linalg.norm(d)
        if Ld < 1e-9:
            continue
        u = d / Ld
        for j in range(len(Q)):
            q0, q1 = np.asarray(Q[j]), np.asarray(Q[(j + 1) % len(Q)])
            # both of Q's edge ends on P's edge line
            if abs(u[0] * (q0[1] - p0[1]) - u[1] * (q0[0] - p0[0])) > 1e-6 or abs(u[0] * (q1[1] - p0[1]) - u[1] * (q1[0] - p0[0])) > 1e-6:
                continue
            s0, s1 = sorted([float(np.dot(q0 - p0, u)), float(np.dot(q1 - p0, u))])
            lo, hi = max(0.0, s0), min(Ld, s1)
            if hi - lo > 1e-6:
                out.append((p0 + lo * u, p0 + hi * u))
    return out


def draw_lines(rng, k, min_angle, corner):
    lines = []
    while len(lines) < k:
        e0, e1 = rng.choice(4, 2, replace=False)
        t0, t1 = rng.uniform(corner / 2, 1 - corner / 2, 2)
        a, b = np.asarray(edge_point(e0, t0)), np.asarray(edge_point(e1, t1))
        d = (b - a) / np.linalg.norm(b - a)
        ang = lambda u, v: np.degrees(np.arccos(min(1.0, abs(float(np.dot(u, v))))))  # noqa: E731
        if ang(d, np.array([0.0, 1.0])) < min_angle:   # near the centre crease
            continue
        if any(ang(d, (l[1] - l[0]) / np.linalg.norm(l[1] - l[0])) < min_angle for l in lines):
            continue
        lines.append((a, b))
    return lines


def build(rng, k, min_angle, corner, min_area):
    for _ in range(1000):
        lines = [(np.array([0.0, -1.0]), np.array([0.0, 1.0]))] + draw_lines(rng, k, min_angle, corner)
        polys = [[np.array(p, float) for p in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]]
        for a, b in lines:
            nxt = []
            for P in polys:
                l, r = split(P, a, b)
                nxt += [x for x in (l, r) if x is not None]
            polys = nxt
        if min(abs(area(P)) for P in polys) < min_area * 4.0:
            continue
        return lines, polys
    raise RuntimeError("no valid draw in 1000 tries")


def write(name, lines, polys, out_dir, fs):
    polys = [P if area(P) > 0 else P[::-1] for P in polys]
    cents = [np.mean(np.asarray(P), axis=0) for P in polys]
    side = ["l" if c[0] < 0 else "r" for c in cents]
    creases = []   # (i, j, a, b)
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            for a, b in shared_edges(polys[i], polys[j]):
                creases.append((i, j, a, b))
    centre = [c for c in creases if abs(c[2][0]) < 1e-6 and abs(c[3][0]) < 1e-6]
    adj = {i: [] for i in range(len(polys))}
    for c in creases:
        if c not in centre:
            adj[c[0]].append((c[1], c))
            adj[c[1]].append((c[0], c))
    root = min((i for i in range(len(polys)) if side[i] == "l"), key=lambda i: (abs(cents[i][0] + 0.5), abs(cents[i][1])))
    bridge = max(centre, key=lambda c: np.linalg.norm(c[3] - c[2]))    # the longest centre segment carries the fold
    right0 = bridge[0] if side[bridge[0]] == "r" else bridge[1]
    left0 = bridge[1] if right0 == bridge[0] else bridge[0]
    parent, used = {}, {id(bridge)}
    for start in (root, right0):
        seen, order = {start}, [start]
        while order:
            u = order.pop(0)
            for v, c in adj[u]:
                if v not in seen and side[v] == side[start]:
                    seen.add(v)
                    parent[v] = (u, c)
                    used.add(id(c))
                    order.append(v)
    parent[right0] = (left0, bridge)
    if len(parent) != len(polys) - 1:
        raise RuntimeError(f"{name}: hinge tree does not span ({len(parent)} of {len(polys) - 1})")
    seams = [c for c in creases if id(c) not in used]
    # names: l0 = root, then by side in BFS-ish order of index
    order = [root] + [i for i in range(len(polys)) if i != root]
    names, cnt = {}, {"l": 0, "r": 0}
    for i in order:
        names[i] = f"{side[i]}{cnt[side[i]]}"
        cnt[side[i]] += 1
    grasp = next((i for i, P in enumerate(polys) if all(
        (P[(m + 1) % len(P)][0] - P[m][0]) * (-0.88 - P[m][1]) - (P[(m + 1) % len(P)][1] - P[m][1]) * (0.88 - P[m][0]) >= 0
        for m in range(len(P)))), right0)
    line_txt = "; ".join(f"({_num(a[0])}, {_num(a[1])}) -> ({_num(b[0])}, {_num(b[1])})" for a, b in lines[1:])
    hinge_lines = "\n".join(f"  {names[v]}: [{names[u]}, {_pts([c[2], c[3]])[1:-1]}]" for v, (u, c) in parent.items())
    seam_lines = "\n".join(f"  - [{names[c[0]]}, {names[c[1]]}, {_pts([c[2], c[3]])[1:-1]}]" for c in seams) or ""
    plate_lines = "\n".join(f"  {names[i]}: {_pts(polys[i])}" for i in order)
    text = f"""\
# {name}: the centre crease + {len(lines) - 1} random edge-to-edge creases (they may cross it and each other)
#
# make_nlines_any.py: lines {line_txt}. {len(polys)} plates, {len(creases)} creases = {len(parent)} hinges (a spanning
# tree, one on the centre crease) + {len(seams)} seams (loop closures, no drive). Units of L = size / 2.
name: {name}
label: centre + {len(lines) - 1} random lines ({len(polys)} plates, {len(seams)} seams)
size: 0.1
thickness: 0.002
hinge: surface
bidirectional: true
plates:  # first = root (the stationary piece); CCW polygons
{plate_lines}
hinges:  # child: [parent, line start, line end]
{hinge_lines}
seams:{"  # [plate1, plate2, line start, line end]" if seams else " []"}
{seam_lines}
folds:
  "half: right over left": [{{{names[right0]}: 180}}]
grasp: {{plate: {names[grasp]}, xy: [1, -1], inset: [-1, 1]}}
"""
    p = out_dir / f"{name}.yaml"
    p.write_text(text)
    s = fs.load_design(p)
    return p, s


def clip_line(phi_deg: float, d: float):
    """The chord of the square [-1, 1]^2 on the line n.p = d, n = (cos phi, sin phi); None if it misses."""
    n = np.array([np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))])
    t = np.array([-n[1], n[0]])
    p0 = d * n
    ts = []
    for k in range(2):           # x = +-1, y = +-1
        for s_ in (-1.0, 1.0):
            if abs(t[k]) > 1e-12:
                u = (s_ - p0[k]) / t[k]
                q = p0 + u * t
                if np.all(np.abs(q) <= 1.0 + 1e-9):
                    ts.append(u)
    if len(ts) < 2 or max(ts) - min(ts) < 1e-6:
        return None
    return p0 + min(ts) * t, p0 + max(ts) * t


def probe(fs, out_root, phis, ds, min_area):
    """The targeted probe set: the centre crease + ONE line at normal angle phi (0: parallel to the centre crease,
    90: perpendicular, crossing it) and signed offset d (for steep lines: + = the right, folding half)."""
    out = out_root / "probe1"
    out.mkdir(parents=True, exist_ok=True)
    centre = (np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    for phi in phis:
        for d in ds:
            ch = clip_line(phi, d)
            if ch is None or (abs(phi) < 1e-9 and abs(d) < 1e-9):
                continue
            lines = [centre, ch]
            polys = [[np.array(p, float) for p in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]]
            for a_, b_ in lines:
                nxt = []
                for P in polys:
                    l, r = split(P, a_, b_)
                    nxt += [x for x in (l, r) if x is not None]
                polys = nxt
            small = min(abs(area(P)) for P in polys) / 4.0
            name = f"probe1_p{int(round(phi)):02d}_d{'m' if d < 0 else 'p'}{int(round(abs(d) * 100)):03d}-top-both"
            if small < min_area:
                print(f"skip {name}: smallest plate {small:.3f} of the sheet")
                continue
            p, s = write(name, lines, polys, out, fs)
            print(f"wrote {p.name}: {len(s.plates)} plates, {len(s.hinges)} hinges, {len(s.seams)} seams")


def probe2(fs, out_root, ycs, alphas, min_area):
    """T-junction probe: the centre crease + ONE line from (0, yc) on it into the FOLDING (right) half, at alpha deg
    from the centre crease (pointing down-right). It splits the folding half into a piece that stays on the centre
    crease's long segment (the bridge hinge) and one held by the line AND the short centre segment -- a seam: run with
    rigid_cloth.cut_seams=true to free it (the near piece then folds over alone, as cloth does), false to lock it."""
    out = out_root / "probe2"
    out.mkdir(parents=True, exist_ok=True)
    centre = (np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    for yc in ycs:
        for al in alphas:
            u = np.array([np.sin(np.radians(al)), -np.cos(np.radians(al))])
            p0 = np.array([0.0, yc])
            left = [np.array(p, float) for p in [(-1, -1), (0, -1), (0, 1), (-1, 1)]]
            right = [np.array(p, float) for p in [(0, -1), (1, -1), (1, 1), (0, 1)]]
            l, r = split(right, p0, p0 + u)
            polys = [left] + [x for x in (l, r) if x is not None]
            name = f"probe2_y{'m' if yc < 0 else 'p'}{int(round(abs(yc) * 100)):03d}_a{int(round(al)):02d}-top-both"
            if len(polys) < 3 or min(abs(area(P)) for P in polys) / 4.0 < min_area:
                print(f"skip {name}"); continue
            # the drawn line: from (0, yc) to where it leaves the right half
            ts = [t for t in ((1 - p0[0]) / u[0] if u[0] > 1e-12 else np.inf, (-1 - p0[1]) / u[1] if u[1] < -1e-12 else np.inf) if t > 0]
            q = p0 + min(ts) * u
            p, s_ = write(name, [centre, (p0, q)], polys, out, fs)
            print(f"wrote {p.name}: {len(s_.plates)} plates, {len(s_.hinges)} hinges, {len(s_.seams)} seams")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=2)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_angle", type=float, default=15.0, help="deg from the centre crease / from each other")
    ap.add_argument("--corner", type=float, default=0.1, help="ends kept this far (of an edge's length) from corners")
    ap.add_argument("--min_area", type=float, default=0.02, help="smallest plate, as a fraction of the sheet")
    ap.add_argument("--probe2", action="store_true", help="write the T-junction probe (lines ending on the centre crease)")
    ap.add_argument("--probe", action="store_true", help="write the targeted one-line probe grid instead")
    ap.add_argument("--phis", type=float, nargs="+", default=[0, 15, 30, 45, 60, 75, 90])
    ap.add_argument("--ds", type=float, nargs="+", default=[-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
    a = ap.parse_args()
    fs = _fold_shapes()
    if a.probe2:
        probe2(fs, REPO / "isaacsimenvs/tasks/cloth/config/designs", [-0.5, 0.0, 0.5], [15, 30, 45, 60, 75], a.min_area)
        return
    if a.probe:
        probe(fs, REPO / "isaacsimenvs/tasks/cloth/config/designs", a.phis, a.ds, a.min_area)
        return
    rng = np.random.default_rng(a.seed)
    out = REPO / f"isaacsimenvs/tasks/cloth/config/designs/{a.lines}lines_any"
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.count):
        lines, polys = build(rng, a.lines, a.min_angle, a.corner, a.min_area)
        p, s = write(f"{a.lines}lines_any_{k:02d}-top-both", lines, polys, out, fs)
        print(f"wrote {p.name}: {len(s.plates)} plates, {len(s.hinges)} hinges, {len(s.seams)} seams")


if __name__ == "__main__":
    main()
