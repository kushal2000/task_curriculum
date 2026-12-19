"""The fold-shape families: box2, split, corner_flaps, strips, center_precise_vert, center_precise_diag.

    .venv_isaaclab3/bin/python isaacsimenvs/scripts/visualization/rigid_cloth/make_fold_families.py

Writes ``tasks/cloth/config/designs/<family>/``: the family's design YAMLs, its ``family.yaml`` (100 geometries +
which shape each (design, aspect, size bin) uses; read by ``mdp/geometry/fold_families.py``, NOT a design) and one
diagram ``<family>.png``. A recipe uses them with ``fold_pool.families: [box2, split, ...]``.

Every family: 5 designs (where the hinges are; box2 has 1) x 100 geometries. A geometry = sheet side 10-25 cm
(given to an env from the family's table, fixed for the run) x aspect 0.5 / 0.75 / 1 (height / width; the centre
crease runs along the height), 1 mm plates. Aspect is part of a pool shape (it turns slanted creases), so each
design is written once per aspect.

The two center precise families keep their decoy creases 5-15 mm from the centre crease at EVERY sheet size: a
design is laid out in mm and written once per size bin (8 bins over 10-25 cm, ``SIZE_BINS``), in units of L at the
bin centre. Inside a bin the sheet side varies by up to +-8.6 % (the first bin), so decoys are drawn in
``DECOY_DRAW_MM`` (5.5-13.8 mm at the bin centre), which stays inside 5-15 mm across every bin.

Families (user decisions 12-01 / 12-02):
  box2                one centre crease.
  split               1-2 slits (no hinge) per half, staggered; a single slit 0.1-0.3 L off the middle.
  corner_flaps        a triangle flap off every outer corner (small / medium / mixed), two designs with big flaps.
  strips              N = 4, 6, 8, 12, 16 vertical strips, random widths, halves cut independently.
  center_precise_vert parallel decoys, >= 1 per side, at most 3 in all.
  center_precise_diag slanted decoys (ends 5-15 mm from the centre, on either side), some cross the centre crease
                      (loops closed by seams); at most 3; every plate >= 4 mm wide and >= 100 mm^2 on a 10 cm square.
Hinge factors are geometric (``FoldShape.hinge_material_factor``); the target is always the half fold (flat starts).

A design here is ``(plates, hinges, seams, fold)`` in units of L, the sheet frame [-1, 1]^2 before the aspect
scaling: plates ``{name: CCW polygon}`` (first = root), hinges ``{child: (parent, line start, line end)}``, seams
``[(plate, plate, line start, line end)]`` (loop closures), fold = the hinges the half fold turns by 180 deg.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
DESIGNS = REPO / "isaacsimenvs/tasks/cloth/config/designs"
SEED = 1204
FAMILY_FILE = "family.yaml"
FAMILIES = ("box2", "split", "corner_flaps", "strips", "center_precise_vert", "center_precise_diag")
PRECISE = ("center_precise_vert", "center_precise_diag")

N_GEOMETRIES = 100
ASPECTS = (0.5, 0.75, 1.0)
SIZE_RANGE = (0.10, 0.25)  # [m]; a side stays below the top (fold_pool.size_range's top is excluded)
SIZE_TOP = 0.249
N_SIZE_BINS = 8
SIZE_BINS = [(SIZE_RANGE[0] + k * (SIZE_RANGE[1] - SIZE_RANGE[0]) / N_SIZE_BINS,
              SIZE_RANGE[0] + (k + 1) * (SIZE_RANGE[1] - SIZE_RANGE[0]) / N_SIZE_BINS) for k in range(N_SIZE_BINS)]

GRID = 0.01  # [L] strip widths and slit heights are on this grid (exact areas)
STRIP_N = (4, 6, 8, 12, 16)
STRIP_MIN_SHARE = 0.5  # a strip is at least this x the mean strip width of its half
SPLIT_CUTS = ((1, 1), (1, 1), (1, 2), (2, 1), (2, 2))  # slits (left, right)
SPLIT_ONE_CUT = (0.1, 0.3)  # [L] a single slit's distance from the middle
SPLIT_MIN_PIECE = 0.15  # [L] closest left and right slits
#: corner flaps: legs [L] (a along the outer edge, b along the top / bottom edge) per corner tl, bl, tr, br
CORNER_DESIGNS = (
    ("4 small corners", [(0.3, 0.5)] * 4),
    ("4 medium corners", [(0.5, 0.8)] * 4),
    ("4 mixed corners", [(0.3, 0.9)] * 4),
    ("1 big flap + 3 small", [(1.0, 1.3), (0.3, 0.5), (0.3, 0.5), (0.3, 0.5)]),
    ("2 big flaps (opposite) + 2 small", [(1.0, 1.3), (0.3, 0.5), (0.3, 0.5), (1.0, 1.3)]),
)
DECOY_MM = (5.0, 15.0)  # the promise: decoy crease ends this far from the centre crease at every size
#: drawn at a bin centre; x (bin edge / centre) keeps it inside DECOY_MM in every bin (worst: the first)
DECOY_DRAW_MM = (math.ceil(10 * DECOY_MM[0] * max((lo + hi) / (2 * lo) for lo, hi in SIZE_BINS)) / 10,
                 math.floor(10 * DECOY_MM[1] * min((lo + hi) / (2 * hi) for lo, hi in SIZE_BINS)) / 10)
CHECK_L_MM = 50.0  # plate-size checks of the precise designs on a 10 cm square
MIN_PLATE_MM = 4.0  # precise: every plate at least this wide, decoy ends this far apart (strip16's narrowest strip)
MIN_PLATE_MM2 = 100.0  # precise diag: every plate at least this big (strip16's smallest strip: 400 mm^2)
VERT_DECOYS = ((1, 1), (1, 1), (1, 2), (2, 1), (1, 2))  # (left, right)
DIAG_DECOYS = ((1, 1), (2, 1), (2, 2), (3, 1), (2, 0))  # (decoys, how many cross the centre crease)
GRASP_INSET_L = 0.12  # fold_shapes.GRASP_INSET (6 mm) at the nominal L = 50 mm

BLUES = ("#c9dcea", "#9fbfd8", "#7aa3c4", "#dfeaf3")
ORANGES = ("#f8e2c8", "#f2c79a", "#e8a96c", "#fcefdf")
INK, SEAM = "#24384f", "#b03a2e"


def _fold_shapes():
    # By path: importing the package would register every gym task.
    path = REPO / "isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py"
    spec = importlib.util.spec_from_file_location("fold_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fold_shapes"] = mod
    spec.loader.exec_module(mod)
    return mod


# --- polygons: the sheet cut into convex plates by straight creases


def _cross(a, b) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _area(poly) -> float:
    return 0.5 * sum(_cross(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def _width(poly) -> float:
    """Narrowest extent of a convex polygon."""
    best = math.inf
    for i in range(len(poly)):
        a, e = np.asarray(poly[i]), np.subtract(poly[(i + 1) % len(poly)], poly[i])
        best = min(best, max(abs(_cross(e, np.subtract(v, a))) for v in poly) / float(np.linalg.norm(e)))
    return best


def _ccw(poly):
    return poly if _area(poly) > 0 else poly[::-1]


def _is_left(poly) -> bool:
    return float(np.mean(np.asarray(poly, float)[:, 0])) < 0


def cut(poly, p, q):
    """Cut a CCW convex polygon along the line through ``p -> q``: ``[poly]`` if the line misses its
    interior, else the two CCW pieces."""
    p, d = np.asarray(p, float), np.subtract(q, p).astype(float)
    side = [_cross(d, np.subtract(v, p)) for v in poly]
    side = [0.0 if abs(s) < 1e-7 else s for s in side]
    if all(s >= 0 for s in side) or all(s <= 0 for s in side):
        return [poly]
    a, b = [], []
    for i, v in enumerate(poly):
        w, sv, sw = poly[(i + 1) % len(poly)], side[i], side[(i + 1) % len(poly)]
        if sv >= 0:
            a.append(v)
        if sv <= 0:
            b.append(v)
        if sv * sw < 0:
            t = sv / (sv - sw)
            x = (v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1]))
            a.append(x)
            b.append(x)
    return [a, b]


def _snap(polys):
    """One canonical value (4 decimals of L) per vertex, so shared edges match end to end. ``None`` if
    a vertex lies inside another plate's edge (a T junction: a crease that stops on another crease
    instead of crossing it is rigidly locked -- three creases at a vertex cannot fold)."""
    verts: list[tuple[float, float]] = []

    def canon(v):
        u = (round(v[0], 4) + 0.0, round(v[1], 4) + 0.0)
        if u not in verts:
            verts.append(u)
        return u

    polys = [[canon(v) for v in poly] for poly in polys]
    polys = [[v for i, v in enumerate(poly) if v != poly[i - 1]] for poly in polys]  # a cut through a vertex
    polys = [poly for poly in polys if len(poly) >= 3 and _area(poly) > 1e-6]
    for poly in polys:
        for i, v in enumerate(poly):
            e = np.subtract(poly[(i + 1) % len(poly)], v)
            n = float(np.dot(e, e))
            for u in verts:
                t = float(np.dot(np.subtract(u, v), e)) / n
                if 1e-6 < t < 1 - 1e-6 and abs(_cross(e, np.subtract(u, v))) / math.sqrt(n) < 1e-5:
                    return None  # a crease stops inside another crease: it could never fold
    return polys


def arrange(creases):
    """Plates of the sheet cut by the centre crease and ``creases`` = ``[(p, q)]`` (each cuts every plate it
    passes through); ``None`` if a crease stops on another one (see ``_snap``)."""
    polys = [[(-1.0, -1.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 1.0)], [(0.0, -1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)]]
    for p, q in creases:
        polys = [piece for poly in polys for piece in cut(poly, p, q)]
    return _snap(polys)


def plates_to_tree(polys):
    """``(plates, hinges, seams)`` of cut plates. The root is the left plate on the longest piece of the centre
    crease; ONE centre hinge (r0, the half fold) carries the right side; the off-centre creases hang the other
    plates on; every other shared edge is a seam."""
    n = len(polys)
    left = [_is_left(p) for p in polys]
    edges = {}  # (a, b) directed edge -> plate
    for k, poly in enumerate(polys):
        for i, v in enumerate(poly):
            edges[(v, poly[(i + 1) % len(poly)])] = k
    adj = {k: [] for k in range(n)}  # k -> [(other, a, b, on centre)]
    for (a, b), k in edges.items():
        o = edges.get((b, a))
        if o is not None:
            adj[k].append((o, a, b, a[0] == 0.0 and b[0] == 0.0))
    root, (r0, ca, cb, _) = max(
        ((k, e) for k in range(n) if left[k] for e in adj[k] if e[3]), key=lambda ke: math.dist(ke[1][1], ke[1][2])
    )
    parent = {root: None, r0: (root, ca, cb)}
    order = [root]
    for start in (root, r0):
        if start != root:
            order.append(start)
        todo = deque([start])
        while todo:
            k = todo.popleft()
            for o, a, b, centre in adj[k]:
                if not centre and o not in parent:
                    parent[o] = (k, a, b)
                    order.append(o)
                    todo.append(o)
    if len(order) != n:
        raise RuntimeError("plates are not connected through the off-centre creases")
    names, nl, nr = {}, 0, 0
    for k in order:
        if left[k]:
            names[k], nl = f"l{nl}", nl + 1
        else:
            names[k], nr = f"r{nr}", nr + 1
    plates = {names[k]: polys[k] for k in order}
    hinges = {names[k]: (names[parent[k][0]], parent[k][1], parent[k][2]) for k in order[1:]}
    seams = []
    for k in range(n):
        for o, a, b, _ in adj[k]:
            if k < o and (parent[k] is None or parent[k][0] != o) and (parent[o] is None or parent[o][0] != k):
                seams.append((names[k], names[o], a, b))
    return plates, hinges, seams


def _inside(poly, xy, margin=0.02) -> bool:
    for i in range(len(poly)):
        a, e = np.array(poly[i]), np.subtract(poly[(i + 1) % len(poly)], poly[i])
        if _cross(e, np.subtract(xy, a)) / np.linalg.norm(e) < margin:
            return False
    return True


def grasp_point(plates):
    """Viewer pinch point on the moving (+x) half: an outer corner or the outer edge's middle."""
    for xy, inset in (((1, -1), (-1, 1)), ((1, 1), (-1, -1)), ((1, 0), (-1, 0))):
        pt = (xy[0] + GRASP_INSET_L * inset[0], xy[1] + GRASP_INSET_L * inset[1])
        for name, poly in plates.items():
            if name.startswith("r") and _inside(poly, pt):
                return name, xy, inset
    raise RuntimeError("no grasp point")


# --- the designs


def _widths(rng, n: int, total: float, min_share: float) -> list[float]:
    """``n`` widths on the GRID summing to ``total``, each >= min_share x the mean."""
    units = round(total / GRID)
    lo = math.ceil(min_share * units / n)
    extra = units - lo * n
    w = rng.dirichlet(np.full(n, 2.0)) * extra
    k = np.floor(w).astype(int)
    for i in np.argsort(-(w - k))[: extra - int(k.sum())]:  # largest remainder
        k[i] += 1
    return [GRID * (lo + int(i)) for i in k]


def box2():
    plates = {"left": [(-1.0, -1.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 1.0)],
              "right": [(0.0, -1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)]}
    return plates, {"right": ("left", (0.0, -1.0), (0.0, 1.0))}, [], ["right"]


def split_rows(hl: list[float], hr: list[float]):
    """Both halves slit into rows l1.. / r1.. from the top (heights ``hl`` / ``hr``); the hinges are the pieces
    of the centre crease, a chain rooted at the left row on the middle of the sheet; the half fold turns them all."""
    def rows(h, x0, x1, side):
        out, y = {}, 1.0
        for i, d in enumerate(h, 1):
            lo = round(y - d, 4) + 0.0
            out[f"{side}{i}"] = [(x0, lo), (x1, lo), (x1, y), (x0, y)]
            y = lo
        return out

    left, right = rows(hl, -1.0, 0.0, "l"), rows(hr, 0.0, 1.0, "r")
    span = {k: (v[0][1], v[2][1]) for k, v in {**left, **right}.items()}  # (bottom, top)
    edges = []  # (left, right, y low, y high): pieces of the centre crease
    for a in left:
        for b in right:
            lo, hi = max(span[a][0], span[b][0]), min(span[a][1], span[b][1])
            if hi - lo > 1e-9:
                edges.append((a, b, lo, hi))
    root = next(k for k in left if span[k][0] <= 0.0 < span[k][1])
    order, hinges = [root], {}
    while len(order) < len(left) + len(right):
        for a, b, lo, hi in edges:
            for par, ch in ((a, b), (b, a)):
                if par in order and ch not in order:
                    order.append(ch)
                    hinges[ch] = (par, (0, lo), (0, hi))
    plates = {k: {**left, **right}[k] for k in order}
    return plates, hinges, [], list(hinges)


def split(rng, nl, nr):
    """``nl`` / ``nr`` slits on the left / right half, staggered: every two slits >= SPLIT_MIN_PIECE apart."""
    def heights(n):
        if n == 1:
            c = float(rng.choice([-1.0, 1.0])) * round(float(rng.uniform(*SPLIT_ONE_CUT)), 2)
            return [round(1.0 - c, 2), round(1.0 + c, 2)]
        return _widths(rng, n + 1, 2.0, 0.5)
    while True:
        hl, hr = heights(nl), heights(nr)
        cuts = sorted({1.0, -1.0} | {round(1.0 - c, 4) for c in np.cumsum(hl)} | {round(1.0 - c, 4) for c in np.cumsum(hr)})
        if len(cuts) == nl + nr + 2 and min(np.diff(cuts)) >= SPLIT_MIN_PIECE - 1e-9:
            return split_rows(hl, hr)


def corner_flaps(rng, legs):
    def leg(lo_hi):
        return round(float(rng.uniform(*lo_hi)), 2)
    while True:
        (a_tl, b_tl), (a_bl, b_bl), (a_tr, b_tr), (a_br, b_br) = [
            (min(leg(r), 1.6), min(leg((r[0], min(r[1], 1.0))), 1.0)) for r in legs]
        if a_tl + a_bl <= 1.8 and a_tr + a_br <= 1.8:
            break

    def dedupe(poly):
        return [v for i, v in enumerate(poly) if v != poly[i - 1]]

    def rnd(v):
        return round(v[0], 4) + 0.0, round(v[1], 4) + 0.0
    plates = {
        "l0": dedupe([(0.0, -1.0), (-1 + b_bl, -1.0), (-1.0, -1 + a_bl), (-1.0, 1 - a_tl), (-1 + b_tl, 1.0), (0.0, 1.0)]),
        "l1": [(-1.0, 1 - a_tl), (-1.0, 1.0), (-1 + b_tl, 1.0)],
        "l2": [(-1.0, -1.0), (-1 + b_bl, -1.0), (-1.0, -1 + a_bl)],
        "r0": dedupe([(0.0, -1.0), (0.0, 1.0), (1 - b_tr, 1.0), (1.0, 1 - a_tr), (1.0, -1 + a_br), (1 - b_br, -1.0)]),
        "r1": [(1.0, 1 - a_tr), (1.0, 1.0), (1 - b_tr, 1.0)],
        "r2": [(1.0, -1.0), (1.0, -1 + a_br), (1 - b_br, -1.0)],
    }
    plates = {k: [rnd(v) for v in _ccw(p)] for k, p in plates.items()}
    hinges = {"l1": ("l0", (-1.0, 1 - a_tl), (-1 + b_tl, 1.0)), "l2": ("l0", (-1 + b_bl, -1.0), (-1.0, -1 + a_bl)),
              "r0": ("l0", (0.0, -1.0), (0.0, 1.0)),
              "r1": ("r0", (1.0, 1 - a_tr), (1 - b_tr, 1.0)), "r2": ("r0", (1 - b_br, -1.0), (1.0, -1 + a_br))}
    hinges = {k: (p, rnd(a), rnd(b)) for k, (p, a, b) in hinges.items()}
    return plates, hinges, [], ["r0"]


def vertical_strips(left: list[tuple[float, float]], right: list[tuple[float, float]]):
    """Strips l1.. (centre outward to -x), r1.. (to +x), cut by the creases ``(|x| at the bottom edge, |x| at the
    top edge)`` of each side, inner to outer; every cut a hinge, root l1, the half fold turns r1."""
    def lines(dec, sign):  # boundaries from the centre out: (x bottom, x top)
        return [(0.0, 0.0)] + [(sign * b, sign * t) for b, t in dec] + [(sign * 1.0, sign * 1.0)]

    plates, hinges = {}, {}
    ll = lines(left, -1.0)
    for i in range(1, len(ll)):
        (ib, it), (ob, ot) = ll[i - 1], ll[i]  # inner (nearer the centre), outer
        plates[f"l{i}"] = [(ob, -1.0), (ib, -1.0), (it, 1.0), (ot, 1.0)]
        if i > 1:
            hinges[f"l{i}"] = (f"l{i - 1}", (ib, -1.0), (it, 1.0))
    rl = lines(right, 1.0)
    for i in range(1, len(rl)):
        (ib, it), (ob, ot) = rl[i - 1], rl[i]
        plates[f"r{i}"] = [(ib, -1.0), (ob, -1.0), (ot, 1.0), (it, 1.0)]
        hinges[f"r{i}"] = (f"r{i - 1}" if i > 1 else "l1", (ib, -1.0), (it, 1.0))
    plates = {k: [(round(x, 4) + 0.0, y) for x, y in v] for k, v in plates.items()}
    hinges = {k: (p, (round(a[0], 4) + 0.0, a[1]), (round(b[0], 4) + 0.0, b[1])) for k, (p, a, b) in hinges.items()}
    return plates, hinges, [], ["r1"]


def strips(rng, n):
    """``n`` vertical strips, random widths, the halves cut independently."""
    nl = n // 2 if n < 8 else int(rng.integers(math.ceil(3 * n / 8), math.floor(5 * n / 8) + 1))

    def cuts(widths):  # strip widths, inner to outer -> the creases between them
        x = np.cumsum(widths)[:-1]
        return [(float(v), float(v)) for v in x]
    return vertical_strips(cuts(_widths(rng, nl, 1.0, STRIP_MIN_SHARE)), cuts(_widths(rng, n - nl, 1.0, STRIP_MIN_SHARE)))


def _decoy_mm(rng) -> float:
    return round(float(rng.uniform(*DECOY_DRAW_MM)), 1)


def vert_decoys(rng, nl, nr):
    """Decoy distances [mm] per side, inner to outer: >= MIN_PLATE_MM apart."""
    def side(n):
        while True:
            d = sorted(_decoy_mm(rng) for _ in range(n))
            if all(b - a >= MIN_PLATE_MM - 1e-9 for a, b in zip(d, d[1:])):
                return d
    return side(nl), side(nr)


def diag_decoys(rng, n, n_cross):
    """Decoys ``[(bottom end x, top end x)]`` in mm (signed); ``n_cross`` with ends on opposite sides."""
    while True:
        ends = []
        for i in range(n):
            sb = float(rng.choice([-1.0, 1.0]))
            ends.append((sb * _decoy_mm(rng), (-sb if i < n_cross else sb) * _decoy_mm(rng)))
        if any(abs(t - b) < 2.5 for b, t in ends):  # slanted: >= 2.5 mm between its ends
            continue
        if min(np.diff(sorted(e[0] for e in ends)), default=99) < MIN_PLATE_MM or \
                min(np.diff(sorted(e[1] for e in ends)), default=99) < MIN_PLATE_MM:
            continue
        polys = arrange([((b / CHECK_L_MM, -1.0), (t / CHECK_L_MM, 1.0)) for b, t in ends])
        if polys is None:
            continue
        if min(_width(v) for v in polys) * CHECK_L_MM < MIN_PLATE_MM or \
                min(_area(v) for v in polys) * CHECK_L_MM ** 2 < MIN_PLATE_MM2:
            continue
        return ends


def vert_decoys_at(decoys, L_mm):
    left, right = decoys
    return vertical_strips([(round(d / L_mm, 4),) * 2 for d in left], [(round(d / L_mm, 4),) * 2 for d in right])


def diag_decoys_at(decoys, L_mm):
    polys = arrange([((round(b / L_mm, 4), -1.0), (round(t / L_mm, 4), 1.0)) for b, t in decoys])
    if polys is None:
        raise RuntimeError(f"diag decoys {decoys} at L {L_mm} mm: a crease stops on another")
    plates, hinges, seams = plates_to_tree(polys)
    return plates, hinges, seams, ["r0"]


def build_families(rng):
    """family -> (about, labels {design: label}, designs {(design, size bin | None): design})."""
    fams = {"box2": ("One centre crease.", {"d0": "box2"}, {("d0", None): box2()})}
    lab, des = {}, {}
    for k, (a, b) in enumerate(SPLIT_CUTS):
        lab[f"d{k}"] = f"{a} left + {b} right slit{'s' if a + b > 2 else ''}"
        des[(f"d{k}", None)] = split(rng, a, b)
    fams["split"] = ("Both halves slit (no hinge) into rows, staggered; the hinges are the pieces of the centre crease.", lab, des)
    lab, des = {}, {}
    for k, (label, legs) in enumerate(CORNER_DESIGNS):
        lab[f"d{k}"], des[(f"d{k}", None)] = label, corner_flaps(rng, legs)
    fams["corner_flaps"] = ("A triangle flap off every outer corner, hinged to its half; some flaps big.", lab, des)
    lab, des = {}, {}
    for k, n in enumerate(STRIP_N):
        lab[f"d{k}"], des[(f"d{k}", None)] = f"{n} strips", strips(rng, n)
    fams["strips"] = ("N vertical strips, random widths, the halves cut independently.", lab, des)
    lab, des = {}, {}
    for k, (nl, nr) in enumerate(VERT_DECOYS):
        decoys = vert_decoys(rng, nl, nr)
        lab[f"d{k}"] = (f"{nl} left + {nr} right decoys, " + "/".join(f"{d:g}" for d in decoys[0]) + " | "
                        + "/".join(f"{d:g}" for d in decoys[1]) + " mm")
        for b, (lo, hi) in enumerate(SIZE_BINS):
            des[(f"d{k}", b)] = vert_decoys_at(decoys, (lo + hi) / 2 * 500.0)
    fams["center_precise_vert"] = ("Parallel decoy creases 5-15 mm from the centre crease at every sheet size, >= 1 per side, "
                                   "<= 3 in all.", lab, des)
    lab, des = {}, {}
    for k, (n, c) in enumerate(DIAG_DECOYS):
        decoys = diag_decoys(rng, n, c)
        lab[f"d{k}"] = f"{n} slanted decoys, {c} crossing, " + ", ".join(f"{b:+g}/{t:+g}" for b, t in decoys) + " mm"
        for b, (lo, hi) in enumerate(SIZE_BINS):
            des[(f"d{k}", b)] = diag_decoys_at(decoys, (lo + hi) / 2 * 500.0)
    fams["center_precise_diag"] = ("Slanted decoy creases, ends 5-15 mm from the centre crease at every sheet size, some crossing "
                                   "it (seams close the loops); <= 3; plates >= 4 mm wide, >= 100 mm^2 on a 10 cm square.", lab, des)
    return fams


def geometries(rng) -> list[tuple[float, float]]:
    """100 (side [m], aspect) rows, stratified over the size bins x aspects (so every precise shape is used)."""
    cells = [(b, a) for b in range(N_SIZE_BINS) for a in ASPECTS]
    order = rng.permutation(len(cells))
    rows = []
    for i in range(N_GEOMETRIES):
        b, a = cells[order[i % len(cells)]]
        lo, hi = SIZE_BINS[b]
        lo_mm, hi_mm = math.ceil(lo * 1000 - 1e-9), min(math.ceil(hi * 1000 - 1e-9) - 1, round(SIZE_TOP * 1000))
        rows.append((int(rng.integers(lo_mm, hi_mm + 1)) / 1000.0, a))
    return rows


# --- writing + checks


def _num(v: float) -> str:
    v = round(float(v), 4) + 0.0
    return str(int(v)) if v == int(v) else f"{v:g}"


def _pts(poly) -> str:
    return "[" + ", ".join(f"[{_num(x)}, {_num(y)}]" for x, y in poly) + "]"


def write_design(path: Path, name: str, label: str, about: str, design, aspect: float) -> None:
    plates, hinges, seams, fold = design
    try:
        gp, gxy, gin = grasp_point(plates)
        grasp = f"grasp: {{plate: {gp}, xy: [{gxy[0]}, {gxy[1]}], inset: [{gin[0]}, {gin[1]}]}}  # viewer pinch point: xy * L + inset * 6 mm\n"
    except RuntimeError:  # the outermost plates are narrower than the 6 mm pinch inset (strips): no pinch point
        grasp = ""
    w = max(map(len, plates)) + 1
    seam_txt = "seams: []" if not seams else "seams:  # loop closures: [plate, plate, line start, line end]\n" + "\n".join(
        f"  - [{a}, {b}, {_pts([p, q])[1:-1]}]" for a, b, p, q in seams)
    path.write_text(f"""\
# {name}: {label}, aspect {aspect:g}, 1 mm plates
#
# {about}
# Written by isaacsimenvs/scripts/visualization/rigid_cloth/make_fold_families.py (seed {SEED}); the family's
# geometries and its other shapes are in {FAMILY_FILE} beside this file. Only the half fold is listed: training
# starts flat. The sheet side is set per env from the family's geometry table; `size` here is nominal.
# Coordinates are in units of L = size / 2 along x and aspect x L along y (the sheet frame is [-1, 1]^2 before the
# y scaling, +z up); fold angles in degrees, +180 = a full fold up and over onto the parent. Schema:
# fold_shapes.load_design.
name: {name}
label: {label}, aspect {aspect:g}
size: 0.1
thickness: 0.001
hinge: mid
aspect: {aspect:g}
plates:  # first = root (the stationary piece); CCW polygons
""" + "\n".join(f"  {k + ':':<{w}} {_pts(v)}" for k, v in plates.items()) + """
hinges:  # child: [parent, line start, line end]
""" + "\n".join(f"  {k + ':':<{w}} [{par}, {_pts([a, b])[1:-1]}]" for k, (par, a, b) in hinges.items()) + f"""
{seam_txt}
folds:  # name: [stage, ...]; a stage turns its hinges together
  "half: right over left": [{{{", ".join(f"{c}: 180" for c in fold)}}}]
""" + grasp)


def check(fs, path: Path) -> None:
    """Loads (CCW plates, a tree, area = sheet, seams closed) and the half fold lands the right half on the left."""
    s = fs.load_design(path)
    err = max(s.seam_error(), s.seam_error(s.fold_angles(fs.HALF_FOLD)))
    if err > 1e-9:
        raise RuntimeError(f"{s.name}: seams open by {err} m")
    tf = s.transforms(s.fold_angles(fs.HALF_FOLD))
    for p in s.plates:
        r, t = tf[p.name]
        for v in p.polygon:
            q = r @ np.array([v[0], v[1], 0.0]) + t
            want = (v[0], v[1], 0.0) if p.centroid[0] < 0 else (-v[0], v[1], 0.0)
            if not np.allclose(q, want, atol=1e-9):
                raise RuntimeError(f"{s.name}: half fold puts {p.name} at {q}, want {want}")


def write_family(out: Path, family: str, labels: dict[str, str], shapes: dict[str, tuple], rows, about: str) -> None:
    precise = family in PRECISE
    bins = "null" if not precise else "[" + ", ".join(f"[{lo:g}, {hi:g}]" for lo, hi in SIZE_BINS) + "]"
    (out / FAMILY_FILE).write_text(f"""\
# {family}: what fold_families.py needs to give an env its shape and sheet size. NOT a design
# (fold_shapes.design_paths skips it). Written by isaacsimenvs/scripts/visualization/rigid_cloth/make_fold_families.py
# (seed {SEED}). {about}
# An env gets one (design, geometry) pair: its sheet side and aspect come from the geometry row, its pool shape is
# the one listed for (design, aspect{", the size bin holding the side" if precise else ""}).
family: {family}
size_bins: {bins}  # [lo, hi) m per bin; null = one shape for every size
designs:  # design: label
""" + "\n".join(f'  {d}: "{lab}"' for d, lab in labels.items()) + f"""
geometries:  # [sheet side m, aspect]; {len(rows)} rows
""" + "\n".join(f"  - [{s:g}, {a:g}]" for s, a in rows) + """
shapes:  # name: [design, aspect, size bin or null]
""" + "\n".join(f"  {n}: [{d}, {a:g}, {'null' if b is None else b}]" for n, (d, a, b) in shapes.items()) + "\n")


# --- diagram


def _draw_shape(ax, s, fs, title: str) -> None:
    L = s.size / 2.0
    centre = set(s.folds[fs.HALF_FOLD][0])
    for p in s.plates:
        pal = BLUES if p.centroid[0] < 0 else ORANGES
        idx = int("".join(ch for ch in p.name if ch.isdigit()) or 0)
        ax.add_patch(Polygon(np.asarray(p.polygon) / L, fc=pal[idx % len(pal)], ec=INK, lw=0.5))
    for h in s.hinges:
        a, b = np.asarray(h.a) / L, np.asarray(h.b) / L
        cc = h.child in centre
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=2.2 if cc else 0.9, ls="-" if cc else (0, (4, 2)))
    for sm in s.seams:
        a, b = np.asarray(sm.a) / L, np.asarray(sm.b) / L
        ax.plot([a[0], b[0]], [a[1], b[1]], color=SEAM, lw=1.0, ls=(0, (1, 1.5)))
    ax.set_title(title, fontsize=7, color=INK)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")


def draw_family(fs, out: Path, family: str, shapes: dict[str, tuple], labels: dict[str, str]) -> None:
    """Rows = designs; columns = the aspects (precise: the size bins at aspect 1, then bin 0 at 0.75 / 0.5)."""
    precise = family in PRECISE
    cols = [(a, None) for a in ASPECTS] if not precise else [(1.0, b) for b in range(N_SIZE_BINS)] + [(0.75, 0), (0.5, 0)]
    designs = list(labels)
    h = 2.0 * len(designs) + 1.0
    fig, axes = plt.subplots(len(designs), len(cols), figsize=(1.9 * len(cols), h), squeeze=False)
    by_key = {v: k for k, v in shapes.items()}
    for r, d in enumerate(designs):
        for c, (a, b) in enumerate(cols):
            ax = axes[r, c]
            ax.axis("off")
            name = by_key.get((d, a, b))
            if name is None:
                continue
            title = f"{d}, aspect {a:g}" if b is None else f"{d}, {SIZE_BINS[b][0] * 100:.1f}-{SIZE_BINS[b][1] * 100:.1f} cm, a {a:g}"
            _draw_shape(ax, fs.load_design(out / f"{name}.yaml"), fs, title)
        axes[r, 0].text(-1.1, -1.4, labels[d], fontsize=7, color=INK, transform=axes[r, 0].transData)
    extra = "\nprecise: one shape per size bin, decoys 5-15 mm at every size (bins at aspect 1, then bin 0 at 0.75 / 0.5)" if precise else ""
    fig.suptitle(f"{family}: {len(designs)} design(s) x aspect 0.5 / 0.75 / 1 -- thick = centre hinge, "
                 f"dashed = other hinges, red dotted = seam{extra}", fontsize=9, color=INK)
    fig.subplots_adjust(0.01, 0.3 / h, 0.99, 1 - 0.8 / h, 0.05, 0.4)
    fig.savefig(out / f"{family}.png", dpi=80)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    fams = build_families(rng)
    fs = _fold_shapes()
    print(f"decoys drawn in {DECOY_DRAW_MM} mm at the bin centres -> {DECOY_MM} mm at every size")
    for family in FAMILIES:
        about, labels, designs = fams[family]
        out = DESIGNS / family
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob("*.yaml")) + list(out.glob("*.png")):
            old.unlink()
        shapes = {}
        for (d, b), design in designs.items():
            for a in ASPECTS:
                name = f"{family}_{d}" + ("" if b is None else f"_b{b}") + f"_a{round(a * 100):03d}"
                label = labels[d] + ("" if b is None else f" ({SIZE_BINS[b][0] * 100:.2f}-{SIZE_BINS[b][1] * 100:.2f} cm)")
                path = out / f"{name}.yaml"
                write_design(path, name, label, about, design, a)
                check(fs, path)
                shapes[name] = (d, a, b)
        rows = geometries(rng)
        write_family(out, family, labels, shapes, rows, about)
        draw_family(fs, out, family, shapes, labels)
        print(f"{family}: {len(shapes)} shapes, {len(rows)} geometries")


if __name__ == "__main__":
    main()
