"""Designs of the Dec 1 families that were not in the repo (v18 red-team), written to config/designs/custom/.

    python experiments/dec01_v18_redteam/make_families.py

strips<N+2>-top-both: N hinge lines besides the centre one, N / 2 per side, evenly spaced (N = 4, 8, 12, 16).
stripsrandN_KK-top-both: the same N lines at RANDOM places per side (the family need not be evenly spaced).
centreprecise_vert_PP-top-both: 2 hinges parallel to the centre hinge, PP % of the sheet width either side (PP = 10; 5, 20).
centreprecise_diag_PP: the same ends, but the 2 hinges cross the centre hinge (an X); files built with make_nlines_any.py.
twocuts_NN-top-both: one slit across each half near mid-height (each within +-10% of the full side).
cornerflaps4_NN-top-both: the half fold + a flap on each of the FOUR corners. A corner's crease runs from a random point
on its horizontal edge (between the centre crease and the corner) to a random point on its vertical edge (between the
corner and mid-height); each of the 8 points is drawn uniformly in [LO, HI] of that stretch. Hinged (creases), top-face
hinges, both ways. Units of L = size / 2; the right half folds over the left.
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "isaacsimenvs/tasks/cloth/config/designs/custom"
LO, HI = 0.15, 0.85
r = lambda v: f"{v:.4f}".rstrip("0").rstrip(".")   # noqa: E731


def corner_flaps(i: int, rng) -> tuple[str, dict]:
    # distance of each crease end from its corner, as a share of the half-side: horizontal (h) and vertical (v) edge
    f = {k: float(rng.uniform(LO, HI)) for k in ("ne_h", "ne_v", "se_h", "se_v", "nw_h", "nw_v", "sw_h", "sw_v")}
    a, b = 1 - f["ne_h"], 1 - f["ne_v"]          # top-right: (a, 1) -> (1, b)
    c, d = 1 - f["se_h"], 1 - f["se_v"]          # bottom-right: (c, -1) -> (1, -d)
    e, g = 1 - f["nw_h"], 1 - f["nw_v"]          # top-left: (-e, 1) -> (-1, g)
    h, k = 1 - f["sw_h"], 1 - f["sw_v"]          # bottom-left: (-h, -1) -> (-1, -k)
    P = lambda *pts: "[" + ", ".join(f"[{r(x)}, {r(y)}]" for x, y in pts) + "]"   # noqa: E731
    name = f"cornerflaps4_{i:02d}-top-both"
    text = "\n".join([
        f"# {name}: the half fold + a flap on each of the four corners (make_families.py, seed 0, flap ends {LO}-{HI} of",
        "# the half-side from the corner). Units of L = size / 2; the right half folds over the left. 2026-12-01, v18 red-team.",
        f"name: {name}", f"label: 4 corner flaps {i:02d}", "size: 0.1", "thickness: 0.002", "hinge: surface", "bidirectional: true",
        "plates:  # first = root (the stationary piece); CCW polygons",
        f"  l0: {P((0, 1), (-e, 1), (-1, g), (-1, -k), (-h, -1), (0, -1))}",
        f"  l1: {P((-e, 1), (-1, 1), (-1, g))}",
        f"  l2: {P((-1, -k), (-1, -1), (-h, -1))}",
        f"  r0: {P((0, -1), (c, -1), (1, -d), (1, b), (a, 1), (0, 1))}",
        f"  r1: {P((a, 1), (1, b), (1, 1))}",
        f"  r2: {P((c, -1), (1, -1), (1, -d))}",
        "hinges:  # child: [parent, line start, line end]",
        "  r0: [l0, [0, -1], [0, 1]]",
        f"  l1: [l0, [{r(-e)}, 1], [-1, {r(g)}]]",
        f"  l2: [l0, [-1, {r(-k)}], [{r(-h)}, -1]]",
        f"  r1: [r0, [{r(a)}, 1], [1, {r(b)}]]",
        f"  r2: [r0, [{r(c)}, -1], [1, {r(-d)}]]",
        "seams: []", "folds:", '  "half: right over left": [{r0: 180}]', "grasp: {plate: r0, xy: [1, 0], inset: [-1, 0]}", ""])
    return name, {"text": text, "creases": [((a, 1), (1, b)), ((c, -1), (1, -d)), ((-e, 1), (-1, g)), ((-h, -1), (-1, -k))]}


def all_corner_flaps(n: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [corner_flaps(i, rng) for i in range(n)]


HEAD = ["size: 0.1", "thickness: 0.002", "hinge: surface", "bidirectional: true",
        "plates:  # first = root (the stationary piece); CCW polygons"]
P = lambda *pts: "[" + ", ".join(f"[{r(x)}, {r(y)}]" for x, y in pts) + "]"   # noqa: E731
def centre_precise(pct: int) -> tuple[str, dict]:
    """centre precise, VERTICAL: the half fold + 2 hinges parallel to the centre hinge, one on each side, both ends
    ``pct`` % of the sheet's WIDTH away from the centre line (the definition is 10 %: 1 cm on a 10 cm sheet; 5 and
    20 are variations). In units of L = half the width that is 2 x pct / 100."""
    u = 2.0 * pct / 100.0
    name = f"centreprecise_vert_{pct:02d}-top-both"
    text = "\n".join([
        f"# {name}: the half fold + 2 hinges parallel to the centre hinge, {pct}% of the sheet width either side of it.",
        "# make_families.py. Units of L = size / 2; the right half folds over the left. 2026-12-01, v18 red-team.",
        f"name: {name}", f"label: centre precise vertical, {pct}% of the width", *HEAD,
        f"  s2: {P((-u, -1), (0, -1), (0, 1), (-u, 1))}",
        f"  s1: {P((-1, -1), (-u, -1), (-u, 1), (-1, 1))}",
        f"  s3: {P((0, -1), (u, -1), (u, 1), (0, 1))}",
        f"  s4: {P((u, -1), (1, -1), (1, 1), (u, 1))}",
        "hinges:  # child: [parent, line start, line end]",
        f"  s1: [s2, [{r(-u)}, -1], [{r(-u)}, 1]]",
        "  s3: [s2, [0, -1], [0, 1]]",
        f"  s4: [s3, [{r(u)}, -1], [{r(u)}, 1]]",
        "seams: []", "folds:", '  "half: right over left": [{s3: 180}]', "grasp: {plate: s4, xy: [1, 0], inset: [-1, 0]}", ""])
    return name, {"text": text, "creases": [((-u, -1), (-u, 1)), ((u, -1), (u, 1))]}


BAND = (5.0, 10.0)   # asymmetric centre-precise designs: each end's distance from the centre line, % of the sheet WIDTH


def centre_precise_random(k: int, rng) -> tuple[str, dict]:
    """centre precise, vertical, NOT symmetric: the two parallel hinges at different distances from the centre line,
    each drawn uniformly in BAND % of the sheet width (so up to 10 %)."""
    ul, ur = (2.0 * float(rng.uniform(*BAND)) / 100.0 for _ in range(2))
    name = f"centreprecise_vert_r{k:02d}-top-both"
    text = "\n".join([
        f"# {name}: the half fold + 2 hinges parallel to the centre hinge, {50 * ul:.1f}% of the sheet width to its left and",
        f"# {50 * ur:.1f}% to its right (not symmetric; each drawn in {BAND[0]:g}-{BAND[1]:g}%). make_families.py, seed 0. Units of L = size / 2.",
        f"name: {name}", f"label: centre precise vertical, asymmetric {k:02d}", *HEAD,
        f"  s2: {P((-ul, -1), (0, -1), (0, 1), (-ul, 1))}",
        f"  s1: {P((-1, -1), (-ul, -1), (-ul, 1), (-1, 1))}",
        f"  s3: {P((0, -1), (ur, -1), (ur, 1), (0, 1))}",
        f"  s4: {P((ur, -1), (1, -1), (1, 1), (ur, 1))}",
        "hinges:  # child: [parent, line start, line end]",
        f"  s1: [s2, [{r(-ul)}, -1], [{r(-ul)}, 1]]",
        "  s3: [s2, [0, -1], [0, 1]]",
        f"  s4: [s3, [{r(ur)}, -1], [{r(ur)}, 1]]",
        "seams: []", "folds:", '  "half: right over left": [{s3: 180}]', "grasp: {plate: s4, xy: [1, 0], inset: [-1, 0]}", ""])
    return name, {"text": text, "creases": [((-ul, -1), (-ul, 1)), ((ur, -1), (ur, 1))]}


def centre_precise_diag_lines_random(k: int, seed: int = 0):
    """centre precise, diagonal, NOT symmetric: design k's two lines across the centre hinge, every end at its own
    distance from the centre line, drawn uniformly in BAND % of the sheet width. Line A: left of the centre line at
    the bottom to right of it at the top; line B the other way. (They cross the centre hinge at different points.)"""
    rng = np.random.default_rng(1000 + seed)
    for _ in range(k + 1):
        a, b, c, d = (2.0 * float(v) / 100.0 for v in rng.uniform(*BAND, 4))
    return [((-a, -1), (b, 1)), ((c, -1), (-d, 1))]


def centre_precise_diag_lines(pct: int):
    """centre precise, DIAGONAL: 2 hinges that cross the centre hinge, every end ``pct`` % of the sheet's width from
    the centre line -- an X through the sheet's centre. (The design files need plates and seams for the crossing: they
    are built with isaacsimenvs/scripts/visualization/rigid_cloth/make_nlines_any.py from these two lines.)"""
    u = 2.0 * pct / 100.0
    return [((-u, -1), (u, 1)), ((u, -1), (-u, 1))]


CUT_Y = 0.20   # slit height range, units of the half-height: +-10% of the sheet's full side (2026-12-01 clarification)


def two_cuts(i: int, rng) -> tuple[str, dict]:
    """The half fold + one SLIT across each half near mid-height: each slit's height drawn separately within +-10% of the
    sheet's FULL height around the middle (|y| <= CUT_Y = 0.2 in units of the half-height), at least 0.02 apart, so the
    plates stay joined in a chain through three segments of the centre hinge. All three centre-hinge joints turn +180 in
    the half fold: the stationary plate that hangs off a folding plate turns +180 RELATIVE to it, which keeps it flat on
    the table at every angle (fold_states.enumerate_tasks finds the same signs)."""
    while True:
        yl, yr = (float(rng.uniform(-CUT_Y, CUT_Y)) for _ in range(2))
        if abs(yl - yr) >= 0.02:
            break
    name = f"twocuts_{i:02d}-top-both"
    plates = [f"  lt: {P((-1, yl), (0, yl), (0, 1), (-1, 1))}", f"  lb: {P((-1, -1), (0, -1), (0, yl), (-1, yl))}",
              f"  rt: {P((0, yr), (1, yr), (1, 1), (0, 1))}", f"  rb: {P((0, -1), (1, -1), (1, yr), (0, yr))}"]
    if yl < yr:   # centre hinge: lt-rt above yr, lt-rb between, lb-rb below yl
        hinges = [f"  rt: [lt, [0, {r(yr)}], [0, 1]]", f"  rb: [lt, [0, {r(yl)}], [0, {r(yr)}]]", f"  lb: [rb, [0, -1], [0, {r(yl)}]]"]
        fold = "{rt: 180, rb: 180, lb: 180}"
    else:         # lt-rt above yl, lb-rt between, lb-rb below yr
        hinges = [f"  rt: [lt, [0, {r(yl)}], [0, 1]]", f"  lb: [rt, [0, {r(yr)}], [0, {r(yl)}]]", f"  rb: [lb, [0, -1], [0, {r(yr)}]]"]
        fold = "{rt: 180, lb: 180, rb: 180}"
    text = "\n".join([
        f"# {name}: the half fold + one slit across each half near mid-height (left at y = {r(yl)}, right at {r(yr)}; each within +-{CUT_Y / 2:.0%} of the FULL side).",
        "# make_families.py, seed 0. Units of L = size / 2; the right half folds over the left. 2026-12-01, v18 red-team.",
        f"name: {name}", f"label: 2 cuts {i:02d}", *HEAD, *plates, "hinges:  # child: [parent, line start, line end]", *hinges,
        "seams:  # CUTS (seams_are_cuts): [plate1, plate2, line start, line end]",
        f"  - [lt, lb, [-1, {r(yl)}], [0, {r(yl)}]]", f"  - [rt, rb, [0, {r(yr)}], [1, {r(yr)}]]", "seams_are_cuts: true",
        "folds:", f'  "half: right over left": [{fold}]', "grasp: {plate: rt, xy: [1, 1], inset: [-1, -1]}", ""])
    return name, {"text": text, "cuts": [((-1, yl), (0, yl)), ((0, yr), (1, yr))]}


def equal_strips(lines: int) -> tuple[str, dict]:
    """``lines`` hinge lines besides the centre one, lines / 2 per side, evenly spaced: lines + 2 equal strips."""
    n = lines + 2
    x = [round(-1.0 + 2.0 * k / n, 6) for k in range(n + 1)]
    root = n // 2
    order = [root] + [k for k in range(1, n + 1) if k != root]
    name = f"strips{n}-top-both"
    text = "\n".join([
        f"# {name}: {lines} hinge lines besides the centre one ({lines // 2} per side, evenly spaced): {n} equal strips.",
        "# make_families.py. Units of L = size / 2; the right half folds over the left. 2026-12-01, v18 red-team.",
        f"name: {name}", f"label: {n - 1} fold lines ({n} strips)", *HEAD,
        *[f"  s{k}: {P((x[k - 1], -1), (x[k], -1), (x[k], 1), (x[k - 1], 1))}" for k in order],
        "hinges:  # child: [parent, line start, line end]",
        *[f"  s{k}: [s{k + 1}, [{r(x[k])}, -1], [{r(x[k])}, 1]]" for k in range(root - 1, 0, -1)],
        *[f"  s{k}: [s{k - 1}, [{r(x[k - 1])}, -1], [{r(x[k - 1])}, 1]]" for k in range(root + 1, n + 1)],
        "seams: []", "folds:", f'  "half: right over left": [{{s{root + 1}: 180}}]', f"grasp: {{plate: s{n}, xy: [1, 0], inset: [-1, 0]}}", ""])
    return name, {"text": text, "creases": [((v, -1), (v, 1)) for v in x[1:-1] if abs(v) > 1e-9]}


def random_strips(lines: int, k: int, rng, min_gap: float = 0.06) -> tuple[str, dict]:
    """``lines`` hinge lines besides the centre one, lines / 2 per side, at RANDOM places (not evenly spaced): each
    side's lines drawn uniformly, redrawn until every strip is at least ``min_gap`` (of the half-width) wide."""
    def side():
        while True:
            v = np.sort(rng.uniform(0.0, 1.0, lines // 2))
            if np.all(np.diff(np.concatenate(([0.0], v, [1.0]))) >= min_gap):
                return [round(float(x), 4) for x in v]
    left, right = [-x for x in side()][::-1], side()
    x = [-1.0, *left, 0.0, *right, 1.0]
    n = lines + 2
    root = lines // 2 + 1                               # the strip just left of the centre hinge
    order = [root] + [j for j in range(1, n + 1) if j != root]
    name = f"stripsrand{lines}_{k:02d}-top-both"
    text = "\n".join([
        f"# {name}: {lines} hinge lines besides the centre one, {lines // 2} per side, at random places (strips >= {min_gap} L wide).",
        "# make_families.py, seed 0. Units of L = size / 2; the right half folds over the left. 2026-12-01, v18 red-team.",
        f"name: {name}", f"label: {lines} random strip lines {k:02d} ({n} strips)", *HEAD,
        *[f"  s{j}: {P((x[j - 1], -1), (x[j], -1), (x[j], 1), (x[j - 1], 1))}" for j in order],
        "hinges:  # child: [parent, line start, line end]",
        *[f"  s{j}: [s{j + 1}, [{r(x[j])}, -1], [{r(x[j])}, 1]]" for j in range(root - 1, 0, -1)],
        *[f"  s{j}: [s{j - 1}, [{r(x[j - 1])}, -1], [{r(x[j - 1])}, 1]]" for j in range(root + 1, n + 1)],
        "seams: []", "folds:", f'  "half: right over left": [{{s{root + 1}: 180}}]', f"grasp: {{plate: s{n}, xy: [1, 0], inset: [-1, 0]}}", ""])
    return name, {"text": text, "creases": [((v, -1), (v, 1)) for v in x[1:-1] if abs(v) > 1e-9]}


def family(kind: str, n: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    if kind == "corner":
        return [corner_flaps(i, rng) for i in range(n)]
    if kind == "vert":
        return [centre_precise(pct) for pct in (10, 5, 20)]
    if kind == "vert_random":
        return [centre_precise_random(k, rng) for k in range(n)]
    if kind == "diag":   # drawings only: the files come from make_nlines_any.py
        return [(f"centreprecise_diag_{pct:02d}-top-both", {"creases": centre_precise_diag_lines(pct)}) for pct in (10, 5, 20)]
    if kind == "diag_random":
        return [(f"centreprecise_diag_r{k:02d}-top-both", {"creases": centre_precise_diag_lines_random(k)}) for k in range(n)]
    if kind == "cuts":
        return [two_cuts(i, rng) for i in range(n)]
    if kind == "strips_random":   # 2 designs for each N
        return [random_strips(lines, k, rng) for lines in (4, 8, 12, 16) for k in range(2)]
    return [equal_strips(k) for k in (4, 8, 12, 16)]


if __name__ == "__main__":
    existing = {p.stem for p in OUT.glob("*.yaml")}
    for kind, n in (("vert_random", 3),):   # 2026-12-01 later: only what this session still owns (the others are their agents')
        for name, d in family(kind, n):
            if kind == "strips" and name in existing:
                continue      # strips6 / strips8 are the repo's own files
            (OUT / f"{name}.yaml").write_text(d["text"])
            print("wrote", name)
