"""The overnight design set (2026-12-02): 7 families x 20 design variations, as VARIANT GROUPS (one folder per family
under config/designs/, every design of a folder with the same plates, hinges and seams by name, so a family is one
articulation), and 200 sheets (length x width x slab) that every design is trained on.

    .venv/isaacsim/bin/python experiments/dec02_overnight_families/make_designs.py

Families (the definitions of experiments/dec01_v18_redteam, as the user gave them on 2026-12-01):
  ov1_box2         the half fold alone (1 design: it has nothing to vary)
  ov1_twocuts      one SLIT across each half near mid-height, each slit's height within +-10% of the sheet's side around
                   the middle, drawn separately (plates named by role, so both orderings are one topology)
  ov1_cornerflaps  a hinged flap on each of the 4 corners, random size
  ov1_strips4      4 hinge lines besides the centre one (2 per side), at random places
  ov1_strips8      8 hinge lines (4 per side), at random places
  ov1_cpvert       centre precise, vertical: 2 hinges parallel to the centre one, each 5-10% of the width from it
  ov1_cpdiag       centre precise, diagonal: 2 hinges that cross the centre one, every end 5-10% of the width from it
                   (only the draws whose crossing lies in ONE topology class: see `diag_group`)
Sheets: experiments/dec02_overnight_families/sheets_200.json -- length and width U[10, 25] cm, slab U[1, 5] mm.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DESIGNS = REPO / "isaacsimenvs/tasks/cloth/config/designs"
sys.path.insert(0, str(REPO / "experiments/dec01_v18_redteam"))
sys.path.insert(0, str(REPO / "isaacsimenvs/scripts/visualization/rigid_cloth"))
import make_families as mf  # noqa: E402

N_VAR, N_SHEETS, SEED = 20, 200, 20261202
P, r, HEAD = mf.P, mf.r, mf.HEAD


def renamed(text: str, old: str, new: str, label: str) -> str:
    out = []
    for line in text.replace(old, new).splitlines():
        out.append(f"label: {label}" if line.startswith("label:") else line)
    return "\n".join(out) + "\n"


def two_cuts(k: int, rng) -> str:
    """Plates by ROLE so every design is the same chain p0 -> p1 -> p2 -> p3 (p0: a left piece, the root; p1: the right
    piece joined to it along an OUTER stretch of the centre hinge; p2: the other left piece, joined to p1 along the
    MIDDLE stretch between the two slit heights; p3: the other right piece). Left slit above the right one: p0 is the
    top-left piece; below: the bottom-left piece (the mirror image, same names)."""
    while True:
        yl, yr = (float(rng.uniform(-0.2, 0.2)) for _ in range(2))
        if abs(yl - yr) >= 0.02:
            break
    LT, LB = P((-1, yl), (0, yl), (0, 1), (-1, 1)), P((-1, -1), (0, -1), (0, yl), (-1, yl))
    RT, RB = P((0, yr), (1, yr), (1, 1), (0, 1)), P((0, -1), (1, -1), (1, yr), (0, yr))
    if yl > yr:
        plates = [LT, RT, LB, RB]
        hinges = [f"[p0, [0, {r(yl)}], [0, 1]]", f"[p1, [0, {r(yr)}], [0, {r(yl)}]]", f"[p2, [0, -1], [0, {r(yr)}]]"]
    else:
        plates = [LB, RB, LT, RT]
        hinges = [f"[p0, [0, -1], [0, {r(yl)}]]", f"[p1, [0, {r(yl)}], [0, {r(yr)}]]", f"[p2, [0, {r(yr)}], [0, 1]]"]
    name = f"ov1_twocuts_{k:02d}-top-both"
    return "\n".join([
        f"# {name}: the half fold + one slit across each half (left at y = {r(yl)}, right at y = {r(yr)}; units of L).",
        "# experiments/dec02_overnight_families/make_designs.py. Plates by role (see two_cuts). The right half folds over the left.",
        f"name: {name}", f"label: 2 cuts {k:02d}", *HEAD,
        *[f"  p{i}: {pl}" for i, pl in enumerate(plates)],
        "hinges:  # child: [parent, line start, line end]",
        *[f"  p{i + 1}: {h}" for i, h in enumerate(hinges)],
        "seams:  # CUTS (seams_are_cuts): [plate1, plate2, line start, line end]",
        f"  - [p0, p2, [-1, {r(yl)}], [0, {r(yl)}]]", f"  - [p1, p3, [0, {r(yr)}], [1, {r(yr)}]]", "seams_are_cuts: true",
        "folds:", '  "half: right over left": [{p1: 180, p2: 180, p3: 180}]', "grasp: {plate: p1, xy: [1, 0], inset: [-1, 0]}", ""])


def diag_group(rng, n: int):
    """n designs of ONE topology class: draws are written with make_nlines_any (plates, a spanning tree of hinges, seams)
    and keyed by their plate names, hinge parents and seam pairs; the first class to reach n designs is the family."""
    import make_nlines_any as mn
    fs = mn._fold_shapes()
    tmp = HERE / "_tmp_diag"
    tmp.mkdir(exist_ok=True)
    centre = (np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    classes, texts, tried = {}, {}, 0
    while True:
        tried += 1
        a, b, c, d = (2.0 * float(v) / 100.0 for v in rng.uniform(*mf.BAND, 4))
        lines = [centre, (np.array([-a, -1.0]), np.array([b, 1.0])), (np.array([c, -1.0]), np.array([-d, 1.0]))]
        polys = [[np.array(q, float) for q in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]]
        for la, lb in lines:
            nxt = []
            for poly in polys:
                l_, r_ = mn.split(poly, la, lb)
                nxt += [x for x in (l_, r_) if x is not None]
            polys = nxt
        if min(abs(mn.area(q)) for q in polys) < 4 * 2.0e-4:      # a sliver under 0.02% of the sheet: redraw
            continue
        path, _s = mn.write(f"tmpdiag_{tried:04d}-top-both", lines, polys, tmp, fs)
        sh = fs.load_design(path)
        sig = (tuple(pl.name for pl in sh.plates), tuple(sorted((c_, sh.hinge_of(c_).parent) for c_ in [pl.name for pl in sh.plates if pl.name != sh.root])),
               tuple(sorted(tuple(sorted((s.plate1, s.plate2))) if hasattr(s, "plate1") else tuple(sorted(s[:2])) for s in sh.seams)))
        classes.setdefault(sig, []).append((path.read_text(), (a, b, c, d)))
        path.unlink()
        if len(classes[sig]) == n:
            break
        if tried > 4000:
            raise RuntimeError(f"no topology class reached {n} designs: {Counter({k: len(v) for k, v in classes.items()})}")
    print(f"[diag] {tried} draws, {len(classes)} topology classes {sorted(len(v) for v in classes.values())}; using the first with {n}")
    out = []
    for k, (text, (a, b, c, d)) in enumerate(classes[sig]):
        old = [ln for ln in text.splitlines() if ln.startswith("name:")][0].split(":", 1)[1].strip()
        new = f"ov1_cpdiag_{k:02d}-top-both"
        text = renamed(text, old, new, f"centre precise diagonal {k:02d}")
        head = (f"# {new}: the half fold + 2 hinges that cross the centre hinge; ends {50 * a:.1f}% / {50 * b:.1f}% (line A, bottom / top)"
                f" and {50 * c:.1f}% / {50 * d:.1f}% (line B) of the sheet width from the centre line.\n"
                "# experiments/dec02_overnight_families/make_designs.py::diag_group (geometry by make_nlines_any.py).\n")
        out.append((new, head + "\n".join(ln for ln in text.splitlines() if not ln.startswith("# ")) + "\n"))
    tmp.rmdir()
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    groups = {}
    box2 = (DESIGNS / "box2-top-both.yaml").read_text()
    groups["ov1_box2"] = [("ov1_box2_00-top-both", renamed(box2, "box2-top-both", "ov1_box2_00-top-both", "half fold (2 plates)"))]
    groups["ov1_twocuts"] = [(f"ov1_twocuts_{k:02d}-top-both", two_cuts(k, rng)) for k in range(N_VAR)]
    groups["ov1_cornerflaps"] = []
    for k in range(N_VAR):
        old, d = mf.corner_flaps(k, rng)
        groups["ov1_cornerflaps"].append((f"ov1_cornerflaps_{k:02d}-top-both", renamed(d["text"], old, f"ov1_cornerflaps_{k:02d}-top-both", f"4 corner flaps {k:02d}")))
    for lines in (4, 8):
        g = f"ov1_strips{lines}"
        groups[g] = []
        for k in range(N_VAR):
            old, d = mf.random_strips(lines, k, rng)
            groups[g].append((f"{g}_{k:02d}-top-both", renamed(d["text"], old, f"{g}_{k:02d}-top-both", f"{lines} strip lines {k:02d}")))
    groups["ov1_cpvert"] = []
    for k in range(N_VAR):
        old, d = mf.centre_precise_random(k, rng)
        groups["ov1_cpvert"].append((f"ov1_cpvert_{k:02d}-top-both", renamed(d["text"], old, f"ov1_cpvert_{k:02d}-top-both", f"centre precise vertical {k:02d}")))
    groups["ov1_cpdiag"] = diag_group(rng, N_VAR)
    for g, items in groups.items():
        (DESIGNS / g).mkdir(exist_ok=True)
        for old in (DESIGNS / g).glob("*.yaml"):
            old.unlink()
        for name, text in items:
            (DESIGNS / g / f"{name}.yaml").write_text(text)
        print(f"{g}: {len(items)} designs")
    srng = np.random.default_rng(SEED + 1)
    sheets = [[round(float(srng.uniform(0.10, 0.25)), 4), round(float(srng.uniform(0.10, 0.25)), 4), round(float(srng.uniform(0.001, 0.005)), 5)]
              for _ in range(N_SHEETS)]
    (HERE / "sheets_200.json").write_text(json.dumps(sheets))
    print(f"sheets: {len(sheets)} -> {HERE / 'sheets_200.json'}; length {min(s[0] for s in sheets)}-{max(s[0] for s in sheets)}, "
          f"width {min(s[1] for s in sheets)}-{max(s[1] for s in sheets)}, slab {min(s[2] for s in sheets)}-{max(s[2] for s in sheets)}")


if __name__ == "__main__":
    main()
