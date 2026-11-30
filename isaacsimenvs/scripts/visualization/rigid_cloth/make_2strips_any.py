"""Write the 2strips_any fold-shape group: the half fold plus one random VERTICAL crease in each half.

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_2strips_any.py [--n 32] [--seed 0]

The vertical-hinge counterpart of 2flaps_any (``make_2flaps_any.py``): same hinge count (3), same flap-size rule
(each flap 15-60 % of its half), creases drawn independently per half -- but every extra crease runs top to
bottom parallel to the centre crease (x = const), so the only difference between the two families is the creases'
DIRECTION. Writes ``tasks/cloth/config/designs/2strips_any/2strips_any_NN-top-both.yaml`` and a diagram. Plates
form the chain l_out - l_in - r_in - r_out; top-face hinges both ways (as box2-top-both). Units of L = size / 2.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
DESIGNS = REPO / "isaacsimenvs/tasks/cloth/config/designs"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


old = _load("make_2flaps_hinge", HERE / "make_2flaps_hinge.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--group", default="2strips_any", help="output folder and name prefix (e.g. 2strips_any_1000)")
    ap.add_argument("--no_diagram", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flap_frac", type=float, nargs=2, default=(0.15, 0.60))
    a = ap.parse_args()
    OUT_DIR = DESIGNS / a.group
    fs = old._fold_shapes()
    rng = np.random.default_rng(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pts = old._pts
    paths = []
    for i in range(a.n):
        # the flap (outer strip) of a half cut at |x| = u is (1 - u) of the half: u in [1 - hi, 1 - lo]
        xl, xr = (round(float(rng.uniform(1 - a.flap_frac[1], 1 - a.flap_frac[0])), 2) for _ in range(2))
        l_in, l_out = old.split(-1, (-xl, 1.0), (-xl, -1.0))
        r_in, r_out = old.split(1, (xr, -1.0), (xr, 1.0))
        gp, gxy, gin = old._grasp(r_in, r_out)
        name = f"{a.group}_{i:0{max(2, len(str(a.n - 1)))}d}-top-both"
        text = f"""\
# {name}: half fold + one random vertical crease in each half (left at x = -{xl} L, right at x = {xr} L)
#
# One of the {a.n} 2strips_any variants (make_2strips_any.py, seed {a.seed}): the vertical-crease counterpart of
# 2flaps_any -- same 3 hinges, same flap sizes, creases parallel to the centre crease. Top-face hinges both ways.
name: {name}
label: 2strips_any {i:02d}, outer creases at -{xl} / {xr} L (4 plates)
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
  l_out: [l_in, {pts([(-xl, 1.0), (-xl, -1.0)])[1:-1]}]
  r_in:  [l_in, [0, -1], [0, 1]]
  r_out: [r_in, {pts([(xr, -1.0), (xr, 1.0)])[1:-1]}]
seams: []
folds:  # name: [stage, ...]; a stage turns its hinges together
  "half: right over left": [{{r_in: 180}}]
  "left flap": [{{l_out: 180}}]
  "right flap": [{{r_out: 180}}]
  "both flaps": [{{l_out: 180, r_out: 180}}]
grasp: {{plate: {gp}, xy: [{gxy[0]}, {gxy[1]}], inset: [{gin[0]}, {gin[1]}]}}  # viewer pinch point: xy * L + inset * 6 mm
"""
        p = OUT_DIR / f"{name}.yaml"
        p.write_text(text)
        fs.load_design(p)
        paths.append(p)
    out = OUT_DIR / f"{a.group}.png"
    if not a.no_diagram:
        old.draw(fs, paths[:32], out)
    print(f"wrote {a.n} designs and {out}")


if __name__ == "__main__":
    main()
