"""Write the EXPRESSIVE sheet: an n x n grid of cells, each split into 2 triangles along alternating diagonals (a
"union jack" pattern, so no bending direction is preferred), every shared triangle edge a crease.

    python isaacsimenvs/scripts/visualization/rigid_cloth/make_usheet.py --n 4

Writes ``tasks/cloth/config/designs/usheet/usheet{n}-top-both.yaml`` (n even: the centre crease x = 0 must be a grid
line). The crease graph has loops: as make_nmesh.py / make_nlines_any.py, a spanning tree of HINGES half by half joined
by one centre-crease hinge (the half fold), every other crease a SEAM -- meant to run with
``rigid_cloth.soft_seam_stiffness > 0`` (soft seams: free bending, a little in-plane give) rather than rigid loops.
n = 4: 32 triangles (PhysX articulations allow 64 links).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("nla", Path(__file__).with_name("make_nlines_any.py"))
nla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nla)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    if a.n % 2:
        raise SystemExit("n must be even (the centre crease x = 0 must be a grid line)")
    xs = np.linspace(-1.0, 1.0, a.n + 1)
    polys = []
    for i in range(a.n):
        for j in range(a.n):
            p00, p10, p11, p01 = (np.array(v) for v in [(xs[i], xs[j]), (xs[i + 1], xs[j]), (xs[i + 1], xs[j + 1]), (xs[i], xs[j + 1])])
            if (i + j) % 2 == 0:      # diagonal p00-p11
                polys += [[p00, p10, p11], [p00, p11, p01]]
            else:                     # diagonal p10-p01
                polys += [[p00, p10, p01], [p10, p11, p01]]
    out = REPO / "isaacsimenvs/tasks/cloth/config/designs/usheet"
    out.mkdir(parents=True, exist_ok=True)
    fs = nla._fold_shapes()
    centre = (np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    p, s = nla.write(f"usheet{a.n}-top-both", [centre], polys, out, fs)
    text = p.read_text().replace(f"# {s.name}: the centre crease + 0 random edge-to-edge creases (they may cross it and each other)",
                                 f"# {s.name}: expressive sheet, {a.n} x {a.n} cells x 2 triangles (union jack), every edge a crease (make_usheet.py)")
    text = text.replace("label: centre + 0 random lines", f"label: expressive sheet {a.n}x{a.n}x2")
    p.write_text(text)
    s = fs.load_design(p)
    print(f"wrote {p}: {len(s.plates)} plates, {len(s.hinges)} hinges, {len(s.seams)} seams")


if __name__ == "__main__":
    main()
