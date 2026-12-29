"""A hinge's stiffness threshold from the weight it has to hold, for a design yaml (fold_shapes.load_design):

    k1 = rho g sum(A d) / pi        the spring at 180 deg carries the folded-over plates' weight torque about the crease

A, d: area and centroid distance to the crease of the plates that ride on the hinge. On the centre crease (x = 0)
these are the right-hand plate and what hangs on it on its side; the hinges that plate has on the crease share the
threshold by their length (a split sheet: one plate, two hinges). Any other hinge carries the plates beyond it.
Values at 1 kg/m^2; they scale with the areal density.

    python hinge_formula.py split_d0_a100 0.15
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml

DESIGNS = Path(__file__).resolve().parents[2] / "isaacsimenvs/tasks/cloth/config/designs"


def moments(poly, a, b):
    """Area, first and second moment of the polygon's distance to the line a-b."""
    d = (b - a) / np.linalg.norm(b - a)
    dist = (poly[:, 0] - a[0]) * d[1] - (poly[:, 1] - a[1]) * d[0]
    A = M1 = M2 = 0.0
    for i in range(1, len(poly) - 1):                                    # a fan of triangles (the plates are convex)
        p, q, r = poly[0], poly[i], poly[i + 1]
        t = 0.5 * ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
        d1, d2, d3 = dist[0], dist[i], dist[i + 1]
        A += t
        M1 += t * (d1 + d2 + d3) / 3
        M2 += t * (d1 * d1 + d2 * d2 + d3 * d3 + d1 * d2 + d2 * d3 + d1 * d3) / 6
    return A, M1, M2


def hinge_thresholds(design, side, adjacent=False):
    """{child: dict(k1 [N m/rad], I [kg m^2], plates)} at 1 kg/m^2 for a sheet of this side [m].
    adjacent: only the plate that sits on the hinge counts, not what hangs on it (strips: the spring lifts the first
    strip and the others fold away at their own hinges, so the whole half overestimates the threshold)."""
    L = side / 2
    scale = np.array([L, L * float(design.get("aspect", 1.0))])
    plates = {k: np.array(v, dtype=float) * scale for k, v in design["plates"].items()}
    hinges = {c: (h[0], np.array(h[1], dtype=float) * scale, np.array(h[2], dtype=float) * scale) for c, h in design["hinges"].items()}
    right = {k: float(v[:, 0].mean()) > 0.0 for k, v in plates.items()}
    kids = {k: [c for c, h in hinges.items() if h[0] == k] for k in plates}

    def subtree(k, keep=lambda c: True):
        return [k] + [x for c in kids[k] if keep(c) for x in subtree(c, keep)]

    groups = {}
    for c, (p, a, b) in hinges.items():
        if right[c] != right[p]:                                         # on the centre crease
            m = c if right[c] else p
            groups.setdefault(("crease", m), []).append(c)
        else:
            groups[("inner", c)] = [c]
    out = {}
    for (kind, m), members in groups.items():
        p, a, b = hinges[members[0]]
        load = [m] if adjacent else (subtree(m, lambda c: right[c]) if kind == "crease" else subtree(m))
        M1 = abs(sum(moments(plates[k], a, b)[1] for k in load))
        M2 = sum(moments(plates[k], a, b)[2] for k in load)
        length = {c: float(np.linalg.norm(hinges[c][2] - hinges[c][1])) for c in members}
        for c in members:
            share = length[c] / sum(length.values())
            out[c] = dict(k1=share * 9.81 * M1 / math.pi, I=share * M2, plates=load)
    return out


if __name__ == "__main__":
    design = yaml.safe_load(next(DESIGNS.rglob(f"{sys.argv[1]}.yaml")).read_text())
    for c, v in hinge_thresholds(design, float(sys.argv[2]), adjacent="adjacent" in sys.argv).items():
        print(f"{c}: k1 {v['k1']:.3g} N m/rad, I {v['I']:.3g} kg m^2, carries {v['plates']}")
