"""Kushal's hinge stiffness on 8 strips (our strips_d2_a100), released from 175 deg (weekly meeting, 2026-12-30). 0.3 kg/m^2, bending time 0.25 s.

Kushal: stiffness = density * g * c^3 * 1.45 * crease length / distance between the two strips' middles, damping = 0.25 s * stiffness, armature ~ 0.
physics_probe.py runs unchanged: the threshold function it asks per hinge is replaced so that S = 1 is Kushal's stiffness at c = 0.8 cm
(S grows with c^3), and its inertia so that zeta = sqrt(S) gives the damping above.
"""
import runpy
import sys
from pathlib import Path

import numpy as np
import yaml

PROBE = Path(__file__).resolve().parents[1] / "dec23_hinge_bounce"
sys.path.insert(0, str(PROBE))
import grids  # noqa: E402
import hinge_formula  # noqa: E402

# Kushal's own strips design in place of strips_d2_a100, in memory (plates renamed left l1.. / right r1.. from the centre; hinge on the mid plane)
if "--kushal_design" in sys.argv:
    i = sys.argv.index("--kushal_design")
    kushal_file = Path(__file__).parent / "kushal_designs" / f"{sys.argv[i + 1]}.yaml"
    del sys.argv[i : i + 2]
    kd = yaml.safe_load(kushal_file.read_text())
    side_of = {k: ("r" if np.mean([p[0] for p in v]) > 0 else "l", abs(np.mean([p[0] for p in v]))) for k, v in kd["plates"].items()}
    new = {k: s + str(1 + sum(t == s and y < x for t, y in side_of.values())) for k, (s, x) in side_of.items()}
    swap = dict(plates={new[k]: v for k, v in kd["plates"].items()}, hinges={new[c]: [new[h[0]], h[1], h[2]] for c, h in kd["hinges"].items()},
                folds={"half: right over left": [{"r1": 180}]}, grasp=dict(kd["grasp"], plate=new[kd["grasp"]["plate"]]))
    real_load = yaml.safe_load

    def load(stream):
        d = real_load(stream)
        return dict(d, **swap) if isinstance(d, dict) and d.get("name") == "strips_d2_a100" else d

    yaml.safe_load = load

SOFTEST, BENDING_TIME, CORRECTION = 0.008, 0.25, 1.45
real_thresholds = hinge_formula.hinge_thresholds


def kushal_hinges(design, side, adjacent=False):
    real = real_thresholds(design, side)
    middle = {k: np.mean([p[0] for p in v]) * side / 2 for k, v in design["plates"].items()}
    out = {}
    for child, (parent, a, b) in design["hinges"].items():
        factor = abs(b[1] - a[1]) * side / 2 / abs(middle[child] - middle[parent])
        k = 9.81 * SOFTEST**3 * CORRECTION * factor                       # at 1 kg/m^2
        out[child] = dict(k1=k, I=BENDING_TIME**2 * k / 4)
        print(f"[kushal] {child}: factor {factor:.1f}, S at c 0.8 cm {k / real[child]['k1']:.2f}", flush=True)
    return out


hinge_formula.hinge_thresholds = kushal_hinges
grids.GRIDS["kushal_strips"] = lambda: [dict(mass_scale=0.3, stiffness=0.0, damping=0.0, armature=0.0, S=(c / SOFTEST) ** 3, zeta=(c / SOFTEST) ** 1.5, arm=0.0, per_hinge=True, pic=True, c=c)
                                        for c in (0.008, 0.020, 0.005, 0.012)]
runpy.run_path(str(PROBE / "physics_probe.py"), run_name="__main__")
