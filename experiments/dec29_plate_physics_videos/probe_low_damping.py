"""Damping inside the old range (2e-4 to 2e-3) against zeta 2, box2 released from 175 deg at 3 kg/m^2 (weekly meeting video, 2026-12-29).

Runs dec23_hinge_bounce/physics_probe.py unchanged, with one more grid (low_damping_<side in cm>) added in memory.
"""
import math
import runpy
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "dec23_hinge_bounce"
sys.path.insert(0, str(PROBE))
import grids  # noqa: E402

DENSITY, OLD_ARMATURE = 3.0, 1.0e-3


def low_damping(side):
    mass, arm = DENSITY * side * side / 2, side / 2                      # box2's moving plate and its width
    inertia = mass * arm * arm / 3
    k1 = mass * 9.81 * arm / 2 / math.pi

    def one(k, armature, damping=None):
        critical = 2 * math.sqrt(k * (inertia + armature))
        c = 2.0 * critical if damping is None else damping
        return dict(name=f"k {k:.1e} J {armature:.1e} c {c:.1e} zeta {c / critical:.2f}", mass_scale=DENSITY, stiffness=k, damping=c, armature=armature, pic=True)

    return ([one(1.5 * k1, inertia, 2.0e-4)]
            + [one(k, OLD_ARMATURE, c) for k in (1.5 * k1, 2.0e-2, 5.0e-2) for c in (2.0e-4, 6.0e-4, 2.0e-3, None)]
            + [one(k, inertia) for k in (1.5 * k1, 2.0e-2, 5.0e-2)])


for cm in (10, 15, 25):
    grids.GRIDS[f"low_damping_{cm}"] = lambda cm=cm: low_damping(cm / 100)
runpy.run_path(str(PROBE / "physics_probe.py"), run_name="__main__")
