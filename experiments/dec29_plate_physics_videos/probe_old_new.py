"""Old fixed hinge values against the new size-scaled ones, box2 released from 175 deg (weekly meeting videos, 2026-12-29).

Runs dec23_hinge_bounce/physics_probe.py unchanged, with one more grid (old_new_<side in cm>) added in memory.
"""
import math
import runpy
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "dec23_hinge_bounce"
sys.path.insert(0, str(PROBE))
import grids  # noqa: E402

OLD_STIFFNESS, OLD_DAMPING, OLD_ARMATURE = 1.0e-2, 6.0e-4, 1.0e-3      # inside the old training ranges, the same for every sheet


def old_new(side):
    sets = []
    for density in (3.0, 10.0):
        mass, arm = density * side * side / 2, side / 2                 # box2's moving plate and its width
        inertia = mass * arm * arm / 3
        k1 = mass * 9.81 * arm / 2 / math.pi

        def one(name, k, c=None, armature=inertia):
            c = 2.0 * 2 * math.sqrt(k * (inertia + armature)) if c is None else c      # zeta 2
            return dict(name=name, mass_scale=density, stiffness=k, damping=c, armature=armature, pic=True)

        sets += [one("old stiffness", OLD_STIFFNESS), one("new stiffness S 0.5", 0.5 * k1), one("new stiffness S 1.5", 1.5 * k1),
                 one("old damping, S 1.5", 1.5 * k1, OLD_DAMPING), one("old damping, S 0.5", 0.5 * k1, OLD_DAMPING),
                 one("all old", OLD_STIFFNESS, OLD_DAMPING, OLD_ARMATURE)]
    return sets


for cm in (10, 15, 25):
    grids.GRIDS[f"old_new_{cm}"] = lambda cm=cm: old_new(cm / 100)
runpy.run_path(str(PROBE / "physics_probe.py"), run_name="__main__")
