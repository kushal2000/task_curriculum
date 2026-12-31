"""Damping when a half-folded box2 is let go: old values, new values (S up to 1) and Kushal's (weekly meeting video, 2026-12-30).

Runs dec23_hinge_bounce/physics_probe.py with two more grids and other release angles, both changed in memory only.
  half_ours_<cm>      3 kg/m^2: old (armature 1e-3) stiffness x damping, then new S x zeta
  half_kushal_<cm>    0.3 kg/m^2: softest and stiffest bending length allowed x bending time (run_half_release.sh: his 480 Hz, no shell)
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "dec23_hinge_bounce"
sys.path[:0] = [str(PROBE), str(HERE)]
import grids  # noqa: E402
from probe_kushal import STIFFEST, kushal  # noqa: E402

DENSITY, OLD_ARMATURE = 3.0, 1.0e-3
ANGLES = "(90.0, 60.0, 120.0, 175.0)"


def half_ours(side):
    mass, arm = DENSITY * side * side / 2, side / 2                      # box2's moving plate and its width
    inertia = mass * arm * arm / 3
    k1 = mass * 9.81 * arm / 2 / math.pi

    def one(label, k, armature, damping):
        return dict(name=label, k_over_k1=k / k1, zeta_=damping / (2 * math.sqrt(k * (inertia + armature))), mass_scale=DENSITY, stiffness=k, damping=damping, armature=armature, pic=True)

    old = [one(f"old k {k:.0e} c {c:.0e}", k, OLD_ARMATURE, c) for k in (5.0e-3, 1.5e-2, 5.0e-2) for c in (2.0e-4, 6.0e-4, 2.0e-3)]
    new = [one(f"new S {S} zeta {z}", S * k1, inertia, z * 2 * math.sqrt(S * k1 * 2 * inertia)) for S in (0.5, 1.0) for z in (1.5, 2.0, 3.0)]
    return old + new


for cm in (10, 15, 25):
    grids.GRIDS[f"half_ours_{cm}"] = lambda cm=cm: half_ours(cm / 100)
    grids.GRIDS[f"half_kushal_{cm}"] = lambda cm=cm: [kushal(0.3, c, tau) for c in (0.008, STIFFEST[cm]) for tau in (0.1, 0.25, 0.6)]

path = PROBE / "physics_probe.py"
line = "RELEASE_ANGLES = (175.0, 120.0, 60.0, 20.0)"
source = path.read_text()
assert source.count(line) == 1
__file__ = str(path)
exec(compile(source.replace(line, f"RELEASE_ANGLES = {ANGLES}"), str(path), "exec"))
