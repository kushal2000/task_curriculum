"""Our plate physics against Kushal's, each with its own parameters, box2 (weekly meeting videos, 2026-12-30).

Runs dec23_hinge_bounce/physics_probe.py unchanged, with these grids added in memory:
  ours_density             our densities (1-10 kg/m^2), S 1, zeta 2, J = I
  kushal_density           Kushal's densities (0.06-1.5), bending length 1.2 cm, bending time 0.25 s
  kushal_release_<cm>      0.3 kg/m^2; the stiffest and the softest bending length Kushal's hold limits allow at this size, x bending time
Kushal's hinge (origin/kushal/2026-12-03_finalize_sim_experiments, dr/materials.yaml, box2):
  stiffness = density * g * bending_length^3 * 3.9 * 2,  damping = bending_time * stiffness,  armature 1e-7
"""
import runpy
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "dec23_hinge_bounce"
sys.path.insert(0, str(PROBE))
import grids  # noqa: E402

STIFFEST = {10: 0.016, 15: 0.020, 25: 0.032}      # hold_limits/ov1_families_200sheets.csv, the box2 sheet nearest each square


def kushal(density, bending_length, bending_time):
    k = density * 9.81 * bending_length**3 * 3.9 * 2.0
    return dict(name=f"w {density} c {bending_length} tau {bending_time} k {k:.2e}", mass_scale=density, stiffness=k, damping=bending_time * k, armature=1.0e-7, pic=True)


grids.GRIDS["ours_density"] = lambda: [dict(mass_scale=w, stiffness=0.0, damping=0.0, armature=0.0, S=1.0, zeta=2.0, per_hinge=True, pic=True) for w in (1.0, 3.0, 10.0, 2.0, 5.0)]
grids.GRIDS["kushal_density"] = lambda: [kushal(w, 0.012, 0.25) for w in (0.06, 0.3, 1.5, 0.15, 0.4)]
for cm, c in STIFFEST.items():
    grids.GRIDS[f"kushal_release_{cm}"] = lambda c=c: [kushal(0.3, b, tau) for b in (c, 0.008) for tau in (0.1, 0.25, 0.6)]
SIX = (0.06, 0.3, 1.0, 1.5, 3.0, 10.0)            # both sides' densities together
grids.GRIDS["ours_six"] = lambda: [dict(mass_scale=w, stiffness=0.0, damping=0.0, armature=0.0, S=1.0, zeta=2.0, per_hinge=True, pic=True) for w in SIX]
grids.GRIDS["kushal_six"] = lambda: [kushal(w, 0.012, 0.25) for w in SIX]
# released at every density: the stiffest bending length allowed, then 3.2 cm (the range's top, not allowed on small sheets); least damping
for cm, c in STIFFEST.items():
    grids.GRIDS[f"kushal_weights_{cm}"] = lambda c=c: [kushal(w, b, 0.1) for b in (c, 0.032) for w in SIX]
if __name__ == "__main__":
    runpy.run_path(str(PROBE / "physics_probe.py"), run_name="__main__")
