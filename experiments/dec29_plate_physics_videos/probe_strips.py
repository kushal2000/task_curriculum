"""The new plate physics on strips, released from 175 deg at 3 kg/m^2 (weekly meeting video, 2026-12-29).

Runs dec23_hinge_bounce/physics_probe.py unchanged, with one more grid (new_strips) added in memory: S 0.5, 1.5, 0.7 and 1.0, zeta 2, J = I.
"""
import runpy
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "dec23_hinge_bounce"
sys.path.insert(0, str(PROBE))
import grids  # noqa: E402

grids.GRIDS["new_strips"] = lambda: [dict(mass_scale=3.0, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=2.0, per_hinge=True, pic=True) for S in (0.5, 1.5, 0.7, 1.0)]  # the probe needs 4 envs or more
runpy.run_path(str(PROBE / "physics_probe.py"), run_name="__main__")
