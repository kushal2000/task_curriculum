"""Table of the half-release tests: end angle, furthest past flat, time to stay within 5 deg of the end, fastest hinge speed."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).parent / "results"
for side in ("ours", "kushal"):
    for cm in (10, 15, 25):
        d = R / f"half_{side}_{cm}cm"
        if not (d / "meta.json").exists(): print(d.name, "missing"); continue
        g = json.loads((d / "meta.json").read_text())["grid"]
        for deg in (90, 60, 120, 175):
            z = np.load(d / f"release_{deg}.npz"); h = z["hinge"][3:, :, 0]; v = np.rad2deg(z["peak_dof_vel"][3:])
            print(f"== {side} {cm} cm from {deg}")
            for i, p in enumerate(g):
                a = h[:, i]; off = np.nonzero(abs(a - a[-1]) > 5)[0]; t = (off[-1] + 1) / 60 if len(off) else 0
                s = np.sign(np.diff(a)) * (abs(np.diff(a)) > .3); s = s[s != 0]; rev = int((np.diff(s) != 0).sum())
                print(f"{p['name']:42s} zeta {p.get('zeta_', 0):.2f} S {p.get('k_over_k1', 0):.2f} end {a[-1]:6.1f} min {a.min():6.1f} settle {t:.2f}s reversals {rev} vmax {v[:, i].max():.0f}")
