"""Material sweeps: per design, success @1 cm in the low / mid / high third of each drawn axis (and the spread)."""
import glob, json, sys
import numpy as np
AX = ["mat_c", "mat_mass", "mat_tau", "table_friction", "slat_friction", "robot_friction",
      "hinge_centre_stiffness_scale", "hinge_flap_stiffness_scale", "hinge_centre_damping_scale", "hinge_flap_damping_scale"]
SHORT = {"mat_c": "bend len", "mat_mass": "density", "mat_tau": "tau", "table_friction": "tbl fric", "slat_friction": "cloth fric",
         "robot_friction": "hand fric", "hinge_centre_stiffness_scale": "ctr k", "hinge_flap_stiffness_scale": "flap k",
         "hinge_centre_damping_scale": "ctr d", "hinge_flap_damping_scale": "flap d"}
for f in sorted(glob.glob("outputs/realworld_repro/hyp/matsweep_*/eval__*.json")):
    d = json.load(open(f)); ep = d["env_params"]; des = np.array(ep["design"]); b = np.array(d["surface"]["best_layered_dist"]) * 1000
    print(f"\n== {f.split('/')[-2]}   (cells: success% low/mid/high third of the axis; spread = high - low)")
    for dn in sorted(set(des)):
        m = des == dn; ok = (b[m] <= 10)
        parts = []
        for k in AX:
            if k not in ep: continue
            x = np.array(ep[k], float)[m]
            if np.ptp(x) < 1e-9: continue
            q = np.quantile(x, [1/3, 2/3]); g = [ok[x <= q[0]], ok[(x > q[0]) & (x <= q[1])], ok[x > q[1]]]
            s = [100 * v.mean() if v.size else np.nan for v in g]
            parts.append((abs(s[2] - s[0]), f"{SHORT[k]} {s[0]:.0f}/{s[1]:.0f}/{s[2]:.0f}"))
        parts.sort(reverse=True)
        print(f"  {dn[:30]:30s} n {m.sum():3d} succ {100*ok.mean():3.0f}% | " + " | ".join(p for _, p in parts[:6]))
