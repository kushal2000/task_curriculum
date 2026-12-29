"""Which parameter sets behave: verdict.py <result dir> [--show mass_scale=3 ...]

One row per env in <dir>/verdict.json; printed: per criterion the share of envs that fail, then pass / fail maps
(stiffness x damping for each mass and armature). The limits are judgement calls, written next to each criterion.
"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--maps", nargs="*", default=None)
a = ap.parse_args()
d = json.load(open(a.dir + "/metrics.json")); g = d["grid"]; M = d["metrics"]; n = len(g)
def m(ph, k): return np.array(M[ph][k], float)
rel = [p for p in M if p.startswith("release")]; press = [p for p in M if p.startswith("press")]; pinch = [p for p in M if p.startswith("pinch")]
def worst(phs, k, f=np.maximum):
    out = None
    for p in phs:
        if k in M[p]: out = m(p, k) if out is None else f(out, m(p, k))
    return out
C = {}   # criterion -> (value, limit, fails if above)
C["release: stationary half pulled up [mm]"] = (worst(rel, "stat_lift_mm"), 5.0)
C["release: whole sheet off the table [mm]"] = (worst(rel, "hop_mm"), 2.0)
C["release: swings back up after landing [deg]"] = (worst(rel, "rebound_deg"), 5.0)
C["release: bends through flat the other way [deg]"] = (-worst(rel, "angle_min", np.minimum), 10.0)
C["release: still faster than 20 deg/s after [s]"] = (worst(rel, "settle_s"), 2.0)
if "release_60" in M:   # a half let go at 60 deg must come down: never (nan) counts as 9 s
    C["release: from 60 deg, not down within [s]"] = (np.nan_to_num(m("release_60", "t_open_s"), nan=9.0), 1.0)
C["release: stationary half slides [mm]"] = (worst(rel, "slide_mm"), 10.0)
C["release: hinge speed peak [deg/s]"] = (worst(rel, "peak_hinge_dps"), 1500.0)
C["press: a hinge kicked [deg]"] = (worst([p for p in press if "edge" not in p], "kick_deg"), 3.0)
C["press: finger into the shell [mm]"] = (worst(press, "shell_pen_hold_mm"), 2.0)
C["press: finger into the slab [mm]"] = (worst(press, "slab_depth_mm"), 0.5)
C["press: fastest sheet point [m/s]"] = (worst(press, "peak_pt_mps"), 0.5)
C["press: sheet ends away from its place [mm]"] = (worst(press, "slide_end_mm"), 15.0)
C["pinch: flew"] = (worst(pinch, "flew"), 0.5)
C["pinch: stationary half dragged [mm]"] = (worst(pinch, "slide_hold_mm"), 10.0)
C["pinch: fold flattened in the grasp, 45 - angle [deg]"] = (45.0 - worst(pinch, "angle_free", np.minimum), 15.0)
C["pinch: fastest sheet point [m/s]"] = (worst(pinch, "peak_pt_mps"), 0.5)
C["any: non-finite or terminated"] = (worst(list(M), "nonfinite"), 0.5)
fails = {k: (np.nan_to_num(v, nan=0.0) > lim) for k, (v, lim) in C.items() if v is not None}
ok = ~np.any(list(fails.values()), axis=0)
print(f"{a.dir}: {ok.sum()} of {n} parameter sets pass every criterion\n")
for k, f in fails.items():
    v, lim = C[k]
    print(f"  {k:55} limit {lim:<7g} fails {f.mean():5.2f}   median {np.nanmedian(v):8.3g}  worst {np.nanmax(v):8.3g}")
json.dump(dict(grid=g, ok=ok.tolist(), fails={k: f.tolist() for k, f in fails.items()}, values={k: np.nan_to_num(v).tolist() for k, (v, _) in C.items() if v is not None}), open(a.dir + "/verdict.json", "w"))
ap_ = ("S", "tau", "mass_scale", "JI") if "S" in g[0] else ("stiffness", "damping", "mass_scale", "armature")
ks, cs, ms, js = (sorted({x[k] for x in g}) for k in ap_)
short = {k: "".join(w[0] for w in k.split(":")[0].split()) + str(i) for i, k in enumerate(fails)}
def cell(sel, which):
    if not sel.any(): return "-"
    if which is None: return "ok" if ok[sel].all() else ",".join(sorted({short[k] for k, f in fails.items() if f[sel].any()}))[:21]
    return "ok" if not fails[which][sel].any() else "FAIL"
for which in ([None] + (a.maps if a.maps else [])):
    key = None if which is None else next(k for k in fails if which in k)
    print(f"\n=== {'all criteria (failed ones: ' + ', '.join(f'{v} = {k}' for k, v in short.items()) + ')' if key is None else key}")
    for ms_ in ms:
        for j in js:
            print(f"\n mass x{ms_:g}, {ap_[3]} {j:g}     columns: {ap_[1]}")
            print(f"{ap_[0]:>10}" + "".join(f"{c:>22g}" for c in cs))
            for k_ in ks:
                line = f"{k_:>10g}"
                for c in cs:
                    sel = np.array([x[ap_[0]] == k_ and x[ap_[1]] == c and x[ap_[2]] == ms_ and x[ap_[3]] == j for x in g])
                    line += f"{cell(sel, key):>22}"
                print(line)
