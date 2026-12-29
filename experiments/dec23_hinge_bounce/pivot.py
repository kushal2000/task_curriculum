"""Pivot tables of <dir>/metrics.json:  pivot.py <dir> <phase> <metric> [--rows stiffness damping] [--cols armature mass_scale] [--where key=value ...]"""
import argparse, json, itertools
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("phase"); ap.add_argument("metrics", nargs="+")
ap.add_argument("--rows", nargs="+", default=["stiffness", "damping"]); ap.add_argument("--cols", nargs="+", default=["mass_scale", "armature"])
ap.add_argument("--where", nargs="*", default=[])
a = ap.parse_args()
d = json.load(open(a.dir + "/metrics.json")); g = d["grid"]
keep = np.ones(len(g), bool)
for w in a.where:
    k, v = w.split("="); keep &= np.isclose([x[k] for x in g], float(v))
def keyset(ks): return sorted({tuple(x[k] for k in ks) for x, kp in zip(g, keep) if kp})
R, C = keyset(a.rows), keyset(a.cols)
for met in a.metrics:
    m = np.array(d["metrics"][a.phase][met], float)
    print(f"\n{a.phase}  {met}   rows {a.rows}  cols {a.cols}  {' '.join(a.where)}")
    print(" " * 18 + "".join(f"{'/'.join(f'{v:g}' for v in c):>11}" for c in C))
    for r in R:
        line = f"{'/'.join(f'{v:g}' for v in r):>18}"
        for c in C:
            s = keep & np.array([tuple(x[k] for k in a.rows) == r and tuple(x[k] for k in a.cols) == c for x in g])
            line += f"{np.nanmean(m[s]):>11.3g}" if s.any() and np.isfinite(m[s]).any() else f"{'-':>11}"
        print(line)
