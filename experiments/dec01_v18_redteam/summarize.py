"""Tables from redteam_eval.py JSONs: success by design x sheet, by stiffness x damping, by density, how failures end.

    python experiments/dec01_v18_redteam/summarize.py outputs/v18_redteam/<run>.json [more.json ...] [--holdable]

--holdable: only cells whose bending length is below the sheet's analytic fold-hold limit (a fold above it springs
open whatever the policy does; those cells measure the physics, not the policy).
"""
import argparse
import json
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--holdable", action="store_true")
p.add_argument("--boundaries", default=None, help="write the success -> failure boundaries found (JSON) here")
p.add_argument("--hi", type=float, default=0.7)
p.add_argument("--lo", type=float, default=0.3)
a = p.parse_args()
rows, edges = [], None
for f in a.files:
    d = json.load(open(f))
    edges = d["edges"]
    rows += d["rows"]
if a.holdable:
    rows = [r for r in rows if r["c"] <= r["c_max_analytic"]]
print(f"{len(rows)} cells, {sum(r['episodes'] for r in rows)} episodes, "
      f"success {100 * sum(r['successes'] for r in rows) / max(sum(r['episodes'] for r in rows), 1):.1f}%"
      + (" (holdable cells only)" if a.holdable else ""))


def table(title, rkey, ckey, rows=rows, fmt=None):
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (rkey(r), ckey(r))
        acc[k][0] += r["successes"]; acc[k][1] += r["episodes"]
    rs, cs = sorted({k[0] for k in acc}), sorted({k[1] for k in acc})
    print(f"\n{title}  (success %, n episodes per cell ~{max(v[1] for v in acc.values())})")
    w = max(len(str(x)) for x in rs) + 2
    print(" " * w + "".join(f"{str(c):>13s}" for c in cs))
    for r_ in rs:
        print(f"{str(r_):<{w}s}" + "".join(
            f"{100 * acc[(r_, c)][0] / acc[(r_, c)][1]:>12.0f}%" if acc[(r_, c)][1] else f"{'-':>13s}" for c in cs))


sheet = lambda r: f"{100 * r['length']:.0f}x{100 * r['width']:.0f}cm"            # noqa: E731
slab = lambda r: f"{1000 * r['slab']:.0f}mm"                                      # noqa: E731
cbin = lambda r: f"c{1000 * edges['c'][r['ci']]:.0f}-{1000 * edges['c'][r['ci'] + 1]:.0f}mm"          # noqa: E731
tbin = lambda r: f"t{edges['tau'][r['ti']]:g}-{edges['tau'][r['ti'] + 1]:g}s"     # noqa: E731
wbin = lambda r: f"w{edges['w'][r['wi']]:g}-{edges['w'][r['wi'] + 1]:g}"          # noqa: E731
des = lambda r: r["design"].replace("-top-both", "")                              # noqa: E731
table("design x sheet size", des, sheet)
table("design x slab thickness", des, slab)
table("design x stiffness (bending length)", des, cbin)
table("design x damping (bending time)", des, tbin)
table("design x areal density", des, wbin)
table("sheet size x slab", sheet, slab)
table("stiffness x damping (all designs)", cbin, tbin)
table("sheet size x stiffness", sheet, cbin)
hold = defaultdict(lambda: [0, 0])
for r in rows:
    k = "holdable" if r["c"] <= r["c_max_analytic"] else "above hold limit"
    hold[k][0] += r["successes"]; hold[k][1] += r["episodes"]
print("\nby analytic fold-hold limit: " + "; ".join(f"{k}: {100 * v[0] / max(v[1], 1):.0f}% of {v[1]}" for k, v in hold.items()))
ends = defaultdict(lambda: defaultdict(int))
for r in rows:
    for k, v in r.items():
        if k.startswith("end_"):
            ends[des(r)][k[4:]] += v
    ends[des(r)]["episodes"] += r["episodes"]
print("\nhow episodes end (% of episodes):")
for dname, e in sorted(ends.items()):
    n = max(e["episodes"], 1)
    print(f"  {dname:<12s} " + "  ".join(f"{k} {100 * v / n:.0f}%" for k, v in e.items() if k != "episodes" and v))
worst = sorted((r for r in rows if r["episodes"] >= 5), key=lambda r: (r["successes"] / r["episodes"], -r["best_mm"]))[:12]
print("\nworst cells:")
for r in worst:
    print(f"  {des(r):<10s} {sheet(r):>9s} {slab(r):>4s} {cbin(r):>10s} {tbin(r):>14s} {wbin(r):>11s}  {r['successes']}/{r['episodes']}  "
          f"best {r['best_mm']:.0f} mm  hold limit {1000 * r['c_max_analytic']:.0f} mm")

# --- boundaries: per (design, sheet), along one material axis with the other two fixed, two NEIGHBOURING bins where
# success goes from >= --hi to <= --lo (either direction). Each is a before / after pair for a video.
if a.boundaries:
    cell = {(r["design"], r["length"], r["width"], r["slab"], r["ci"], r["wi"], r["ti"]): r for r in rows}
    found = []
    for (dn, L, W, S, ci, wi, ti), r in cell.items():
        for axis, nxt in (("c", (ci + 1, wi, ti)), ("w", (ci, wi + 1, ti)), ("tau", (ci, wi, ti + 1))):
            q = cell.get((dn, L, W, S, *nxt))
            if q is None or not r["episodes"] or not q["episodes"]:
                continue
            s0, s1 = r["successes"] / r["episodes"], q["successes"] / q["episodes"]
            if (s0 >= a.hi and s1 <= a.lo) or (s0 <= a.lo and s1 >= a.hi):
                i = {"c": ci, "w": wi, "tau": ti}[axis]
                found.append({"design": dn, "sheet": [L, W, S], "axis": axis, "edges": edges[axis][i:i + 3],
                              "fixed": {k: edges[k][j:j + 2] for k, j in (("c", ci), ("w", wi), ("tau", ti)) if k != axis},
                              "success": [s0, s1], "best_mm": [r["best_mm"], q["best_mm"]],
                              "above_hold_limit": [r["c"] > r["c_max_analytic"], q["c"] > q["c_max_analytic"]]})
    json.dump(found, open(a.boundaries, "w"), indent=1)
    print(f"\n{len(found)} boundaries -> {a.boundaries}")
    by = defaultdict(int)
    for b in found:
        by[(des({"design": b["design"]}), b["axis"])] += 1
    for k, v in sorted(by.items()):
        print(f"  {k[0]:<24s} along {k[1]:<3s}: {v}")
