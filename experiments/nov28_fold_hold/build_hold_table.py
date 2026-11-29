"""Measured fold-hold limit per training geometry, from fold_hold_check CSVs (one per bending length).

    python experiments/nov28_fold_hold/build_hold_table.py outputs/audits/fold_hold/c*.csv \
        --out isaacsimenvs/tasks/cloth/config/hold_limits/material_finetune_1000geoms.csv

A geometry's limit c_max = the largest tested bending length at which its designated fold holds (opening < 5 deg and
drift < 5 mm over one 400-step episode), with every smaller tested length holding too. A test with the hand within
10 cm or an episode that ended is unknown and does not break the chain. 0 = holds at none (goal_random falls back to
the softest material).
"""
import argparse
import csv
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("csvs", nargs="+")
p.add_argument("--out", required=True)
a = p.parse_args()
res = defaultdict(dict)          # geometry key -> {c: True/False/None}
for path in a.csvs:
    for r in csv.DictReader(open(path)):
        key = (r["design"], round(float(r["length"]), 6), round(float(r["width"]), 6), round(float(r["slab"]), 7))
        c = round(float(r["c"]), 3)          # the pinned value (its 3 bins jitter it by <0.03%)
        known = r["alive"] == "1" and r["hand_near"] == "0"
        res[key][c] = (r["holds"] == "1") if known else None
cs = sorted({c for v in res.values() for c in v})
rows, hist = [], defaultdict(int)
for key, v in sorted(res.items()):
    cmax = 0.0
    for c in cs:
        h = v.get(c)
        if h is None:
            continue
        if not h:
            break
        cmax = c
    rows.append((*key, cmax))
    hist[(key[0], cmax)] += 1
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["design", "length", "width", "slab", "c_max"])
    w.writerows(rows)
print(f"{len(rows)} geometries, tested c = {cs}")
for d in sorted({k[0] for k in res}):
    print(f"  {d:18s} " + "  ".join(f"c_max {1000 * c:4.0f} mm: {hist[(d, c)]:3d}" for c in [0.0] + cs if hist[(d, c)]))
