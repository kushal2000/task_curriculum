#!/bin/bash
# v20 hold table: the 9 curated sets' own-mode hold checks (one table), plus "simple"-mode rows = s0's (box2 on the
# same sheets: emulating the simple hinge welds every other crease and gives the centre box2's stiffness), per sheet.
cd /share/portal/kk837/task_curriculum_nov25; A=outputs/audits/fold_hold_curated; H=isaacsimenvs/tasks/cloth/config/hold_limits
n=$(ls $A/curated_*_500_locked_own_c*.csv 2>/dev/null | wc -l); echo "own CSVs: $n / 63"; [ "$n" = 63 ] || { echo "MISSING CSVs"; exit 1; }
python3 experiments/nov28_fold_hold/build_hold_table.py $A/curated_*_500_locked_own_c*.csv --out $H/curated_4500_locked.csv | tail -3
python3 - <<'PY'
import csv
H = "isaacsimenvs/tasks/cloth/config/hold_limits/curated_4500_locked.csv"
rows = list(csv.DictReader(open(H)))
s0 = [r for r in rows if r["design"].startswith("curated_s0_hinge_500_locked_")]
simple = [dict(r, design="simple") for r in s0]
with open(H, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows + simple)
print(f"{H}: {len(rows)} own rows + {len(simple)} simple rows (from s0)")
PY
