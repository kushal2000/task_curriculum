#!/bin/bash
# v20c hold table: own + simple from the usheet4 hold check; "partial" = own's rows (random welds stiffen the sheet:
# a fold that holds with every crease free holds with some welded).
cd /share/portal/kk837/task_curriculum_nov25; A=outputs/audits/fold_hold_usheet; H=isaacsimenvs/tasks/cloth/config/hold_limits
n=$(ls $A/usheet4_*_c*.csv | wc -l); echo "CSVs $n / 14"; [ "$n" = 14 ] || exit 1
python3 experiments/nov28_fold_hold/build_hold_table.py $A/usheet4_*_c*.csv --out $H/usheet4_1000.csv | tail -2
python3 - <<'PY'
import csv
H = "isaacsimenvs/tasks/cloth/config/hold_limits/usheet4_1000.csv"
rows = list(csv.DictReader(open(H)))
own = [r for r in rows if r["design"] == "usheet4-top-both"]
part = [dict(r, design="partial") for r in own]
with open(H, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows + part)
import collections; print(H, collections.Counter(r["design"] for r in rows + part))
PY
