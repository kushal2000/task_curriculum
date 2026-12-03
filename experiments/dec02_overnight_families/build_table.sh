#!/bin/bash
# The overnight run's hold-limit table from the 7 families' hold checks (hold_check.sbatch): every (design, sheet)'s
# measured limit in "own" mode, plus the "simple" rows = box2's on the same sheets (the box2 emulation welds every
# non-centre hinge and gives the centre box2's stiffness), as experiments/dec01_realworld_failure_approximations/v20.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
A=outputs/overnight_families/fold_hold; H=isaacsimenvs/tasks/cloth/config/hold_limits/ov1_families_200sheets.csv
bad=0
for g in ov1_box2 ov1_twocuts ov1_cornerflaps ov1_strips4 ov1_strips8 ov1_cpvert ov1_cpdiag; do
  n=$(ls $A/${g}_own_c*.csv 2>/dev/null | wc -l); echo "$g: $n own CSVs, $(ls $A/${g}_simple_c*.csv 2>/dev/null | wc -l) simple"
  [ "$n" = 7 ] || { echo "MISSING own CSVs for $g (want 7)"; bad=1; }; done
[ "$bad" = 0 ] || exit 1
python3 experiments/nov28_fold_hold/build_hold_table.py $A/ov1_*_own_c*.csv --out $H | tail -4
python3 - "$H" <<'PY' || exit 1
import csv, sys
H = sys.argv[1]
rows = list(csv.DictReader(open(H)))
box2 = [r for r in rows if r["design"].startswith("ov1_box2_")]
simple = [dict(r, design="simple") for r in box2]
with open(H, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows + simple)
print(f"{H}: {len(rows)} own rows + {len(simple)} simple rows (box2's)")
import collections
by = collections.Counter(r["design"].split("_")[1] for r in rows)
zero = collections.Counter(r["design"].split("_")[1] for r in rows if float(r["c_max"]) <= 0.0)
print("rows per family:", dict(by), "| hold at no tested bending length:", dict(zero))
want = 200 + 6 * 20 * 200
if len(rows) != want or len(simple) != 200:
    raise SystemExit(f"TABLE INCOMPLETE: {len(rows)} own rows (want {want}), {len(simple)} simple (want 200)")
PY
