"""results/curves/fixed_<board>_<run>/ep_*.npz -> results/curves/fixed_4cm_curves.csv (run,board,method,start,epoch,metric,value,episodes) and a table."""
import csv, glob
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent / "results/curves"; rows = []; KIND = ("home", "on_the_way", "lifted")
RUNS = [(476141, "split", "agentReset"), (476142, "split", "homeOnly"), (476170, "strips", "agentReset"), (476175, "strips", "homeOnly"), (476210, "diag", "agentReset"), (476176, "diag", "homeOnly")]
for job, b, m in RUNS:
    print("==", b, m, "| epoch: home 4cm / any slide / best>=30deg / fold given >=30deg | on the way 4cm / any | lifted 4cm / any")
    for f in sorted(glob.glob(str(H / f"fixed_{b}_{m}/ep_*.npz"))):
        z = np.load(f); e = int(f[-9:-4]); line = []
        for k, s in enumerate(KIND):
            on = z["kind"] == k; n = int(on.sum()); up = on & (z["best_deg"] >= 30)
            v = dict(success_4cm_pct=z["fold"][on].mean(), success_any_slide_pct=z["fold_any_slide"][on].mean())
            if s == "home": v |= dict(reached_30deg_pct=up.sum() / n)
            rows += [(job, b, m, s, e, k_, "%.2f" % (100 * x), n) for k_, x in v.items()]; line += [100 * x for x in v.values()]
            if s == "home":
                c = 100 * z["fold_any_slide"][up].mean() if up.sum() >= 30 else np.nan; line.append(c)
                if up.sum() >= 30: rows.append((job, b, m, s, e, "success_any_slide_given_30deg_pct", "%.2f" % c, int(up.sum())))
                for d, name in enumerate(("r2l", "t2b", "l2r", "b2t")):
                    q = on & (z["direction"] == d); rows.append((job, b, m, s, e, "success_4cm_pct_" + name, "%.2f" % (100 * z["fold"][q].mean()), int(q.sum())))
        print(f"{e:5d}", *["%5.1f" % x for x in line])
with open(H / "fixed_4cm_curves.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("run board method start epoch metric value episodes".split()); w.writerows(rows)
print(len(rows), "rows")
