"""As pick_cells.py at the 4 cm limit, for the columns of the weekly page: the wanted pair of outcomes, each near the median of its run's successes / failures in
that direction. -> results/cells_4cm.json (candidates, best first) and results/cells_4cm_jobs.json (render them all)"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; out, jobs = {}, []
WANT = {"split": dict(b2t=(0, 1), l2r=(0, 1)), "strips": dict(t2b=(0, 1), b2t=(1, 1), l2r=(0, 1), r2l=(1, 1)), "diag": dict(t2b=(1, 1), b2t=(1, 1), r2l=(1, 1))}
for s, cols in WANT.items():
    J = {n: json.load(open(H / f"results/{s}_{n}_ep9000_four_slide0.04/outcomes.json")) for n in ("agentReset", "homeOnly")}
    R = {n: {r["env"]: r for r in j["rows"]} for n, j in J.items()}
    both = set(J["agentReset"]["recorded"]) & set(J["homeOnly"]["recorded"])
    for d, want in cols.items():
        cost = {w: 0. for w in both if R["agentReset"][w]["direction"] == d}; pairs = 0
        for n, ok in zip(R, want):
            on = [r for r in R[n].values() if r["direction"] == d]; cls = [r for r in on if r["fold"] == bool(ok)]
            med = {k: float(np.median([r[k] for r in cls])) for k in ("slide_cm", "best_deg", "end_deg", "steps")}
            print(s, d, n, "n", len(on), "rate %.1f" % (100 * np.mean([r["fold"] for r in on])), "want", "success" if ok else "fail", "median", {k: round(v, 1) for k, v in med.items()})
            for w in cost:
                r = R[n][w]
                cost[w] += (1000 if r["fold"] != bool(ok) or (ok and r["slide_cm"] > 3.3) else 0) + abs(r["slide_cm"] - med["slide_cm"]) + abs(r["end_deg"] - med["end_deg"]) / (15 if ok else 25) + abs(r["best_deg"] - med["best_deg"]) / 20 + abs(r["steps"] - med["steps"]) / 100
        best = sorted(cost, key=cost.get); print("   pairs that fit:", sum(c < 1000 for c in cost.values()), "of", len(cost)); best = best[:4]; out[f"{s}_{d}"] = best
        for w in best:
            print("   env", w, "cost %.1f" % cost[w], "side %.1f" % (100 * R["agentReset"][w]["side"]), [(R[n][w]["fold"], R[n][w]["reason"], "slide %.1f best %.0f end %.0f steps %d" % tuple(R[n][w][k] for k in ("slide_cm", "best_deg", "end_deg", "steps"))) for n in R])
            for r, n in (("ar", "agentReset"), ("home", "homeOnly")):
                jobs.append(dict(pkl=f"results/{s}_{n}_ep9000_four_slide0.04/episodes/home_{w:04d}.pkl", out=f"results/cand4/{s}_{d}_{best.index(w)}_{r}.mp4", frames=330, cam=[120, -35, .42, 0, 0, .035]))
(H / "results/cells_4cm.json").write_text(json.dumps(out, indent=1)); (H / "results/cells_4cm_jobs.json").write_text(json.dumps(jobs))
