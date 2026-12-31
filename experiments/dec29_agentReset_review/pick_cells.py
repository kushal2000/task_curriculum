"""Per board and direction one recorded start (same board and start for both runs) whose two outcomes are each run's majority outcome at the 2 cm limit, with
slide and end angle near the median of that outcome. -> results/cells.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; out = {}
for s in ("split", "strips", "diag"):
    J = {n: json.load(open(H / f"results/{s}_{n}_ep9000_four_slide0.02/outcomes.json")) for n in ("agentReset", "homeOnly")}
    R = {n: {r["env"]: r for r in j["rows"]} for n, j in J.items()}
    both = set(J["agentReset"]["recorded"]) & set(J["homeOnly"]["recorded"])
    for n in R: print(s, n, len(R[n]), "all %.1f" % (100 * np.mean([r["fold"] for r in R[n].values()])))
    for d in ("t2b", "b2t", "l2r", "r2l"):
        cost, info = {}, {}
        for n in R:
            on = [r for r in R[n].values() if r["direction"] == d]; rate = np.mean([r["fold"] for r in on]); want = rate >= .5
            cls = [r for r in on if r["fold"] == want]; med = {k: np.median([r[k] for r in cls]) for k in ("slide_cm", "end_deg", "steps")}
            info[n] = (len(on), rate, med, np.mean([r["end_deg"] > 150 for r in cls]))
            for w in both:
                r = R[n][w]
                if r["direction"] == d:
                    cost.setdefault(w, 0); cost[w] += (1000 if r["fold"] != want else 0) + abs(r["slide_cm"] - med["slide_cm"]) + abs(r["end_deg"] - med["end_deg"]) / 15 + abs(r["steps"] - med["steps"]) / 100
        best = sorted(cost, key=cost.get)[:3]
        for n in R:
            m = info[n][2]; print(f"  {d} {n:10s} n {info[n][0]} rate {100*info[n][1]:.1f} class median slide {m['slide_cm']:.1f} end {m['end_deg']:.0f} steps {m['steps']:.0f}, over150 {info[n][3]:.0%} |", [(w, round(cost[w], 1), R[n][w]["fold"], R[n][w]["reason"], round(R[n][w]["end_deg"]), round(R[n][w]["slide_cm"], 1), R[n][w]["steps"], round(100 * R[n][w]["side"], 1)) for w in best])
        out[f"{s}_{d}"] = best
(H / "results/cells.json").write_text(json.dumps(out, indent=1))
