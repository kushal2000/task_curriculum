"""results/curves/training_curves.csv -> page_curves/curves_{epoch,home_episodes}.png"""
import csv, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
D = collections.defaultdict(dict)
for r in csv.DictReader(open("results/curves/training_curves.csv")): D[r["board"], r["method"], r["start"], r["metric"]][int(r["epoch"])] = float(r["value"])
L = [("homeOnly", "home", "#777777", "-", "Home only: from home"), ("agentReset", "home", "#d62728", "-", "AgentReset: from home"), ("agentReset", "lifted", "#1f77b4", "--", "AgentReset: from lifted")]
smooth = lambda v: np.array([np.mean(v[max(0, i - 3):i + 1]) for i in range(len(v))])      # 100 epochs
for x in ("epoch", "home_episodes"):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for a, b in zip(ax, ("split", "strips", "diag")):
        for m, s, c, ls, n in L:
            if x != "epoch" and s != "home": continue
            v = D[b, m, s, "success_pct"]; e = sorted(v); y = smooth([v[k] for k in e]); cum = D[b, m, s, "episodes_cumulative"]
            a.plot(e if x == "epoch" else [cum.get(k, np.nan) / 1e6 for k in e], y, color=c, ls=ls, lw=2, label=n)
        a.set_title(b.capitalize()); a.set_ylim(0, 100); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("Training epoch" if x == "epoch" else "Episodes from home (million)"); a.set_xlim(0, 9000 if x == "epoch" else 6)
    ax[0].set_ylabel("Success rate (%)"); ax[0].legend(frameon=False, loc="upper left" if x != "epoch" else "lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(f"page_curves/curves_{x}.png", dpi=170)
