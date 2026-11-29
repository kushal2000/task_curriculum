"""VBD default (90 deg pinned start) vs training time for one policy lineage: box2-only training, then the strips
design curriculum. Per checkpoint, pooled over its seeds: the mean of each episode's best layered distance (with a
bootstrap 95% interval) and the success rate (layered < 10 mm, held 10 steps).

    python3 experiments/nov27_controlled_evals/plot_vbd_lineage.py --out outputs/plots/vbd_lineage_v14b_v15b.png
"""
import argparse
import glob
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL = "outputs/controlled_evals/eval_pinned_{cloth}_widetable_yaw90"
# (label prefix, checkpoint-name prefix, epoch offset onto one training-time axis)
LINEAGE = [("box2 only", "v14b_ep", 0), ("box2 only", "v14bR_ep", 0), ("box2 + strips4 + strips8", "v15b_ep", 4000)]
KEEP = {}   # every evaluated checkpoint (was the 10-checkpoint subset)
COLORS = {"box2 only": "#257de0", "box2 + strips4 + strips8": "#f47230"}   # categorical slots 1, 2 (light)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(cloth):
    pts = []
    for group, prefix, off in LINEAGE:
        eps = {}
        for f in glob.glob(f"{EVAL.format(cloth=cloth)}/{prefix}*__n20__s*.json"):
            m = re.search(rf"/{prefix}(\d+)__n20__s(\d+)\.json$", f)
            if not m:
                continue
            d = json.load(open(f))
            s = d["surface"]
            eps.setdefault(int(m.group(1)), []).append((np.array(s["best_layered_dist"], float),
                                                         int(d["termination_reasons"].get("fold_held", 0))))
        for e, runs in eps.items():
            if e not in KEEP.get(prefix, {e}):
                continue
            dist = np.concatenate([r[0] for r in runs]) * 1000
            dist = np.where(np.isfinite(dist), dist, np.nan)
            n = len(dist)
            rng = np.random.default_rng(0)
            boots = [np.nanmean(rng.choice(dist, n)) for _ in range(2000)]
            pts.append(dict(group=group, epoch=e + off, mean=np.nanmean(dist), lo=np.percentile(boots, 2.5),
                            hi=np.percentile(boots, 97.5), succ=sum(r[1] for r in runs) / n, n=n))
    return sorted(pts, key=lambda p: p["epoch"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cloth", default="default", help="default / towel / handkerchief")
    a = ap.parse_args()
    pts = load(a.cloth)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw=dict(hspace=0.12))
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=10)
        ax.axvline(4000, color=INK2, lw=1.2, ls=":")
    for g, c in COLORS.items():
        q = [p for p in pts if p["group"] == g]
        if not q:
            continue
        x = [p["epoch"] for p in q]
        axes[0].fill_between(x, [p["lo"] for p in q], [p["hi"] for p in q], color=c, alpha=0.15, lw=0)
        axes[0].plot(x, [p["mean"] for p in q], color=c, lw=2, marker="o", ms=7, mec="white", mew=2, label=g)
        axes[1].plot(x, [100 * p["succ"] for p in q], color=c, lw=2, marker="o", ms=7, mec="white", mew=2, label=g)
    axes[0].axhline(10, color=INK2, lw=1, ls=(0, (1, 2)))
    axes[0].text(axes[0].get_xlim()[0], 10.4, " success threshold (10 mm)", color=INK2, fontsize=9, va="bottom")
    axes[0].set_ylabel("best layered distance,\nmean over episodes [mm]", color=INK, fontsize=10)
    axes[1].set_ylabel("held folds [%]", color=INK, fontsize=10)
    axes[1].set_xlabel("training epochs (v14b → v14bR, then v15b from v14bR ep4000)", color=INK, fontsize=10)
    axes[0].text(4040, axes[0].get_ylim()[1], "design curriculum starts", color=INK2, fontsize=9, va="top")
    axes[1].legend(frameon=False, fontsize=10, labelcolor=INK, loc="upper left")
    fig.suptitle(f"Zero-shot on VBD {a.cloth} cloth (90° pinned start, sampled actions, 60 episodes per checkpoint)",
                 color=INK, fontsize=12, x=0.07, ha="left")
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor="white")
    for p in pts:
        print(f"{p['group']:26s} ep {p['epoch']:5d}  n={p['n']:3d}  mean {p['mean']:.1f} mm [{p['lo']:.1f}, {p['hi']:.1f}]  "
              f"success {100 * p['succ']:.0f}%")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
