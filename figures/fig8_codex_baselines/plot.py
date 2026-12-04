"""Fold success at 3 cm and time to fold, styled as outputs/figures/uploads/reference_plot.png (365 px wide panels,
120 dpi). Gripper/Wuji: Codex-written policies on held-out starts (first fold within 3 cm; time = mean release of
those folds, fold_thresholds.py). Ours: values supplied by the user.
    python figures/fig8_codex_baselines/plot.py figures/fig8_codex_baselines/figure8"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
LIGHT, DARK = "#a9c8ee", "#2a78d6"
INK, TICK, SPINE, GRID, RULE = "#52514e", "#898781", "#c3c2b7", "#edede9", "#878684"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
names = ["Robotiq gripper\nCodex-written", "Wuji hand\nCodex-written", "Ours"]
cols = [LIGHT, LIGHT, DARK]
succ, succ_lbl = [50, 0, 80], ["5/10", "0/5", "8/10"]
tim, tim_lbl = [20.5, None, 2.97], ["20.5 s", "no fold", "2.97 s"]
DPI, W, H = 120, 365, 172
fig = plt.figure(figsize=(2 * W / DPI, H / DPI), dpi=DPI)
def panel(x0, vals, lbls, top, ticks, ylab, header):
    ax = fig.add_axes([(x0 + 78) / (2 * W), (H - 142) / H, (W - 78 - 6) / (2 * W), (142 - 36) / H])
    xs = [0, 1, 2]
    for x, v, c, l in zip(xs, vals, cols, lbls):
        if v:
            ax.bar(x, v, width=24 / ((W - 84) / 3.2), color=c, linewidth=0, zorder=3)
        ax.text(x, (v or 0) + top * 0.03, l, ha="center", va="bottom", color=INK, fontsize=6.5, zorder=4)
    ax.set_ylim(0, top); ax.set_xlim(-0.6, 2.6)
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks], color=TICK, fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(names, color=INK, fontsize=6.5, linespacing=1.1)
    ax.set_ylabel(ylab, color=INK, fontsize=8.5, labelpad=3)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SPINE); ax.spines["left"].set_linewidth(1.5)
    ax.tick_params(axis="y", length=3, color=TICK, pad=2); ax.tick_params(axis="x", length=0, pad=3)
    yr = (H - 22.5) / H
    fig.add_artist(plt.Line2D([(x0 + 85) / (2 * W), (x0 + W - 12) / (2 * W)], [yr, yr], color=RULE, lw=1.5))
    fig.text((x0 + (85 + W - 6) / 2) / (2 * W), (H - 19) / H, header, ha="center", va="bottom", color=INK, fontsize=8)
panel(0, succ, succ_lbl, 100, [0, 25, 50, 75, 100], "Success (%)", "Success rate")
panel(W, tim, tim_lbl, 25, [0, 5, 10, 15, 20, 25], "Time (s)", "Time to fold")
out = sys.argv[1]
fig.savefig(out + ".png", dpi=DPI, facecolor="white")
fig.savefig(out + "@5x.png", dpi=5 * DPI, facecolor="white")
fig.savefig(out + ".pdf", facecolor="white")
