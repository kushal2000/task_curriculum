"""Figure of side_factors.py: share of attempts still lifted at the end per factor, 95 % intervals over start poses.
    python plot_side_factors.py <results/side_factors> <font> <out.png>"""
import sys
R, font, out = sys.argv[1:]
import analyse_side_factors as A  # noqa: E402  reads argv[1]
import matplotlib; matplotlib.use("Agg")  # noqa: E401,E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

fm.fontManager.addfont(font); plt.rcParams.update({"font.family": fm.FontProperties(fname=font).get_name(), "font.size": 11, "axes.unicode_minus": False})
INK, MUTE = "#191919", "#666666"
COL = {"stat": "#f47230", "inner": "#257de0", "none": "#8a8a8a"}
NAME = {"stat": "拇指压不动的一半", "inner": "拇指压活动一半的里侧", "none": "不压"}
real = lambda x: x["press_real"].float()
PANELS = [
    ("实际压力 (N)", [("<1", 0, 1), ("1–3", 1, 3), ("3–5.5", 3, 5.5), ("5.5–8", 5.5, 8), ("8–12", 8, 12), (">12", 12, 1e3)], real),
    ("手指目标高度：比板子中线 (mm)", [("低 3", -3.1, -2.9), ("低 1", -1.1, -.9), ("高 1", .9, 1.1), ("高 3", 2.9, 3.1)], lambda x: x["height"]),
    ("推进去的深度 (mm)", [("5", 4, 7), ("10", 7, 15), ("20", 15, 25), ("30", 25, 35), ("≤45", 35, 50)], lambda x: x["push"]),
    ("推完手指抬起 (mm)", [(str(u), u - .1, u + .1) for u in (0, 5, 10, 20, 40)], lambda x: x["up"]),
    ("抬的时候再往里推 (mm)", [(str(u), u - .1, u + .1) for u in (0, 10, 20)], lambda x: x["more"])]
fig, ax = plt.subplots(2, 5, figsize=(19, 8.2), facecolor="white"); fig.subplots_adjust(left=.045, right=.99, top=.80, bottom=.09, hspace=.5, wspace=.16)
for row, (design, thr, top, title) in enumerate((("split", 5.0, 30, "两片的板子：最后还抬着（≥5°）的比例"), ("strips", 8.5, 5, "多片的板子：最后拱得比最外一条高（≥8.5°）的比例，注意纵轴只到 5%"))):
    A.THRESH = thr
    X = {p: A.load(A.ROOT / f"full_{design}_{p}") for p in ("none", "stat", "inner")}
    for a, (name, bins, value) in zip(ax[row], PANELS):
        for p, x in X.items():
            if p == "none" and value is real: continue
            v, pts = value(x), []
            for i, (_, lo, hi) in enumerate(bins):
                m = x["good"] & (v >= lo) & (v < hi)
                if int(m.sum()) >= 50: pts.append((i + {"none": 0, "stat": -.06, "inner": .06}[p],) + A.rate(x["end"][m], x["env"][m])[:3])
            i, y, lo, hi = zip(*pts)
            a.plot(i, y, "-o", color=COL[p], lw=2, ms=7, mec="white", mew=1.2); a.vlines(i, lo, hi, color=COL[p], lw=1.6, alpha=.6)
        a.set_xticks(range(len(bins)), [b[0] for b in bins]); a.set_xlim(-.4, len(bins) - .6); a.set_ylim(-.02 * top, top)
        a.set_title(name, loc="left", fontsize=12.5, color=INK); a.yaxis.set_major_formatter(lambda y, _: f"{y:g}%")
        for s in ("top", "right", "left"): a.spines[s].set_visible(False)
        a.spines["bottom"].set_color("#bbbbbb"); a.grid(axis="y", color="#ececec"); a.set_axisbelow(True); a.tick_params(length=0, colors=INK)
    b = ax[row, 0].get_position(); fig.text(b.x0 - .015, b.y1 + .055, title, fontsize=14.5, color=INK)
fig.text(.03, .95, "每个因素单独看：竖线是 95% 误差范围，其他因素随机", fontsize=18, color=INK)
xp = .03
for p in ("stat", "inner", "none"):
    fig.patches.append(plt.Rectangle((xp, .913), .009, .014, transform=fig.transFigure, color=COL[p])); fig.text(xp + .013, .912, NAME[p], fontsize=12.5, color=INK); xp += .04 + .0095 * len(NAME[p])
fig.savefig(out, dpi=130)
