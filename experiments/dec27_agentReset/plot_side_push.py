"""The scripted side pushes in one figure: does holding the sheet still matter? (side_push.py, side_push_variants.py)"""
import sys, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
R, font, out = sys.argv[1:]
fm.fontManager.addfont(font); plt.rcParams.update({"font.family": fm.FontProperties(fname=font).get_name(), "font.size": 12, "axes.unicode_minus": False})
INK, MUTE = "#191919", "#666666"
COL = {"fixed": "#257de0", "stat": "#f47230", "none": "#00b894"}
NAME = {"fixed": "板子完全固定（理想的压住）", "stat": "拇指压不动的半边", "none": "不压"}
load = lambda r: torch.load(f"{R}/{r}/envs.pt", weights_only=False)
pc = lambda v, k: 100 * float(v[k].float().mean())
fig, ax = plt.subplots(2, 2, figsize=(13, 9.2), facecolor="white"); fig.subplots_adjust(hspace=.42, wspace=.2, left=.05, right=.98, top=.83, bottom=.07)


def bars(a, xs, vals, w, c, fmt="{:.0f}%"):
    a.bar(xs, vals, w, color=c, edgecolor="white", linewidth=1.5)
    for x, v in zip(xs, vals):
        a.text(x, v + a.get_ylim()[1] * .012, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=12)


def dress(a, title, sub):
    a.set_title(title, loc="left", color=INK, fontsize=14.5, pad=27); a.text(0, 1.03, sub, transform=a.transAxes, color=MUTE, fontsize=11)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.spines["bottom"].set_color("#bbbbbb"); a.tick_params(length=0, colors=INK); a.set_yticks([])


a = ax[0, 0]; a.set_ylim(0, 36)
for i, (r, c) in enumerate((("smoke4_fixed", "fixed"), ("s5_split_none", "none"))):
    x = load(r); A = x["angle"].amax(-1); bars(a, [i - .2, i + .8 - .6], [pc(A.amax(0) >= 5, x["ok"]), pc(A[-1] >= 5, x["ok"])], .36, COL[c])
    for dx, t in ((-.2, "中途抬到过"), (.2, "最后还抬着")): a.text(i + dx, -1.2, t, ha="center", va="top", fontsize=10.5, color=MUTE)
a.set_xticks([0, 1], ["板子完全固定", "不压、不固定"]); a.tick_params(axis="x", pad=20)
dress(a, "1  两片的板：固定住，才抬得起来", "同样的动作，抬起其中一片（5° 以上）的比例")
V, X = ("p15", "p30", "p50", "p75"), ["推 15 mm", "推 30 mm", "推 50 mm", "推 75 mm"]
b, d = ax[0, 1], ax[1, 0]; b.set_ylim(0, 105); d.set_ylim(0, 14)
for j, c in enumerate(("fixed", "stat", "none")):
    D = [load(f"v1_strips_{c}/{v}") for v in V]; xs = [i + (j - 1) * .27 for i in range(4)]
    bars(b, xs, [pc(x["angle"][..., 0].amax(0) >= 5, x["ok"]) for x in D], .25, COL[c])
    bars(d, xs, [pc(x["angle"][-1, :, 1] >= 8.5, x["ok"]) for x in D], .25, COL[c])
for z in (b, d): z.set_xticks(range(4), X)
dress(b, "2  strip 板：固定时，边缘多半翘得起来", "边缘中途翘到过 5° 以上的比例")
dress(d, "3  strip 板：只有固定时，才会整片拱起来", "最后拱得比最外一条更高（8.5° 以上）的比例")
e = ax[1, 1]; e.set_ylim(0, 7.4)
x = load("v1_strips_stat/p30"); k = x["ok"]; t = x["tips"].index("thumb"); f = x["force"][92]
script = [float(f[k][:, :2, 0].sum(-1).median()), float(f[k][:, t, 1].median())]
print("script push / press N", script)
for i, (p, q) in enumerate(((5.5, 6.0), script)):
    bars(e, [i - .2], [p], .36, "#6a4ce2", "{:.1f} N"); bars(e, [i + .2], [q], .36, "#f2a600", "{:.1f} N")
    for dx, s in ((-.2, "推侧面"), (.2, "压不动半边")): e.text(i + dx, -.25, s, ha="center", va="top", fontsize=10.5, color=MUTE)
e.set_xticks([0, 1], ["会折的策略", "我的脚本（拇指压，推 30 mm）"]); e.tick_params(axis="x", pad=20)
dress(e, "4  我的脚本压得太轻，没有压住", "手指用力的中位数；会折的策略里，74% 的折叠压着不动的半边")
fig.text(.05, .955, "压不压住：板子不动，才抬得起来", fontsize=19, color=INK)
xp = .05
for c in ("fixed", "stat", "none"):
    fig.patches.append(plt.Rectangle((xp, .907), .012, .016, transform=fig.transFigure, color=COL[c])); fig.text(xp + .017, .908, NAME[c], fontsize=12, color=INK); xp += .06 + .0135 * len(NAME[c])
fig.savefig(out, dpi=150)
