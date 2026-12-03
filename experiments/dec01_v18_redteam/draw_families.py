"""How I read the six design families of the Dec 1 Notion page (a figure to discuss, not the designs themselves).

    python experiments/dec01_v18_redteam/draw_families.py   ->  experiments/dec01_v18_redteam/figures/families_interpretation.png

Sheet coordinates in units of half the side; the RIGHT half (orange) folds over the left (blue), about the centre
crease. Lines: centre crease (thick), other creases = hinges (dashed), slits = cuts with no joint (red).
"""
from pathlib import Path

import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, RED = "#c6dbea", "#f3c794", "#1f3a57", "#c0392b"


def strips(n):
    xs = [-1 + 2 * i / n for i in range(1, n)]
    return {"creases": [((x, -1), (x, 1)) for x in xs if abs(x) > 1e-9]}


def split(k):
    ys = [-1 + 2 * i / k for i in range(1, k)]
    return {"creases": [((-1, y), (0, y)) for y in ys], "cuts": [((0, y), (1, y)) for y in ys]}


import make_families as mf


def row(kind, n=3):
    return [(nm.replace("-top-both", ""), {k: v for k, v in d.items() if k != "text"}) for nm, d in mf.family(kind, n)]


st = row("strips")
FAMILIES = [
    ("1  box2", "one centre hinge, nothing else", [("box2", {})]),
    ("2  2 cuts", "one SLIT across each half, near mid-height:\neach slit within +-10% of the middle\n(heights drawn separately: to be confirmed)", row("cuts")),
    ("3  corner flaps", "a hinged flap on each of the FOUR corners:\nfrom a random point on the corner's horizontal\nedge to a random point on its vertical edge", row("corner")),
    ("4  strips N  (N = 4 ... 16)", "N hinge lines besides the centre one,\nN / 2 per side; NOT necessarily evenly spaced\n(shown: even N = 8; random N = 8 and N = 16)",
     [("strips N=8, evenly spaced", st[1][1])] + [(nm.replace("-top-both", "").replace("stripsrand", "strips N=").replace("_0", ", random #"), {"creases": d["creases"]})
                                                   for nm, d in mf.family("strips_random") if nm.startswith(("stripsrand8_00", "stripsrand16_00"))]),
    ("5  centre precise, vertical", "2 hinges parallel to the centre hinge, each\n10% of the sheet width away from the centre line\n(1 cm on a 10 cm sheet); need NOT be symmetric:\neach hinge 5-10% of the width from the centre", row("vert")[:1] + row("vert_random", 2)),
    ("6  centre precise, diagonal", "2 hinges that CROSS the centre hinge (an X):\nevery end is 10% of the sheet width away from\nthe centre line; need NOT be symmetric:\neach end 5-10% of the width from the centre", row("diag")[:1] + row("diag_random", 2)),
]

fig, axes = plt.subplots(len(FAMILIES), 4, figsize=(16, 20), gridspec_kw={"width_ratios": [1.45, 1, 1, 1]})
for r, (name, note, designs) in enumerate(FAMILIES):
    ax = axes[r, 0]
    ax.axis("off")
    ax.text(0.0, 0.72, name, fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(0.0, 0.38, note, fontsize=11.5, color="#333333", va="center", linespacing=1.4)
    for c in range(3):
        ax = axes[r, c + 1]
        zoom = "ZOOMED" in note
        half = 0.5 if zoom else 1.0                       # the half-width shown
        ax.axis("off"); ax.set_xlim(-1.12 * half, 1.12 * half); ax.set_ylim(-1.3, 1.25)
        ax.set_aspect(half if zoom else "equal")
        if c >= len(designs):
            continue
        title, d = designs[c]
        ax.add_patch(plt.Rectangle((-half, -1), half, 2, fc=BLUE, ec="none"))
        ax.add_patch(plt.Rectangle((0, -1), half, 2, fc=ORANGE, ec="none"))
        if zoom:   # open at the sides: the sheet goes on
            for y in (-1, 1):
                ax.plot([-half, half], [y, y], color=INK, lw=1.0)
            for x in (-0.2, 0.2):
                ax.plot([x, x], [-1, 1], color="#8a8a8a", lw=0.8, ls=":")
                ax.text(x, 1.08, "10% of width", ha="center", fontsize=8.5, color="#666666")
        else:
            ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="none", ec=INK, lw=1.0))
        for (a, b) in d.get("creases", []):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.8 if zoom else 1.4, ls=(0, (4, 3)))
        for (a, b) in d.get("cuts", []):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=RED, lw=2.6)
        ax.plot([0, 0], [-1, 1], color=INK, lw=3.0 if zoom else 4.0, solid_capstyle="butt")
        if "centreprecise" in title:
            tops = sorted(max(a, b, key=lambda q: q[1])[0] for a, b in d["creases"])     # each line's end on the top edge
            for x in tops:
                ax.annotate("", xy=(x, 1.07), xytext=(0, 1.07), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3, shrinkA=0, shrinkB=0))
            ax.text(0, 1.16, " | ".join(f"{50 * abs(x):.0f}%" for x in tops) + " of the width", ha="center", va="center", fontsize=10, color=RED)
            title = "symmetric, 10%" if title.endswith("_10") else "not symmetric (" + title.rsplit("_", 1)[1] + ")"
        ax.text(0, -1.17, title, ha="center", va="center", fontsize=11.5, color=INK)
h = [plt.Line2D([], [], color=INK, lw=4, label="centre crease (the half fold)"),
     plt.Line2D([], [], color=INK, lw=1.4, ls=(0, (4, 3)), label="crease (hinge)"),
     plt.Line2D([], [], color=RED, lw=2.6, label="slit (cut, not joined)"),
     plt.Rectangle((0, 0), 1, 1, fc=ORANGE, label="folding half"), plt.Rectangle((0, 0), 1, 1, fc=BLUE, label="stationary half")]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=12)
fig.suptitle("The six design families (right half folds over the left)", fontsize=19, fontweight="bold", color=INK, y=0.995)
fig.tight_layout(rect=(0, 0.025, 1, 0.985))
out = Path(__file__).parent / "figures" / "families_interpretation.png"
fig.savefig(out, dpi=110)
print(out)
