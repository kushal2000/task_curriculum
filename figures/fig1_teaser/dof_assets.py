"""Fig. 1 DOF drawings as standalone assets on white: the rigid proxy and the VBD sheet, from dof_schematic.py's json.

    python figures/fig1_teaser/dof_assets.py <dof.json> [out_dir]     # any Python with numpy + matplotlib

Writes, per drawing (rigid_dof, cloth_dof): .pdf and .svg (vector) and .png (600 dpi), each in two variants:
<name>   the drawing with its on-figure labels (p, R and theta on the rigid proxy) and the q / DOF lines under it
<name>_bare   the drawing alone
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

d = json.load(open(sys.argv[1]))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/figures/fig1_teaser/assets")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "svg.fonttype": "none", "pdf.fonttype": 42})
ACCENT = "#e8731c"


def attrs(a):
    return dict(re.findall(r'([\w-]+)="([^"]*)"', a))


def draw(ax, markup):
    """The SVG markup dof_schematic.py writes (polygon, line, polyline, circle), in its own pixel units, y down."""
    for z, m in enumerate(re.finditer(r"<(polygon|line|polyline|circle) ([^>]*)>", markup)):
        tag, at = m.group(1), attrs(m.group(2))
        sw = float(at.get("stroke-width", 1))
        if tag in ("polygon", "polyline"):
            pts = [tuple(map(float, p.split(","))) for p in at["points"].split()]
            if tag == "polygon":
                ax.add_patch(Polygon(pts, closed=True, facecolor=at.get("fill", "none"), alpha=None,
                                     edgecolor="none" if at.get("stroke", "none") == "none" else at["stroke"],
                                     linewidth=sw, zorder=z))
                if "fill-opacity" in at:
                    ax.patches[-1].set_facecolor(matplotlib.colors.to_rgba(at["fill"], float(at["fill-opacity"])))
            else:
                ax.plot(*zip(*pts), color=at["stroke"], linewidth=sw, solid_capstyle="round", zorder=z)
        elif tag == "line":
            ax.plot([float(at["x1"]), float(at["x2"])], [float(at["y1"]), float(at["y2"])], color=at["stroke"],
                    linewidth=sw, solid_capstyle="round", zorder=z)
        else:
            ax.add_patch(Circle((float(at["cx"]), float(at["cy"])), float(at["r"]), facecolor=at["fill"],
                                edgecolor=at.get("stroke", "none"), linewidth=float(at.get("stroke-width", 0)), zorder=z))


def figure(name, part, labels, lines):
    w, h = part["w"], part["h"]
    for bare in (False, True):
        extra = 0 if bare else 26 * len(lines)
        fig = plt.figure(figsize=(w / 72, (h + extra) / 72))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, w); ax.set_ylim(h + extra, 0); ax.set_aspect("equal"); ax.axis("off")
        fig.patch.set_facecolor("white")
        draw(ax, part["svg"])
        if not bare:
            for (x, y), text, kw in labels:
                ax.text(x, y, text, zorder=1000, **{"fontsize": 13, **kw})
            for k, (text, kw) in enumerate(lines):
                ax.text(w / 2, h + 14 + 26 * k, text, ha="center", va="center", **kw)
        stem = name + ("_bare" if bare else "")
        for ext in ("pdf", "svg", "png"):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
        plt.close(fig)
        print("[fig1]", OUT / f"{stem}.pdf", flush=True)


r, c = d["rigid"], d["cloth"]
ox, oy = r["origin"]
tx, ty = r["theta"]
figure("rigid_dof", r,
       [((ox - 30, oy + 14), r"$p,\,R$", {}), ((tx + 5, ty - 4), r"$\theta$", {"fontsize": 14})],
       [(r"$q = (p,\ R,\ \theta)$", {"fontsize": 14}), ("7 DOF", {"fontsize": 17, "fontweight": "bold", "color": ACCENT})])
figure("cloth_dof", c, [],
       [(r"$q = (x_1,\ \ldots,\ x_{49})$", {"fontsize": 14}), ("147 DOF", {"fontsize": 17, "fontweight": "bold", "color": ACCENT})])
