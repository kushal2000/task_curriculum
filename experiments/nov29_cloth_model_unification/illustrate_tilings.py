"""Why 1D hinge chains cannot approximate cloth, and what a 2D rigid approximation needs (illustration only).

    python3 experiments/nov29_cloth_model_unification/illustrate_tilings.py --out outputs/plots/tilings.png

Top row: where each rigid model can bend (its hinge lines) on a square sheet [-1, 1]^2.
Bottom row: one target deformation every soft sheet does -- a corner lifted and folded over a diagonal crease
(x + y = 1, flap raised 70 deg) -- and the closest each model can get: box2 / strips can only bend about lines
parallel to x = const, so their best fit is z = f(x) (least squares over the sheet); a triangulated tiling has the
diagonal as a hinge line and reproduces it exactly; a square-tile grid has only x / y lines.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"


def target(x, y, deg=70.0):
    """Corner flap (x + y > 1) rotated up by deg about the crease x + y = 1."""
    d = (x + y - 1.0) / np.sqrt(2.0)                 # signed distance across the crease
    a = np.radians(deg)
    on = d > 0
    xs, ys, z = x.copy(), y.copy(), np.zeros_like(x)
    back = d * (1 - np.cos(a)) / np.sqrt(2.0)         # the flap's in-plane foreshortening
    xs[on] -= back[on]
    ys[on] -= back[on]
    z[on] = d[on] * np.sin(a)
    return xs, ys, z


def hinge_lines(ax, kind, n=4):
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="#f8e2c8", ec=INK, lw=1))
    t = np.linspace(-1, 1, n + 1)[1:-1]
    if kind == "box2":
        ax.plot([0, 0], [-1, 1], color=INK, lw=2.2)
    elif kind == "strips8":
        for xv in np.linspace(-1, 1, 9)[1:-1]:
            ax.plot([xv, xv], [-1, 1], color=INK, lw=2.2 if abs(xv) < 1e-9 else 1.0)
    elif kind == "quad":
        for v in t:
            ax.plot([v, v], [-1, 1], color=INK, lw=1.0)
            ax.plot([-1, 1], [v, v], color=INK, lw=1.0)
    elif kind == "tri":
        for v in t:
            ax.plot([v, v], [-1, 1], color=INK, lw=1.0)
            ax.plot([-1, 1], [v, v], color=INK, lw=1.0)
        for k in np.linspace(-2, 2, 2 * n + 1):           # anti-diagonals x + y = k
            xs = np.array([max(-1, k - 1), min(1, k + 1)])
            ax.plot(xs, k - xs, color=INK, lw=1.0)
    ax.plot([0, 1], [1, 0], color=ORANGE, lw=2.0, ls=(0, (3, 2)))   # the target crease
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.axis("off")


def surf(ax, X, Y, Z, title, err=None):
    ax.plot_surface(X, Y, Z, color=BLUE if err is None or err < 1e-3 else ORANGE, alpha=0.85, edgecolor="white", lw=0.3)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(0, 1.2); ax.view_init(28, -60)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title(title + (f"\nmax height error {err:.2f} L" if err is not None else ""), color=INK, fontsize=10)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    u = np.linspace(-1, 1, 41)
    X, Y = np.meshgrid(u, u)
    Xt, Yt, Zt = target(X, Y)
    fig = plt.figure(figsize=(14, 7.2))
    names = [("box2", "box2: 1 hinge"), ("strips8", "strips8: 7 parallel hinges"),
             ("quad", "square tiles 4x4: x and y lines"), ("tri", "triangulated 4x4: x, y and diagonals")]
    for i, (k, t) in enumerate(names):
        ax = fig.add_subplot(2, 4, i + 1); hinge_lines(ax, k); ax.set_title(t, color=INK, fontsize=11)
    # best fits of the target height field
    ax = fig.add_subplot(2, 4, 5, projection="3d"); surf(ax, Xt, Yt, Zt, "target: corner folded\nover the diagonal (70°)")
    zx = Zt.mean(axis=0, keepdims=True).repeat(len(u), 0)          # z = f(x): best fit for x-only bending
    ax = fig.add_subplot(2, 4, 6, projection="3d"); surf(ax, X, Y, zx, "strips (any number): z = f(x)", np.abs(zx - Zt).max())
    zq = 0.5 * (Zt.mean(axis=0, keepdims=True) + Zt.mean(axis=1, keepdims=True))   # rough x/y-separable fit
    ax = fig.add_subplot(2, 4, 7, projection="3d"); surf(ax, X, Y, zq, "square tiles: folds on x / y lines\n(one direction at a vertex)", np.abs(zq - Zt).max())
    ax = fig.add_subplot(2, 4, 8, projection="3d"); surf(ax, Xt, Yt, Zt, "triangulated: the diagonal is a hinge", 0.0)
    fig.text(0.5, 0.005, "orange dashed: the crease a lifted corner makes. Rigid tiles can only fold along their own edges.",
             ha="center", color=INK2, fontsize=10)
    fig.tight_layout(); fig.savefig(a.out, dpi=130, facecolor="white"); print("wrote", a.out)


if __name__ == "__main__":
    main()
