"""Which corner folds each n-mesh triangulation can make (illustration only).

    python3 experiments/nov29_cloth_model_unification/illustrate_mesh_corners.py --out outputs/plots/mesh_corners.png

Rows: three ways to triangulate an n x n grid. Columns: the four corner folds (a corner flap folded over the 45 deg
crease cutting off that corner). A fold is exact when its crease is a straight run of hinge lines; otherwise the
closest a rigid mesh gets is a staircase of edges, with a crease-position error of about one cell (L/n).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, ORANGE, OK, BAD = "#191919", "#666666", "#f47230", "#008a17", "#ec4647"
N = 4
CORNERS = {"top right": (1, 1), "top left": (-1, 1), "bottom left": (-1, -1), "bottom right": (1, -1)}


def edges(kind):
    t = np.linspace(-1, 1, N + 1)
    E = []
    for v in t[1:-1]:
        E += [((v, -1), (v, 1)), ((-1, v), (1, v))]
    h = 2 / N
    for i in range(N):
        for j in range(N):
            x0, y0 = t[i], t[j]
            if kind == "one" or (kind == "alt" and (i + j) % 2 == 0):
                E.append(((x0, y0 + h), (x0 + h, y0)))            # "\" diagonal: x + y = const
            elif kind == "alt":
                E.append(((x0, y0), (x0 + h, y0 + h)))            # "/" diagonal: x - y = const
            if kind == "x":
                E += [((x0, y0 + h), (x0 + h, y0)), ((x0, y0), (x0 + h, y0 + h))]
    return E


def crease(corner):
    cx, cy = corner
    return (cx, 0.0), (0.0, cy)          # the 45 deg crease cutting the corner, through the edge midpoints


def on_hinges(E, a, b, tol=1e-9):
    """Is segment a-b covered by hinge segments (straight, collinear)?"""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d); d /= L
    cov = []
    for p, q in E:
        p, q = np.array(p, float), np.array(q, float)
        if abs(np.cross(d, p - a)) < tol and abs(np.cross(d, q - a)) < tol:
            s = sorted([np.dot(p - a, d), np.dot(q - a, d)])
            cov.append(s)
    cov.sort(); x = 0.0
    for s0, s1 in cov:
        if s0 > x + 1e-9:
            break
        x = max(x, s1)
    return x >= L - 1e-9


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    kinds = [("one", "one diagonal direction ( \\ )"), ("alt", "alternating diagonals"), ("x", "both diagonals in every cell (X)")]
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 10))
    for r, (k, title) in enumerate(kinds):
        E = edges(k)
        for c, (cname, corner) in enumerate(CORNERS.items()):
            ax = axes[r, c]
            ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="#f8e2c8", ec=INK, lw=1))
            for p, q in E:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.8)
            p, q = crease(corner)
            ok = on_hinges(E, p, q)
            ax.plot([p[0], q[0]], [p[1], q[1]], color=ORANGE, lw=2.6, ls=(0, (3, 2)))
            ax.text(0, -1.22, "exact" if ok else "staircase only (error ~ L/n)", ha="center", va="top",
                    color=OK if ok else BAD, fontsize=10, fontweight="bold")
            ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.45, 1.15); ax.set_aspect("equal"); ax.axis("off")
            if r == 0:
                ax.set_title(f"fold the {cname} corner", color=INK, fontsize=11)
        axes[r, 0].text(-1.35, 0, title, rotation=90, ha="center", va="center", color=INK, fontsize=11)
    fig.text(0.5, 0.01, "orange dashed: the crease of a 45 deg corner fold. n = 4 cells per side.", ha="center", color=INK2, fontsize=10)
    fig.tight_layout(rect=(0.03, 0.02, 1, 1)); fig.savefig(a.out, dpi=120, facecolor="white"); print("wrote", a.out)


if __name__ == "__main__":
    main()
