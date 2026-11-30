"""The three rigid-sheet families at n = 2 / 4 / 6 (illustration; seeded random n-flaps creases).

    python3 experiments/nov29_cloth_model_unification/illustrate_families.py --out outputs/plots/families.png

1. Simple hinge: box2, one hinge at any n                                   joints O(1)
2. n-flaps: the centre crease + n/2 random creases in each half, ends on two different non-centre edges of the
   half, never crossing inside it (each half stays a tree of plates)        joints n + 1        O(n)
3. n-mesh: n x n cells, each split into 4 triangles by both diagonals (X); every shared edge a hinge
                                                                            joints 4n^2 + 2n(n-1)  O(n^2)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2 = "#191919", "#666666"
L_SH = ["#c9dcea", "#9fbfd8", "#7fa8cc", "#5f91bf", "#4a7fb0"]     # left half: blue shades by depth
R_SH = ["#f8e2c8", "#f2c79a", "#eaa96c", "#e18f4a", "#d4782f"]     # right half: orange shades by depth


def boundary_point(t):
    """The LEFT half's non-centre boundary as one path, t in [0, 3]: top (0, 1) -> (-1, 1), outer -> (-1, -1),
    bottom -> (0, -1). Returns (point, edge)."""
    if t < 1:
        return np.array([-t, 1.0]), "top"
    if t < 2:
        return np.array([-1.0, 1 - 2 * (t - 1)]), "outer"
    return np.array([-1 + (t - 2), -1.0]), "bottom"


def random_creases(rng, k, min_len=0.8, min_gap=0.3):
    """k non-crossing chords of the left half, ends on different edges: endpoints along the boundary path,
    paired as a random non-crossing matching (a random balanced bracket sequence)."""
    while True:
        ts = np.sort(rng.uniform(0.05, 2.95, 2 * k))
        if np.diff(ts).min(initial=1.0) < min_gap:   # spread the ends: no sliver flaps
            continue
        if np.abs(ts[:, None] - np.array([0.0, 1.0, 2.0, 3.0])[None]).min() < 0.15:   # and off the half's corners
            continue
        seq = []
        while len(seq) < 2 * k:   # random Dyck word
            opens, closes = seq.count(1), seq.count(-1)
            can_open, can_close = opens < k, closes < opens
            seq.append(1 if can_open and (not can_close or rng.random() < 0.5) else -1)
        stack, pairs = [], []
        for t, s in zip(ts, seq):
            if s == 1:
                stack.append(t)
            else:
                pairs.append((stack.pop(), t))
        chords = [(boundary_point(a), boundary_point(b)) for a, b in pairs]
        if all(pa[1] != pb[1] and np.linalg.norm(pa[0] - pb[0]) >= min_len for pa, pb in chords):
            return [(pa[0], pb[0]) for pa, pb in chords]


def depth_image(chords, sx, res=301):
    """Nesting depth of every point of the half x in [0, sx] (sx = -1 left, +1 right): creases crossed from the
    centre crease (side of (0, 0) is depth 0)."""
    xs = np.linspace(0, sx, res)
    ys = np.linspace(-1, 1, res)
    X, Y = np.meshgrid(xs, ys)
    D = np.zeros_like(X, dtype=int)
    for a, b in chords:
        a, b = a * [sx * -1, 1], b * [sx * -1, 1]          # mirror the left-half chords for the right half
        d = b - a
        side = lambda px, py: d[0] * (py - a[1]) - d[1] * (px - a[0])   # noqa: E731
        ref = np.sign(side(0.0, 0.0)) or np.sign(side(0.0, 0.5))
        D += (np.sign(side(X, Y)) == -ref).astype(int)
    return X, Y, D


def draw_flaps(ax, rng, n):
    k = n // 2
    for sx, shades in ((-1, L_SH), (1, R_SH)):
        chords = random_creases(rng, k)
        X, Y, D = depth_image(chords, sx)
        cmap = matplotlib.colors.ListedColormap(shades[: k + 1])
        ax.pcolormesh(X, Y, D, cmap=cmap, vmin=-0.5, vmax=k + 0.5, shading="auto", rasterized=True)
        for a, b in chords:
            a, b = a * [-sx, 1], b * [-sx, 1]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.1, ls=(0, (4, 2)))
    ax.plot([0, 0], [-1, 1], color=INK, lw=2.6)
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="none", ec=INK, lw=1))


def draw_hinge(ax):
    ax.add_patch(plt.Rectangle((-1, -1), 1, 2, fc=L_SH[0], ec=INK, lw=1))
    ax.add_patch(plt.Rectangle((0, -1), 1, 2, fc=R_SH[0], ec=INK, lw=1))
    ax.plot([0, 0], [-1, 1], color=INK, lw=2.6)


def draw_mesh(ax, n):
    t = np.linspace(-1, 1, n + 1)
    for i in range(n):
        for j in range(n):
            x0, x1, y0, y1 = t[i], t[i + 1], t[j], t[j + 1]
            c = ((x0 + x1) / 2, (y0 + y1) / 2)
            tris = [[(x0, y0), (x1, y0), c], [(x1, y0), (x1, y1), c], [(x1, y1), (x0, y1), c], [(x0, y1), (x0, y0), c]]
            for m, tri in enumerate(tris):
                base = L_SH if c[0] < 0 else R_SH
                ax.add_patch(plt.Polygon(tri, fc=base[m % 2], ec=INK, lw=0.6))
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="none", ec=INK, lw=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ns = (2, 4, 6)
    rows = [("1. Simple hinge", "O(1)", lambda n: 1),
            ("2. n-flaps", "O(n)", lambda n: n + 1),
            ("3. n-mesh", "O(n²)", lambda n: 4 * n * n + 2 * n * (n - 1))]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 11))
    for r, (name, order, joints) in enumerate(rows):
        for c, n in enumerate(ns):
            ax = axes[r, c]
            if r == 0:
                draw_hinge(ax)
            elif r == 1:
                draw_flaps(ax, rng, n)
            else:
                draw_mesh(ax, n)
            ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_aspect("equal"); ax.axis("off")
            ax.set_title(f"n = {n}:  {joints(n)} hinge{'s' if joints(n) > 1 else ''}", color=INK, fontsize=11)
        axes[r, 0].text(-1.32, 0, f"{name}\nhinges {order}", rotation=90, ha="center", va="center", color=INK,
                        fontsize=12, fontweight="bold")
    fig.text(0.5, 0.012, "thick line: the centre crease (the half fold). Dashed: flap creases. "
             "n-mesh: every triangle edge inside the sheet is a hinge.", ha="center", color=INK2, fontsize=10)
    fig.tight_layout(rect=(0.04, 0.025, 1, 1)); fig.savefig(a.out, dpi=130, facecolor="white"); print("wrote", a.out)


if __name__ == "__main__":
    main()
