"""Videos of a physics_probe.py result folder: the chosen envs side by side, one mp4 per phase, in real time.

    .venv_isaacsim/bin/python experiments/dec23_hinge_bounce/video.py <result dir> --envs 0 3 5 [--labels a b c] [--phases release_175 ...]

The envs must be among the folder's picture envs (their hand points are recorded). Writes <dir>/videos/<phase>.mp4.
"""
import argparse
import json
from pathlib import Path

import imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--envs", type=int, nargs="+", required=True)
ap.add_argument("--labels", nargs="*", default=None)
ap.add_argument("--phases", nargs="*", default=None)
ap.add_argument("--every", type=int, default=2, help="one frame per this many policy steps (2: 30 fps in real time)")
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--out", default=None)
args = ap.parse_args()

root = Path(args.root)
meta = json.loads((root / "meta.json").read_text())
grid, top, L = meta["grid"], meta["table_top"], meta["half_side"]
dt = meta["sim_dt"] * meta["decimation"]
labels = args.labels or [", ".join(f"{k} {v:g}" for k, v in grid[e].items() if k in ("mass_scale", "S", "tau", "JI")) for e in args.envs]
rows = [meta["pic_envs"].index(e) for e in args.envs]
is_pad = np.array(meta["hand_is_pad"], bool)
out = Path(args.out) if args.out else root / "videos"
out.mkdir(parents=True, exist_ok=True)
DIRS = [(0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0)]
R = 1.25 * L                                     # half width of the view [m]
n = 7                                            # the sheet's points: a 7 x 7 grid
quads = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(n - 1) for j in range(n - 1)]
stat = set(meta["stationary_idx"])
quad_color = ["#4a7fb5" if all(q in stat or q % n == n // 2 for q in quad) else "#d9534f" for quad in quads]

for name, ph in meta["phases"].items():
    if args.phases and name not in args.phases:
        continue
    z = np.load(root / f"{name}.npz", allow_pickle=True)
    marks = json.loads(str(z["marks"]))
    pts, hand, hinge = z["points"], z["hand"], z["hinge"]
    mh = np.array(meta["moving_hinge"], bool)
    mx, my = DIRS[ph["direction"]]

    def turn(x):
        """World points -> (along the fold direction, along the crease, height above the table)."""
        return np.stack([x[..., 0] * mx + x[..., 1] * my, -x[..., 0] * my + x[..., 1] * mx, x[..., 2] - top], -1)

    t0 = max(0, marks["release"] - 15) if ph["test"] == "release" else 0
    frames = range(t0, len(pts), args.every)
    nc = min(args.cols, len(rows))
    nr = -(-len(rows) // nc)
    fig = plt.figure(figsize=(3.2 * nc, 3.2 * nr), dpi=100)
    axes, polys, clouds, pads, texts = [], [], [], [], []
    for j, label in enumerate(labels):
        ax = fig.add_subplot(nr, nc, j + 1, projection="3d")
        ax.set_xlim(-R, R), ax.set_ylim(-R, R), ax.set_zlim(0, 1.2 * R)
        ax.set_box_aspect((1, 1, 0.6))
        ax.view_init(elev=18, azim=-72)
        ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
        ax.set_title(label, fontsize=9, y=0.93)
        poly = Poly3DCollection([np.zeros((4, 3))] * len(quads), facecolors=quad_color, edgecolors="k", linewidths=0.3, alpha=0.9)
        ax.add_collection3d(poly)
        clouds.append(ax.plot([], [], [], ".", ms=1.0, color="0.55")[0])
        pads.append(ax.plot([], [], [], ".", ms=2.0, color="k")[0])
        texts.append(ax.text2D(0.2, 0.12, "", transform=ax.transAxes, fontsize=8))
        axes.append(ax), polys.append(poly)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.97, wspace=0, hspace=0)
    with imageio.get_writer(out / f"{name}.mp4", fps=round(1 / (dt * args.every)), codec="libx264", quality=6, macro_block_size=2) as writer:
        for t in frames:
            for j, (e, k) in enumerate(zip(args.envs, rows)):
                p = turn(pts[t, e])
                polys[j].set_verts([p[list(q)] for q in quads])
                h = turn(hand[t, k])
                near = (np.abs(h[:, 0]) < R) & (np.abs(h[:, 1]) < R) & (h[:, 2] < 1.2 * R)
                for line, m in ((clouds[j], near & ~is_pad), (pads[j], near & is_pad)):
                    line.set_data(h[m, 0], h[m, 1])
                    line.set_3d_properties(h[m, 2])
                texts[j].set_text(f"t = {(t - t0) * dt:4.2f} s   fold {np.mean(hinge[t, e, mh]):4.0f} deg")
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    print(out / f"{name}.mp4")
