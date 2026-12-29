"""Tables and pictures of a physics_probe.py result folder.

    .venv_isaacsim/bin/python experiments/dec23_hinge_bounce/analyse.py <result dir> [--pics]

Per phase one row per env into <dir>/metrics.json; printed: each metric's median over the envs sharing one value
of one parameter (the other parameters pooled), and the worst envs. --pics: <dir>/pics/<phase>_env<i>.png, the sheet
(side view along the crease, and from above) with the hand's surface points at 8 moments.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--pics", action="store_true")
ap.add_argument("--pic_envs", type=int, nargs="*", default=None)
ap.add_argument("--phases", nargs="*", default=None)
args = ap.parse_args()
root = Path(args.dir)
meta = json.loads((root / "meta.json").read_text())
grid = meta["grid"]
n = len(grid)
mov, stat = np.array(meta["moving_idx"]), np.array(meta["stationary_idx"])
mh = np.array(meta["moving_hinge"])
dt = meta["sim_dt"] * meta["decimation"]
L, PH, top = meta["half_side"], meta["shell"], meta["table_top"]
keys = ["mass_scale", "S", "tau", "JI"] if "S" in grid[0] else [k for k in grid[0] if k != "pic"]
P = {k: np.array([g[k] for g in grid]) for k in keys}


def metrics(name, ph):
    z = np.load(root / f"{name}.npz")
    marks = json.loads(str(z["marks"]))
    hinge, pts, dead = z["hinge"], z["points"], z["dead"]
    T = len(hinge)
    ang = hinge[:, :, mh]                                   # (T, n, moving hinges) deg
    statc = pts[:, :, stat].mean(2)                         # (T, n, 3)
    lowest = pts[..., 2].min(2)                             # (T, n) the sheet's lowest grid point
    speed = np.r_[np.zeros((1, n)), np.linalg.norm(np.diff(pts, axis=0), axis=-1).max(2) / dt]   # fastest grid point
    out = dict(nonfinite=(~np.isfinite(hinge).all((0, 2)) | dead.any(0)).astype(float))
    if ph["test"] == "release":
        t0 = marks["release"]
        a = ang[t0:].mean(2)                                # (t, n)
        a0 = ph["angle"]
        opened = a < 10.0
        out["opens"] = opened.any(0).astype(float)
        out["t_open_s"] = np.where(opened.any(0), opened.argmax(0) * dt, np.nan)
        out["angle_1s"] = a[60]
        out["angle_end"] = a[-1]
        out["closes"] = (a[-1] > 170.0).astype(float)
        out["angle_min"] = a.min(0)                         # below 0: the half swung through flat and bent the sheet the other way
        out["peak_hinge_dps"] = np.degrees(z["peak_dof_vel"][t0:].max(0))
        out["peak_pt_mps"] = speed[t0:].max(0)
        # rebound: after the first landing (below 10 deg), how far the half comes up again
        reb = np.zeros(n)
        for e in range(n):
            if opened[:, e].any():
                reb[e] = a[opened[:, e].argmax():, e].max() - 10.0
        out["rebound_deg"] = np.clip(reb, 0, None)
        # swings: sign changes of the mean hinge speed after the release (an undamped hinge keeps swinging)
        v = z["hinge_vel"][t0:][:, :, mh].mean(2)
        moving_ = np.abs(v) > 0.2
        sgn = np.sign(v) * moving_
        out["swings"] = np.array([np.count_nonzero(np.diff(s[s != 0])) for s in sgn.T]).astype(float)
        out["settle_s"] = np.array([(np.nonzero(np.abs(np.degrees(v[:, e])) > 20.0)[0].max() + 1) * dt if (np.abs(np.degrees(v[:, e])) > 20.0).any() else 0.0 for e in range(n)])
        out["hop_mm"] = 1e3 * (lowest[t0:].max(0) - lowest[t0])
        out["slide_mm"] = 1e3 * np.linalg.norm(statc[-1, :, :2] - statc[t0, :, :2], axis=-1)
        out["pieces_apart_deg"] = np.abs(ang[t0:, :, 0] - ang[t0:, :, -1]).max(0)
        sz = pts[..., 2][:, :, stat]
        out["stat_lift_mm"] = 1e3 * (sz[t0:].max((0, 2)) - sz[t0].max(1))
    else:
        f = z["force"]                                      # (T, n, 5 digits, [moving, stationary])
        pd_ = z["pad_dist"]                                 # (T, n, 5, [to the moving plane, to the stationary plane])
        a, b, c, o_, e_ = marks["free"], marks["push"], marks["hold"], marks["open"], marks["after"]
        d = marks.get("lift", o_)                       # the end of the hold on the table
        own = np.stack([f[..., :4, 0].sum(-1), f[..., 4, 1 if ph["test"] == "press" else 0]], -1)     # fingers on the moving half, the thumb on its half
        pen = PH - np.concatenate([pd_[..., :4, 0], pd_[..., 4:, 1 if ph["test"] == "press" else 0]], -1)   # (T, n, 5) [m] into the shell
        pen = np.where(np.concatenate([f[..., :4, 0], f[..., 4:, 1 if ph["test"] == "press" else 0]], -1) > 0.01, pen, 0.0)
        out["force_contact_N"] = own[b - 5:b].sum(-1).mean(0)
        out["force_hold_N"] = own[d - 30:d].sum(-1).mean(0)
        out["force_peak_N"] = own[b:d].sum(-1).max(0)
        out["fingers_hold"] = (f[d - 30:d, :, :4, 0] > 0.1).mean(0).sum(-1)
        out["pen_hold_mm"] = 1e3 * pen[d - 30:d].max(-1).mean(0)
        out["pen_peak_mm"] = 1e3 * pen[b:d].max((0, 2))
        out["slab_depth_mm"] = 1e3 * z["slab_depth"][a:d].max(0)
        if "shell_pen" in z:
            out["shell_pen_hold_mm"] = 1e3 * z["shell_pen"][d - 30:d].mean(0)      # PhysX's own: the deepest finger link inside a plate's contact shell
            out["shell_pen_peak_mm"] = 1e3 * z["shell_pen"][a:d].max(0)
        out["sheet_sink_mm"] = 1e3 * (lowest[a] - lowest[a:d].min(0))
        out["peak_pt_mps"] = speed[a:].max(0)
        out["peak_hinge_dps"] = np.degrees(z["peak_dof_vel"][a:].max(0))
        out["slide_hold_mm"] = 1e3 * np.linalg.norm(statc[d, :, :2] - statc[a, :, :2], axis=-1)
        out["slide_end_mm"] = 1e3 * np.linalg.norm(statc[-1, :, :2] - statc[a, :, :2], axis=-1)
        out["hop_mm"] = 1e3 * (lowest[a:].max(0) - lowest[a])
        m_ang = ang.mean(2)
        out["angle_free"] = m_ang[b]
        out["angle_hold"] = m_ang[d]
        out["angle_max"] = m_ang[a:].max(0)
        out["angle_end"] = m_ang[-1]
        out["kick_deg"] = np.abs(hinge[a:d] - hinge[a]).max((0, 2))        # any hinge, while the hand is on the sheet
        if "lift" in marks:
            mz = pts[..., 2][:, :, mov].mean(2)
            cz = pts[..., 2].mean(2)
            out["lifted_mm"] = 1e3 * (mz[o_] - mz[d])                         # how far the pinched half went up with the hand
            out["drop_mps"] = speed[o_:].max(0)
            tmin = cz[o_:].argmin(0) + o_
            out["drop_rebound_mm"] = 1e3 * np.array([cz[tmin[e]:, e].max() - cz[tmin[e], e] for e in range(n)])
            out["slide_lift_mm"] = 1e3 * np.linalg.norm(statc[-1, :, :2] - statc[d, :, :2], axis=-1)
        out["joint_err_hold"] = z["joint_err"][d - 30:d].mean(0)
        # flew: a grid point faster than 1.5 m/s, or the sheet 5 cm from where it was, or 2 cm up
        out["flew"] = ((out["peak_pt_mps"] > 1.5) | (out["slide_end_mm"] > 50) | (out["hop_mm"] > 20)).astype(float)
    return out, z, marks


def table(name, m):
    print(f"\n=== {name}  ({n} envs; median over the envs with that value, the other parameters pooled)")
    cols = [k for k in m]
    for k in keys:
        vals = np.unique(P[k])
        if len(vals) < 2:
            continue
        print(f"  by {k}")
        print("    " + f"{'value':>9}" + "".join(f"{c[:13]:>14}" for c in cols))
        for v in vals:
            s = P[k] == v
            row = "".join(f"{np.nanmedian(m[c][s]) if np.isfinite(m[c][s]).any() else float('nan'):>14.3g}" if c not in ("opens", "closes", "nonfinite", "flew") else f"{np.mean(m[c][s]):>14.2f}" for c in cols)
            print("    " + f"{v:>9.3g}" + row)


def pictures(name, ph, z, marks, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts, hand, hinge = z["points"], z["hand"], z["hinge"]
    pic_envs = meta["pic_envs"]
    T = len(pts)
    if ph["test"] == "release":
        t0 = marks["release"]
        frames = [t0, t0 + 4, t0 + 8, t0 + 12, t0 + 18, t0 + 26, t0 + 40, t0 + 60, t0 + 100, T - 1]
    else:
        frames = [marks["close"], marks["free"], marks["push"], marks["hold"], marks.get("lift", marks["open"]) - 1] + ([marks["open"] - 1] if "lift" in marks else []) + [marks["after"], marks["after"] + 6, marks["after"] + 20, T - 1]
    dirs = [(0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0)]
    mx, my = dirs[ph["direction"]]
    (root / "pics").mkdir(exist_ok=True)
    for e in envs:
        k = pic_envs.index(e) if e in pic_envs else None
        fig, axes = plt.subplots(2, len(frames), figsize=(2.6 * len(frames), 5.4))
        for j, t in enumerate(frames):
            p, h = pts[t, e], (hand[t, k] if k is not None else np.zeros((0, 3)))
            is_pad = np.array(meta.get("hand_is_pad") or [False] * len(h), bool) if len(h) else np.zeros(0, bool)
            for row, (ax, proj) in enumerate(zip(axes[:, j], ("side", "top"))):
                def uv(x):
                    a_ = x[:, 0] * mx + x[:, 1] * my
                    b_ = -x[:, 0] * my + x[:, 1] * mx
                    return (a_, x[:, 2] - top) if proj == "side" else (a_, b_)
                near = (np.abs(h[:, 0]) < 0.2) & (np.abs(h[:, 1]) < 0.2) & (h[:, 2] - top < 0.16)
                ax.scatter(*uv(h[near & ~is_pad]), s=1, c="0.6", linewidths=0)
                ax.scatter(*uv(h[near & is_pad]), s=2, c="k", linewidths=0)
                ax.scatter(*uv(p[stat]), s=7, c="tab:blue", linewidths=0)
                ax.scatter(*uv(p[mov]), s=7, c="tab:red", linewidths=0)
                if proj == "side":
                    ax.axhline(0.0, color="k", lw=0.8)
                    ax.axhline(2 * PH, color="k", lw=0.3, ls=":")
                    ax.set_ylim(-0.02, 0.15)
                    ax.set_title(f"t={(t - frames[0]) * dt:.2f}s  {np.mean(hinge[t, e, mh]):.0f} deg", fontsize=8)
                else:
                    ax.set_ylim(-0.12, 0.12)
                ax.set_xlim(-0.13, 0.13)
                ax.set_aspect("equal")
                ax.tick_params(labelsize=5)
        g = grid[e]
        fig.suptitle(f"{name}  env {e}: " + ", ".join(f"{k_} {v:g}" for k_, v in g.items() if k_ != "pic") + f"   (side view: red = moving half, blue = stationary, dotted = sheet top; {1 / meta['sim_dt']:.0f} Hz)", fontsize=9)
        fig.tight_layout()
        fig.savefig(root / "pics" / f"{name}_env{e:03d}.png", dpi=80)
        plt.close(fig)


all_m = {}
for name, ph in meta["phases"].items():
    if args.phases and name not in args.phases:
        continue
    m, z, marks = metrics(name, ph)
    all_m[name] = {k: v.tolist() for k, v in m.items()}
    table(name, m)
    if args.pics:
        pictures(name, ph, z, marks, args.pic_envs if args.pic_envs is not None else meta["pic_envs"])
(root / "metrics.json").write_text(json.dumps(dict(grid=grid, metrics=all_m)))
