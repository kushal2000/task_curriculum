"""The design curriculum's re-sampling step: per-geometry success of the stage that just ended -> the probabilities
with which the next stage's envs draw their (design, sheet) (fold_pool.geometry_weights).

    python experiments/dec02_overnight_families/make_weights.py --stats <run>/design_stats/stage_S --out <run>/weights_stage_S+1.npy \
        --summary <run>/curriculum_stage_S.json [--prior <earlier stages' stats dirs ...>]

A geometry index g is (family = g % 7, slot = g // 7): slot = sheet x 20 + design (box2's one design repeats).
Success = finished fold-in-place episodes on the env's OWN design that folded (mdp/goal_random.py::_design_stats).
Estimate per geometry: its own episodes, shrunk toward the mean of its design (over sheets) and of its family x sheet
length class (20 pseudo-episodes), so a pair with few episodes -- or none, if it was not drawn -- is still placed.
Weight: Success Guided Sampling's kernel at target 0.5, temperature 2 -- sqrt(p (1 - p)) ^ (1/2) -- so pairs near
50% are drawn most, mastered ones less, and unsolved ones least; then 20% of the probability is spread evenly over all
geometries, so nothing is ever dropped and an unsolved family keeps being measured. Any failure here writes UNIFORM
weights: the training must go on.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

FAMILIES = ["box2", "twocuts", "cornerflaps", "strips4", "strips8", "cpvert", "cpdiag"]
N_VAR, N_SHEETS = 20, 200
K = len(FAMILIES) * N_SHEETS * N_VAR
EPS, TARGET, TEMP, FLOOR, PSEUDO = 1.0e-4, 0.5, 2.0, 0.2, 20.0


def load(dirs):
    eps, succ, envs = np.zeros(K), np.zeros(K), np.zeros(K)
    files = [f for d in dirs for f in sorted(glob.glob(os.path.join(d, "rank*.npz"))) if not f.endswith(".tmp.npz")]
    for f in files:
        z = np.load(f)
        g, c = z["geometry"].astype(np.int64), z["counts"]
        np.add.at(eps, g, c[:, 0]); np.add.at(succ, g, c[:, 1]); np.add.at(envs, g, 1.0)
    return eps, succ, envs, files


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--prior", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None)
    a = p.parse_args()
    g = np.arange(K)
    fam, slot = g % len(FAMILIES), g // len(FAMILIES)
    design, sheet = slot % N_VAR, slot // N_VAR
    design = np.where(fam == 0, 0, design)                       # box2: one design
    sheets = np.asarray(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sheets_200.json"))))
    long_sheet = (sheets[sheet, 0] >= 0.175).astype(np.int64)    # the SGS groups' length split
    eps, succ, envs, files = load([a.stats])
    if not files or eps.sum() < 1000:
        raise RuntimeError(f"{a.stats}: {len(files)} stats files, {eps.sum():.0f} own-fold episodes -- not enough")
    if a.prior:                                                   # older stages count half
        e0, s0, _n0, _f0 = load(a.prior)
        eps_all, succ_all = eps + 0.5 * e0, succ + 0.5 * s0
    else:
        eps_all, succ_all = eps, succ

    def mean_by(key):
        k = np.unique(key, return_inverse=True)[1]
        e, s = np.bincount(k, eps_all), np.bincount(k, succ_all)
        return (s / np.maximum(e, 1.0))[k], e[k]

    p_fam, _ = mean_by(fam)
    p_des, e_des = mean_by(fam * 1000 + design)
    p_len, e_len = mean_by(fam * 10 + long_sheet)
    w_des, w_len = np.minimum(e_des, 200.0), np.minimum(e_len, 200.0)
    prior = np.where(w_des + w_len > 0, (w_des * p_des + w_len * p_len) / np.maximum(w_des + w_len, 1e-9), p_fam)
    p_hat = (succ_all + PSEUDO * prior) / (eps_all + PSEUDO)
    kern = ((p_hat + EPS) ** TARGET * (1.0 - p_hat + EPS) ** (1.0 - TARGET)) ** (1.0 / TEMP)
    w = (1.0 - FLOOR) * kern / kern.sum() + FLOOR / K
    np.save(a.out, w)
    rows = []
    print(f"[curriculum] {a.stats}: {len(files)} files, {int(eps.sum())} own-design fold episodes, {int((envs > 0).sum())} of {K} "
          f"geometries had an env")
    print(f"{'family':<12s} {'episodes':>9s} {'success':>8s} {'envs now':>9s} {'envs next':>10s}   best / worst design (success)")
    for i, name in enumerate(FAMILIES):
        m = fam == i
        e, s = eps[m].sum(), succ[m].sum()
        d_e = np.bincount(design[m], eps[m], minlength=N_VAR); d_s = np.bincount(design[m], succ[m], minlength=N_VAR)
        d_p = np.where(d_e > 0, d_s / np.maximum(d_e, 1), np.nan)
        best, worst = (int(np.nanargmax(d_p)), int(np.nanargmin(d_p))) if np.isfinite(d_p).any() else (0, 0)
        row = {"family": name, "episodes": int(e), "success": float(s / max(e, 1)), "share_now": float(envs[m].sum() / max(envs.sum(), 1)),
               "share_next": float(w[m].sum()), "success_short_sheets": float(succ[m & (long_sheet == 0)].sum() / max(eps[m & (long_sheet == 0)].sum(), 1)),
               "success_long_sheets": float(succ[m & (long_sheet == 1)].sum() / max(eps[m & (long_sheet == 1)].sum(), 1)),
               "design_success": [None if not np.isfinite(x) else float(x) for x in d_p]}
        rows.append(row)
        print(f"{name:<12s} {int(e):>9d} {100 * row['success']:>7.1f}% {100 * row['share_now']:>8.1f}% {100 * row['share_next']:>9.1f}%   "
              f"#{best:02d} {100 * np.nan_to_num(d_p[best]):.0f}% / #{worst:02d} {100 * np.nan_to_num(d_p[worst]):.0f}%   "
              f"(sheets < 17.5 cm {100 * row['success_short_sheets']:.0f}%, longer {100 * row['success_long_sheets']:.0f}%)")
    if a.summary:
        json.dump({"stats": a.stats, "episodes": int(eps.sum()), "families": rows,
                   "weight_ratio_max_min": float(w.max() / w.min())}, open(a.summary, "w"), indent=1)
    return 0


if __name__ == "__main__":
    a_out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- the training must go on: uniform weights
        print(f"[curriculum] FAILED ({exc!r}): writing UNIFORM weights", flush=True)
        if a_out:
            np.save(a_out, np.full(K, 1.0 / K))
        sys.exit(0)
