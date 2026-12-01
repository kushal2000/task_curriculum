"""probe1 as a picture: each (phi, d) cell draws its design, tinted by v18's success @1 cm there (grey = not run yet)."""
import glob, json, os, re
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
phis = [0, 15, 30, 45, 60, 75, 90]; ds = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
succ, n = {}, {}
for f in glob.glob("outputs/realworld_repro/hyp/probe1_phi*/eval__*.json"):
    d = json.load(open(f)); des = np.array(d["env_params"]["design"]); b = np.array(d["surface"]["best_layered_dist"]) * 1000
    for dn in set(des):
        succ[dn] = 100 * (b[des == dn] <= 10).mean(); n[dn] = int((des == dn).sum())
cm = plt.get_cmap("RdYlGn")
fig, axs = plt.subplots(len(phis), len(ds), figsize=(15, 15.5))
for i, ph in enumerate(phis[::-1]):
    for j, dv in enumerate(ds):
        ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        name = f"probe1_p{ph:02d}_d{'m' if dv < 0 else 'p'}{int(round(abs(dv) * 100)):03d}-top-both"
        path = f"isaacsimenvs/tasks/cloth/config/designs/probe1/{name}.yaml"
        if not os.path.exists(path):
            ax.axis("off"); ax.set_title("sliver: not built", fontsize=8, color="gray"); continue
        s = succ.get(name)
        ax.set_facecolor(cm(s / 100) if s is not None else (0.85, 0.85, 0.85))
        y = yaml.safe_load(open(path))
        for nm, P in y["plates"].items():
            P = np.array(P); ax.fill(P[:, 0], P[:, 1], color=("#6baed6" if nm.startswith("r") else "#fdae6b"), ec="k", lw=0.6, alpha=0.9)
        ax.plot([0, 0], [-1, 1], "k", lw=2.2)
        for sm in (y.get("seams") or []):
            ax.plot([sm[2][0], sm[3][0]], [sm[2][1], sm[3][1]], color="k", ls=":", lw=1.2)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
        ax.text(0, -1.2, (f"{s:.0f}%" if s is not None else "pending"), ha="center", va="bottom", fontsize=12, weight="bold")
        if i == len(phis) - 1: ax.set_xlabel(f"d = {dv:+.2f}", fontsize=11)
        if j == 0: ax.set_ylabel(f"phi = {ph} deg", fontsize=11)
fig.suptitle("probe1: centre crease + ONE extra line -- v18 random flaps success @1 cm (50 episodes), rw1 denim 23x23 cm, pinned 90 deg\n"
             "phi: line angle (0 = parallel to the centre fold, 90 = perpendicular). Blue = folding half (under the palm), orange = root half. "
             "Background: red 0% -> green 100%", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig("outputs/realworld_repro/probe1_grid.png", dpi=85); print("wrote outputs/realworld_repro/probe1_grid.png", len(succ), "cells")
