"""probe1 maps over (phi, d): success @1 cm, median best error, drag, final footprint -- v18 random flaps, rw1 geometry."""
import glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
phis = [0, 15, 30, 45, 60, 75, 90]; ds = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
M = {k: np.full((len(phis), len(ds)), np.nan) for k in ("succ", "best", "drag", "area", "n")}
for f in glob.glob("outputs/realworld_repro/hyp/probe1_phi*/eval__*.json"):
    d = json.load(open(f)); des = np.array(d["env_params"]["design"]); b = np.array(d["surface"]["best_layered_dist"]) * 1000
    s = d["signature"]
    for dn in set(des):
        m = re.match(r"probe1_p(\d+)_d([mp])(\d+)", dn); ph = int(m.group(1)); dv = (-1 if m.group(2) == "m" else 1) * int(m.group(3)) / 100
        i, j = phis.index(ph), ds.index(dv); sel = des == dn
        M["succ"][i, j] = 100 * (b[sel] <= 10).mean(); M["best"][i, j] = np.median(b[sel]); M["n"][i, j] = sel.sum()
        M["drag"][i, j] = 100 * np.median(np.array(s["drag_max_m"])[sel]); M["area"][i, j] = np.median(np.array(s["area_last"])[sel])
fig, axs = plt.subplots(1, 4, figsize=(20, 5))
for ax, (k, t, cm, vr) in zip(axs, [("succ", "success @1 cm [%]", "RdYlGn", (0, 100)), ("best", "median best error [mm]", "RdYlGn_r", (0, 80)),
                                    ("drag", "median max drag [cm]", "magma_r", (0, 15)), ("area", "median final footprint (0.5 = half fold)", "coolwarm", (0.4, 1.0))]):
    im = ax.imshow(M[k], cmap=cm, vmin=vr[0], vmax=vr[1], origin="lower", aspect="auto")
    for i in range(len(phis)):
        for j in range(len(ds)):
            if np.isfinite(M[k][i, j]): ax.text(j, i, f"{M[k][i, j]:.0f}" if k != "area" else f"{M[k][i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(ds))); ax.set_xticklabels([f"{x:+.2f}" for x in ds]); ax.set_yticks(range(len(phis))); ax.set_yticklabels(phis)
    ax.set_xlabel("offset d (steep lines: + = folding half, under the palm)"); ax.set_ylabel("line angle phi [deg] (0 = parallel to centre)")
    ax.set_title(t); plt.colorbar(im, ax=ax)
fig.suptitle("probe1: centre crease + one line, v18 random flaps ep4200, rw1 denim 23x23 cm, pinned 90 deg, 50 episodes per cell (blank = sliver, not built)")
plt.tight_layout(); plt.savefig("outputs/realworld_repro/probe1_heatmap.png", dpi=100); print("wrote outputs/realworld_repro/probe1_heatmap.png")
print(np.array2string(M["succ"], precision=0, max_line_width=200))
