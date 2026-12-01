"""Collaborator figure: the 9 curated subproblems, one representative design each (+ 3 small variants), with v18
random flaps' success @1 cm on the denim-sized cloth (23 x 23 cm, 0.19 kg/m^2, pinned 90 deg) on top."""
import json
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
SUBS = [("s0_hinge", "S0  Simple hinge", "the centre fold\nonly"),
        ("s1_outerflaps", "S1  Outer flaps", "a crease per half\nbetween outer edges"),
        ("s2_strip", "S2  Strip beside the fold", "a strip of the folding half\nnext to the fold"),
        ("s3_tpiece", "S3  T-piece", "line from the fold into the folding half;\npiece cut from the fold"),
        ("s4_crosscut", "S4  Diagonal through the fold", "crossing line;\none folding-half piece cut free"),
        ("s5_diagend", "S5  Diagonal from a fold end", "big triangle touching the fold\nonly at its end"),
        ("s6_corners", "S6  Fold-end corners", "both corners at the fold cut off,\nheld by short creases"),
        ("s7_twotees", "S7  Two T-lines", "top and bottom pieces cut from the fold,\nhinged to the middle piece"),
        ("s8_cutstrips", "S8  Cut strips", "3 strips cut from each other,\neach hinged to the root")]
res = json.load(open("outputs/realworld_repro/curated_baseline_v18_denim.json"))
cm = plt.get_cmap("RdYlGn")
fig = plt.figure(figsize=(15, 17))
gs = GridSpec(3, 3, figure=fig, hspace=0.32, wspace=0.12)
def draw(ax, path, big=True):
    y = yaml.safe_load(open(path))
    cols = {"r0": "#6baed6", "r1": "#9e9ac8", "r2": "#74c476"}
    for nm, P in y["plates"].items():
        P = np.array(P); ax.fill(P[:, 0], P[:, 1], color=("#fdae6b" if nm.startswith("l") else cols.get(nm, "#6baed6")), ec="k", lw=0.6)
    for c, (par, a, b) in y["hinges"].items():
        ax.plot([a[0], b[0]], [a[1], b[1]], "k", lw=2.4 if big else 1.2)
    for s in (y.get("seams") or []):
        ax.plot([s[2][0], s[3][0]], [s[2][1], s[3][1]], color="red", lw=4 if big else 2)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for k, (sub, title, desc) in enumerate(SUBS):
    cell = gs[k // 3, k % 3].subgridspec(2, 3, height_ratios=[3, 1], hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(cell[0, :])
    draw(ax, f"isaacsimenvs/tasks/cloth/config/designs/curated_{sub}_500_locked/curated_{sub}_500_locked_0000-top-both.yaml")
    s, n = res[sub]
    ax.set_title(f"{title}\n{desc}", fontsize=11)
    ax.text(0.5, 1.0, f"v18: {s:.0f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=0)
    ax.add_patch(plt.Rectangle((-1.05, 0.78), 0.86, 0.27, color=cm(s / 100), zorder=5))
    ax.text(-0.62, 0.915, f"v18 {s:.0f}%", ha="center", va="center", fontsize=14, weight="bold", zorder=6)
    for j, i in enumerate([83, 166, 249]):
        draw(fig.add_subplot(cell[1, j]), f"isaacsimenvs/tasks/cloth/config/designs/curated_{sub}_500_locked/curated_{sub}_500_locked_{i:04d}-top-both.yaml", big=False)
fig.suptitle("Curated rigid-plate approximations: 9 subproblems x 500 locked designs (4500 problems; design i of every subproblem on the same sheet i)\n"
             "Orange = root half, blue / purple / green = pieces of the folding half (the half under the palm). Black = hinge, RED = cut (no joint).\n"
             "Top-left box: current policy (v18 random flaps) success @1 cm on a denim-sized sheet (23 x 23 cm, 0.19 kg/m2, bending length 20 mm, pinned 90 deg; "
             "6 designs x 8 episodes per subproblem)", fontsize=12)
plt.savefig("outputs/realworld_repro/curated_9_subproblems_v18.png", dpi=90, bbox_inches="tight"); print("ok")
