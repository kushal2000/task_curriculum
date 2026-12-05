"""Train vs test along the v14 -> v18 lineage. x = env steps (786,432 per epoch on 4 GPUs; v14b -> v14bR is one
epoch count, the v18 arms continue from v14bR ep4000). Left: rigid-body cloth success on each branch's own locked design
set (training criterion). Right: VBD handkerchief success (1 cm, held). Pinned yaw-90 start, sampled actions."""
import json, glob, os, re
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/share/portal/kk837/task_curriculum_nov25/outputs/controlled_evals"
SPE = 786432; BASE = 4000
STEP_EP = int(os.environ.get("STEP_EP", "0"))   # >0: keep only checkpoints at multiples of this epoch
MAX_EP = int(os.environ.get("MAX_EP", "0"))   # >0: drop v18 checkpoints after this epoch (truncated view)
SMOOTH = int(os.environ.get("SMOOTH", "0"))   # >0: right panel = rolling mean over checkpoints within +-SMOOTH epochs
ARMS = [("simple", "Single hinge (box2)", "#8a8f98", "D"), ("2vertical", "Strips", "#e07b39", "s"),
        ("2flaps", "Ours: random flaps", "#2a5db0", "o")]
if os.environ.get("NO_STRIPS"): ARMS = [a for a in ARMS if a[0] != "2vertical"]
if os.environ.get("OURS_BOTH"):   # both multi-hinge arms are "ours"; box2 is the baseline
    ARMS = [("simple", "Single hinge (box2)", "#8a8f98", "D"), ("2vertical", "Ours: random strips", "#6fa8dc", "s"),
            ("2flaps", "Ours: random flaps", "#1f4e9c", "o")]
PAPER = bool(os.environ.get("PAPER"))
if os.environ.get("FIG4_STYLE"):   # bold words in titles in the same sans font as the rest
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.bf": "Nimbus Sans:bold"})
if PAPER: ARMS = [(a, {"simple": "Single hinge", "2vertical": "Strips", "2flaps": "Ours"}[a], c, m) for a, _, c, m in ARMS]
if os.environ.get("FIG4_STYLE"):   # match the paper's Fig. 4: its names and bar colours (blue ours, orange single hinge)
    ARMS = [(a, {"simple": "Rigid2Deform (Single Hinge)", "2vertical": "Strips", "2flaps": "Rigid2Deform (Ours)"}[a],
             {"simple": "#F0913A", "2vertical": "#6fa8dc", "2flaps": "#3F78D1"}[a], m) for a, _, _, m in ARMS]
if os.environ.get("ONLY"): ARMS = [a for a in ARMS if a[0] in os.environ["ONLY"].split(",")]   # e.g. ONLY=simple,2vertical
def steps(name):
    m = re.match(r"(v14b|v14bR|v18_\w+?)_ep(\d+)$", name); src, ep = m.group(1), int(m.group(2))
    return (ep if src.startswith("v14") else BASE + ep) * SPE / 1e9
VBD_TOL = float(os.environ.get("VBD_TOL", "0.02"))   # [m] VBD success threshold for the plot
def rate(f):
    r = json.load(open(f))
    if "surface" in r and r["surface"].get("best_layered_dist") and abs(VBD_TOL - 0.01) > 1e-9:   # 1 cm: the eval's own held-fold success   # VBD: best layered Hausdorff distance over the episode
        # at 1 cm this count equals the eval's own fold_held exactly (checked 2026-12-03 on all 20 files)
        return sum(d is not None and d < VBD_TOL for d in r["surface"]["best_layered_dist"]), r["num_envs"]
    return r["termination_reasons"]["fold_held"], r["num_envs"]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def series(files, arm):
    pts = []; seen = set()
    for f in files:
        n = os.path.basename(f).split("__")[0]
        if n.startswith("v18_") and not n.startswith(f"v18_{arm}_"): continue
        if not (n.startswith("v14") or n.startswith("v18_")): continue
        if STEP_EP and int(n.split("_ep")[1]) % STEP_EP: continue   # thinned grid
        if MAX_EP and n.startswith("v18_") and int(n.split("_ep")[1]) > MAX_EP: continue   # truncated view
        k, N = rate(f); x = steps(n)
        if x in seen: continue   # same checkpoint evaluated twice (traintest listed first): keep the first
        seen.add(x); pts.append((x, k, N))
    return sorted(pts)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "DejaVu Sans"], "font.size": 7 if PAPER else 9})
fig, axes = plt.subplots(1, 2, figsize=((float(os.environ.get("FIGW", 3.55)), float(os.environ.get("FIGH", 1.9))) if PAPER else (7.0, 2.6)), sharey=True)
CLOTH = os.environ.get("VBD_CLOTH", "handkerchief")   # handkerchief | default
if os.environ.get("VBD_SET"):   # 100-episode sets (2026-12-03): fixed3it_n100 (fixed coupler relaxation) | aitken3it_n100 (Aitken), 3 iterations
    vbd = glob.glob(f"{R}/eval_pinned_{CLOTH}_{os.environ['VBD_SET']}_yaw90/*.json")
else:                                              # the 20-episode Aitken evals
    vbd = glob.glob(f"{R}/eval_pinned_handkerchief_traintest_yaw90/*.json") + glob.glob(f"{R}/eval_pinned_handkerchief_v18_yaw90/*.json") \
          + glob.glob(f"{R}/eval_pinned_handkerchief_report400_yaw90/v14bR_ep4000__n20__s1.json")
for ax, title, getfiles in [(axes[0], "Train: rigid-body cloth (own family, 2 cm)", lambda a: glob.glob(f"{R}/traintest/rigid_{a}/*.json")),
                            (axes[1], f"Test: VBD {CLOTH.replace('default', 'default cloth')} ({VBD_TOL*100:g} cm)", lambda a: vbd)]:
    for a, label, col, m in ARMS:
        pts = series(getfiles(a), a)
        if not pts: continue
        x = np.array([p[0] for p in pts]); y = np.array([k / n for _, k, n in pts])
        if SMOOTH and ax is axes[1]:
            # rolling mean: pool the episodes of every checkpoint within +-SMOOTH epochs (same arm), Wilson CI on the pool
            W = SMOOTH * SPE / 1e9
            pool = [(sum(k for xx, k, n in pts if abs(xx - x0) <= W + 1e-9), sum(n for xx, k, n in pts if abs(xx - x0) <= W + 1e-9)) for x0 in x]
            ys = np.array([k / n for k, n in pool]); ci = np.array([wilson(k, n) for k, n in pool])
            ax.scatter(x, y, color=col, s=9, alpha=0.35, lw=0, zorder=2)          # raw checkpoints, faint
            ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
            ax.plot(x, ys, color=col, lw=1.8, label=label, zorder=3)
            continue
        ci = np.array([wilson(k, n) for _, k, n in pts])
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.plot(x, y, color=col, marker=m, ms=3 if PAPER else 4.5, lw=1.3 if PAPER else 1.8, label=label, markeredgecolor="white", markeredgewidth=0.8)
    if PAPER: title = "Train: rigid-body cloth" if ax is axes[0] else "Test: VBD cloth"
    if os.environ.get("FIG4_STYLE"):
        title = "$\\bf{Train}$: Rigid-Body\nApproximation" if ax is axes[0] else "$\\bf{Test}$: VBD Deformable\nSimulation"
    ax.set_title(title, fontsize=7.5 if PAPER else 9.5); ax.set_xlabel("Env. steps (B)" if PAPER else "Environment steps (billions)", labelpad=1 if PAPER else 4)
    ax.set_ylim(-0.02, 1.0); ax.set_xlim(0, (BASE + MAX_EP) * SPE / 1e9 + 0.2 if MAX_EP else 7.4)
    ax.grid(False)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]: ax.spines[s].set_color("#999999")
for ax in axes:
    ax.set_ylabel("Fold success"); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.tick_params(axis="y", labelleft=True)
h, l = axes[1].get_legend_handles_labels()
if os.environ.get("FIG4_STYLE"):   # one legend under both panels, as in Fig. 4
    from matplotlib.patches import Patch   # square colour swatches, as in Fig. 4's legend
    sw = [Patch(facecolor=hh.get_color(), edgecolor="none") for hh in h[::-1]]
    fig.legend(sw, l[::-1], frameon=False, loc="lower center", ncol=2, fontsize=7, handlelength=1.0, handleheight=1.0,
               handletextpad=0.5, columnspacing=1.5, borderpad=0.05, bbox_to_anchor=(0.5, 0.0))
    axes[1].set_ylabel(""); axes[1].tick_params(axis="y", labelleft=False)   # shared y axis: label it once
    for ax in axes: ax.set_xlim(0, 5); ax.set_xticks(range(6)); ax.set_yticks([0, .25, .5, .75, 1])
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.115, 1, 1))   # room for the legend below the x labels
    for ax in axes:   # axis ends on a tick (0..5), so the centred title and x label sit over a symmetric scale
        ax.set_xlim(0, 5); ax.set_xticks(range(6)); ax.set_title(ax.get_title(), fontsize=7.5, y=1.0, va="bottom")
    x0, x1 = axes[0].get_position().x0, axes[1].get_position().x1
    fig.legends[0].set_bbox_to_anchor(((x0 + x1) / 2, 0.0), transform=fig.transFigure)   # centre under the plot boxes
else:
    axes[1].legend(h[::-1], l[::-1], frameon=False, loc="upper left", fontsize=6.5 if PAPER else 7.5)
    fig.tight_layout(pad=0.3 if PAPER else 1.08)
out = "/share/portal/kk837/task_curriculum_nov25/outputs/plots/traintest_v14_v18" + ("_box2_vs_ours" if os.environ.get("NO_STRIPS") else "") + ("_" + os.environ["ONLY"].replace(",", "_") if os.environ.get("ONLY") else "") + ("_" + os.environ["VBD_SET"] if os.environ.get("VBD_SET") else "") + ("_" + CLOTH if CLOTH != "handkerchief" else "") + (f"_smooth{SMOOTH}" if SMOOTH else "") + ("_oursboth" if os.environ.get("OURS_BOTH") else "") + (f"_to{MAX_EP}" if MAX_EP else "") + (f"_every{STEP_EP}" if STEP_EP else "")
out = os.environ.get("OUT", out)
for ext in ["png", "pdf"]: fig.savefig(f"{out}.{ext}", dpi=250)
print("saved", out)
