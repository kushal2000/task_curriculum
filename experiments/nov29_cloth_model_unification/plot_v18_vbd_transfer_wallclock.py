"""VBD handkerchief fold success vs total wall-clock training time (4x RTX 6000 Ada), counted from the start of
cloth training (v14b, from the rigid-object play prior; the play prior itself is not counted).
Shared stage: v14b (play prior -> ep1200, job 208034) + v14bR (ep1200 -> ep4000, job 223314) on box2 only = v17_base_ep4000.
Then three arms from v17_base_ep4000: v18_simple (box2), v18_2vertical (strips), v18_2flaps (random flaps).
Success = the eval's own criterion (termination 'fold_held': within 1 cm, held), pinned start, 20 sampled episodes,
protocol eval/default.yaml with the handkerchief cloth (outputs/controlled_evals/eval_pinned_handkerchief_*_yaw90)."""
import json, glob, os
from datetime import datetime
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/share/portal/kk837/task_curriculum_nov25/outputs"
MF = f"{R}/material_finetune"
ts = lambda s: datetime.fromisoformat(s).timestamp()
# shared box2 stage: job start -> checkpoint written, for each of the two jobs
v14b = os.path.getmtime(glob.glob(f"{MF}/2026-11-28_*v14b_box2*/0_*/nn/periodic_*_ep_1200.pth")[0]) - ts("2026-11-28T20:21:36")
v14bR = os.path.getmtime(glob.glob(f"{MF}/2026-11-29_*v14bR_box2*/0_*/nn/periodic_*_ep_4000.pth")[0]) - ts("2026-11-29T00:47:31")
T0 = (v14b + v14bR) / 3600
START = {"2flaps": "2026-11-29T20:21:29", "simple": "2026-11-29T20:19:58", "2vertical": "2026-11-29T20:20:31"}
RUNS = [("simple", "Single hinge (box2)", "#8a8f98", "D"), ("2vertical", "Strips", "#e07b39", "s"),
        ("2flaps", "Ours: random flaps", "#2a5db0", "o")]          # drawn in this order: ours on top
def hours(v, ep):
    nn = f"{MF}/2026-11-29_v18_{v}/0_v18_{v}/nn"
    f = (glob.glob(f"{nn}/*ep_{ep}.pth") + glob.glob(f"{nn}/*ep_{ep}_*.pth"))[0]
    return T0 + (os.path.getmtime(f) - ts(START[v])) / 3600
def succ(f):
    r = json.load(open(f)); return r["termination_reasons"]["fold_held"], r["num_envs"]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
k0, n0 = succ(f"{R}/controlled_evals/eval_pinned_handkerchief_report400_yaw90/v14bR_ep4000__n20__s1.json")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Nimbus Sans", "DejaVu Sans"], "font.size": 9})
fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.axvspan(0, T0, color="#f2f2f2", lw=0)
ax.text(T0 / 2, 0.66, "shared stage:\nsingle hinge (box2)", ha="center", va="top", fontsize=7.5, color="#666666")
for v, label, col, m in RUNS:
    pts = [(T0, k0, n0)]
    for f in glob.glob(f"{R}/controlled_evals/eval_pinned_handkerchief_v18_yaw90/v18_{v}_ep*__n20__s1.json"):
        ep = int(os.path.basename(f).split("_ep")[1].split("__")[0]); pts.append((hours(v, ep), *succ(f)))
    pts.sort(); x = [p[0] for p in pts]; y = [k / n for _, k, n in pts]
    lo = [yy - wilson(k, n)[0] for yy, (_, k, n) in zip(y, pts)]; hi = [wilson(k, n)[1] - yy for yy, (_, k, n) in zip(y, pts)]
    ax.errorbar(x[1:], y[1:], yerr=[lo[1:], hi[1:]], color=col, lw=0, elinewidth=1, alpha=0.6)
    ax.plot(x, y, color=col, marker=m, ms=6, lw=2, label=label, markeredgecolor="white", markeredgewidth=1)
ax.set_xlabel("Training wall-clock time (h, 4 GPUs)"); ax.set_ylabel("Handkerchief fold success (VBD)")
ax.set_xlim(0, 23); ax.set_ylim(-0.03, 0.7); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
for s in ["left", "bottom"]: ax.spines[s].set_color("#999999")
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left", bbox_to_anchor=(0.43, 1.02), fontsize=7.5)
fig.tight_layout()
for ext in ["png", "pdf"]: fig.savefig(f"{R}/plots/v18_vbd_transfer_wallclock.{ext}", dpi=250)
print(f"shared stage {T0:.2f} h (v14b {v14b/3600:.2f} + v14bR {v14bR/3600:.2f}); v14bR ep4000 {k0}/{n0}")
