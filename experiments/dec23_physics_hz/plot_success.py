"""Success (fold) rate in training against wall-clock training hours, up to the in-place gate's first step (50 % folds).
    .venv_isaacsim/bin/python experiments/dec23_physics_hz/plot_success.py <out.png>
A run continued in a new job is one line: the hours of its parts add up, from each part's first logged epoch (simulator start-up not counted)."""

import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

FRAMES = 24576 * 32          # per epoch
ARMS = [("120 Hz", "#2a78d6", {1: [461922, 462574], 2: [461923, 462575]}),
        ("480 Hz", "#eb6834", {1: [461924, 462576], 2: [461925, 462577]})]
WINDOW = 50                  # logged points averaged


def series(jobs):
    hours, rate, offset, start, stepped, epoch = [], [], 0.0, 0, None, 0
    for job in jobs:
        found = glob.glob(f"outputs/2026-12-*/*/*_{job}")
        if not found or not glob.glob(found[0] + "/summaries/*"):
            continue
        step = next((json.loads(x)["epoch"] for x in open(found[0] + "/shape_stats.jsonl") if (json.loads(x)["gate_stage"] or 0) >= 1), None)
        ea = EventAccumulator(found[0] + "/summaries", size_guidance={"scalars": 0}); ea.Reload()
        if "episode_final/done_fold" not in ea.Tags()["scalars"]:
            continue
        S = [s for s in ea.Scalars("episode_final/done_fold") if step is None or s.step / FRAMES <= step]
        t0 = S[0].wall_time
        hours += [offset + (s.wall_time - t0) / 3600 for s in S]
        rate += [100 * s.value for s in S]
        offset, epoch = hours[-1], S[-1].step / FRAMES
        if step is not None:
            stepped = step
            break
    smooth, total = [], 0.0
    for i, r in enumerate(rate):
        total += r - (rate[i - WINDOW] if i >= WINDOW else 0.0)
        smooth.append(total / min(i + 1, WINDOW))
    return hours, smooth, stepped, epoch


fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
for name, colour, seeds in ARMS:
    for seed, jobs in seeds.items():
        h, r, stepped, epoch = series(jobs)
        ax.plot(h, r, color=colour, lw=2, ls="-" if seed == 1 else (0, (4, 1.5)), label=f"{name}, seed {seed}")
        print(f"{name} s{seed}: {h[-1]:.1f} h, epoch {epoch:.0f}, {r[-1]:.1f} %, first curriculum step {'at epoch %d' % stepped if stepped else 'not yet'}; "
              + ", ".join(f"{t} % at {next((f'{x:.1f} h' for x, y in zip(h, r) if y >= t), '-')}" for t in (5, 10, 20, 30, 40)))
ax.axhline(50, color="#55544f", lw=1, ls=":")
ax.set(xlabel="Wall-clock training time (hours) on 1 NVIDIA RTX PRO 6000 Blackwell Max-Q, 24,576 parallel envs", ylabel="Success rate in training (%)", xlim=(0, None), ylim=(0, 55))
ax.set_title("Success rate vs wall-clock time", loc="left", fontsize=12)
ax.grid(axis="y", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.88))
fig.tight_layout(); fig.savefig(sys.argv[1])
