"""One line per RL run: fold rate in training (exploration noise on, at the gate of the moment) every --every epochs, gate, crease angle, how
episodes end.  watch_rl.py [--every 100] <job> ...;  --until <epoch>: wait until every running job is there (or has ended)."""
import argparse
import glob
import subprocess
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ap = argparse.ArgumentParser()
ap.add_argument("jobs", nargs="+")
ap.add_argument("--every", type=int, default=100)
ap.add_argument("--until", type=int, default=0)
a = ap.parse_args()


def load(job):
    out = {}
    for f in sorted(glob.glob(f"outputs/*/*/*_{job}/summaries/events*")):
        e = EventAccumulator(f, size_guidance={"scalars": 0}); e.Reload()
        for t in e.Tags()["scalars"]:
            out.setdefault(t, {}).update({s.step: s.value for s in e.Scalars(t)})
    return {t: [v[k] for k in sorted(v)] for t, v in out.items()}


def running(job):
    return bool(subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True).stdout.strip())


while a.until and any(running(j) and len(load(j).get("gate_max_in_place_dist", [])) < a.until for j in a.jobs):
    time.sleep(120)
for j in a.jobs:
    s = load(j)
    if "gate_max_in_place_dist" not in s:
        print(j, "no log yet", "running" if running(j) else "ENDED"); continue
    n = len(s["gate_max_in_place_dist"])
    mean = lambda t, i: sum(s[t][i:i + a.every]) / max(len(s[t][i:i + a.every]), 1) if t in s else float("nan")  # noqa: E731
    print(f"{j} {'running' if running(j) else 'ENDED'} epoch {n}")
    for i in range(0, n, a.every):
        ends = " ".join(f"{k} {mean('episode_final/done_' + k, i):.2f}" for k in ("timeout", "off_table", "finger_penetration"))
        print(f"   {i:5d}+ fold {100 * mean('episode_final/done_fold', i):5.1f} % gate {100 * s['gate_max_in_place_dist'][min(i + a.every, n) - 1]:.0f} cm "
              f"end angle {mean('episode_final/fold_angle_deg', i):4.0f} deg  {ends}")
