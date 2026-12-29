"""One line per run of a jobs file, from its tensorboard log (mean over the last --last epochs): fold rate from home / flat / lifted starts, the
curriculum stages, the crease angle at the episode's end, how the episodes end.  watch_runs.py [jobs file] [--last 30] [--at <epoch>]"""
import argparse
import glob
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("jobs", nargs="?", default=str(here / "jobs_strips_diag.txt"))
ap.add_argument("--last", type=int, default=30)
ap.add_argument("--at", type=int, default=None)
a = ap.parse_args()
for line in Path(a.jobs).read_text().splitlines():
    name, job = line.split()[0], line.split()[-1]
    files = sorted(glob.glob(f"{here.parents[1]}/outputs/*/*/*_{job}/summaries/events*"))
    if not files:
        print(f"{name:32s} {job} no log yet"); continue
    series = {}
    for f in files:                                                          # a resumed run has one file per attempt
        e = EventAccumulator(f, size_guidance={"scalars": 0}); e.Reload()
        for t in e.Tags()["scalars"]:
            series.setdefault(t, {}).update({s.step: s.value for s in e.Scalars(t)})

    def get(tag):
        s = series.get(tag)
        if not s:
            return float("nan")
        steps = sorted(k for k in s if a.at is None or True)
        if a.at is not None:
            steps = steps[: a.at]
        v = [s[k] for k in steps[-a.last:]]
        return sum(v) / max(len(v), 1)
    rate = lambda k: 100 * get(f"episode_final/fold_from_{k}") / max(get(f"episode_final/start_{k}"), 1e-9)  # noqa: E731
    n = len(series.get("fixed_sheet_stage", series.get("gate_stage", {})))
    share, on_fixed, folds = get("episode_final/sheet_fixed"), get("episode_final/fold_fixed"), get("episode_final/done_fold")
    split = f"fold on fixed {100 * on_fixed / max(share, 1e-6):.1f} free {'-' if share > 0.995 else f'{100 * (folds - on_fixed) / (1 - share):.1f}'} | " if share == share else ""
    ends = sorted(((get(t), t.split("done_")[1]) for t in series if t.startswith("episode_final/done_") and "shape_" not in t and "fold_" not in t), reverse=True)[:4]
    print(f"{name:32s} {job} ep {n:5d} home {rate('home'):5.1f} flat {rate('bank_flat'):5.1f} lifted {rate('bank_lifted'):5.1f} % | {split}fixed {get('fixed_sheet_share'):.2f} (window {100 * get('fixed_sheet_window_rate'):.1f}) "
          f"gate {100 * get('gate_max_in_place_dist'):.0f} cm (window {100 * get('gate_window_rate'):.1f}) | pinched {100 * get('pinched_rate'):.1f} pinch_rew {get('episode_cumulative/pinch_rew'):.2f} "
          f"end angle {get('episode_final/fold_angle_deg'):.0f} deg | nonfinite {get('nonfinite_total'):.0f} | " + " ".join(f"{k} {v:.2f}" for v, k in ends))
