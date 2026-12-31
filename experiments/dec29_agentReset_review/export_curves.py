"""Training curves of the six runs from their tensorboard logs -> results/curves/raw_<job>.json {tag: [[epoch, value], ...]}, the epoch from info/epochs."""
import glob, json, sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
KEYS = ("episode_final/start_", "episode_final/fold_from_", "episode_final/done_", "episode_final/fold_angle", "episode_final/fold_in_tol", "episode_final/fold_goal", "episode_final/longest",
        "episode_final/stationary_drift", "episode_final/fold_flat", "gate_", "bank_home", "info/epochs", "episode_lengths/iter", "segment/", "episode_final/successes", "successes_per_block")
job = sys.argv[1]
f, = glob.glob(f"outputs/*/*/*_{job}/summaries/events*")
a = EventAccumulator(f, size_guidance={"scalars": 0}); a.Reload()
ep = {e.step: e.value for e in a.Scalars("info/epochs")}
out = {t: [[int(ep[e.step]), e.value] for e in a.Scalars(t) if e.step in ep] for t in a.Tags()["scalars"] if t.startswith(KEYS) and t != "episode_lengths/iter"}
o = Path(__file__).parent / "results/curves"; o.mkdir(parents=True, exist_ok=True); (o / f"raw_{job}.json").write_text(json.dumps(out))
print(job, len(ep), "epochs", min(ep.values()), max(ep.values()), "frames per epoch", (max(ep) - min(ep)) / max(1, len(ep) - 1), {t: len(v) for t, v in out.items() if len(v) < len(ep) - 5})
