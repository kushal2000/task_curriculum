"""compare.sh's episodes as numbers: success, how it is lost, drift and turn of the folds, by direction and size, finger shares."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "compare"


def share(rows, test):
    return f"{100 * np.mean([bool(test(r)) for r in rows]):5.1f}" if rows else "    -"


for name in sys.argv[1:] or ["teacher", "student"]:
    rows = [json.loads(line) for line in open(HERE / f"{name}.jsonl")]
    folds = [r for r in rows if r["fold"]]
    print(f"\n{name}: {len(rows)} episodes, success {share(rows, lambda r: r['fold'])} %")
    print("  folded and held 10 steps, any drift", share(rows, lambda r: r["hold_nogate"] >= 10), " within the gate", share(rows, lambda r: r["hold"] >= 10))
    print("  success and drift < 2 / 3 / 4 cm   ", *(share(rows, lambda r, d=d: r["fold"] and r["drift"] < d) for d in (0.02, 0.03, 0.04)))
    print("  ended by", {k: share(rows, lambda r, k=k: r[k]) for k in ("off_table", "finger_penetration", "airborne", "timeout", "nonfinite")})
    print("  successes, median: drift cm %.1f, turn deg %.0f, steps %.0f" % tuple(
        np.median([f(r) for r in folds]) for f in (lambda r: 100 * r["drift"], lambda r: abs(r["yaw"]), lambda r: r["len"])))
    print("  direction", {f"{a}-{a + 30}": share([r for r in rows if a <= r["dir"] % 360 < a + 30], lambda r: r["fold"]) for a in range(30, 150, 30)})
    print("  side cm", {f"{a}-{b}": share([r for r in rows if a <= 100 * r["side"] < b], lambda r: r["fold"]) for a, b in ((10, 13), (13, 16), (16, 19), (19, 22), (22, 26))})
    stats = json.load(open(HERE / f"{name}.json"))["fold_progress_fingers"]
    print("  fingers", {k: v for k, v in stats.items() if k in ("share_by_count", "fingers", "share_pressing_moving", "share_pressing_stationary", "force_moving")})
