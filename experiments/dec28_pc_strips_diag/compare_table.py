"""evaluate.sh's episodes as numbers: success at 6 cm, with the drift under 2 / 4 cm, by design, direction and size, how episodes end.
    .venv_isaacsim/bin/python experiments/dec28_pc_strips_diag/compare_table.py [name ...]"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # this checkout, not the installed one
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families  # noqa: E402

HERE = Path(__file__).parent / "results"
FAMILY = {"strips": ["strips"], "diag": ["center_precise_diag"], "both": ["strips", "center_precise_diag"]}
DESIGNS = ["strips/d2", "center_precise_diag/d1"]   # the teachers'


def share(rows, test=lambda r: r["fold"]):
    return f"{100 * np.mean([bool(test(r)) for r in rows]):5.1f}" if rows else "    -"


for name in sys.argv[1:] or sorted(p.name.removesuffix(".meta.json") for p in HERE.glob("*.meta.json")):
    meta = json.loads((HERE / f"{name}.meta.json").read_text())
    rows = [json.loads(line) for line in open(HERE / f"{name}.jsonl")]
    sheets = meta["sheets"]
    # which design each env carries: the env's own assignment (backend.py), 4096 envs and size_seed 0 as evaluate.sh
    got = fold_families.assign(dict.fromkeys(FAMILY[sheets.removesuffix("_all")], 1.0), 4096, 1, None if sheets.endswith("_all") else DESIGNS, [1.0])
    for r in rows:
        e = int(r["env"])
        r["design"] = f"{got.families[got.env_family[e]].name.replace('center_precise_', '')} {got.env_design[e]}"
    print(f"\n{name} ({sheets}), {len(rows)} episodes: success {share(rows)} %, drift < 4 / 2 cm {share(rows, lambda r: r['fold'] and r['drift'] < 0.04)} / "
          f"{share(rows, lambda r: r['fold'] and r['drift'] < 0.02)}   {meta['checkpoint']}")
    for d in sorted({r["design"] for r in rows}):
        on = [r for r in rows if r["design"] == d]
        print(f"  {d:10s} {share(on)}  drift < 2 cm {share(on, lambda r: r['fold'] and r['drift'] < 0.02)}  ({len(on)})")
    print("  at 0 / 90 / 180 / 270 deg", *(share([r for r in rows if round(r["dir"] / 90) % 4 == k]) for k in range(4)))
    print("  side cm", {f"{a}-{b}": share([r for r in rows if a <= 100 * r["side"] < b]) for a, b in ((10, 13), (13, 16), (16, 19), (19, 22), (22, 26))})
    print("  ended by", {k: share(rows, lambda r, k=k: r[k]) for k in ("off_table", "finger_penetration", "airborne", "timeout", "nonfinite") if k in rows[0]})
