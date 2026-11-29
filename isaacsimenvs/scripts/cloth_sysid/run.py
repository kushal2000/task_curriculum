"""Run cloth sysid tests on an eval world's VBD sheet.

    .venv/isaaclab3/bin/python -m isaacsimenvs.scripts.cloth_sysid.run \
        --protocol isaacsimenvs/tasks/cloth/config/eval/towel.yaml --tests cantilever flap \
        [--set edge_ke=3e-2 edge_kd=1e-2] [--sweep edge_kd=1e-3,1e-2,1e-1] [--out results.jsonl]

``--set``: ClothSpec field overrides; ``--sweep``: one field over a list of values (each run separately).
Prints one JSON line per test run (and appends them to --out).
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("PYGLET_HEADLESS", "1")


def _kv(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="isaacsimenvs/tasks/cloth/config/eval/default.yaml")
    ap.add_argument("--tests", nargs="+", default=["cantilever", "flap"])
    ap.add_argument("--set", nargs="*", default=[], help="ClothSpec overrides, field=value")
    ap.add_argument("--sweep", default=None, help="one field over values: field=v1,v2,...")
    ap.add_argument("--out", default=None, help="append the JSON lines here")
    ap.add_argument("--video", default=None, help="directory: also render each test run to <dir>/<material>/<NN>_<test>_<overrides>.mp4, NN = "
                    "the test's place in scenes.ORDER")
    ap.add_argument("--slowmo", type=float, default=1.0, help="video slow-motion factor (the flap is fast: try 4)")
    a = ap.parse_args()

    import warp as wp

    from isaacsimenvs.scripts.cloth_sysid.scenes import ClothSpec, run_test

    wp.init()
    base = _kv(a.set)
    runs = [base]
    if a.sweep:
        field, values = a.sweep.split("=", 1)
        runs = [{**base, field: float(v)} for v in values.split(",")]
    for over in runs:
        spec = ClothSpec.from_protocol(a.protocol, over)
        for name in a.tests:
            rec = [] if a.video else None
            res = run_test(name, spec, **({"record": rec} if rec is not None else {}))
            if a.video:
                from pathlib import Path

                from isaacsimenvs.scripts.cloth_sysid.video import render

                tag = "_".join(f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}" for k, v in over.items()) or "base"
                proto = Path(a.protocol).stem
                from isaacsimenvs.scripts.cloth_sysid.scenes import NUMBER, ORDER

                num = NUMBER.get(name) or (f"{ORDER.index(name) + 1:02d}" if name in ORDER else "99")
                path = render(name, spec, rec, res, Path(a.video) / proto / f"{num}_{name}_{tag}.mp4",
                              slowmo=a.slowmo if name == "flap" else 1.0)
                res["video"] = str(path)
            line = json.dumps(res)
            print(line, flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
