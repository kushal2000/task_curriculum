"""Tables from rigid_bench.py:  python physics_tests/mujoco/summarize.py [outputs/mujoco4]

Same-parameters tables use only cells whose solref no arm clamps (solref >= 2 dt); the mean is over plate thickness,
strike speed >= 0.5 m/s and the remaining solrefs, so every arm averages exactly the same cells."""
import json
import sys

import numpy as np

o = sys.argv[1] if len(sys.argv) > 1 else "outputs/mujoco4"
C = [c for v in ("v3", "v4") for c in json.load(open(f"{o}/{v}.json"))["cells"]]
ARMS = "ABCDE"


def mean(key, arm, scene, shell, sub, solref=None, t=None, cmin=0.5, cond=None, unclamped=True):
    x = [r[key] for c in C if c["arm"] == arm and c["scene"] == scene and c["shell_mm"] == shell and c["sub"] == sub
         and (not unclamped or c["solref"] >= 2 * c["dt"] - 1e-9) and (solref is None or c["solref"] == solref)
         and (t is None or c["t_mm"] == t) for r in c["by"]
         if key in r and (r["cond"] == cond if cond is not None else (not scene.startswith("strike") or r["cond"] >= cmin))]
    return np.mean(x) if x else float("nan")


def table(title, scene, key, shell, scale=1.0, **kw):
    print(f"\n{title}  [{scene}, shell {shell:g} mm, {key}]\n  sub " + "".join(f"{a:>9}" for a in ARMS))
    for sub in (1, 2, 4, 6):
        print(f"  {sub:<4}" + "".join(f"{scale * mean(key, a, scene, shell, sub, **kw):9.3g}" for a in ARMS))


if __name__ == "__main__":
    print("unstable cells:", {a: sum(c["bad"] > 0 for c in C if c["arm"] == a) for a in ARMS}, " of",
          sum(c["arm"] == "A" for c in C), " overflow:", sum(c["overflow"] for c in C))
    for sh in (0.0, 7.0):
        for sc in ("strike_flap", "strike_table"):
            table("% tip centre past the plate", sc, "tunnel", sh, 100)
            table("% ends on the wrong side", sc, "stuck", sh, 100)
            table("median peak depth, mm", sc, "depth_mm", sh)
            table("plate speed p95, m/s", sc, "plate_v", sh)
        table("press 20 N: held depth, mm", "press", "hold_depth_mm", sh, cond=20.0)
        table("press: finger chatter, mm/s", "press", "chatter_f", sh, 1e3)
        table("press: plate into table, mm", "press", "table_mm", sh)
        table("hinge: plate speed p95", "hinge", "plate_v", sh)
        table("hinge: residual plate speed, mm/s", "hinge", "chatter_p", sh, 1e3)
        table("hinge: plate into table, mm", "hinge", "table_mm", sh)
    for sh in (0.0, 7.0):
        for sc in ("strike_flap", "strike_table"):
            print(f"\nBest own settings, {sc}, shell {sh:g}: lowest mean depth (ties: fewer substeps) over all solref incl. clamped")
            for a in ARMS:
                g = [(mean("depth_mm", a, sc, sh, s, solref=r, unclamped=False), s, r, mean("stuck", a, sc, sh, s, solref=r, unclamped=False),
                      mean("plate_v", a, sc, sh, s, solref=r, unclamped=False)) for s in (1, 2, 4, 6) for r in (0.02, 0.01, 0.005)]
                d, s, r, k, v = min(g)
                one = min(x for x in g if x[1] == 1)
                print(f"  {a}: {d:.2f} mm at {s} sub, solref {r} (stuck {100 * k:.0f}%, plate {v:.2f} m/s) | at 1 sub: {one[0]:.2f} mm, "
                      f"solref {one[2]} (stuck {100 * one[3]:.0f}%, plate {one[4]:.2f} m/s)")
    for v in ("v3", "v4"):
        for s in json.load(open(f"{o}/{v}.json"))["speed"]:
            print(f"speed {s['arm']}: {s['world_steps_per_s'] / 1e6:.2f} M world-steps/s")
