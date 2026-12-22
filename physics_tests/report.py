"""Tables of every finished result:  python3 physics_tests/run.py --report   (or: report.py [outputs/physics_tests])

Numbers only: there are no pass / fail thresholds. Results named +quick come from few envs; do not conclude from them.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/physics_tests")
# which PhysX values each one-setting variant is allowed to move against its base
ALLOWED = {"density": {"areal_density_kgm2"}, "timestep": {"cfg.dt", "cfg.decimation"},
           "margin": {"contact_minus_rest_m", "exact.robot_contact_offset"}, "shell": {"shell_m"}, "yield": {"hinge_yield_deg"},
           "damping": {"hinge_damping", "exact.hinge_armature"},
           "friction": {"cfg.friction_model", "exact.plate_friction", "exact.robot_friction", "exact.table_friction"}}


def load(test, name):
    f = D / test / (name + ".json")
    return json.loads(f.read_text()) if f.is_file() else None


def names(*tests):
    return sorted({f.stem for t in tests for f in (D / t).glob("*.json")} | {f.stem for t in tests for f in (D / t).glob("*.npz")})


def table(title, head, rows):
    rows = [[("-" if v is None or (isinstance(v, float) and np.isnan(v)) else v if isinstance(v, str) else f"{v:.3g}") for v in r] for r in rows]
    rows = [r for r in rows if any(x != "-" for x in r[1:])]
    if not rows:
        return
    w = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    print(f"\n{title}")
    for r in [head, ["-" * x for x in w]] + rows:
        print("  " + "  ".join(x.ljust(w[i]) if i == 0 else x.rjust(w[i]) for i, x in enumerate(r)))


def finger(test, name):
    """Mean over the plates (thickness, shell, density cells). Strikes at 3 m/s: % whose tip centre passed the plate, median peak
    depth; press at 10 N: steady depth as % of the plate's thickness. blown: runs that went non-finite or > 50 m/s, all conditions."""
    j = load(test, name)
    if j is None:
        return None, None, None
    by = [(c, b) for c in j["cells"] for b in c["by"]]
    blown = 100 * sum(b["n"] - b["ok"] for _, b in by) / sum(b["n"] for _, b in by)
    if test == "press":
        v = [100 * b["steady_mm"] / c["t_mm"] for c, b in by if b["cond"] == 10 and "steady_mm" in b]
        return (np.mean(v) if v else None), None, blown
    v = [(100 * b["tunnel"], b["depth_mm"]) for _, b in by if b["cond"] == 3.0 and "tunnel" in b]
    return (*np.mean(v, 0), blown) if v else (None, None, blown)


def rest(test, name):
    j = load(test, name)
    if j is None or not any(j["keep"]):
        return [None] * 4
    k = np.array(j["keep"], bool)
    g = {a: np.array(j[a])[k] for a in ("rms_mm_s", "drift_mm", "fold_deg")}
    return [np.median(g["rms_mm_s"]), np.percentile(g["rms_mm_s"], 95), np.median(g["drift_mm"]), 100 * (g["fold_deg"] > 170).mean()]


def pinch(name):
    f = D / "pinch" / (name + ".npz")
    if not f.is_file():
        return [None] * 3
    z = np.load(f)
    ph, on, side = z["phase"], z["tips_on"], z["tips_side"]
    k = np.nonzero(ph == 1)[0][-1]
    th = int(np.argmax((on[k] & (side[k] < 0)).mean(0)))      # the thumb: the one pad on the lower face
    ft = [i for i in range(on.shape[-1]) if i != th]
    good = on[k][:, th] & (side[k][:, th] < 0) & ((on[k][:, ft] & (side[k][:, ft] > 0)).sum(-1) >= 3)
    drop = z["slip"][ph >= 2].max(0) * 1000 > 30
    return [100 * good.mean(), 100 * drop[good].mean() if good.any() else None, 100 * z["through"][ph >= 1].mean()]


def policy(name):
    f = D / "policy" / (name + ".npz")
    if not f.is_file():
        return [None] * 8
    z = np.load(f)
    R = {k: z[k][5:] for k in ("through", "physx", "speed", "force_mean", "force_max", "jumps", "ended", "success", "tips")}
    tc, con, n = R["force_mean"] > 0.05, R["tips"] >= 1, int(R["ended"].sum())
    return [n, 100 * R["success"].sum() / n if n else None, 100 * R["through"][con].mean() if con.any() else None,
            100 * (R["physx"][con] > 0.005).mean() if con.any() else None, np.median(R["force_mean"][tc]) if tc.any() else None,
            np.percentile(R["force_max"][tc], 99) if tc.any() else None, 60 * R["jumps"].sum() / R["jumps"].size,
            np.percentile(R["speed"], 99)]


def moved(x, y):
    if x is None or y is None:
        return True
    if isinstance(x, list) and len(x) == 3 and not isinstance(x[0], str):   # randomized [min, median, max]
        top = max(map(abs, x + y)) or 1.0
        # the median by > 30%, or an end of the range by > 25% (ends under 2% of the top of the range are not compared)
        return abs(x[1] - y[1]) > 0.3 * max(abs(x[1]), abs(y[1])) or any(
            max(abs(p), abs(q)) > 0.02 * top and abs(p - q) > 0.25 * max(abs(p), abs(q)) for p, q in zip(x, y))
    return x != y


def params():
    for n in names("params"):
        j, who = load("params", n), n.partition("__")[0]
        setup, _, rest_ = n.partition("+")
        base = load("params", who.partition("+")[0] + ("+quick" if n.endswith("+quick") else ""))
        if "__" not in setup:
            print(f"\nparams {n}: " + ", ".join(f"{k.split('.')[-1]} {v}" for k, v in j.items() if ".robot." not in k))
        elif base:
            ch, ok = {k for k in set(j) | set(base) if moved(base.get(k), j.get(k))}, ALLOWED.get(setup.split("__")[1], set())
            print(f"\nparams {n} against its base: " + ("only what it should change" if ch == ok else "LOOK, more or less moved than its name says (if only the ends of a wide random range moved, that is sampling)"))
            for k in sorted(ch | ok):
                print(f"    {k}: {base.get(k)} -> {j.get(k)}" + ("" if k in ch and k in ok else "   (unexpected)" if k in ch else "   (did not change)"))


def vbd():
    for t in ("vbd_press", "vbd_pinch", "vbd_fold", "vbd_foldline", "vbd_droop"):
        for n in names(t):
            log = (D / t / (n + ".log")).read_text(errors="replace").splitlines()
            j = load(t, n)
            print(f"\n{t} {n}: finite {j.get('finite')}")
            print("\n".join("  " + x for x in log if x.startswith(("[press] ", "[pinch] ", "[probe] "))))


def mujoco():
    for n in names("mujoco3", "mujoco4"):
        rows = []
        for t in ("mujoco3", "mujoco4"):
            j = load(t, n)
            C = j["cells"] if j else []
            for arm in sorted({c["arm"] for c in C}):
                for sh in sorted({c["shell_mm"] for c in C}):
                    for ref in sorted({c["solref"] for c in C}, reverse=True):
                        r = [arm, sh, ref]
                        for sc in ("strike_table", "strike_flap"):
                            b = [x for c in C if (c["arm"], c["shell_mm"], c["solref"], c["scene"]) == (arm, sh, ref, sc) for x in c["by"]
                                 if x["cond"] >= 0.5 and "tunnel" in x]
                            r += [100 * np.mean([x["tunnel"] for x in b]), np.mean([x["depth_mm"] for x in b])] if b else [None, None]
                        rows.append(r + [sum(c["bad"] > 0 for c in C if (c["arm"], c["shell_mm"], c["solref"]) == (arm, sh, ref))])
        table(f"mujoco {n}: strikes >= 0.5 m/s, mean over plates and substeps (A 3.11 | B 4.1 | C +speculative | D discrete | E both)",
              ["arm", "shell mm", "solref", "table %thru", "depth mm", "flap %thru", "depth mm", "bad cells"], [[str(r[0])] + r[1:] for r in rows])


def main():
    if not D.is_dir():
        sys.exit(f"nothing in {D} yet")
    params()
    F = names("strike_table", "strike_flap", "press")
    table("contact: scripted fingertip, mean over plates; strikes at 3 m/s, press at 10 N",
          ["setup", "table %thru", "depth mm", "%blown", "flap %thru", "depth mm", "%blown", "press sunk %thick", "%blown"],
          [[n, *finger("strike_table", n), *finger("strike_flap", n), *(lambda p: (p[0], p[2]))(finger("press", n))] for n in F])
    S = {n: load("stack", n) or {} for n in names("flat", "folded", "stack")}
    table("rest: hand away (speed = rms over the sheet)",
          ["setup", "flat mm/s med", "p95", "drift mm", "folded mm/s med", "p95", "drift mm", "stay shut %", "hinge from deg", "to deg", "stacked flat %"],
          [[n, *rest("flat", n)[:3], *rest("folded", n), s.get("holds_from_deg"), s.get("holds_to_deg"),
            100 * s["stacked"] / s["n"] if s else None] for n, s in S.items()])
    table("grasp: scripted edge pinch", ["setup", "pinch formed %", "then dropped %", "finger through % of time"], [[n, *pinch(n)] for n in names("pinch")])
    table("policy: a trained policy's episodes",
          ["setup", "episodes", "success %", "through %", ">5 mm deep %", "tip force N med", "peak p99 N", "jumps/env-s", "plate p99 m/s"],
          [[n, *policy(n)] for n in names("policy")])
    vbd()
    mujoco()


main()
