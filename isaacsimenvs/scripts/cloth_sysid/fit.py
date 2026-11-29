"""Fit the bending parameters to measured targets: the fixed point of the chained calibration.

    .venv/isaaclab3/bin/python -m isaacsimenvs.scripts.cloth_sysid.fit \
        --protocol isaacsimenvs/tasks/cloth/config/eval/towel.yaml \
        --targets isaacsimenvs/tasks/cloth/config/sysid/kitchen_towel.yaml [--set dt=...] [--out fit.json]

The cantilever's bending length depends mostly on edge_ke (and density), the flap's fall time on edge_kd -- but
not only: VBD at a limited iteration count delivers less bending stiffness when edge_kd is high. So the two 1-D
fits alternate (edge_ke to the bending length with edge_kd held, then edge_kd to the fall time with edge_ke held)
until neither moves: the set point where both tests hit their targets together. Each 1-D fit is a bisection on
log10 of the parameter (bending length rises with edge_ke; fall time rises with edge_kd). Targets are the
midpoints of the ranges in the targets file. The result holds only at the eval world's cloth step and
iteration count (both recorded).
"""

from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("PYGLET_HEADLESS", "1")


def _bisect_log(f, target: float, lo: float, hi: float, tol: float, iters: int = 10) -> tuple[float, float]:
    """x in [lo, hi] (log scale) with f(x) ~ target, f increasing. Returns (x, f(x))."""
    a, b = math.log10(lo), math.log10(hi)
    best = None
    for _ in range(iters):
        m = 0.5 * (a + b)
        v = f(10 ** m)
        if best is None or abs(v - target) < abs(best[1] - target):
            best = (10 ** m, v)
        if abs(v - target) <= tol:
            break
        if v < target:
            a = m
        else:
            b = m
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="isaacsimenvs/tasks/cloth/config/eval/towel.yaml")
    ap.add_argument("--targets", default="isaacsimenvs/tasks/cloth/config/sysid/kitchen_towel.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="ClothSpec overrides held fixed, field=value")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tol_cm", type=float, default=0.05, help="bending-length tolerance [cm]")
    ap.add_argument("--tol_s", type=float, default=0.01, help="fall-time tolerance [s]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import warp as wp
    import yaml

    from isaacsimenvs.scripts.cloth_sysid.run import _kv
    from isaacsimenvs.scripts.cloth_sysid.scenes import ClothSpec, cantilever, flap

    wp.init()
    tg = yaml.safe_load(open(a.targets))["targets"]
    mid = lambda r: 0.5 * (r[0] + r[1]) if isinstance(r, list) else float(r)
    c_target = mid(tg["cantilever"]["bending_length_cm"]["value"])
    t_target = mid(tg["flap"]["fall_s"]["value"])
    base = _kv(a.set)
    spec0 = ClothSpec.from_protocol(a.protocol, base)
    ke, kd = spec0.edge_ke, spec0.edge_kd
    print(f"[fit] targets: bending length {c_target:.2f} cm, flap fall {t_target:.3f} s; start edge_ke {ke:.3g}, "
          f"edge_kd {kd:.3g}; dt 1/{round(1 / spec0.dt)} s, {spec0.vbd_iterations} iterations", flush=True)

    def bending_length(ke_, kd_):
        return cantilever(ClothSpec.from_protocol(a.protocol, {**base, "edge_ke": ke_, "edge_kd": kd_}))["bending_length_cm"]

    def fall_time(ke_, kd_):
        t = flap(ClothSpec.from_protocol(a.protocol, {**base, "edge_ke": ke_, "edge_kd": kd_}))["fall_s"]
        return t if t is not None else 99.0  # never fell: very slow

    history = []
    for r in range(1, a.rounds + 1):
        ke, c = _bisect_log(lambda x: bending_length(x, kd), c_target, ke / 10, ke * 10, a.tol_cm)
        kd, t = _bisect_log(lambda x: fall_time(ke, x), t_target, kd / 10, kd * 10, a.tol_s)
        c_check = bending_length(ke, kd)  # the stiffness fit, re-checked at the new damping
        history.append(dict(round=r, edge_ke=ke, edge_kd=kd, bending_length_cm=c_check, fall_s=t))
        print(f"[fit] round {r}: edge_ke {ke:.4g} edge_kd {kd:.4g} -> bending length {c_check:.2f} cm "
              f"(target {c_target:.2f}), fall {t:.3f} s (target {t_target:.3f})", flush=True)
        if abs(c_check - c_target) <= a.tol_cm and abs(t - t_target) <= a.tol_s:
            break
    res = dict(protocol=a.protocol, targets=dict(bending_length_cm=c_target, fall_s=t_target), held=base,
               dt=spec0.dt, vbd_iterations=spec0.vbd_iterations, density=spec0.density, edge_ke=ke, edge_kd=kd,
               converged=bool(abs(history[-1]["bending_length_cm"] - c_target) <= a.tol_cm
                              and abs(history[-1]["fall_s"] - t_target) <= a.tol_s), history=history)
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
