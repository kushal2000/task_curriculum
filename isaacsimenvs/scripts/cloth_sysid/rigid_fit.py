"""The same sysid for the hinged rigid plates: fit a design's hinge stiffness and damping so its plates pass the
VBD cloth's cantilever and flap tests with the cloth's targets.

    .venv/isaaclab3/bin/python -m isaacsimenvs.scripts.cloth_sysid.rigid_fit \
        --designs box2-mid custom/strips4-mid custom/strips6-mid custom/strips8-mid \
        [--targets isaacsimenvs/tasks/cloth/config/sysid/kitchen_towel.yaml] [--density 0.4]

The tests are those of :mod:`scenes` (``cantilever``: half the sheet over the table edge, the Peirce bending
length; ``flap``: the free half lifted to 80 deg and released, the time to fall below 10 deg), on the free
half of the design as a planar chain of plates -- the plates are rigid, so only the hinges across the free half
(the centre fold line and every parallel line beyond it) bend. One stiffness and one damping for every hinge
(a uniform towel). The chain is simulated in MuJoCo (a reference integrator, not the training world's PhysX):
plates 2 mm thick, the design's areal density, the hinge armature PhysX runs (``--armature``). What the plates cannot match: stretch (they
are rigid), bending between hinge lines, crease plasticity (``joint_yield_deg`` would), and the press test's
soft contact (``contact_radius`` sets where a fingertip meets them instead).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DESIGNS = Path("isaacsimenvs/tasks/cloth/config/designs")
HALF = 0.05  # the free half's width [m] (10 cm sheet)
WIDTH = 0.10  # hinge length [m]
THICK = 0.002  # plate thickness [m]
G = 9.81


def free_half_hinges(design: str) -> list[float]:
    """x [m] of the hinge lines across the free half (x >= 0, the centre line first), from a design file."""
    import yaml

    d = yaml.safe_load(open(DESIGNS / f"{design}.yaml"))
    L = float(d.get("size", 0.1)) / 2.0
    xs = set()
    for _child, (_parent, a, b) in d["hinges"].items():
        if abs(a[0] - b[0]) < 1e-9 and a[0] >= -1e-9:  # lines parallel to the centre fold, on the free side
            xs.add(round(a[0] * L, 6))
    return sorted(xs)


def _model(hinges: list[float], k: float, d: float, density: float, root_deg: float, table: bool,
           armature: float = 0.0):
    """MJCF of the free half: plates between consecutive hinge lines, each hinged to the one before about y."""
    import mujoco

    edges = hinges + [HALF]
    body = ""
    for i in range(len(hinges)):
        ln = edges[i + 1] - edges[i]
        m = density * WIDTH * ln
        ref = f' ref="0"' if i else ""
        body += (f'<body pos="{0 if i == 0 else edges[i] - edges[i - 1]} 0 0" '
                 f'>'
                 f'<joint name="h{i}" type="hinge" axis="0 1 0" stiffness="{k}" damping="{d}" armature="{armature}"{ref}/>'
                 f'<geom type="box" size="{ln / 2} {WIDTH / 2} {THICK / 2}" pos="{ln / 2} 0 0" mass="{m}" '
                 f'contype="1" conaffinity="0" friction="0.5"/>')
    body += "</body>" * len(hinges)
    floor = '<geom type="plane" size="0.3 0.3 0.01" pos="0 0 0" contype="0" conaffinity="1"/>' if table else ""
    xml = (f'<mujoco><option timestep="2e-5" integrator="implicitfast" gravity="0 0 -{G}"/>'
           f'<worldbody>{floor}<body pos="0 0 {THICK / 2 + 1e-4}">'
           f'<geom type="box" size="0.001 0.001 0.001" contype="0" conaffinity="0"/>{body}</body></worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = -math.radians(root_deg)  # the whole free half lifted about the centre line (springs rest flat)
    mujoco.mj_forward(model, data)
    return model, data


def _tip(model, data) -> np.ndarray:
    """World position of the free edge's mid point (the last plate's far end)."""
    last = model.nbody - 1
    ln = 2 * model.geom_size[-1][0]
    return data.xpos[last] + data.xmat[last].reshape(3, 3) @ np.array([ln, 0.0, 0.0])


def cantilever(hinges, k, density, seconds=4.0, armature=0.0) -> dict:
    import mujoco

    from isaacsimenvs.scripts.cloth_sysid.scenes import peirce_bending_length

    model, data = _model(hinges, k, d=max(1e-6, 0.05 * k), density=density, root_deg=0.0, table=False,
                         armature=armature)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    tip = _tip(model, data)
    z0 = THICK / 2 + 1e-4
    angle = math.degrees(math.atan2(z0 - tip[2], max(tip[0], 1e-6)))
    return dict(droop_deg=round(angle, 1), bending_length_cm=round(100 * peirce_bending_length(HALF, angle), 2))


def flap(hinges, k, d, density, seconds=2.0, armature=0.0) -> dict:
    import mujoco

    model, data = _model(hinges, k, d, density, root_deg=80.0, table=True, armature=armature)
    z0 = THICK / 2 + 1e-4
    dt = model.opt.timestep
    t, fall, peak, prev = 0.0, None, 0.0, 80.0
    while t < seconds:
        for _ in range(50):
            mujoco.mj_step(model, data)
        t += 50 * dt
        tip = _tip(model, data)
        a = math.degrees(math.atan2(tip[2] - z0, tip[0]))
        peak = max(peak, abs(a - prev) / (50 * dt))
        prev = a
        if fall is None and a < 10.0:
            fall = t
            break
    return dict(fall_s=round(fall, 4) if fall is not None else None, peak_rate_deg_s=round(peak, 1))


def _bisect_log(f, target, lo, hi, tol, iters=30):
    a, b = math.log10(lo), math.log10(hi)
    best = None
    for _ in range(iters):
        m = 0.5 * (a + b)
        v = f(10 ** m)
        if best is None or abs(v - target) < abs(best[1] - target):
            best = (10 ** m, v)
        if abs(v - target) <= tol:
            break
        a, b = (m, b) if v < target else (a, m)
    return best


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["box2-mid", "custom/strips4-mid", "custom/strips6-mid",
                                                     "custom/strips8-mid"])
    ap.add_argument("--targets", default="isaacsimenvs/tasks/cloth/config/sysid/kitchen_towel.yaml")
    ap.add_argument("--density", type=float, default=0.4, help="areal density [kg/m^2]")
    ap.add_argument("--armature", type=float, default=1.0e-5,
                    help="hinge armature [kg m^2]: what PhysX runs (rigid_cloth.joint_armature when "
                         "physx_chain.hinge_armature is 0)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tg = yaml.safe_load(open(a.targets))["targets"]
    mid = lambda r: 0.5 * (r[0] + r[1])
    c_t, t_t = mid(tg["cantilever"]["bending_length_cm"]["value"]), mid(tg["flap"]["fall_s"]["value"])
    rows = []
    for design in a.designs:
        hinges = free_half_hinges(design)
        ar = a.armature
        k, c = _bisect_log(lambda x: cantilever(hinges, x, a.density, armature=ar)["bending_length_cm"], c_t, 1e-6,
                           1e-1, 0.01)
        d, t = _bisect_log(lambda x: flap(hinges, k, x, a.density, armature=ar)["fall_s"] or 99.0, t_t, 1e-7, 1e-1,
                           0.002)
        undamped = flap(hinges, k, 0.0, a.density, armature=ar)["fall_s"]
        row = dict(design=design, hinges_m=hinges, joint_stiffness=float(f"{k:.3g}"), joint_damping=float(f"{d:.3g}"),
                   bending_length_cm=c, fall_s=t, undamped_fall_s=undamped,
                   armature=ar, cantilever=cantilever(hinges, k, a.density, armature=ar))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
