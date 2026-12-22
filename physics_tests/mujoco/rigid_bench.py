"""Thin rigid plates: MuJoCo 3.11 (today) vs MuJoCo 4.1, on the GPU with plain MuJoCo Warp (no Newton / Isaac Lab).

    experiments/newton_py  physics_tests/mujoco/rigid_bench.py --arms A --out outputs/mujoco4/v3.json
    experiments/newton4_py physics_tests/mujoco/rigid_bench.py --arms B,C,D,E --out outputs/mujoco4/v4.json

Arms: A 3.11 implicitfast | B 4.1 implicitfast | C B + speculative | D 4.1 discrete | E D + speculative.
Every arm compiles the SAME MJCF (all solver and contact values written out); the integrator and the speculative
flag are the only things set afterwards. Scenes:

  strike_table  a fingertip hits a plate lying on the table at 0.1-3 m/s
  strike_flap   the same fingertip hits an upright plate hinged at its lower edge (nothing behind it)
  press         a slow press on the plate on the table at 5 / 10 / 20 N, then hold
  hinge         two hinged plates: settle, PD-fold one half to 170 deg, hold, release

Distances are to the plate's TRUE surfaces, also when a contact shell (geom margin) is on. State is read every
physics step. The table is a plane: MJWarp 3.11 rejects a margin on box-box pairs unless native CCD is off, and that
also turns speculative contacts off in 4.1. `poke`: the fingertip sticks out of the plate's far face. `tunnel`: the fingertip's centre is past it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

R, TIP_LEN, FINGER_M, KP = 0.008, 0.04, 0.1, 500.0       # fingertip radius, shaft length, mass, PD gain
SIDE, DENSITY = 0.10, 2.0                                # plate side [m], kg/m^2 (task.yaml rigid_cloth.density)
MU, MU_TIP = 0.3535533905932738, 0.6123724356957945      # task.yaml slat / fingertip friction
SPEEDS = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0)
LOADS = (5.0, 10.0, 20.0)
REP = 16                                                 # worlds per speed / load, start gap spread over one step
FRAME = 1.0 / 120.0

ARMS = {"A": ("implicitfast", False), "B": ("implicitfast", False), "C": ("implicitfast", True),
        "D": ("discrete", False), "E": ("discrete", True)}


def mjcf(scene: str, t: float, shell: float, solref: float, dt: float) -> str:
    kd = 2.0 * np.sqrt(KP * FINGER_M)
    con = f'solref="{solref} 1" solimp="0.9 0.95 0.001 0.5 2" condim="6" gap="0"'
    tor = "0.005 0.0001"
    m = DENSITY * SIDE * SIDE
    plate = f'type="box" friction="{MU} {tor}" margin="{shell}" {con}'
    finger = lambda axis, d, z=0.0: (  # noqa: E731  tip centre at the body origin, shaft behind it
        f'<body name="finger" pos="0 0 {z}" gravcomp="1"><joint name="f" type="slide" axis="{axis}" limited="false" damping="0" '
        f'armature="0" frictionloss="0"/><geom name="tip" type="capsule" size="{R}" fromto="0 0 0 {d}" mass="{FINGER_M}" '
        f'friction="{MU_TIP} {tor}" margin="0" {con}/></body>')
    free = f'<freejoint name="free"/><geom name="plate" size="{SIDE/2} {SIDE/2} {t/2}" mass="{m}" {plate}/>'
    act = f'<position name="pf" joint="f" kp="{KP}" kv="{kd}" ctrllimited="false" forcelimited="true" forcerange="-60 60"/>'
    if scene in ("strike_table", "press"):
        body = f'<body name="plate">{free}</body>' + finger("0 0 -1", f"0 0 {TIP_LEN}")
    elif scene == "strike_flap":
        body = (f'<body name="plate" pos="0 0 {0.012 + shell}"><joint name="h" type="hinge" axis="0 1 0" damping="0.05" '
                f'armature="0.001" limited="false"/><geom name="plate" pos="0 0 {SIDE/2}" '
                f'size="{t/2} {SIDE/2} {SIDE/2}" mass="{m}" {plate}/></body>' + finger("1 0 0", f"-{TIP_LEN} 0 0", 0.012 + shell + 0.06))
    else:
        w = SIDE / 2 - 0.001                             # each half, leaving a 2 mm crease
        half = f'size="{w/2} {SIDE/2} {t/2}" mass="{m/2}" {plate}'
        body = (f'<body name="plate"><freejoint name="free"/><geom name="plate" pos="{-(w/2 + 0.001)} 0 0" {half}/>'
                f'<body name="plate2" pos="0 0 0"><joint name="h" type="hinge" axis="0 -1 0" damping="0" armature="0.001" '
                f'limited="true" range="-10 175" solreflimit="0.02 1" solimplimit="0.9 0.95 0.001 0.5 2" margin="0"/>'
                f'<geom name="plate2" pos="{w/2 + 0.001} 0 0" {half}/></body></body>')
        act = '<general name="pf" joint="h" gaintype="fixed" biastype="affine" gainprm="2" biasprm="0 -2 -0.05" ctrllimited="false"/>'
    return f"""<mujoco model="{scene}">
  <compiler angle="degree" autolimits="false"/>
  <option timestep="{dt!r}" integrator="implicitfast" solver="Newton" cone="elliptic" impratio="10" iterations="100"
    ls_iterations="15" ccd_iterations="35" tolerance="1e-6" ls_tolerance="0.01" ccd_tolerance="1e-6" noslip_iterations="0"
    gravity="0 0 -9.81" density="0" viscosity="0" jacobian="dense">
    <flag multiccd="enable" nativeccd="enable" warmstart="enable" refsafe="enable" filterparent="enable" eulerdamp="enable"/>
  </option>
  <worldbody>
    <geom name="table" type="plane" size="0.3 0.3 0.15" pos="0 0 0" friction="{MU} {tor}" margin="0" {con}/>
    {body}
  </worldbody>
  <actuator>{act}</actuator>
</mujoco>"""


def rot(q):  # wxyz -> (N, 3, 3)
    w, x, y, z = q.T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(-1, 3, 3)


def compile_model(scene, t, shell, solref, sub, arm):
    m = mujoco.MjModel.from_xml_string(mjcf(scene, t, shell, solref, FRAME / sub))
    integ, spec = ARMS[arm]
    if integ == "discrete":
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    if spec:
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SPECULATIVE
    return m


def run(scene, t, shell, solref, sub, arm, nrep=REP, record=True):
    m = compile_model(scene, t, shell, solref, sub, arm)
    dt = float(m.opt.timestep)
    pid, fid = m.body("plate").id, (m.body("finger").id if scene != "hinge" else -1)
    cond = {"strike_table": SPEEDS, "strike_flap": SPEEDS, "press": LOADS, "hinge": (0.0,)}[scene]
    val = np.repeat(np.array(cond), nrep)
    frac = np.tile((np.arange(nrep) + 0.5) / nrep, len(cond))
    n = len(val)
    qpos = np.tile(m.qpos0, (n, 1)).astype(np.float32)
    qvel = np.zeros((n, m.nv), np.float32)
    fq = m.jnt_qposadr[m.joint("f").id] if fid >= 0 else -1
    fv = m.jnt_dofadr[m.joint("f").id] if fid >= 0 else -1
    if scene != "strike_flap":
        a = m.jnt_qposadr[m.joint("free").id]
        qpos[:, a + 2] = shell + t / 2 + (0.0 if scene != "hinge" else 0.005 * frac)
    surf = {"strike_table": shell + t, "press": shell + t, "strike_flap": -t / 2, "hinge": 0.0}[scene]
    kd = 2.0 * np.sqrt(KP * FINGER_M)
    if scene in ("strike_table", "strike_flap"):
        # tip surface this far from the plate's true face; the jitter spans one coarse (1/120 s) step of travel
        gap = shell + 0.004 + val * (0.05 + FRAME * frac)
        T = 0.35 + float((gap / val).max() if scene == "strike_flap" else 0.0)
        start = -(surf + R + gap) if scene == "strike_table" else surf - R - gap
        stop = (-(surf + R) + 0.005) if scene == "strike_table" else surf - R + 0.040
        target = lambda time_: np.minimum(start + val * time_, stop)  # noqa: E731
        T = float((gap / val).max()) + 0.3
        qpos[:, fq], qvel[:, fv] = start, val
    elif scene == "press":
        start = np.full(n, -(surf + R + shell + 0.002))
        hold = -(surf + R) + val / KP
        target = lambda time_: np.minimum(start + (0.02 + val / KP) * time_ / 0.4, hold)  # noqa: E731
        T = 1.2
        qpos[:, fq] = start
    else:
        ang = np.radians(170.0)
        target = lambda time_: np.full(n, ang * 0.5 * (1 - np.cos(np.pi * np.clip((time_ - 0.5) / 1.0, 0, 1))))  # noqa: E731
        T = 2.0
    if scene in ("strike_table", "strike_flap"):         # the PD's velocity lag, so the tip really moves at `val`
        lag = kd * val / KP
        inner = target
        target = lambda time_: np.where(inner(time_) >= stop - 1e-9, stop, inner(time_) + lag)  # noqa: E731

    d0 = mujoco.MjData(m)
    d0.qpos[:] = qpos[0]
    mujoco.mj_forward(m, d0)
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d0, nworld=n, nconmax=64, njmax=256)
    wd.qpos = wp.array(qpos, dtype=float)
    wd.qvel = wp.array(qvel, dtype=float)
    mjw.step(wm, wd)                                     # compile before the capture, then restore the start
    wd.qacc_warmstart.zero_()
    wp.copy(wd.qpos, wp.array(qpos, dtype=float)); wp.copy(wd.qvel, wp.array(qvel, dtype=float)); wd.time.zero_()
    ctrl = wp.zeros((n, m.nu), dtype=float)
    wp.copy(wd.ctrl, ctrl)
    with wp.ScopedCapture() as cap:
        mjw.step(wm, wd)
    frames = int(np.ceil(T / FRAME))
    if not record:
        wp.synchronize(); t0 = time.perf_counter()
        for _ in range(200):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        return n * 200 / (time.perf_counter() - t0)

    S = {k: [] for k in ("dist", "along", "pv", "fv", "pz", "q", "ncon", "nefc", "pw")}
    for k in range(frames):
        wd.ctrl.assign(np.asarray(target((k + 1) * FRAME), np.float32).reshape(n, 1))
        for _ in range(sub):
            wp.capture_launch(cap.graph)
            q, v = wd.qpos.numpy().copy(), wd.qvel.numpy().copy()
            # xpos / xquat lag qpos by one step, so poses come from qpos
            if scene == "strike_flap":
                h = q[:, m.jnt_qposadr[m.joint("h").id]]
                hv = v[:, m.jnt_dofadr[m.joint("h").id]]
                tip = np.stack((q[:, fq], np.full(n, 0.06)), 1)                  # tip centre from the hinge, (x, z)
                nrm = np.stack((-np.cos(h), np.sin(h)), 1)                       # plate normal toward the finger
                up = np.stack((np.sin(h), np.cos(h)), 1)
                S["dist"].append((tip * nrm).sum(1)); S["along"].append((tip * up).sum(1))
                S["pv"].append(np.abs(hv) * SIDE); S["pw"].append(np.abs(hv)); S["q"].append(h)
                S["pz"].append(np.zeros(n))
            else:
                p, Q = q[:, a:a + 3], rot(q[:, a + 3:a + 7])
                S["pv"].append(np.linalg.norm(v[:, :3], axis=1)); S["pw"].append(np.linalg.norm(v[:, 3:6], axis=1))
                # lowest point of the plate's true box (root half for the hinge scene)
                hx = SIDE / 2
                xs = (-hx, hx) if scene != "hinge" else (-hx, -0.001)
                cor = np.array([[x, y, z] for x in xs for y in (-hx, hx) for z in (-t / 2, t / 2)])
                S["pz"].append((p[:, None, 2] + np.einsum("nij,cj->nci", Q, cor)[..., 2]).min(1))
                if fid >= 0:
                    rel = np.stack((np.zeros(n), np.zeros(n), -q[:, fq]), 1) - p
                    loc = np.einsum("nji,nj->ni", Q, rel)
                    S["dist"].append(loc[:, 2]); S["along"].append(np.abs(loc[:, :2]).max(1))
                else:
                    S["q"].append(q[:, m.jnt_qposadr[m.joint("h").id]])
            S["fv"].append(v[:, fv] if fid >= 0 else v[:, -1])
            S["ncon"].append(int(wd.nacon.numpy()[0])); S["nefc"].append(int(wd.nefc.numpy().max()))
    X = {k: np.array(v) for k, v in S.items() if v}
    bad = ~np.isfinite(X["pv"]).all(0) | (np.nan_to_num(X["pv"], nan=1e9).max(0) > 50)
    out = {"scene": scene, "t_mm": t * 1e3, "shell_mm": shell * 1e3, "solref": solref, "sub": sub, "arm": arm,
           "solref_eff": solref if ARMS[arm][0] == "discrete" else max(solref, 2 * dt), "dt": dt,
           "overflow": bool(X["ncon"].max() >= 64 * n or X["nefc"].max() >= 256), "bad": float(bad.mean()), "by": []}
    tail = slice(int(len(X["pv"]) * 0.75), None)
    for c in cond:
        s = (val == c) & ~bad
        row = {"cond": c, "n": int((val == c).sum()), "ok": int(s.sum())}
        if s.any():
            row["plate_v"] = float(np.percentile(X["pv"][:, s].max(0), 95))
            row["table_mm"] = float(np.median(np.maximum(0, -X["pz"][:, s]).max(0)) * 1e3)
            if fid >= 0:
                on = X["along"][:, s] < (SIDE if scene == "strike_flap" else SIDE / 2)
                if scene == "strike_flap":
                    on &= X["along"][:, s] > 0
                D = np.where(on, X["dist"][:, s], np.inf)                        # tip centre to the plate's mid-plane
                row["depth_mm"] = float(np.median(np.maximum(0, R + t / 2 - D).max(0)) * 1e3)
                row["depth_max_mm"] = float(np.maximum(0, R + t / 2 - D).max() * 1e3)
                row["poke"] = float((D < R - t / 2).any(0).mean())
                row["tunnel"] = float((D < -t / 2).any(0).mean())
                row["stuck"] = float((D[-1] < 0).mean())                         # ends on the wrong side
                row["hold_depth_mm"] = float(np.median(np.maximum(0, R + t / 2 - D[tail]).mean(0)) * 1e3)
                row["chatter_f"] = float(np.median(X["fv"][tail][:, s].std(0)))
            row["chatter_p"] = float(np.median(np.sqrt((X["pv"][tail][:, s] ** 2).mean(0))))
            row["chatter_pw"] = float(np.median(np.sqrt((X["pw"][tail][:, s] ** 2).mean(0))))
            if scene == "hinge":
                row["hinge_deg"] = float(np.degrees(np.median(X["q"][-1, s])))
                row["hinge_err_deg"] = float(np.degrees(np.median(np.abs(X["q"][-1, s] - np.radians(170)))))
                i = int(0.45 / dt)
                row["settle_v"] = float(np.median(X["pv"][i - int(0.1 / dt):i, s].max(0)))
        out["by"].append(row)
    return out


def dump_params(path):
    """Every numeric mjModel / mjOption field of each scene, to diff between the versions."""
    z = {}
    for sc in ("strike_table", "strike_flap", "press", "hinge"):
        m = mujoco.MjModel.from_xml_string(mjcf(sc, 0.002, 0.007, 0.01, FRAME / 6))
        for o, pre in ((m, ""), (m.opt, "opt.")):
            for f in dir(o):
                if f.startswith("_") or f in ("names", "paths", "text_data"):
                    continue
                try:
                    v = getattr(o, f)
                    if not callable(v) and np.asarray(v).dtype.kind in "fiub":
                        z[f"{sc}/{pre}{f}"] = np.asarray(v)
                except Exception:
                    pass
    np.savez_compressed(path, **z)


def cradle(xml: str):
    """MuJoCo's own 3 mm plate example: does the last plate move (hit passed on) or not, flag off / on."""
    for spec in (False, True):
        m = mujoco.MjModel.from_xml_path(xml)
        bit = int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
        m.opt.enableflags = (m.opt.enableflags | bit) if spec else (m.opt.enableflags & ~bit)
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        wm, wd = mjw.put_model(m), mjw.put_data(m, d, nworld=1, nconmax=64, njmax=256)
        with wp.ScopedCapture() as cap:
            mjw.step(wm, wd)
        crossed, q5, finite = False, 0.0, True
        for _ in range(200):
            wp.capture_launch(cap.graph)
            q = wd.qpos.numpy()[0]
            finite &= bool(np.isfinite(q).all())
            x = np.array([-0.04, -0.02, 0, 0.02, 0.04]) - np.sin(q + np.radians([58, 0, 0, 0, 0]))  # plate centres' x
            crossed |= bool((np.diff(x) < 0).any()); q5 = max(q5, abs(q[4]))
        print(f"[cradle] speculative={spec}: plates passed through each other: {crossed}; "
              f"last plate swung {np.degrees(q5):.1f} deg; finite {finite}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", default="strike_table,strike_flap,press,hinge")
    ap.add_argument("--thick", default="1,2,3,5"); ap.add_argument("--shells", default="0,7")
    ap.add_argument("--subs", default="1,2,4,6"); ap.add_argument("--solrefs", default="0.02,0.01,0.005")
    ap.add_argument("--cradle", default=""); ap.add_argument("--speed_worlds", type=int, default=4096)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    wp.config.quiet = True
    wp.init()
    print(f"[bench] mujoco {mujoco.__version__}  warp {wp.__version__}  {wp.get_preferred_device().name}", flush=True)
    dump_params(a.out.with_suffix(".params.npz"))
    if a.cradle:
        cradle(a.cradle)
    f = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
    res = {"mujoco": mujoco.__version__, "gpu": wp.get_preferred_device().name, "cells": [], "speed": []}
    for arm in a.arms.split(","):
        for sc in a.scenes.split(","):
            t0 = time.time()
            for t in f(a.thick):
                for sh in f(a.shells):
                    for sub in (int(x) for x in f(a.subs)):
                        for sr in f(a.solrefs):
                            res["cells"].append(run(sc, t / 1e3, sh / 1e3, sr, sub, arm))
            c = [x for x in res["cells"] if x["arm"] == arm and x["scene"] == sc]
            print(f"[bench] {arm} {sc}: {len(c)} cells {time.time() - t0:.0f} s, unstable {sum(x['bad'] > 0 for x in c)}, "
                  f"overflow {sum(x['overflow'] for x in c)}", flush=True)
            a.out.write_text(json.dumps(res))
        if a.speed_worlds:
            v = run("press", 0.002, 0.0, 0.02, 6, arm, nrep=a.speed_worlds // len(LOADS), record=False)
            res["speed"].append({"arm": arm, "world_steps_per_s": v})
            print(f"[bench] {arm} speed {v:.3g} world-steps/s", flush=True)
        a.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
