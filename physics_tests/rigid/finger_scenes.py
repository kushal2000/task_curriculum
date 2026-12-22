"""Scripted fingertip on one plate, with either setup's plates, frictions, hinge and time step (no robot, no policy).

    <isaac sim python> finger_scenes.py --plates yibo|kushal --timing yibo|kushal --scene strike_table|strike_flap|press --out x.json --headless

press: the fingertip pushed down on the plate on the table with a force ramped 0 -> F in 0.5 s and held 1.5 s.
Copied from task_curriculum/experiments/dec10_mujoco4/physx_strike.py (2026-12-21); its notes:

The scene is rigid_bench.py's, built in USD: a 0.1 kg capsule fingertip (R 8 mm, 40 mm shaft behind it, no gravity)
on a prismatic joint with an implicit PD drive (kp 500, critical damping, 60 N cap); a 10 cm plate of 2 kg/m^2 lying
on the table (strike_table) or hinged at its lower edge, upright (strike_flap). Frictions as rigid_bench (max combine).
The contact shell is PhysX's rest offset on the plate (as in training); contact offset = rest offset + margin.
Solver as task.yaml (TGS, 8 position / 0 velocity iterations, bounce threshold 0.2, no CCD).
Arms: P120 1/120 s, 2 mm margin (repo default) | P480 1/480 s, 0.5 mm margin (Kushal) | P480m2 1/480 s, 2 mm margin.
Every (thickness, shell, speed, repeat) is its own env in one scene; states are read after every physics step.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--plates", required=True, choices=("yibo", "kushal")); ap.add_argument("--timing", required=True, choices=("yibo", "kushal"))
ap.add_argument("--scene", required=True, choices=("strike_table", "strike_flap", "press"))
ap.add_argument("--shells", default=None, help="[m], comma list"); ap.add_argument("--thick", default=None); ap.add_argument("--weights", default=None)
ap.add_argument("--friction", default=None, choices=("yibo", "kushal")); ap.add_argument("--hinge", default=None, choices=("yibo", "kushal"))
ap.add_argument("--margin", type=float, default=None, help="[m] contact margin of plate and finger (None: the timing's)")
ap.add_argument("--hz", type=int, default=None, help="physics rate, a multiple of 60 (None: the timing's)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--rep", type=int, default=16)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R, TIP_LEN, FINGER_M, KP = 0.008, 0.04, 0.1, 500.0          # as rigid_bench.py
SIDE = 0.10
# (thickness, shell, areal density) cells: the corners and middle of each setup's training range; friction plate-table and plate-finger
if args.plates == "yibo":
    CELLS = [(0.001, s, w) for s in (0.0, 0.005, 0.010) for w in (1.0, 3.16, 10.0)]
    MU, MU_TIP = 0.3535533905932738, 0.6123724356957945
    HINGE = lambda w: (6.32e-5, 6.32e-3); ARMATURE = 1.0e-3     # 2 x geometric-mean B and C  # noqa: E731
else:
    CELLS = [(t, 0.0, w) for t in (0.001, 0.003, 0.005) for w in (0.06, 0.3, 1.5)]
    MU, MU_TIP = 0.55, 0.60                                     # cloth_min: min(0.6, 0.55), min(0.6, 0.9)
    HINGE = lambda w: (2 * 3.9 * w * 9.81 * 0.016 ** 3, 0.245 * 2 * 3.9 * w * 9.81 * 0.016 ** 3); ARMATURE = 1.0e-7  # noqa: E731
# one switch at a time (None: the setup's own value)
if args.shells is not None or args.thick is not None or args.weights is not None:
    f_ = lambda v, d: d if v is None else [float(x) for x in v.split(",")]  # noqa: E731
    CELLS = [(t, s, w) for t in f_(args.thick, sorted({c[0] for c in CELLS})) for s in f_(args.shells, sorted({c[1] for c in CELLS}))
             for w in f_(args.weights, sorted({c[2] for c in CELLS}))]
if args.friction == "yibo":
    MU, MU_TIP = 0.3535533905932738, 0.6123724356957945
elif args.friction == "kushal":
    MU, MU_TIP = 0.55, 0.60
if args.hinge == "yibo":       # damping and armature only; the spring stays the setup's
    k_ = HINGE; HINGE = lambda w: (k_(w)[0], 6.32e-3); ARMATURE = 1.0e-3  # noqa: E731
elif args.hinge == "kushal":
    k_ = HINGE; HINGE = lambda w: (k_(w)[0], 2.1e-5); ARMATURE = 1.0e-7  # noqa: E731
TABLE = args.scene != "strike_flap"
PRESS = args.scene == "press"
SPEEDS = (1.0, 2.0, 5.0, 10.0, 20.0) if PRESS else (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0)   # press: forces [N]
FRAME = 1.0 / 120.0
ARMS = {"yibo": (1, 0.002), "kushal": (4, 0.0005)}  # substeps per 1/120 s frame, contact margin (plate and finger)
SPACING, BACK = 0.6, 0.2                                  # env pitch; finger base this far behind its tip at q = 0


def material(stage, path, mu):
    m = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu); api.CreateDynamicFrictionAttr(mu); api.CreateRestitutionAttr(0.0)
    px = PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim())
    px.CreateFrictionCombineModeAttr().Set("max"); px.CreateRestitutionCombineModeAttr().Set("min")
    return m


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def offsets(prim, rest, contact):
    c = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    c.CreateRestOffsetAttr().Set(float(rest)); c.CreateContactOffsetAttr().Set(float(contact))


def body(stage, path, mass, inertia=None):
    p = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(p)
    m = UsdPhysics.MassAPI.Apply(p); m.CreateMassAttr(float(mass))
    if inertia is not None:
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    return p


def finger_usd(path, margin):
    """Fixed base + prismatic joint along +z; tip centre at the tip body's origin, shaft along +z (behind it)."""
    st = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(st, "/finger").GetPrim(); st.SetDefaultPrim(root)
    base = body(st, "/finger/base", 0.1, (1e-4, 1e-4, 1e-4))
    UsdPhysics.ArticulationRootAPI.Apply(base)  # on the root body: fix_root_link adds its world joint
    PhysxSchema.PhysxArticulationAPI.Apply(base).CreateEnabledSelfCollisionsAttr().Set(False)
    tip = body(st, "/finger/tip", FINGER_M)
    PhysxSchema.PhysxRigidBodyAPI.Apply(tip).CreateDisableGravityAttr().Set(True)
    cap = UsdGeom.Capsule.Define(st, "/finger/tip/collider")
    cap.CreateRadiusAttr(R); cap.CreateHeightAttr(TIP_LEN); cap.CreateAxisAttr("Z")
    cap.AddTranslateOp().Set(Gf.Vec3d(0, 0, TIP_LEN / 2))
    UsdPhysics.CollisionAPI.Apply(cap.GetPrim()); offsets(cap.GetPrim(), 0.0, margin)
    bind(cap.GetPrim(), material(st, "/finger/mat", MU_TIP))
    j = UsdPhysics.PrismaticJoint.Define(st, "/finger/f")
    j.CreateBody0Rel().SetTargets(["/finger/base"]); j.CreateBody1Rel().SetTargets(["/finger/tip"]); j.CreateAxisAttr("Z")
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateTypeAttr("force"); d.CreateStiffnessAttr(KP); d.CreateDampingAttr(2 * np.sqrt(KP * FINGER_M)); d.CreateMaxForceAttr(60.0)
    st.GetRootLayer().Save()


def flap_usd(path, t, shell, density, margin):
    """Fixed base + revolute joint about +y at the plate's lower edge; the plate stands along +z, thickness along x."""
    st = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(st, "/flap").GetPrim(); st.SetDefaultPrim(root)
    base = body(st, "/flap/base", 0.1, (1e-4, 1e-4, 1e-4))
    UsdPhysics.ArticulationRootAPI.Apply(base)
    PhysxSchema.PhysxArticulationAPI.Apply(base).CreateEnabledSelfCollisionsAttr().Set(False)
    pl = body(st, "/flap/plate", density * SIDE * SIDE)
    c = UsdGeom.Cube.Define(st, "/flap/plate/collider"); c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(0, 0, SIDE / 2)); c.AddScaleOp().Set(Gf.Vec3f(t, SIDE, SIDE))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim()); offsets(c.GetPrim(), shell, shell + margin)
    bind(c.GetPrim(), material(st, "/flap/mat", MU))
    j = UsdPhysics.RevoluteJoint.Define(st, "/flap/h")
    j.CreateBody0Rel().SetTargets(["/flap/base"]); j.CreateBody1Rel().SetTargets(["/flap/plate"]); j.CreateAxisAttr("Y")
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTypeAttr("force"); d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(0.0)
    st.GetRootLayer().Save()


def rot(q):  # wxyz -> (N, 3, 3)
    w, x, y, z = q.T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(-1, 3, 3)


def main():
    sub, margin = ARMS[args.timing]
    margin = margin if args.margin is None else args.margin
    sub = sub if args.hz is None else round(args.hz * FRAME)
    dt = FRAME / sub
    scene = args.scene
    cells = CELLS
    nrep = args.rep
    val1 = np.repeat(np.array(SPEEDS), nrep); frac1 = np.tile((np.arange(nrep) + 0.5) / nrep, len(SPEEDS))
    per = len(val1)
    n = per * len(cells)
    val, frac = np.tile(val1, len(cells)), np.tile(frac1, len(cells))
    T_ = np.repeat([c[0] for c in cells], per); SH = np.repeat([c[1] for c in cells], per)
    DEN = np.repeat([c[2] for c in cells], per)

    sim = SimulationContext(SimulationCfg(dt=dt, device="cuda:0", gravity=(0.0, 0.0, -9.81), physx=PhysxCfg(
        solver_type=1, min_position_iteration_count=8, max_position_iteration_count=8,
        min_velocity_iteration_count=0, max_velocity_iteration_count=0, bounce_threshold_velocity=0.2,
        friction_offset_threshold=0.04, friction_correlation_distance=0.025, enable_ccd=False,
        gpu_max_rigid_patch_count=2 ** 21)))
    stage = sim.stage
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"physx_strike_{os.getpid()}"; tmp.mkdir(parents=True, exist_ok=True)
    finger_usd(tmp / "finger.usda", margin)

    # table: one static slab, top at z = 0, spanning every env
    cols = int(np.ceil(np.sqrt(n)))
    tb = sim_utils.CuboidCfg(size=(cols * SPACING + 1, cols * SPACING + 1, 0.1),
                             collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=margin, rest_offset=0.0),
                             physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=MU, dynamic_friction=MU,
                                                                             restitution=0.0, friction_combine_mode="max"))
    tb.func("/World/table", tb, translation=((cols - 1) * SPACING / 2, (cols - 1) * SPACING / 2, -0.05))
    origin = np.array([[(i % cols) * SPACING, (i // cols) * SPACING] for i in range(n)])

    # envs grouped by (thickness, shell): /World/g<k>_e<j>
    for i in range(n):
        k, j = divmod(i, per)
        UsdGeom.Xform.Define(stage, f"/World/g{k}_e{j}").AddTranslateOp().Set(Gf.Vec3d(*origin[i], 0.0))
    for k, (t, s, w) in enumerate(cells):
        if TABLE:
            cfg = sim_utils.CuboidCfg(size=(SIDE, SIDE, t), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                      mass_props=sim_utils.MassPropertiesCfg(mass=w * SIDE * SIDE),
                                      collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=s + margin, rest_offset=s),
                                      physics_material=sim_utils.RigidBodyMaterialCfg(
                                          static_friction=MU, dynamic_friction=MU, restitution=0.0, friction_combine_mode="max"))
            cfg.func(f"/World/g{k}_e.*/plate", cfg, translation=(0.0, 0.0, s + t / 2))
            fcfg = sim_utils.UsdFileCfg(usd_path=str(tmp / "finger.usda"),
                                        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True))
            fcfg.func(f"/World/g{k}_e.*/finger", fcfg, translation=(0.0, 0.0, BACK))
        else:
            p = tmp / f"flap_{k}.usda"; flap_usd(p, t, s, w, margin)
            c = sim_utils.UsdFileCfg(usd_path=str(p), articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True))
            c.func(f"/World/g{k}_e.*/flap", c, translation=(0.0, 0.0, 0.012 + s))
            fcfg = sim_utils.UsdFileCfg(usd_path=str(tmp / "finger.usda"),
                                        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True))
            # rotate -90 deg about y: the joint's +z (and the shaft) point along -x, so the tip moves +x as q falls
            fcfg.func(f"/World/g{k}_e.*/finger", fcfg, translation=(-BACK, 0.0, 0.012 + s + 0.06),
                      orientation=(np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0))
    kd = 2.0 * np.sqrt(KP * FINGER_M)
    act = {"f": ImplicitActuatorCfg(joint_names_expr=["f"], stiffness=0.0 if PRESS else KP, damping=0.2 if PRESS else kd, effort_limit_sim=60.0,
                                    velocity_limit_sim=100.0, armature=0.0, friction=0.0)}
    finger = Articulation(ArticulationCfg(prim_path="/World/g.*_e.*/finger", spawn=None, actuators=act))
    if TABLE:
        plate = RigidObject(RigidObjectCfg(prim_path="/World/g.*_e.*/plate", spawn=None))
    else:
        plate = Articulation(ArticulationCfg(prim_path="/World/g.*_e.*/flap", spawn=None, actuators={
            "h": ImplicitActuatorCfg(joint_names_expr=["h"], stiffness=0.0, damping=0.0, armature=ARMATURE, friction=0.0,
                                     velocity_limit_sim=1000.0, effort_limit_sim=1e6)}))
    sim.reset()
    for path in ("/World/g0_e0/finger", "/World/g0_e0/plate", "/World/g0_e0/flap"):
        for pr in Usd.PrimRange(stage.GetPrimAtPath(path)) if stage.GetPrimAtPath(path) else []:
            if pr.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI(pr)
                print(f"[physx] {pr.GetPath()}: PhysxCollisionAPI {pr.HasAPI(PhysxSchema.PhysxCollisionAPI)}, rest "
                      f"{c.GetRestOffsetAttr().Get()}, contact {c.GetContactOffsetAttr().Get()}", flush=True)
    assert finger.num_instances == n and plate.num_instances == n, (finger.num_instances, plate.num_instances, n)
    # env order of the views vs ours, from the plates; the finger bases must agree
    pp = plate.data.root_pos_w.cpu().numpy()[:, :2]
    order = np.array([int(np.argmin(np.linalg.norm(origin - x, axis=1))) for x in pp])
    assert len(set(order.tolist())) == n and np.abs(origin[order] - pp).max() < 1e-4
    fp = finger.data.root_pos_w.cpu().numpy()[:, :2] + (np.array([BACK, 0.0]) if scene == "strike_flap" else 0.0)
    assert np.abs(origin[order] - fp).max() < 1e-4, "finger view order differs from plate view order"
    org = origin[order]
    val, frac, T_, SH, DEN = val[order], frac[order], T_[order], SH[order], DEN[order]
    if not TABLE:
        kd_h = np.array([HINGE(w) for w in DEN], np.float32)
        plate.write_joint_stiffness_to_sim(torch.tensor(kd_h[:, :1], device=plate.device))
        plate.write_joint_damping_to_sim(torch.tensor(kd_h[:, 1:], device=plate.device))
        v = plate.root_physx_view
        print(f"[physx] hinge k {v.get_dof_stiffnesses().min():.3g}-{v.get_dof_stiffnesses().max():.3g}, d {v.get_dof_dampings().min():.3g}-"
              f"{v.get_dof_dampings().max():.3g}, armature {v.get_dof_armatures().max():.3g}", flush=True)
    m_ = plate.root_physx_view.get_masses().sum(1).cpu().numpy() - (0.0 if TABLE else 0.1)
    assert np.allclose(m_, DEN * SIDE * SIDE, rtol=1e-3), (m_[:5], DEN[:5])

    # rigid_bench.run's start / target, in its slide coordinate qm (tip along -z for the table, +x for the flap);
    # here the joint q = -qm - BACK for both (the finger base sits BACK behind, joint +z pointing back)
    surf = np.where(TABLE, SH + T_, -T_ / 2)   # the plate face (past the shell)
    gap = SH + 0.001 + 0.0005 * frac if PRESS else SH + 0.004 + val * (0.05 + FRAME * frac)
    if TABLE:
        start, stop = -(surf + R + gap), -(surf + R) + 0.005
    else:
        start, stop = surf - R - gap, surf - R + 0.040
    lag = kd * val / KP
    T = 2.0 if PRESS else float((gap / val).max()) + 0.3
    drive = lambda k: -val * min(1.0, k * FRAME / 0.5)  # press: joint +z points up  # noqa: E731

    def target(tm):
        inner = np.minimum(start + val * tm, stop)
        return np.where(inner >= stop - 1e-9, stop, inner + lag)

    dev = finger.device
    tt = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
    finger.write_joint_state_to_sim(tt(-start - BACK)[:, None], tt(0 * val if PRESS else -val)[:, None])
    if not PRESS:
        finger.set_joint_position_target(tt(-target(FRAME) - BACK)[:, None])
    finger.write_data_to_sim()
    frames = int(np.ceil(T / FRAME))
    hx = SIDE / 2
    zc = np.stack([np.array([[x, y, z] for x in (-hx, hx) for y in (-hx, hx) for z in (-ti / 2, ti / 2)])
                   for ti in T_])                                                   # plate corners, (n, 8, 3)
    S = {k: [] for k in ("dist", "along", "pv", "pz")}
    t0 = time.time()
    for k in range(frames):
        if PRESS:
            finger.set_joint_effort_target(tt(drive(k + 1))[:, None])
        else:
            finger.set_joint_position_target(tt(-target((k + 1) * FRAME) - BACK)[:, None])
        finger.write_data_to_sim()
        for _ in range(sub):
            sim.step(render=False)
            finger.update(dt); plate.update(dt)
            qm = -finger.data.joint_pos[:, 0].cpu().numpy() - BACK
            if scene == "strike_flap":
                h = plate.data.joint_pos[:, 0].cpu().numpy(); hv = plate.data.joint_vel[:, 0].cpu().numpy()
                tip = np.stack((qm, np.full(n, 0.06)), 1)
                nrm = np.stack((-np.cos(h), np.sin(h)), 1); up = np.stack((np.sin(h), np.cos(h)), 1)
                S["dist"].append((tip * nrm).sum(1)); S["along"].append((tip * up).sum(1))
                S["pv"].append(np.abs(hv) * SIDE); S["pz"].append(np.zeros(n))
            else:
                p = plate.data.root_pos_w.cpu().numpy() - np.c_[org, np.zeros(n)]
                Q = rot(plate.data.root_quat_w.cpu().numpy())
                S["pv"].append(np.linalg.norm(plate.data.root_lin_vel_w.cpu().numpy(), axis=1))
                hx = SIDE / 2
                S["pz"].append((p[:, None, 2] + np.einsum("nij,ncj->nci", Q, zc)[..., 2]).min(1))
                rel = np.stack((np.zeros(n), np.zeros(n), -qm), 1) - p
                loc = np.einsum("nji,nj->ni", Q, rel)
                S["dist"].append(loc[:, 2]); S["along"].append(np.abs(loc[:, :2]).max(1))
    X = {k: np.array(v) for k, v in S.items()}
    print(f"[physx] plates {args.plates}, timing {args.timing}, {scene}: {n} envs, {frames} frames x {sub} steps, {time.time() - t0:.0f} s", flush=True)
    bad = ~np.isfinite(X["pv"]).all(0) | (np.nan_to_num(X["pv"], nan=1e9).max(0) > 50)
    out = {"engine": "physx", "plates": args.plates, "timing": args.timing, "scene": scene, "dt": dt, "margin_mm": margin * 1e3, "cells": []}
    for (t, s, w) in cells:
        cell = {"t_mm": t * 1e3, "shell_mm": s * 1e3, "density": w, "by": []}
        for c in SPEEDS:
            sel = (val == c) & (T_ == t) & (SH == s) & (DEN == w)
            ok = sel & ~bad
            row = {"cond": c, "n": int(sel.sum()), "ok": int(ok.sum())}
            if ok.any():
                on = X["along"][:, ok] < (SIDE if scene == "strike_flap" else SIDE / 2)
                if scene == "strike_flap":
                    on &= X["along"][:, ok] > 0
                D = np.where(on, X["dist"][:, ok], np.inf)
                row["depth_mm"] = float(np.median(np.maximum(0, R + t / 2 - D).max(0)) * 1e3)
                if PRESS:   # steady: the last 0.5 s of the hold
                    last = np.maximum(0, R + t / 2 - D)[-60 * sub:]
                    row["steady_mm"] = float(np.median(np.median(last, 0)) * 1e3)
                    row["through_share"] = float((np.median(last, 0) > t).mean())
                    row["off_plate"] = float((~on[-60 * sub:]).all(0).mean())
                row["depth_max_mm"] = float(np.maximum(0, R + t / 2 - D).max() * 1e3)
                row["poke"] = float((D < R - t / 2).any(0).mean())
                row["tunnel"] = float((D < -t / 2).any(0).mean())
                row["stuck"] = float((D[-1] < 0).mean())
                row["plate_v"] = float(np.percentile(X["pv"][:, ok].max(0), 95))
                row["table_mm"] = float(np.median(np.maximum(0, -X["pz"][:, ok]).max(0)) * 1e3)
            cell["by"].append(row)
        out["cells"].append(cell)
        print(f"[physx] t {t * 1e3:.0f} mm shell {s * 1e3:.0f} mm {w:g} kg/m2: " + "  ".join(
            f"{r['cond']}:{100 * r.get('tunnel', float('nan')):.0f}%/{r.get('depth_mm', float('nan')):.1f}" for r in cell["by"]),
            flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))


main()
os._exit(0)  # app.close() hangs in this container; the result is already written
