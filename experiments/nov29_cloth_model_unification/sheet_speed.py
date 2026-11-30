"""Physics throughput of one rigid-sheet family member in PhysX: simple hinge, n-flaps or n-mesh, sheet + table only.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov29_cloth_model_unification/sheet_speed.py --headless --family mesh --n 4 --num_envs 4096

Every family is built the same way (the only difference is the hinge pattern):
  * a 0.2 m square sheet, 2 mm thick, areal density 0.5 kg/m^2 (density on the colliders), convex-hull plates
    (``backends/rigid/assets._prism``), contact offset 0.5 mm, rest offset 0;
  * every crease a revolute joint about the crease line on the top face (``assets._revolute``) with an angular
    drive: stiffness B x (crease length / distance across it), B = w g c^3 at bending length c = 20 mm, damping
    tau x stiffness (tau 0.3 s); no limits;
  * plates that share a joint do not collide; every other plate pair does (self-collision on);
  * hinge and n-flaps are PhysX articulations (their crease graph is a tree); n-mesh has loops, so its triangles are
    free rigid bodies joined by the same revolute joints (maximal coordinates).
Families: ``hinge`` (box2, 1 joint), ``flaps`` (the centre crease + n/2 non-crossing random creases per half,
n + 1 joints), ``mesh`` (n x n cells, each split into 4 triangles by both diagonals, 4n^2 + 2n(n-1) joints).

The sheet rests on a table; every ``--kick_every`` physics steps every plate gets a random velocity (up to
``--kick_speed``), so contacts and joints stay busy. Timed: ``--steps`` physics steps after ``--warmup``, CUDA
synchronised. Physics at 1/480 s, TGS 8 position / 0 velocity iterations (the training recipe's); env-steps/s =
physics steps/s x envs / 8 (8 substeps per 60 Hz policy step). Prints one JSON line (also --out).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIDE, THICK, AREAL, C_BEND, TAU = 0.2, 0.002, 0.5, 0.02, 0.3


# ---------------------------------------------------------------- geometry (sheet frame, metres, centred at 0)

def _area(p):
    return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))


def _centroid(p):
    a = _area(p)
    cx = sum((p[i][0] + p[(i + 1) % len(p)][0]) * (p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1])
             for i in range(len(p))) / (6 * a)
    cy = sum((p[i][1] + p[(i + 1) % len(p)][1]) * (p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1])
             for i in range(len(p))) / (6 * a)
    return np.array([cx, cy])


def _split(poly, a, b):
    """Split convex CCW ``poly`` by the line a -> b (a, b on its boundary): two CCW polygons."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    side = lambda v: float(np.cross(d, np.asarray(v) - a))  # noqa: E731
    left, right = [], []
    n = len(poly)
    for i in range(n):
        v, w = np.asarray(poly[i], float), np.asarray(poly[(i + 1) % n], float)
        sv, sw = side(v), side(w)
        if sv >= -1e-12:
            left.append(tuple(v))
        if sv <= 1e-12:
            right.append(tuple(v))
        if (sv > 1e-12 and sw < -1e-12) or (sv < -1e-12 and sw > 1e-12):
            t = sv / (sv - sw)
            x = tuple(v + t * (w - v))
            left.append(x)
            right.append(x)
    dedup = lambda P: [P[i] for i in range(len(P)) if np.linalg.norm(np.subtract(P[i], P[i - 1])) > 1e-9]  # noqa: E731
    return dedup(left), dedup(right)


def _inside(poly, q, eps=1e-9):
    return all(float(np.cross(np.subtract(poly[(i + 1) % len(poly)], poly[i]), np.subtract(q, poly[i]))) >= -eps
               for i in range(len(poly)))


def _pieces_and_joints(creases, outline):
    """Cut ``outline`` (CCW) by straight creases (each splits exactly one current piece; for the mesh family the
    caller passes already-final triangles instead). Joint for every crease between the two pieces on its sides."""
    pieces = [list(outline)]
    for a, b in creases:
        mid = 0.5 * (np.asarray(a) + np.asarray(b))
        for i, p in enumerate(pieces):
            if _inside(p, mid, eps=1e-7) and abs(_area(_split(p, a, b)[0])) > 1e-10 and abs(_area(_split(p, a, b)[1])) > 1e-10:
                l, r = _split(p, a, b)
                pieces[i:i + 1] = [l, r]
                break
    return pieces, _joints_from(pieces, creases)


def _joints_from(pieces, creases):
    joints = []
    for a, b in creases:
        a, b = np.asarray(a, float), np.asarray(b, float)
        mid, d = 0.5 * (a + b), (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]]) * 1e-5
        i0 = next(i for i, p in enumerate(pieces) if _inside(p, mid + nrm))
        i1 = next(i for i, p in enumerate(pieces) if _inside(p, mid - nrm))
        joints.append((i0, i1, tuple(a), tuple(b)))
    return joints


def hinge_sheet():
    h = SIDE / 2
    outline = [(-h, -h), (h, -h), (h, h), (-h, h)]
    return _pieces_and_joints([((0.0, -h), (0.0, h))], outline)


def flaps_sheet(n, rng):
    """Centre crease + n/2 non-crossing random creases per half (ends on two different non-centre edges)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from illustrate_families import random_creases   # units of L = SIDE / 2, left half

    h = SIDE / 2
    outline = [(-h, -h), (h, -h), (h, h), (-h, h)]
    creases = [((0.0, -h), (0.0, h))]
    for sx in (-1, 1):
        k = n // 2
        # k <= 2: the figure's sampler (random nesting / side-by-side). Larger k: nested creases (always valid, fast) --
        # for throughput only the crease COUNT and validity matter, not their arrangement.
        cs = random_creases(rng, k) if k <= 2 else nested_creases(rng, k)
        for a, b in cs:
            creases.append(((-sx * a[0] * h, a[1] * h), (-sx * b[0] * h, b[1] * h)))
    return _pieces_and_joints(creases, outline)


def nested_creases(rng, k):
    """k nested non-crossing creases of the LEFT half (units of L): ends k on the upper part of the boundary path
    (top edge, upper outer edge) and k on the lower part, paired outermost-first; both ends never on the outer edge."""
    from illustrate_families import boundary_point

    while True:
        # stratified: one end per stratum of each part of the boundary path, jittered within its stratum -- keeps
        # neighbouring creases apart, so many creases still leave no sliver plates
        # ends on the top edge (t in [0, 1]) and the bottom edge (t in [2, 3]) only: with many creases the innermost
        # ones would otherwise have both ends on the outer edge (not allowed)
        su = np.linspace(0.06, 0.97, k + 1)
        sl = np.linspace(2.03, 2.94, k + 1)
        up = su[:-1] + rng.uniform(0.15, 0.85, k) * np.diff(su)
        lo = (sl[:-1] + rng.uniform(0.15, 0.85, k) * np.diff(sl))[::-1]
        ok = True
        out = []
        for tu, tl in zip(up, lo):
            (pa, ea), (pb, eb) = boundary_point(tu), boundary_point(tl)
            if ea == eb:
                ok = False
                break
            out.append((pa, pb))
        if ok:
            return out


def mesh_sheet(n):
    """n x n cells, each split into 4 triangles around its centre (both diagonals); a joint on every shared edge."""
    h, s = SIDE / 2, SIDE / n
    tris, edges = [], {}
    for i in range(n):
        for j in range(n):
            x0, y0 = -h + i * s, -h + j * s
            c = (x0 + s / 2, y0 + s / 2)
            corners = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]
            for k in range(4):
                tri = [corners[k], corners[(k + 1) % 4], c]
                idx = len(tris)
                tris.append(tri)
                for e in ((corners[k], corners[(k + 1) % 4]), (corners[(k + 1) % 4], c), (c, corners[k])):
                    key = tuple(sorted((tuple(np.round(e[0], 9)), tuple(np.round(e[1], 9)))))
                    edges.setdefault(key, []).append(idx)
    joints = [(ts[0], ts[1], k[0], k[1]) for k, ts in edges.items() if len(ts) == 2]
    return tris, joints


# ---------------------------------------------------------------- USD

def write_sheet_usd(path, pieces, joints, articulated):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    sys.path.insert(0, str(ROOT))
    from isaacsimenvs.tasks.cloth.backends.rigid import assets

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = "/Sheet"
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    if articulated:
        UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(root))
        PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(root)).CreateEnabledSelfCollisionsAttr(True)
    w = AREAL
    bend = w * 9.81 * C_BEND ** 3                               # bending rigidity B [N m]
    for i, poly in enumerate(pieces):
        poly = poly if _area(poly) > 0 else poly[::-1]
        bp = f"{root}/body_{i}"
        prim = UsdGeom.Xform.Define(stage, bp).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(float(AREAL / THICK))
        col = assets._prism(stage, f"{bp}/collision", [tuple(map(float, v)) for v in poly], THICK, (0.6, 0.7, 0.85))
        pc = PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim())
        pc.CreateContactOffsetAttr(0.0005)
        pc.CreateRestOffsetAttr(0.0)
    # Plates that touch only at a point (a shared corner: every cell centre / grid vertex of the mesh, the centre
    # crease's ends for n-flaps) but are not joined would overlap there by the slab and push apart from the first
    # step: filter those pairs (jointed pairs are already filtered by the joint).
    jointed = {frozenset((i0, i1)) for i0, i1, _a, _b in joints}
    vkey = lambda v: (round(float(v[0]), 7), round(float(v[1]), 7))  # noqa: E731
    verts = [{vkey(v) for v in p} for p in pieces]
    touch = {i: [] for i in range(len(pieces))}
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if frozenset((i, j)) not in jointed and verts[i] & verts[j]:
                touch[i].append(j)
    for i, js in touch.items():
        if js:
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/body_{i}")).CreateFilteredPairsRel().SetTargets(
                [f"{root}/body_{j}" for j in js])
    UsdGeom.Scope.Define(stage, f"{root}/joints")
    cents = [_centroid(p if _area(p) > 0 else p[::-1]) for p in pieces]
    for k, (i0, i1, a, b) in enumerate(joints):
        j = assets._revolute(stage, f"{root}/joints/j{k}", f"{root}/body_{i0}", f"{root}/body_{i1}", a, b, THICK / 2)
        a_, b_ = np.asarray(a), np.asarray(b)
        d = (b_ - a_) / np.linalg.norm(b_ - a_)
        across = sum(abs(float(np.cross(d, cents[i] - a_))) for i in (i0, i1))
        stiff = bend * float(np.linalg.norm(b_ - a_)) / max(across, 1e-6)        # [N m / rad]
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(float(stiff * math.pi / 180.0))               # USD angular gains are per degree
        drive.CreateDampingAttr(float(TAU * stiff * math.pi / 180.0))
        if not articulated:
            j.CreateExcludeFromArticulationAttr(True)
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------- run

def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=("hinge", "flaps", "mesh"), required=True)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--warmup", type=int, default=240)
    p.add_argument("--steps", type=int, default=960)
    p.add_argument("--kick_every", type=int, default=60)
    p.add_argument("--kick_speed", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
    from isaaclab.utils import configclass

    rng = np.random.default_rng(args.seed)
    if args.family == "hinge":
        pieces, joints = hinge_sheet()
    elif args.family == "flaps":
        # no sliver plates (PhysX cannot cook GPU hulls for very thin wedges; make_nflaps.py uses the same rule)
        k = max(1, args.n // 2)
        w_min = min(0.12, 0.6 / (k + 1)) * SIDE / 2
        for _ in range(20000):
            pieces, joints = flaps_sheet(args.n, rng)
            if all(np.linalg.norm(np.roll(np.asarray(p), -1, 0) - np.asarray(p), axis=1).min() >= 0.05 * SIDE / 2 and
                   2 * abs(_area(p)) / np.linalg.norm(np.roll(np.asarray(p), -1, 0) - np.asarray(p), axis=1).max() >= w_min
                   for p in pieces):
                break
    else:
        pieces, joints = mesh_sheet(args.n)
    articulated = args.family != "mesh"
    usd_dir = ROOT / "outputs/cloth_model_unification/usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    usd = usd_dir / f"{args.family}_n{args.n}_s{args.seed}_{os.getpid()}.usda"
    write_sheet_usd(usd, pieces, joints, articulated)

    t0 = time.time()
    sim = SimulationContext(SimulationCfg(
        dt=1.0 / 480.0, device="cuda:0",
        physx=PhysxCfg(solver_type=1, min_position_iteration_count=8, max_position_iteration_count=8,
                       max_velocity_iteration_count=0, enable_ccd=False, bounce_threshold_velocity=0.2,
                       gpu_max_rigid_contact_count=2 ** 24, gpu_max_rigid_patch_count=2 ** 22,
                       gpu_found_lost_pairs_capacity=2 ** 23, gpu_found_lost_aggregate_pairs_capacity=2 ** 25,
                       gpu_total_aggregate_pairs_capacity=2 ** 23, gpu_collision_stack_size=2 ** 28,
                       gpu_heap_capacity=2 ** 27, gpu_temp_buffer_capacity=2 ** 25)))

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table",
                             spawn=sim_utils.CuboidCfg(size=(0.5, 0.5, 0.1), collision_props=sim_utils.CollisionPropertiesCfg()),
                             init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)))
        sheet = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Sheet", spawn=sim_utils.UsdFileCfg(usd_path=str(usd)),
                             init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05 + THICK / 2 + 0.002)))

    scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=0.7, replicate_physics=True))
    sim.reset()
    build_s = time.time() - t0

    import omni.physics.tensors as tensors
    view = tensors.create_simulation_view("torch")
    bodies = view.create_rigid_body_view("/World/envs/env_*/Sheet/body_*")
    nb = bodies.count
    g = torch.Generator(device="cuda:0").manual_seed(args.seed)
    all_idx = torch.arange(nb, dtype=torch.int32, device="cuda:0")

    masses = bodies.get_masses().reshape(-1).to("cuda:0")
    pos_buf = torch.zeros(nb, 3, device="cuda:0")

    def kick():
        """A random velocity change of up to kick_speed on every plate, as a one-step impulse force F = m dv / dt
        (velocities cannot be written to articulation links; forces work on links and free bodies alike)."""
        dv = (torch.rand(nb, 3, device="cuda:0", generator=g) * 2 - 1) * args.kick_speed
        dv[:, 2] = dv[:, 2].abs()
        f = masses[:, None] * dv * 480.0
        pos_buf.copy_(bodies.get_transforms()[:, :3])
        bodies.apply_forces_and_torques_at_position(f, None, pos_buf, all_idx, True)

    peak_speed = 0.0
    for k in range(args.warmup):
        if k % args.kick_every == 0:
            kick()
        sim.step(render=False)
    torch.cuda.synchronize()
    t1 = time.time()
    for k in range(args.steps):
        if k % args.kick_every == 0:
            kick()
        sim.step(render=False)
    torch.cuda.synchronize()
    dt = time.time() - t1
    vel = bodies.get_velocities()
    pos = bodies.get_transforms()[:, :3]
    peak_speed = float(vel[:, :3].norm(dim=1).max())
    # kick check: right after a kick every family's plates must move (articulation links included)
    kick(); sim.step(render=False)
    kicked_speed = float(bodies.get_velocities()[:, :3].norm(dim=1).mean())
    def vram_mb():
        """This process's GPU memory per nvidia-smi (PhysX's buffers included; torch's counter sees only torch)."""
        import subprocess
        try:
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
            return sum(float(r.split(",")[1]) for r in q.strip().splitlines() if r.split(",")[0].strip() == str(os.getpid()))
        except Exception:
            return float("nan")

    vram = vram_mb()
    out = dict(family=args.family, n=args.n, num_envs=args.num_envs, bodies_per_sheet=len(pieces), joints=len(joints),
               articulated=articulated, build_s=round(build_s, 1), physics_steps_per_s=round(args.steps / dt, 1),
               env_steps_per_s=round(args.steps / dt * args.num_envs / 8, 0), finite=bool(torch.isfinite(pos).all()),
               max_body_speed_end=round(peak_speed, 3), mean_speed_after_kick=round(kicked_speed, 3), min_body_z=round(float(pos[:, 2].min()), 4),
               gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), vram_gb=round(vram / 1024, 2),
               ms_per_physics_step=round(1000 * dt / args.steps, 3), seed=args.seed)
    print("[sheet_speed]", json.dumps(out), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(out) + "\n")
    os._exit(0)   # Kit shutdown (app.close) can hang for minutes; the result is already written


if __name__ == "__main__":
    main()
