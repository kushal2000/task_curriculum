"""Play with the rigid-sheet families in the browser: real PhysX physics, one 15 x 15 cm sheet per family member.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov29_cloth_model_unification/sheet_play.py --headless [--port 8080]

Sheets in a row on their own little tables: simple hinge, 2 / 4 / 6-flaps, 2 / 4 / 6-mesh -- built exactly as
``sheet_speed.py`` builds them (hinge and n-flaps: PhysX articulations; n-mesh: free rigid triangles joined by
revolute joints), 2 mm plates, 0.5 kg/m^2, every crease a bending spring from one bending length.

In the browser: drag the gizmo (the red/green/blue handle) to where you want a grip, press **Grab** -- the
nearest plate's centre is pulled to the gizmo by a stiff damped spring (a force, so the joints and contacts
stay physical) -- move the gizmo to lift, drag or fold; **Release** drops it. **Reset** puts every sheet back
flat. The bending-length slider rebuilds nothing: it rescales every crease spring live.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

MEMBERS = [("hinge", 1), ("flaps", 2), ("flaps", 4), ("flaps", 6), ("mesh", 2), ("mesh", 4), ("mesh", 6)]
SPACING = 0.3          # [m] between sheets
TABLE_TOP = 0.10       # [m]


def label(fam, n):
    return {"hinge": "simple hinge", "flaps": f"{n}-flaps", "mesh": f"{n}-mesh"}[fam]


def prism(poly, t):
    poly = [tuple(v) for v in poly]
    n = len(poly)
    V = [(x, y, -t / 2) for x, y in poly] + [(x, y, t / 2) for x, y in poly]
    F = [(0, i + 1, i) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    return np.asarray(V, np.float32), np.asarray(F, np.int32)


def main():
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--side", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=3)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    app = AppLauncher(args).app

    import torch
    import viser
    import isaaclab.sim as sim_utils
    from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
    from pxr import Gf, UsdGeom

    import sheet_speed as ss
    ss.SIDE = float(args.side)
    rng = np.random.default_rng(args.seed)

    sim = SimulationContext(SimulationCfg(dt=1.0 / 480.0, device="cpu",
                                          physx=PhysxCfg(solver_type=1, min_position_iteration_count=8,
                                                         max_position_iteration_count=8, max_velocity_iteration_count=0)))
    stage = sim.stage
    usd_dir = ROOT / "outputs/cloth_model_unification/usd_play"
    usd_dir.mkdir(parents=True, exist_ok=True)
    sheets = []
    for k, (fam, n) in enumerate(MEMBERS):
        pieces, joints = {"hinge": ss.hinge_sheet, "flaps": lambda: ss.flaps_sheet(n, rng),
                          "mesh": lambda: ss.mesh_sheet(n)}[fam]()
        usd = usd_dir / f"{fam}_n{n}.usda"
        if usd.exists():
            usd.unlink()
        ss.write_sheet_usd(usd, pieces, joints, fam != "mesh")
        x = (k - (len(MEMBERS) - 1) / 2) * SPACING
        tcfg = sim_utils.CuboidCfg(size=(0.25, 0.25, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                   visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85)))
        tcfg.func(f"/World/table_{k}", tcfg, translation=(x, 0.0, TABLE_TOP - 0.02))
        z = TABLE_TOP + ss.THICK / 2 + 0.001
        ucfg = sim_utils.UsdFileCfg(usd_path=str(usd))
        ucfg.func(f"/World/sheet_{k}", ucfg, translation=(x, 0.0, z))
        sheets.append(dict(fam=fam, n=n, k=k, x=x, z=z, pieces=pieces, joints=joints, art=fam != "mesh"))
    gcfg = sim_utils.GroundPlaneCfg()
    gcfg.func("/World/ground", gcfg)
    sim.reset()

    import omni.physics.tensors as tensors
    view = tensors.create_simulation_view("torch")
    for s in sheets:
        k = s["k"]
        if s["art"]:
            s["view"] = view.create_articulation_view(f"/World/sheet_{k}")
            names = [p.split("/")[-1] for p in s["view"].shared_metatype.link_names] if hasattr(s["view"], "shared_metatype") else None
            names = names or [f"body_{i}" for i in range(len(s["pieces"]))]
            s["order"] = [int(nm.split("_")[-1]) for nm in names]          # view link j -> piece index
            s["root0"] = s["view"].get_root_transforms().clone()
            s["masses"] = s["view"].get_masses()[0]
            s["stiff0"] = s["view"].get_dof_stiffnesses().clone()
            s["damp0"] = s["view"].get_dof_dampings().clone()
        else:
            s["view"] = view.create_rigid_body_view(f"/World/sheet_{k}/body_*")
            s["order"] = [int(p.split("_")[-1]) for p in s["view"].prim_paths]
            s["pose0"] = s["view"].get_transforms().clone()
            s["masses"] = s["view"].get_masses().reshape(-1)

    def poses(s):
        if s["art"]:
            T = s["view"].get_link_transforms()[0]
            V = s["view"].get_link_velocities()[0]
        else:
            T = s["view"].get_transforms()
            V = s["view"].get_velocities()
        return T, V                                     # rows in view order, [x y z qx qy qz qw]

    # ------------------------------------------------------------------ viser
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    for s in sheets:
        server.scene.add_box(f"/table_{s['k']}", dimensions=(0.25, 0.25, 0.04), color=(220, 220, 220),
                             position=(s["x"], 0.0, TABLE_TOP - 0.02))
        server.scene.add_label(f"/label_{s['k']}", label(s["fam"], s["n"]) + f"  ({len(s['joints'])} joints)",
                               position=(s["x"], -0.16, TABLE_TOP + 0.01))
        cols = [(84, 146, 196), (242, 168, 102)]
        s["handles"] = []
        for j, pi in enumerate(s["order"]):
            poly = s["pieces"][pi]
            poly = poly if ss._area(poly) > 0 else poly[::-1]
            V, F = prism(poly, ss.THICK)
            c = cols[0] if ss._centroid(poly)[0] < 0 else cols[1]
            shade = 0.82 + 0.18 * ((pi * 7) % 5) / 4
            s["handles"].append(server.scene.add_mesh_simple(f"/sheet_{s['k']}/p{pi}", V, F,
                                                             color=tuple(int(ch * shade) for ch in c), side="double"))
    gizmo = server.scene.add_transform_controls("/grip", scale=0.08, position=(sheets[0]["x"] + 0.05, 0.0, TABLE_TOP + 0.06),
                                                disable_rotations=True)
    ball = server.scene.add_icosphere("/grip/ball", radius=0.006, color=(200, 40, 40))
    md = server.gui.add_markdown("Drag the gizmo, **Grab**, move it. Sheets: " +
                                 ", ".join(label(f, n) for f, n in MEMBERS))
    b_grab = server.gui.add_button("Grab nearest plate")
    b_rel = server.gui.add_button("Release")
    b_reset = server.gui.add_button("Reset all")
    c_slider = server.gui.add_slider("bending length c [mm]", min=5.0, max=40.0, step=1.0, initial_value=20.0)
    paused = server.gui.add_checkbox("pause", initial_value=False)
    status = server.gui.add_markdown("")

    state = dict(grab=None, reset=False, c=20.0, c_applied=20.0)
    b_grab.on_click(lambda _: state.__setitem__("grab", "request"))
    b_rel.on_click(lambda _: state.__setitem__("grab", None))
    b_reset.on_click(lambda _: state.__setitem__("reset", True))
    c_slider.on_update(lambda _: state.__setitem__("c", float(c_slider.value)))

    def nearest(target):
        best = None
        for s in sheets:
            T, _ = poses(s)
            for j, pi in enumerate(s["order"]):
                cen = ss._centroid(s["pieces"][pi] if ss._area(s["pieces"][pi]) > 0 else s["pieces"][pi][::-1])
                q = T[j, 3:7].numpy()
                R = rot(q)
                p = T[j, :3].numpy() + R @ np.array([cen[0], cen[1], 0.0])
                d = np.linalg.norm(p - target)
                if best is None or d < best[0]:
                    best = (d, s, j, cen)
        return best

    def rot(q):
        x, y, z, w = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def apply_grab():
        g = state["grab"]
        if not isinstance(g, tuple):
            return
        s, j, cen = g
        T, V = poses(s)
        R = rot(T[j, 3:7].numpy())
        p = T[j, :3].numpy() + R @ np.array([cen[0], cen[1], 0.0])
        v = V[j, :3].numpy()
        m = float(s["masses"][j])
        w = 40.0                                         # spring natural frequency [rad/s], critically damped
        f = m * (w * w * (np.asarray(gizmo.position) - p) - 2 * w * v) + np.array([0, 0, m * 9.81])
        f = np.clip(f, -5.0, 5.0)
        if s["art"]:
            nl = s["view"].max_links
            F = torch.zeros(1, nl, 3); P = torch.zeros(1, nl, 3)
            F[0, j] = torch.tensor(f, dtype=torch.float32); P[0, j] = torch.tensor(p, dtype=torch.float32)
            s["view"].apply_forces_and_torques_at_position(F, None, P, torch.tensor([0], dtype=torch.int32), True)
        else:
            nb = len(s["order"])
            F = torch.zeros(nb, 3); P = torch.zeros(nb, 3)
            F[j] = torch.tensor(f, dtype=torch.float32); P[j] = torch.tensor(p, dtype=torch.float32)
            s["view"].apply_forces_and_torques_at_position(F, None, P, torch.arange(nb, dtype=torch.int32), True)

    def do_reset():
        for s in sheets:
            if s["art"]:
                v = s["view"]
                idx = torch.tensor([0], dtype=torch.int32)
                v.set_root_transforms(s["root0"], idx)
                v.set_root_velocities(torch.zeros(1, 6), idx)
                v.set_dof_positions(torch.zeros(1, v.max_dofs), idx)
                v.set_dof_velocities(torch.zeros(1, v.max_dofs), idx)
            else:
                nb = len(s["order"])
                idx = torch.arange(nb, dtype=torch.int32)
                s["view"].set_transforms(s["pose0"], idx)
                s["view"].set_velocities(torch.zeros(nb, 6), idx)

    def apply_c():
        f = (state["c"] / 20.0) ** 3                     # B = w g c^3: every spring scales with c^3
        for s in sheets:
            if s["art"]:
                idx = torch.tensor([0], dtype=torch.int32)
                s["view"].set_dof_stiffnesses(s["stiff0"] * f, idx)
                s["view"].set_dof_dampings(s["damp0"] * f, idx)
        state["c_applied"] = state["c"]

    print(f"[sheet_play] listening *:{args.port}", flush=True)
    frame = 0
    while app.is_running():
        t0 = time.time()
        if state["reset"]:
            do_reset(); state["reset"] = False; state["grab"] = None
        if state["grab"] == "request":
            d, s, j, cen = nearest(np.asarray(gizmo.position))
            state["grab"] = (s, j, cen) if d < 0.08 else None
        if state["c"] != state["c_applied"]:
            apply_c()
        if not paused.value:
            for _ in range(8):                           # 8 x 1/480 s = one 60 Hz frame
                apply_grab()
                sim.step(render=False)
        for s in sheets:
            T, _ = poses(s)
            for j, h in enumerate(s["handles"]):
                q = T[j, 3:7].numpy()
                h.position = tuple(float(v) for v in T[j, :3])
                h.wxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        g = state["grab"]
        frame += 1
        if frame % 30 == 0:
            status.content = (f"grabbing **{label(g[0]['fam'], g[0]['n'])}** plate {g[0]['order'][g[1]]}" if isinstance(g, tuple)
                              else "not grabbing") + (" (mesh springs: fixed at c = 20 mm)" if state["c_applied"] != 20.0 else "")
        time.sleep(max(0.0, 1 / 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()
