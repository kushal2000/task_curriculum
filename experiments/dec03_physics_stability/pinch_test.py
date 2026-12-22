"""Can the rigid-plate physics hold an EDGE PINCH: the four fingers on one face of a plate, the thumb on the other?

    python experiments/dec03_physics_stability/pinch_test.py --headless --tag <name> [hydra overrides]

No policy: the hand is scripted. Overnight-families recipe (identified hand and its drives), box2 sheets 15x15 / 25x15
cm at 1 / 3 / 5 mm, goal_random's material draw (areal density 0.06-1.5 kg/m^2, recorded per env).

1. Posture search (gravity off, hand only, the arm at its home pose):
   fingers -- all four alike, nearly straight and flexed at the knuckle, chosen so that a plane resting on the four
   fingertip pads touches no other finger part (the pads coplanar, facing the same way);
   thumb -- a grid over its four joints: its pad on the plate's BOTTOM face (3 mm below the finger-pad plane) under the
   index / middle pads, facing up, and no other thumb part above its pad; the OPEN thumb is the nearest configuration
   (joint space) with the whole thumb >= --gap below the plate.
2. Placement (gravity off): fingers in the pinch posture, thumb open; the box2 sheet's root plate placed with its TOP
   face on the finger pads, its free edge (opposite the crease) --edge_in behind the pads, the sheet running out past
   the fingertips.
3. Close the thumb in 0.4 s (gravity off): GENTLE half the envs (thumb 20% past the pinch posture, along open -> pinch;
   fingers as they are), FIRM the other half (thumb 60% past it, fingers' knuckles +0.15 rad); settle 0.2 s.
4. Gravity on, hold 1.0 s; swing the arm (joint2 +0.3 rad, joint4 -0.3 rad in 0.6 s); hold 0.6 s.

Every physics substep: the pinch point's displacement in the PALM frame since gravity came on (slip), the pinched
plate's speed relative to the palm (jitter), whether a finger link is THROUGH a plate, how deep a finger vertex is in a
slab; every 1/60 s: which fingertip pads touch a plate and on which face of the pinched plate, PhysX's depth reading.
Writes <out>/<tag>.npz and prints the outcome by squeeze, slab and density.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPE = "experiments/dec02_overnight_families/overnight_families.yaml"
SHAPE = "ov1_box2_00-top-both"
SHEETS = [[L, 0.15, t] for L in (0.15, 0.25) for t in (0.001, 0.003, 0.005)]
FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--num_envs", type=int, default=96)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--verts", type=int, default=384, help="collision vertices kept per finger link")
    p.add_argument("--gap", type=float, default=0.025, help="open thumb: this far below the plate [m]")
    p.add_argument("--edge_in", type=float, default=0.012, help="the plate's free edge this far behind the finger pads [m]")
    p.add_argument("--out", default="outputs/physics_stability/pinch")
    p.add_argument("--recipe", default=RECIPE)
    p.add_argument("--recipe_sheets", action="store_true", help="the recipe's own shape and sheets, not SHAPE x SHEETS")
    p.add_argument("--record", type=int, default=0, help="write render recordings of this many envs per outcome")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sheets = ",".join(f"[{a:g},{b:g},{c:g}]" for a, b, c in SHEETS)
    own = args.recipe_sheets
    sys.argv = [sys.argv[0], *extra] if own else [sys.argv[0], "env.fold_pool.variant_groups=[]", f"env.fold_pool.shapes=[{SHAPE}]",
                f"env.fold_pool.geometry_list=[{sheets}]", f"env.fold_pool.num_geometries={len(SHEETS)}",
                "env.fold_pool.geometry_rank_offset=false", "env.fold_pool.geometry_weights=null",
                "env.fold_pool.goal_task.hold_limit_table=null", *extra]
    AppLauncher(args)

    import carb
    import gymnasium as gym
    import numpy as np
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils
    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.cloth.backends.rigid.pad_contact import pad_points
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    def quat_rot(q):  # wxyz -> (..., 3, 3)
        w, x, y, z = q.unbind(-1)
        return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).view(*q.shape[:-1], 3, 3)

    def rot_to_quat(m):  # (..., 3, 3) -> wxyz
        w = torch.sqrt((1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]).clamp(min=1e-9)) / 2
        x = torch.sqrt((1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp(min=0)) / 2
        y = torch.sqrt((1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]).clamp(min=0)) / 2
        z = torch.sqrt((1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]).clamp(min=0)) / 2
        x = torch.copysign(x, m[..., 2, 1] - m[..., 1, 2])
        y = torch.copysign(y, m[..., 0, 2] - m[..., 2, 0])
        z = torch.copysign(z, m[..., 1, 0] - m[..., 0, 1])
        q = torch.stack((w, x, y, z), -1)
        return q / q.norm(dim=-1, keepdim=True)

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.recipe)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env = gym.make(task, cfg=env_cfg)
        e = env.unwrapped
        b, dev, n = e.backend, e.device, e.num_envs
        robot = e.robot
        SHAPE = b.shapes[0].name
        env.reset()
        env.step(torch.zeros(n, int(e.cfg.action_space), device=dev))
        pen = b.penetration
        pen.read()
        view = sim_utils.SimulationContext.instance().physics_sim_view
        G = float(e.cfg.sim.gravity[2])
        physics_dt, dec = float(e.cfg.sim.dt), int(e.cfg.decimation)

        def gravity(on: bool):
            view.set_gravity(carb.Float3(0.0, 0.0, G if on else 0.0))

        jn, bn = list(robot.joint_names), list(robot.body_names)
        J = {k: i for i, k in enumerate(jn)}
        palm = bn.index("link7")
        tips = list(b.robot_spec.fingertip_link_names)
        tip_ids = [bn.index(t) for t in tips]
        T_THUMB, T_IDX, T_MID = (tips.index(f"r_{f}_distal") for f in ("thumb", "index_finger", "middle_finger"))
        f_tips = [tips.index(f"r_{f}_distal") for f in FINGERS]
        pads = torch.as_tensor(pad_points(b.cfg.assets.robot_urdf, tips), device=dev, dtype=torch.float32)   # (5, S, 3)

        def step_physics(targets, k=1, probe=None):
            for _ in range(k):
                robot.set_joint_position_target(targets)
                e.scene.write_data_to_sim()
                e.sim.step(render=False)
                e.scene.update(physics_dt)
                if probe is not None:
                    probe()

        def pad_state():
            """(N, 5, 3) pad centres, (N, 5, 3) pad normals (palm side, the distal link's +y), world."""
            R = quat_rot(robot.data.body_quat_w[:, tip_ids])
            c = torch.einsum("ntij,tj->nti", R, pads.mean(1)) + robot.data.body_pos_w[:, tip_ids]
            return c, R[..., :, 1]

        # ---------------------------------------------------------------- finger links' collision vertices
        links = list(pen.link_names)
        link_idx = [bn.index(k) for k in links]
        thumb_links = [k for k, nm in enumerate(links) if "thumb" in nm]
        finger_links = [k for k, nm in enumerate(links) if "thumb" not in nm]
        stage = __import__("isaaclab.sim.utils", fromlist=["get_current_stage"]).get_current_stage()
        robot_root = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        rng = np.random.default_rng(0)
        V = []
        for nm in links:
            body = stage.GetPrimAtPath(f"{robot_root}/{nm}")
            pts = []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                for sub in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                    if sub.IsA(UsdGeom.Mesh):
                        v = np.asarray(UsdGeom.Mesh(sub).GetPointsAttr().Get(), np.float64)
                        rel = np.array(xc.GetLocalToWorldTransform(sub) * xc.GetLocalToWorldTransform(body).GetInverse())
                        pts.append((np.c_[v, np.ones(len(v))] @ rel)[:, :3])
            v = np.concatenate(pts)
            V.append(v[rng.choice(len(v), size=args.verts, replace=len(v) < args.verts)])
        V = torch.as_tensor(np.stack(V), device=dev, dtype=torch.float32)

        def link_verts():
            lr = quat_rot(robot.data.body_quat_w[:, link_idx])
            return torch.einsum("nlij,lvj->nlvi", lr, V) + robot.data.body_pos_w[:, link_idx].unsqueeze(2)

        # ---------------------------------------------------------------- the sheet: plates, the pinch point in its frame
        art = b.arts[0]
        plate_names = [k for k in art.body_names if k.startswith("slat_")]
        pidx = [list(art.body_names).index(k) for k in plate_names]
        root_name = art.body_names[0]
        pinched = plate_names.index(root_name)
        boxes = torch.zeros(n, len(plate_names), 5, device=dev)
        Pin, U = [], []
        for i in range(n):
            sh = fs.sized(SHAPE, float(b.env_size_np[i]), float(b.env_slab_np[i]), width=float(b.env_width_np[i]))
            for k, nm in enumerate(plate_names):
                poly = np.asarray(sh.plate(nm[len("slat_"):]).polygon)
                boxes[i, k] = torch.tensor([poly[:, 0].min(), poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max(),
                                            0.5 * float(b.env_slab_np[i])])
            poly = np.asarray(sh.plate(root_name[len("slat_"):]).polygon)
            edges = list(zip(poly, np.roll(poly, -1, 0)))
            line_d = [abs(np.cross(q1 - q0, -q0)) / max(np.linalg.norm(q1 - q0), 1e-12) for q0, q1 in edges]
            q0, q1 = edges[(int(np.argmin(line_d)) + len(edges) // 2) % len(edges)]   # opposite the crease
            m = 0.5 * (q0 + q1)
            inward = poly.mean(0) - m
            inward = inward / np.linalg.norm(inward)
            Pin.append(np.r_[m + args.edge_in * inward, 0.0])
            U.append(inward)
        Pin = torch.as_tensor(np.stack(Pin), device=dev, dtype=torch.float32)
        U = torch.as_tensor(np.stack(U), device=dev, dtype=torch.float32)
        slab_t = torch.as_tensor(np.asarray(b.env_slab_np, np.float32), device=dev)

        # ---------------------------------------------------------------- 1. posture search (gravity off)
        gravity(False)
        shell = b.physics_dr.sample["contact_radius"].to(dev, torch.float32)   # (N,) contact shell on every face
        arm_ids = [J[f"joint{i}"] for i in range(1, 8)]
        lim = robot.data.soft_joint_pos_limits[0]
        base = robot.data.joint_pos.clone()
        base[:, arm_ids] = robot.data.default_joint_pos[:, arm_ids]
        hand = [i for i in range(len(jn)) if i not in arm_ids]
        base[:, hand] = 0.0
        th = ["r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip"]

        def set_fingers(q, m, pi, di):
            for f in FINGERS:
                q[:, J[f"r_{f}_mcp_flex"]], q[:, J[f"r_{f}_pip"]], q[:, J[f"r_{f}_dip"]] = m, pi, di

        def pose(q):
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            step_physics(q, 1)

        def finger_plane():
            """The plate's TOP face on the four finger pads: (point, n_up: plate -> fingers, away: along the fingers,
            s of the free edge), the pads' coplanarity [m] and alignment (min cos)."""
            pc, pn = pad_state()
            fp, fnrm = pc[:, f_tips], pn[:, f_tips]
            n_up = -fnrm.mean(1)
            n_up = n_up / n_up.norm(dim=-1, keepdim=True)
            P0 = fp.mean(1)
            resid = ((fp - P0.unsqueeze(1)) * n_up.unsqueeze(1)).sum(-1).abs().amax(-1)
            align = (fnrm * -n_up.unsqueeze(1)).sum(-1).amin(-1)
            tipdir = robot.data.body_pos_w[:, [bn.index(f"r_{f}_distal") for f in FINGERS]].mean(1) - robot.data.body_pos_w[:, palm]
            away = tipdir - (tipdir * n_up).sum(-1, keepdim=True) * n_up
            away = away / away.norm(dim=-1, keepdim=True)
            s_edge = ((fp - P0.unsqueeze(1)) * away.unsqueeze(1)).sum(-1).amin(-1) - args.edge_in
            return P0, n_up, away, s_edge, resid, align

        def heights(P0, n_up, away, s_edge):
            """(N, L, v) each link vertex's height above the finger-pad plane where it is over the plate, else NaN."""
            rel = link_verts() - P0[:, None, None]
            h = (rel * n_up[:, None, None]).sum(-1)
            sv = (rel * away[:, None, None]).sum(-1)
            return torch.where(sv >= s_edge[:, None, None], h, torch.full_like(h, float("nan")))

        # Fingers and thumb searched together: per finger posture (all four alike), the plate's TOP face 2 mm under the
        # lowest finger part over the plate (no overlap), and the thumb whose pad meets the plate's BOTTOM face (3 mm
        # slab) under the index / middle pads, facing up, with no other thumb part above its pad.
        grids = [np.linspace(float(lim[J[k], 0]) + 0.02, float(lim[J[k], 1]) - 0.02, m) for k, m in zip(th, (7, 8, 5, 5))]
        tgrid = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 4)
        fgrid = [(float(m), pi, di) for m in np.linspace(0.5, 1.4, 6) for pi in (0.0, 0.3, 0.6) for di in (0.0, 0.3)]
        rows = []
        for fpos in fgrid:
            for i0 in range(0, len(tgrid), n):
                c = torch.as_tensor(tgrid[i0:i0 + n], device=dev, dtype=torch.float32)
                q = base.clone()
                set_fingers(q, *fpos)
                for k, nm in enumerate(th):
                    q[: len(c), J[nm]] = c[:, k]
                pose(q)
                P0, n_up, away, s_edge, _r, _a = finger_plane()
                pc, pn = pad_state()
                h = heights(P0, n_up, away, s_edge)
                top = torch.nan_to_num(h[:, finger_links].flatten(1), nan=1.0).amin(-1) - 0.002   # plate top face
                pad_gap = (((pc[:, f_tips] - P0.unsqueeze(1)) * n_up.unsqueeze(1)).sum(-1) - top.unsqueeze(1)).amax(-1)
                ht = h[:, thumb_links].flatten(1)
                tp = pc[:, T_THUMB]
                h_pad = ((tp - P0) * n_up).sum(-1) - (top - 0.003)          # thumb pad above the plate's bottom face
                d = tp - 0.5 * (pc[:, T_IDX] + pc[:, T_MID])
                lat = (d - (d * n_up).sum(-1, keepdim=True) * n_up).norm(dim=-1)
                face = (pn[:, T_THUMB] * n_up).sum(-1)
                ttop = torch.nan_to_num(ht, nan=-1.0).amax(-1) - (top - 0.003)  # thumb's highest part over the plate
                for k in range(len(c)):
                    rows.append(dict(f=fpos, cfg=tgrid[i0 + k], h_pad=float(h_pad[k]), lat=float(lat[k]),
                                     face=float(face[k]), top=float(ttop[k]), pad_gap=float(pad_gap[k])))

        def score(r):
            poke = max(0.0, r["top"] - r["h_pad"] - 0.004)   # another thumb part higher than its pad: it would hit first
            return (abs(r["h_pad"]) + 0.5 * max(0.0, r["lat"] - 0.015) + 0.02 * (1 - r["face"]) + 2.0 * poke
                    + 0.5 * max(0.0, r["pad_gap"] - 0.012))                 # every finger pad within reach of the plate

        rows.sort(key=score)
        tb = rows[0]
        fing, thumb = tb["f"], tb["cfg"]
        print(f"[pinch] posture search over {len(rows)} (finger, thumb) pairs: fingers mcp/pip/dip {np.round(fing, 2).tolist()}, "
              f"thumb {np.round(thumb, 3).tolist()} (cmc_flex, cmc_abd, mcp, ip): thumb pad {1000 * tb['h_pad']:.1f} mm from "
              f"the plate's bottom face, {1000 * tb['lat']:.1f} mm laterally from the index/middle pads, facing up cos "
              f"{tb['face']:.2f}, highest other thumb part {1000 * (tb['top'] - tb['h_pad']):.1f} mm above its pad; the "
              f"farthest finger pad {1000 * tb['pad_gap']:.1f} mm above the plate", flush=True)
        same = [r for r in rows if r["f"] == fing and r["top"] < -args.gap]
        if not same:
            sys.exit("[pinch] no thumb configuration lies wholly below the plate")
        far = min(same, key=lambda r: float(np.linalg.norm(r["cfg"] - thumb)))
        thumb_open = far["cfg"]
        print(f"[pinch] open thumb {np.round(thumb_open, 3).tolist()} ({1000 * -far['top']:.0f} mm below the plate)", flush=True)

        def with_thumb(cfg, extra_mcp=0.0):
            q = base.clone()
            set_fingers(q, fing[0] + extra_mcp, fing[1], fing[2])
            for k, nm in enumerate(th):
                q[:, J[nm]] = torch.as_tensor(cfg[..., k], device=dev, dtype=torch.float32) if np.ndim(cfg) > 1 else float(cfg[k])
            return torch.minimum(torch.maximum(q, lim[:, 0]), lim[:, 1])

        firm = (torch.arange(n, device=dev) % 2 == 1)
        over = np.where(firm.cpu().numpy()[:, None], 0.6, 0.2)
        thumb_close = thumb[None] + over * (thumb - thumb_open)[None]       # (N, 4) past the pinch posture
        q_open = with_thumb(thumb_open)
        q_close = with_thumb(thumb_close, 0.35)                             # fingers close onto the plate
        q_close[firm] = with_thumb(thumb_close, 0.55)[firm]

        # ---------------------------------------------------------------- 2. placement (gravity off)
        pose(q_open)
        step_physics(q_open, 4)
        P0, nrm, away, s_edge, resid, align = finger_plane()
        top = torch.nan_to_num(heights(P0, nrm, away, s_edge)[:, finger_links].flatten(1), nan=1.0).amin(-1) - 0.002
        pc_p, _ = pad_state()
        rel = 0.5 * (pc_p[:, T_IDX] + pc_p[:, T_MID]) - P0
        lat_dir = rel - (rel * nrm).sum(-1, keepdim=True) * nrm - (rel * away).sum(-1, keepdim=True) * away
        centre = (P0 + lat_dir + (s_edge + args.edge_in).unsqueeze(-1) * away
                  + (top - 0.5 * slab_t - shell).unsqueeze(-1) * nrm)   # the padded face under the fingers, not the slab's
        # sheet frame -> world: z -> nrm, the inward direction U (from the free edge into the plate) -> away
        ang = torch.atan2(U[:, 1], U[:, 0]).unsqueeze(-1)
        ey_w = torch.cross(nrm, away, dim=-1)
        bx = torch.cos(ang) * away - torch.sin(ang) * ey_w
        by = torch.sin(ang) * away + torch.cos(ang) * ey_w
        R = torch.stack((bx, by, nrm), -1)
        p_root = centre - torch.einsum("nij,nj->ni", R, Pin)
        art.write_root_pose_to_sim(torch.cat((p_root, rot_to_quat(R)), -1))
        art.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
        art.write_joint_state_to_sim(torch.zeros_like(art.data.joint_pos), torch.zeros_like(art.data.joint_vel))
        step_physics(q_open, 1)

        # ---------------------------------------------------------------- probes
        ref = {}
        acc = {k: torch.zeros(n, device=dev) for k in ("through", "depth", "slip", "relspeed", "speed")}
        link_in = {}

        def pinch_point_in_palm():
            pp, pq = b.pool._pose(art)
            pw = torch.einsum("nij,nj->ni", quat_rot(pq[:, pidx[pinched]]), Pin) + pp[:, pidx[pinched]]
            return torch.einsum("nji,nj->ni", quat_rot(robot.data.body_quat_w[:, palm]), pw - robot.data.body_pos_w[:, palm])

        def probe():
            pp, pq = b.pool._pose(art)
            pp, pr = pp[:, pidx], quat_rot(pq[:, pidx])
            loc = torch.einsum("nkji,nlkvj->nlkvi", pr, link_verts().unsqueeze(2) - pp.unsqueeze(1).unsqueeze(3))
            bx_ = boxes.unsqueeze(1).unsqueeze(3)
            in_rect = torch.stack((loc[..., 0] - bx_[..., 0], bx_[..., 1] - loc[..., 0], loc[..., 1] - bx_[..., 2],
                                   bx_[..., 3] - loc[..., 1]), -1).amin(-1) > 0
            z, ht = loc[..., 2], bx_[..., 4]
            inside = in_rect & (z.abs() < ht)
            through = ((in_rect & (z >= ht)).any(-1) & (in_rect & (z <= -ht)).any(-1)).flatten(1).any(-1)
            depth = torch.where(inside, ht - z.abs(), torch.zeros_like(z)).flatten(1).amax(-1)
            link_in["now"] = inside.any(-1).any(-1)
            acc["through"] = torch.maximum(acc["through"], through.float())
            acc["depth"] = torch.maximum(acc["depth"], depth)
            vel = art.data.body_lin_vel_w[:, pidx[pinched]]
            acc["speed"] = torch.maximum(acc["speed"], vel.norm(dim=-1))
            acc["relspeed"] = torch.maximum(acc["relspeed"], (vel - robot.data.body_lin_vel_w[:, palm]).norm(dim=-1))
            if "p" in ref:
                acc["slip"] = torch.maximum(acc["slip"], (pinch_point_in_palm() - ref["p"]).norm(dim=-1))

        probe()
        li = link_in["now"].float().mean(0).cpu().numpy()
        print(f"[pinch] placed: plate top face {1000 * float(-top.mean()):.1f} mm under the finger-pad plane (mean); a finger link inside a plate in {100 * float(link_in['now'].any(-1).float().mean()):.0f}% "
              f"of envs (" + ", ".join(f"{nm.replace('r_', '')} {100 * v:.0f}%" for nm, v in zip(links, li) if v > 0.01)
              + f"), through one in {100 * float(acc['through'].mean()):.0f}%", flush=True)
        for v in acc.values():
            v.zero_()

        rec = {k: [] for k in ("phase", "through", "depth", "slip", "relspeed", "speed", "tips_on", "tips_side", "physx")}
        film = {k: [] for k in ("body", "plate", "grid", "table")}
        origins = e.scene.env_origins

        def film_frame():
            """Every env's robot bodies, plates, sheet grid and table (env-relative; quaternions xyzw), for render_recording."""
            pos = robot.data.body_pos_w - origins.unsqueeze(1)
            qw = robot.data.body_quat_w
            film["body"].append(torch.cat((pos, qw[..., 1:], qw[..., :1]), -1).cpu().numpy().astype(np.float32))
            pp, pq = b.pool._pose(art)
            pp = pp[:, pidx] - origins.unsqueeze(1)
            pq = pq[:, pidx]
            film["plate"].append(torch.cat((pp, pq[..., 1:], pq[..., :1]), -1).cpu().numpy().astype(np.float32))
            film["grid"].append((b.pool.shape_positions(0) - origins.unsqueeze(1)).cpu().numpy().astype(np.float32))
            tp, tq = e.table.data.root_pos_w - origins, e.table.data.root_quat_w
            film["table"].append(torch.cat((tp, tq[:, 1:], tq[:, :1]), -1).cpu().numpy().astype(np.float32))

        def tick(phase: int, targets):
            for v in acc.values():
                v.zero_()
            b.pre_physics_step()   # hinge plasticity (Yibo's creases), once per policy step as in the env
            step_physics(targets, dec, probe)
            pc, _ = pad_state()
            pp, pq = b.pool._pose(art)
            side = torch.einsum("nji,ntj->nti", quat_rot(pq[:, pidx[pinched]]), pc - pp[:, pidx[pinched]].unsqueeze(1))[..., 2]
            rec["phase"].append(phase)
            for k in ("through", "depth", "slip", "relspeed", "speed"):
                rec[k].append(acc[k].cpu().numpy().copy())
            rec["tips_on"].append(pen.distal_link_contact().cpu().numpy())
            rec["tips_side"].append(side.cpu().numpy())
            rec["physx"].append(pen.read().cpu().numpy())
            if args.record:
                film_frame()

        # ---------------------------------------------------------------- 3-4. close, settle, gravity, hold, swing
        steps = lambda s_: max(1, int(round(s_ * 60)))
        for i in range(steps(0.4)):
            tick(0, q_open + (i + 1) / steps(0.4) * (q_close - q_open))
        for _ in range(steps(0.2)):
            tick(1, q_close)
        gravity(True)
        ref["p"] = pinch_point_in_palm()
        for _ in range(steps(1.0)):
            tick(2, q_close)
        q_sw = q_close
        for i in range(steps(0.6)):
            q_sw = q_close.clone()
            q_sw[:, J["joint2"]] += 0.3 * (i + 1) / steps(0.6)
            q_sw[:, J["joint4"]] -= 0.3 * (i + 1) / steps(0.6)
            tick(3, q_sw)
        for _ in range(steps(0.6)):
            tick(4, q_sw)
        R_ = {k: np.stack(v) if k != "phase" else np.asarray(v) for k, v in rec.items()}
        areal = (b.physics_dr.sample["mass"] * float(e.cfg.rigid_cloth.density)).cpu().numpy()
        slab = np.asarray(b.env_slab_np, float)
        firm = firm.cpu().numpy()
        np.savez_compressed(out / f"{args.tag}.npz", **R_, areal=areal, slab=slab, firm=firm, shell=shell.cpu().numpy(),
                            size=np.asarray(b.env_size_np, float), thumb=thumb, thumb_open=thumb_open, fingers=np.asarray(fing))

        # ---------------------------------------------------------------- report
        ph = R_["phase"]
        on, side = R_["tips_on"], R_["tips_side"]
        k_set = np.nonzero(ph == 1)[0][-1]                                   # the grasp the close made
        thumb_ok = on[k_set][:, T_THUMB] & (side[k_set][:, T_THUMB] < 0)
        n_top = (on[k_set][:, f_tips] & (side[k_set][:, f_tips] > 0)).sum(-1)
        good = thumb_ok & (n_top >= 3)
        slip_hold = R_["slip"][ph == 2].max(0) * 1000
        slip_all = R_["slip"][ph >= 2].max(0) * 1000
        dropped = slip_all > 30.0
        through = R_["through"][ph >= 1].mean(0) * 100
        jitter = np.percentile(R_["relspeed"][ph == 2][-30:], 95, axis=0)
        px5 = (R_["physx"][ph >= 1] > 0.005).sum(0)
        print(f"[pinch] {args.tag}: dt {physics_dt:.6g} x {dec}; {n} envs (gentle {int((~firm).sum())}, firm {int(firm.sum())})", flush=True)
        print(f"[pinch] {args.tag} grasp after closing: thumb pad on the bottom face {100 * thumb_ok.mean():.0f}% of envs; "
              "finger pads on the top face: " + ", ".join(f"{k}: {100 * (n_top == k).mean():.0f}%" for k in range(5)), flush=True)
        print(f"[pinch] {args.tag} {'group':26s} {'envs':>4s} {'4+1 made':>8s} {'slip in hold mm p50/p90/max':>28s} "
              f"{'dropped':>7s} {'through%':>8s} {'jitter m/s':>10s} {'physx>5mm':>9s}", flush=True)

        def row(name, m):
            if m.sum() == 0:
                return
            print(f"[pinch] {args.tag} {name:26s} {int(m.sum()):4d} {100 * good[m].mean():7.0f}% "
                  f"{np.median(slip_hold[m]):9.1f} /{np.percentile(slip_hold[m], 90):7.1f} /{slip_hold[m].max():7.1f} "
                  f"{100 * dropped[m].mean():6.0f}% {np.mean(through[m]):8.1f} {np.median(jitter[m]):10.3f} {px5[m].mean():9.1f}", flush=True)

        flung = slip_all > 200.0
        print(f"[pinch] {args.tag} (all envs; 'dropped': the pinch point moved > 30 mm in the palm frame after gravity, "
              f"'flung' > 200 mm)", flush=True)
        row("all", np.ones(n, bool))
        for sq, mm in (("gentle", ~firm), ("firm", firm)):
            row(sq, mm)
        for t in (0.001, 0.003, 0.005):
            row(f"slab {t * 1000:.0f} mm", np.isclose(slab, t))
        for lo, hi, nm in ((0, 0.15, "light"), (0.15, 0.4, "medium"), (0.4, 99, "heavy")):
            row(f"{nm} {lo:.2f}-{hi:.2f}", (areal >= lo) & (areal < hi))
            for sq, mm in (("gentle", ~firm), ("firm", firm)):
                row(f"  {nm} {sq}", (areal >= lo) & (areal < hi) & mm)
        if args.record:
            phase_name = ["closing (gravity off)", "settle (gravity off)", "gravity on: hold", "arm swing", "hold after swing"]
            closing_fast = R_["speed"][ph <= 1].max(0) > 1.0
            cats = {
                "held": np.nonzero(good & ~dropped)[0],
                "held_most_slip": np.nonzero(good & ~dropped)[0][np.argsort(-slip_all[good & ~dropped])],
                "formed_then_dropped": np.nonzero(good & dropped)[0],
                "not_formed_no_fling": np.nonzero(~good & ~closing_fast)[0],
                "flung_while_closing": np.nonzero(closing_fast & flung)[0],
            }
            body_label = np.array([f"/World/envs/env_0/Robot/{k}" for k in bn] + ["/World/envs/env_0/Table/box"])
            sz = {pl.name: pl for pl in fs.sized(SHAPE, 0.15, 0.003).plates}
            fdir = out / f"{args.tag}_films"
            fdir.mkdir(parents=True, exist_ok=True)
            Bq, Pq, Gq, Tq = (np.stack(film[k]) for k in ("body", "plate", "grid", "table"))
            for cat, ids in cats.items():
                for i in ids[: args.record]:
                    i = int(i)
                    shp = fs.sized(SHAPE, float(slab[i] * 0 + b.env_size_np[i]), float(slab[i]), width=float(b.env_width_np[i]))
                    polys = [np.asarray(shp.plate(k[len("slat_"):]).polygon, np.float32) for k in plate_names]
                    if cat.startswith("held") or cat == "formed_then_dropped":
                        res = f"slip {slip_hold[i]:.1f} mm in the hold, {slip_all[i]:.0f} mm by the end"
                    else:
                        res = "4+1 grasp not formed" + (", plate flung" if flung[i] else "")
                    sq = "firm" if firm[i] else "gentle"
                    lab = (f"PhysX plates, edge-pinch test ({'2x substeps' if dec > 8 else 'current physics'}), 2x slow motion | "
                           f"box2 {100 * float(b.env_size_np[i]):.0f}x{100 * float(b.env_width_np[i]):.0f} cm, "
                           f"{1000 * slab[i]:.0f} mm, {areal[i]:.2f} kg/m^2, {sq} squeeze")
                    np.savez_compressed(
                        fdir / f"{cat}_env{i:03d}.npz", outcome=f"{cat.replace('_', ' ')}: {res}", seed=args.seed, env=i,
                        policy_dt=2.0 / 60.0, sim="physx", label=lab,
                        table_size=np.array([2 * float(v) for v in e.cfg.termination.table_half_extents]
                                            + [2 * float(e.cfg.reset.table_half_height)], np.float32),
                        body_label=body_label, body_q=np.concatenate((Bq[:, i], Tq[:, i][:, None]), 1),
                        cloth=Gq[:, i], tri_moving=np.zeros((0, 3), np.int32), tri_stationary=np.zeros((0, 3), np.int32),
                        plate_names=np.array([k[len("slat_"):] for k in plate_names]),
                        plate_polys=np.array(polys, dtype=object), plate_polys_m=np.array(polys, dtype=object),
                        plate_q=Pq[:, i], plate_thickness=float(slab[i]))
            print(f"[pinch] recordings in {fdir}: " + ", ".join(f"{k} {min(len(v), args.record)}" for k, v in cats.items()), flush=True)
        print(f"[pinch] {args.tag} ONLY envs where the 4+1 grasp formed ({int(good.sum())}): flung {100 * flung[good].mean():.0f}%", flush=True)
        row("4+1 formed", good)
        for sq, mm in (("gentle", ~firm), ("firm", firm)):
            row(f"4+1 {sq}", good & mm)
        for t in (0.001, 0.003, 0.005):
            row(f"4+1 slab {t * 1000:.0f} mm", good & np.isclose(slab, t))
        for lo, hi, nm in ((0, 0.15, "light"), (0.15, 0.4, "medium"), (0.4, 99, "heavy")):
            row(f"4+1 {nm}", good & (areal >= lo) & (areal < hi))
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
