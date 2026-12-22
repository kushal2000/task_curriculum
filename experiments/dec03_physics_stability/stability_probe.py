"""Physics stability probe: a trained policy's own episodes, watched every PHYSICS SUBSTEP.

    python experiments/dec03_physics_stability/stability_probe.py --headless --checkpoint <ckpt.pth> --tag <name> \
        [hydra overrides, e.g. env.physx_chain.slat_max_depenetration_velocity=0.3]

Per env and physics substep: the plates' peak linear speed (a squeezed plate shot out by depenetration shows here), and
from the finger links' collision vertices (a fixed random subset per link) in each plate's frame whether a link is
THROUGH a plate (vertices inside the plate's rectangle above AND below the slab) and how deep a vertex is inside the
slab. Per policy step: PhysX's reported depth (what the finger_penetration reset reads, last substep only) and how many
fingertips (distal links) touch the plates. Everything is grouped by that fingertip count, so the question "is the
physics worse when the whole hand is on the sheet" is answered directly. Sheets: box2 and cornerflaps #00 on 15x15 and
25x15 cm at 1, 3, 5 mm slabs; goal_random's training draw (moves and folds, materials), training DR.
Writes <out>/<tag>.npz and prints a summary.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPE = "experiments/dec02_overnight_families/overnight_families.yaml"
SHAPES = ["ov1_box2_00-top-both", "ov1_cornerflaps_00-top-both"]
SHEETS = [[L, 0.15, t] for L in (0.15, 0.25) for t in (0.001, 0.003, 0.005)]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--num_envs", type=int, default=96)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--verts", type=int, default=384, help="collision vertices kept per finger link")
    p.add_argument("--policy_config", default="pretrained_policy/config.yaml")
    p.add_argument("--out", default="outputs/physics_stability")
    p.add_argument("--recipe", default=RECIPE)
    p.add_argument("--recipe_sheets", action="store_true", help="the recipe's own shape and sheets, not SHAPES x SHEETS")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sheets = ",".join(f"[{a:g},{b:g},{c:g}]" for a, b, c in SHEETS)
    sys.argv = [sys.argv[0], *extra] if args.recipe_sheets else [sys.argv[0], "env.fold_pool.variant_groups=[]", f"env.fold_pool.shapes=[{','.join(SHAPES)}]",
                f"env.fold_pool.geometry_list=[{sheets}]", f"env.fold_pool.num_geometries={len(SHEETS)}",
                "env.fold_pool.geometry_rank_offset=false", "env.fold_pool.geometry_weights=null",
                "env.fold_pool.goal_task.hold_limit_table=null", "env.termination.ordered_tolerance=0.02", *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.scripts.evaluation.eval import _check_student_cloud, _student_checkpoint
    from isaacsimenvs.scripts.visualization.live_viser.policies import SampledStudent
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    student = _student_checkpoint(args.checkpoint)
    if student is None:
        sys.exit(f"[probe] {args.checkpoint} is not a point-cloud student")

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.recipe)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        _check_student_cloud(env_cfg, student["env"])
        env = gym.make(task, cfg=env_cfg)
        e = env.unwrapped
        b, dev, n = e.backend, e.device, e.num_envs
        na = int(e.cfg.action_space)
        player = SampledStudent(EnvCloudStudentPlayer(e, student, str(dev)), args.checkpoint)   # sampled actions
        pen = b.penetration
        obs, _ = env.reset()
        obs, *_ = env.step(torch.zeros(n, na, device=dev))
        pen.read()
        phys = e.cfg.physx_chain
        print(f"[probe] {args.tag}: dt {e.cfg.sim.dt:.6g} x decimation {e.cfg.decimation}, slat depenetration cap "
              f"{phys.slat_max_depenetration_velocity}, air drag cd {e.cfg.rigid_cloth.air_drag_cd}, "
              f"pos iters {phys.solver_position_iterations}", flush=True)

        # finger links: a fixed random subset of their collision vertices, in the link frame
        links = list(pen.link_names)
        robot = e.robot
        link_idx = [robot.body_names.index(nm) for nm in links]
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
            V.append(v[rng.choice(len(v), size=min(args.verts, len(v)), replace=len(v) < args.verts)])
        V = torch.as_tensor(np.stack([np.resize(v, (args.verts, 3)) for v in V]), device=dev, dtype=torch.float32)

        def quat_rot(q):  # wxyz -> (..., 3, 3)
            w, x, y, z = q.unbind(-1)
            return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).view(*q.shape[:-1], 3, 3)

        # plates per pool shape: the carrying envs, the plate bodies, each env's boxes in the plate frame
        per_shape = []
        for s, art in enumerate(b.arts):
            rows = b.pool.members(s)
            if len(rows) == 0:
                continue
            pb = [nm for nm in art.body_names if nm.startswith("slat_")]
            pidx = [list(art.body_names).index(nm) for nm in pb]
            box = torch.zeros(len(rows), len(pb), 5, device=dev)
            for r, env_i in enumerate(rows.tolist()):
                sh = fs.sized(b.shapes[s].name, float(b.env_size_np[env_i]), float(b.env_slab_np[env_i]),
                              width=float(b.env_width_np[env_i]))
                for k, nm in enumerate(pb):
                    poly = np.asarray(sh.plate(nm[len("slat_"):]).polygon)
                    box[r, k] = torch.tensor([poly[:, 0].min(), poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max(),
                                              0.5 * float(b.env_slab_np[env_i])])
            per_shape.append((s, art, rows.to(dev), pidx, box))

        # per-substep accumulators (max over the policy step's substeps)
        acc = {k: torch.zeros(n, device=dev) for k in ("speed", "depth", "through", "inside")}
        tip_f = {"sum": torch.zeros(n, 5, device=dev), "max": torch.zeros(n, 5, device=dev), "k": 0}

        def substep_probe():
            lp = robot.data.body_pos_w[:, link_idx]
            lr = quat_rot(robot.data.body_quat_w[:, link_idx])
            vw = torch.einsum("nlij,lvj->nlvi", lr, V) + lp.unsqueeze(2)              # (N, L, v, 3)
            for s, art, rows, pidx, box in per_shape:
                ppos, pquat = b.pool._pose(art)
                act = b.pool.active[rows] == s
                pp, pr = ppos[:, pidx], quat_rot(pquat[:, pidx])                       # (R, K, 3), (R, K, 3, 3)
                vel = art.data.body_lin_vel_w[:, pidx]
                spd = torch.where(act, vel.norm(dim=-1).amax(-1), torch.zeros_like(act, dtype=torch.float))
                rel = vw[rows].unsqueeze(2) - pp.unsqueeze(1).unsqueeze(3)            # (R, L, K, v, 3)
                loc = torch.einsum("rkji,rlkvj->rlkvi", pr, rel)
                bx = box.unsqueeze(1).unsqueeze(3)
                in_rect = torch.stack((loc[..., 0] - bx[..., 0], bx[..., 1] - loc[..., 0], loc[..., 1] - bx[..., 2],
                                       bx[..., 3] - loc[..., 1]), -1).amin(-1) > 0
                z, ht = loc[..., 2], bx[..., 4]
                inside = in_rect & (z.abs() < ht)
                through = ((in_rect & (z >= ht)).any(-1) & (in_rect & (z <= -ht)).any(-1)).flatten(1).any(-1)
                depth = torch.where(inside, ht - z.abs(), torch.zeros_like(z)).flatten(1).amax(-1)
                through, inside_any = through & act, inside.flatten(1).any(-1) & act
                acc["speed"][rows] = torch.maximum(acc["speed"][rows], spd)
                acc["depth"][rows] = torch.maximum(acc["depth"][rows], torch.where(act, depth, torch.zeros_like(depth)))
                acc["through"][rows] = torch.maximum(acc["through"][rows], through.float())
                acc["inside"][rows] = torch.maximum(acc["inside"][rows], inside_any.float())

        _update = e.scene.update

        def update(*a, **k):
            r = _update(*a, **k)
            for _s, art, *_ in per_shape:   # the plates may live outside the scene's own update
                art.update(e.physics_dt) if art not in e.scene.articulations.values() else None
            substep_probe()
            # net plate force on each fingertip this substep [N]
            f5 = torch.zeros(n * 5, device=dev)
            for (view, _env), (rows_, is_tip) in zip(pen.views, pen.tip_rows):
                f5[rows_] = view.get_contact_force_matrix(dt=pen.physics_dt).to(dev).sum(1).norm(dim=-1)[is_tip]
            tip_f["sum"] += f5.view(n, 5)
            tip_f["max"] = torch.maximum(tip_f["max"], f5.view(n, 5))
            tip_f["k"] += 1
            return r

        e.scene.update = update
        _fp = b.finger_penetration
        last_px = {}

        def fp():
            d = _fp()
            last_px["d"] = d
            return d

        b.finger_penetration = fp

        rec = {k: [] for k in ("speed", "depth", "through", "inside", "physx", "tips", "pen_reset", "ended", "success", "move",
                               "areal", "slab", "length")}
        dens = float(e.cfg.rigid_cloth.density)
        gr = e.goal_random
        hand = list(e.robot_layout.hand_joint_ids)
        rec["shell"], rec["force_mean"], rec["force_max"], rec["jumps"] = [], [], [], []
        q_prev, t_prev = robot.data.joint_pos[:, hand].clone(), e.controller.targets[:, hand].clone()
        fresh = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(args.steps):
            for v in acc.values():
                v.zero_()
            tip_f["sum"].zero_(); tip_f["max"].zero_(); tip_f["k"] = 0
            action = player.get_action(obs["policy"], deterministic=False, teacher=obs.get("teacher"))
            is_move = (gr.case == 1).clone() if hasattr(gr, "case") else torch.zeros(n, dtype=torch.bool, device=dev)
            # this episode's material and sheet (redrawn at every reset): before the step, which may reset
            rec["areal"].append((b.physics_dr.sample["mass"] * dens).cpu().numpy().copy())
            rec["slab"].append(np.asarray(b.env_slab_np, dtype=np.float64).copy())
            rec["length"].append(np.asarray(b.env_size_np, dtype=np.float64).copy())
            rec["shell"].append(b.physics_dr.sample["contact_radius"].cpu().numpy().copy())
            obs, _r, terminated, truncated, extras = env.step(action)
            ended = terminated.bool() | truncated.bool()
            rec["force_mean"].append((tip_f["sum"] / max(tip_f["k"], 1)).cpu().numpy())
            rec["force_max"].append(tip_f["max"].cpu().numpy())
            # a hand joint moving > 5 deg in a policy step that its target did not ask for (not across a reset)
            q_now, t_now = robot.data.joint_pos[:, hand].clone(), e.controller.targets[:, hand].clone()
            dq, dt_ = q_now - q_prev, t_now - t_prev
            asked = (dq.sign() == dt_.sign()) & (dt_.abs() >= 0.5 * dq.abs())
            jump = (dq.abs() > np.radians(5.0)) & ~asked & ~(ended | fresh).unsqueeze(1)
            rec["jumps"].append(jump.sum(1).cpu().numpy())
            q_prev, t_prev, fresh = q_now, t_now, ended.clone()
            tips = pen.distal_link_contact().sum(-1)
            reasons = e.task.termination_reasons
            for k in ("speed", "depth", "through", "inside"):
                rec[k].append(acc[k].cpu().numpy().copy())
            rec["physx"].append(last_px.get("d", torch.zeros(n, device=dev)).cpu().numpy())
            rec["tips"].append(tips.cpu().numpy())
            rec["pen_reset"].append(reasons["finger_penetration"].cpu().numpy() if "finger_penetration" in reasons else np.zeros(n, bool))
            rec["ended"].append(ended.cpu().numpy())
            rec["success"].append((e.task.prev_episode_successes > 0).cpu().numpy() & ended.cpu().numpy())
            rec["move"].append(is_move.cpu().numpy())
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0])
        R = {k: np.stack(v) for k, v in rec.items()}
        np.savez_compressed(out / f"{args.tag}.npz", **R, checkpoint=args.checkpoint)
        sp, th, dp, tp = R["speed"][5:], R["through"][5:] > 0.5, R["depth"][5:] * 1000, R["tips"][5:]
        print(f"[probe] {args.tag}: {sp.shape[0]} steps x {n} envs; episodes ended {int(R['ended'].sum())}, "
              f"success {int(R['success'].sum())}, finger_penetration resets {int(R['pen_reset'].sum())}", flush=True)
        print(f"[probe] {args.tag} {'tips':>5s} {'env-steps':>9s} {'through%':>8s} {'inside%':>8s} {'depth p95':>9s} "
              f"{'speed p50':>9s} {'p99':>6s} {'>0.5m/s%':>8s} {'>1m/s%':>7s}", flush=True)
        for k in range(6):
            m = tp == k
            if m.sum() == 0:
                continue
            print(f"[probe] {args.tag} {k:5d} {int(m.sum()):9d} {100 * th[m].mean():8.2f} {100 * (R['inside'][5:][m] > 0.5).mean():8.2f} "
                  f"{np.percentile(dp[m], 95):9.2f} {np.median(sp[m]):9.3f} {np.percentile(sp[m], 99):6.2f} "
                  f"{100 * (sp[m] > 0.5).mean():8.2f} {100 * (sp[m] > 1.0).mean():7.2f}", flush=True)
        m = np.ones_like(tp, bool)
        print(f"[probe] {args.tag}   all {int(m.sum()):9d} {100 * th.mean():8.2f} {100 * (R['inside'][5:] > 0.5).mean():8.2f} "
              f"{np.percentile(dp, 95):9.2f} {np.median(sp):9.3f} {np.percentile(sp, 99):6.2f} "
              f"{100 * (sp > 0.5).mean():8.2f} {100 * (sp > 1.0).mean():7.2f}", flush=True)
        fm, fx, tc = R["force_mean"][5:], R["force_max"][5:], R["force_mean"][5:] > 0.05
        print(f"[probe] {args.tag} FORCE per touching fingertip: mean {fm[tc].mean():.2f} N, median {np.median(fm[tc]):.2f}, p95 "
              f"{np.percentile(fm[tc], 95):.2f}, peak-substep p99 {np.percentile(fx[tc], 99):.1f} N; touching share {tc.mean():.3f}; "
              f"uncommanded hand-joint jumps {R['jumps'].sum() / (R['jumps'].size / 60):.3f} per env-second", flush=True)
        # by areal density [kg/m^2] (goal_random's bins), steps with a fingertip on the sheet
        ar, touch = R["areal"][5:], tp >= 1
        for lo, hi in ((0.0, 0.15), (0.15, 0.4), (0.4, 1.5), (1.5, 4.0), (4.0, 99.0)):
            for tl, tm in (("1+ tips", touch), ("3+ tips", tp >= 3)):
                m = (ar >= lo) & (ar < hi) & tm
                if m.sum() == 0:
                    continue
                print(f"[probe] {args.tag} density {lo:.2f}-{hi:.2f} {tl}: {int(m.sum()):6d} env-steps, through {100 * th[m].mean():5.2f}%, "
                      f"depth p95 {np.percentile(dp[m], 95):5.2f} mm, speed p99 {np.percentile(sp[m], 99):5.2f} m/s, "
                      f">1 m/s {100 * (sp[m] > 1.0).mean():5.2f}%", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
