"""Audit of the finger-penetration reset: PhysX's reported contact depth vs the true geometric overlap.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/nov27_controlled_evals/audit_finger_penetration.py \
        --headless --checkpoint <policy.pth> --design strips6-top-both --num_envs 16 --steps 300 --out <dir>

The finetune's own episodes (material_finetune.yaml, randomization on), the policy acting (sampled actions). Every step,
for every env, finger link and plate of that env's sheet:

* physx: the depth the reset reads -- -separation of the link's contacts with the plate (backends/rigid/penetration.py),
  max over the pair's contacts, from the same contact views;
* geometry: how deep the link's collision mesh is inside the plate's box -- the deepest of the link's collision
  vertices (from the robot asset, in the link frame) expressed in the plate's frame, inside the plate's rectangle
  (this env's own size) x its slab (this env's own thickness). Exact for vertex-first contact (a fingertip into a face).

Writes ``audit.npz`` (per step: both depths per env x link x plate, and which env reset why) and prints the
comparison where either measure is past the 5 mm reset threshold.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml")
    p.add_argument("--design", default="strips6-top-both")
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", default="outputs/audits/finger_penetration")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra, f"env.fold_pool.shapes=[{args.design}]"]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.scripts.evaluation.eval import _check_student_cloud, _student_checkpoint
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    student = _student_checkpoint(args.checkpoint)
    torch.manual_seed(args.seed)

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        _check_student_cloud(env_cfg, student["env"])
        env = gym.make(task, cfg=env_cfg)
        e = env.unwrapped
        player = EnvCloudStudentPlayer(e, student, "cuda:0")
        b = e.backend
        pen = b.penetration
        dev, n = e.device, e.num_envs
        obs, _ = env.reset()
        env.step(torch.zeros(n, int(e.cfg.action_space), device=dev))  # contact views exist after a step
        pen.read()

        # --- finger links: their collision vertices in the link frame (env 0's robot; every env's is the same asset)
        links = list(pen.link_names)
        robot = e.robot
        link_idx = [robot.body_names.index(nm) for nm in links]
        stage = __import__("isaaclab.sim.utils", fromlist=["get_current_stage"]).get_current_stage()
        robot_root = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        verts_local = []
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
            if not pts:
                raise RuntimeError(f"no collision mesh under {robot_root}/{nm}")
            verts_local.append(np.concatenate(pts))
        nv = max(len(v) for v in verts_local)
        V = np.zeros((len(links), nv, 3))
        for k, v in enumerate(verts_local):
            V[k, : len(v)] = v
            V[k, len(v):] = v[0]
        V = torch.as_tensor(V, device=dev, dtype=torch.float32)                     # (L, nv, 3)
        print(f"[audit] {len(links)} finger links, {nv} collision vertices max per link", flush=True)

        # --- plates: each env's boxes in the plate (body) frame, from its own sized shape
        s = int(b.pool.active[0])
        art = b.arts[s]
        shape = b.shapes[s]
        # The contact views' filter order: the articulation's plate bodies in its own body order (penetration.py).
        plate_bodies = [nm for nm in art.body_names if nm.startswith("slat_")]
        plate_names = [nm[len("slat_"):] for nm in plate_bodies]
        plate_idx = [list(art.body_names).index(nm) for nm in plate_bodies]
        rows = b.pool.members(s)
        box = torch.zeros(n, len(plate_names), 6, device=dev)                       # xmin xmax ymin ymax half_t pad
        for env_i in range(n):
            sh = fs.sized(shape.name, float(b.env_size_np[env_i]), float(b.env_slab_np[env_i]),
                          width=float(b.env_width_np[env_i]))
            for k, nm in enumerate(plate_names):
                poly = np.asarray(sh.plate(nm).polygon)
                box[env_i, k] = torch.tensor([poly[:, 0].min(), poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max(),
                                              0.5 * float(b.env_slab_np[env_i]), 0.0])
        row_of_env = torch.full((n,), -1, dtype=torch.long, device=dev)
        row_of_env[rows] = torch.arange(len(rows), device=dev)

        def quat_rot(q):  # wxyz -> (..., 3, 3)
            w, x, y, z = q.unbind(-1)
            return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).view(*q.shape[:-1], 3, 3)

        def geometric_depth():
            """(N, L, K) how deep each link's deepest collision vertex is inside each plate's box [m] (<=0: outside)."""
            lp = robot.data.body_pos_w[:, link_idx]                                   # (N, L, 3)
            lr = quat_rot(robot.data.body_quat_w[:, link_idx])                        # (N, L, 3, 3)
            vw = torch.einsum("nlij,lvj->nlvi", lr, V) + lp.unsqueeze(2)              # (N, L, nv, 3)
            ppos, pquat = b.pool._pose(art)                                           # (instances, bodies, 3 / 4)
            pp = ppos[row_of_env][:, plate_idx]                                       # (N, K, 3)
            pr = quat_rot(pquat[row_of_env][:, plate_idx])                            # (N, K, 3, 3)
            rel = vw.unsqueeze(2) - pp.unsqueeze(1).unsqueeze(3)                      # (N, L, K, nv, 3)
            loc = torch.einsum("nkji,nlkvj->nlkvi", pr, rel)                          # into the plate frame
            bx = box.unsqueeze(1).unsqueeze(3)                                        # (N, 1, K, 1, 6)
            in_rect = torch.stack((loc[..., 0] - bx[..., 0], bx[..., 1] - loc[..., 0], loc[..., 1] - bx[..., 2],
                                   bx[..., 3] - loc[..., 1]), -1).amin(-1) > 0             # (N, L, K, nv)
            z, ht = loc[..., 2], bx[..., 4]
            inside = in_rect & (z.abs() < ht)                                         # a vertex inside the slab
            above = (in_rect & (z >= ht)).any(-1)
            below = (in_rect & (z <= -ht)).any(-1)
            # how far into the slab (from the face it entered by), and whether the link spans it (through)
            depth_in = torch.where(inside, ht - z.abs(), torch.full_like(z, -1.0)).amax(-1)
            through = above & below
            return torch.stack((depth_in, through.float(), inside.any(-1).float()), -1)  # (N, L, K, 3)

        def physx_depth():
            """(N, L, K) max over the pair's contacts of -separation (the reset's reading), 0 without contact."""
            out_d = np.zeros((n, len(links), len(plate_idx)))
            for view, sensor_env in pen.views:
                _f, _p, _nrm, sep, counts, starts = view.get_contact_data(dt=pen.physics_dt)
                sep = (-sep.reshape(-1).cpu().numpy()).clip(min=0.0)
                counts, starts, senv = counts.cpu().numpy(), starts.cpu().numpy(), sensor_env.cpu().numpy()
                for si, fi in zip(*np.nonzero(counts)):
                    st, c = int(starts[si, fi]), int(counts[si, fi])
                    env_i, li = int(senv[si]), link_of_path[view.sensor_paths[si].rsplit("/", 1)[-1]]
                    out_d[env_i, li, fi] = max(out_d[env_i, li, fi], float(sep[st:st + c].max()))
            return out_d

        link_of_path = {nm: k for k, nm in enumerate(links)}
        import time
        sim_ms = []
        _sim_step = e.sim.step

        def timed_step(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = _sim_step(*a, **k)
            torch.cuda.synchronize()
            sim_ms.append(1000 * (time.perf_counter() - t0))
            return r

        e.sim.step = timed_step
        rec_px, rec_geo, rec_reset = [], [], []
        for t in range(args.steps):
            action = player.get_action(obs["policy"], deterministic=False)
            obs, _r, terminated, truncated, extras = env.step(action)
            rec_px.append(physx_depth())
            rec_geo.append(geometric_depth().cpu().numpy())
            reasons = e.task.termination_reasons
            rec_reset.append(np.stack([reasons[k].cpu().numpy() for k in ("finger_penetration", "off_table", "fold")], -1)
                             if "finger_penetration" in reasons else np.zeros((n, 3), bool))
            ended = terminated.bool() | truncated.bool()
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0])
        px, geo3, rs = np.stack(rec_px), np.stack(rec_geo), np.stack(rec_reset)
        geo, through, inside_any = geo3[..., 0], geo3[..., 1] > 0.5, geo3[..., 2] > 0.5
        np.savez_compressed(out / f"audit_{args.design}.npz", physx=px, geometry=geo, through=through, inside=inside_any,
                            resets=rs, links=np.array(links),
                            plates=np.array(plate_names), slab=np.asarray(b.env_slab_np), checkpoint=args.checkpoint)
        thr = float(e.cfg.termination.max_finger_penetration)
        a, g = px.reshape(-1), geo.reshape(-1)
        th, ins = through.reshape(-1), inside_any.reshape(-1)
        print(f"[audit] {args.design}: {px.shape[0]} steps x {n} envs x {px.shape[2]} links x {px.shape[3]} plates", flush=True)
        print(f"[audit] pairs past {1000 * thr:.0f} mm by physx {int((a > thr).sum())}, by geometry {int((g > thr).sum())}, "
              f"by both {int(((a > thr) & (g > thr)).sum())}", flush=True)
        hot = a > thr
        if hot.any():
            print(f"[audit] where physx > {1000 * thr:.0f} mm ({int(hot.sum())} pair-steps): finger THROUGH the plate "
                  f"{int((hot & th).sum())}, a vertex INSIDE the slab (not through) {int((hot & ins & ~th).sum())}, "
                  f"NO geometric overlap {int((hot & ~ins & ~th).sum())}", flush=True)
            q = np.percentile(g[hot] * 1000, [0, 25, 50, 75, 100])
            print(f"[audit] where physx > {1000 * thr:.0f} mm: physx depth mm p50 {np.median(a[hot]) * 1000:.1f}, max {a[hot].max() * 1000:.1f}; "
                  f"geometric depth mm min/25/50/75/max {q.round(2).tolist()}", flush=True)
        contact = a > 0
        if contact.any():
            print(f"[audit] all contacts: physx mm p50 {np.median(a[contact]) * 1000:.2f} p95 {np.percentile(a[contact], 95) * 1000:.2f}; "
                  f"geometry at those mm p50 {np.median(g[contact]) * 1000:.2f} p95 {np.percentile(g[contact], 95) * 1000:.2f}", flush=True)
        print(f"[audit] physics: {np.median(sim_ms[20:]) if len(sim_ms) > 20 else float('nan'):.2f} ms per sim.step (median, "
              f"{n} envs); through-plate pair-steps {int(th.sum())}, any vertex inside {int(ins.sum())}", flush=True)
        print(f"[audit] finger_penetration resets in the run: {int(rs[..., 0].sum())}; slabs mm "
              f"{np.round(np.asarray(b.env_slab_np) * 1000, 1).tolist()}", flush=True)
        emu = getattr(b, "emu", None)
        if emu is not None:
            print(f"[audit] emulating {emu['names']}: worst locked-hinge excursion over the run "
                  f"{float(np.degrees(float(emu['max_excursion']))):.3f} deg", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
