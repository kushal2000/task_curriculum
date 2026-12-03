"""Record SUCCESSFUL episodes of a point-cloud policy on the rigid plates, many envs at once, no camera.

    .venv_isaacsim/bin/python experiments/dec03_fig1_render/record_rigid_successes.py --headless \
        --checkpoint <student or pc-RL .pth> --experiment isaacsimenvs/tasks/cloth/config/runs/flaps_finetune.yaml \
        --num_envs 64 --want 3 --out outputs/renders/flaps_success [hydra overrides]

Every env is recorded every step (robot bodies, plates, the sheet's grid, the goal; env-relative), like
render_rigid_cloth.py's env 0; an episode that ends in ``fold_held`` is written as an .npz in the same format, for
render_recording.py to turn into an MP4. Stops after ``--want`` successes or ``--max_steps``. Sampled actions, the
recipe's own episodes (randomization on), as in training.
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
    p.add_argument("--experiment", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--want", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.scripts.evaluation.eval import _check_student_cloud, _student_checkpoint
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    student = _student_checkpoint(args.checkpoint)
    torch.manual_seed(args.seed)

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env_cfg.sim.device = "cuda:0"
        _check_student_cloud(env_cfg, student["env"])
        env = gym.make(task, cfg=env_cfg)
        inner = env.unwrapped
        n = inner.num_envs
        player = EnvCloudStudentPlayer(inner, student, "cuda:0")
        origins = inner.scene.env_origins
        b, pool = inner.backend, inner.backend.pool
        names = list(inner.robot.body_names)

        def env_shape(e: int):
            s = int(pool.active[e])
            shape = b.designs[int(b.env_design_np[e])] if getattr(b, "variant_names", None) is not None else b.shapes[s]
            art = b.arts[s]
            row = int((pool.members(s) == e).nonzero()[0, 0])
            idx = [list(art.body_names).index(f"slat_{pl.name}") for pl in shape.plates]
            return s, shape, art, row, idx

        recs = [None] * n

        def fresh(e: int) -> dict:
            s, shape, art, row, idx = env_shape(e)
            return {"s": s, "shape": shape, "art": art, "row": row, "idx": idx,
                    "body_q": [], "cloth": [], "goal": [], "dist": [], "err": [], "plate_q": []}

        def record_all() -> None:
            view = inner.fold_view()
            goal = inner.task.goal_now_w(view)
            bp, bq = inner.robot.data.body_pos_w, inner.robot.data.body_quat_w
            tp, tq = inner.table.data.root_pos_w, inner.table.data.root_quat_w
            dist = inner.task.ordered_dist
            err = inner.fold_error()
            poses = {}
            for e in range(n):
                r = recs[e]
                o = origins[e]
                pos = (bp[e] - o).cpu().numpy()
                wxyz = bq[e].cpu().numpy()
                tpos = (tp[e] - o).cpu().numpy()
                twxyz = tq[e].cpu().numpy()
                r["body_q"].append(np.concatenate([np.concatenate([pos, wxyz[:, 1:], wxyz[:, :1]], 1),
                                                   np.concatenate([tpos, twxyz[1:], twxyz[:1]])[None]], 0).astype(np.float32))
                r["cloth"].append((view.points_w[e] - o).cpu().numpy().astype(np.float32))
                r["goal"].append((goal[e] - o).cpu().numpy().astype(np.float32))
                r["dist"].append(1000 * float(dist[e]))
                r["err"].append(1000 * float(err[e]))
                if r["s"] not in poses:
                    poses[r["s"]] = pool._pose(r["art"])
                ppos, pquat = poses[r["s"]]
                pp = (ppos[r["row"], r["idx"]] - o).cpu().numpy()
                pq = pquat[r["row"], r["idx"]].cpu().numpy()
                r["plate_q"].append(np.concatenate([pp, pq[:, 1:], pq[:, :1]], 1).astype(np.float32))

        def write(e: int, k: int) -> Path:
            r = recs[e]
            sh = r["shape"]
            path = out / f"success_{k:02d}_env{e}_{sh.name.split('-top')[0]}.npz"
            np.savez_compressed(
                path, outcome="fold_held", seed=args.seed, env=e, policy_dt=float(inner.step_dt),
                checkpoint=args.checkpoint, protocol=args.experiment, sim="physx",
                label=f"{args.label} | {sh.name.split('-top')[0]}" if args.label else sh.name.split("-top")[0],
                goal=np.stack(r["goal"]),
                table_size=np.array([2 * float(v) for v in inner.cfg.termination.table_half_extents]
                                    + [2 * float(inner.cfg.reset.table_half_height)], np.float32),
                body_label=np.array([f"/World/envs/env_0/Robot/{x}" for x in names] + ["/World/envs/env_0/Table/box"]),
                body_q=np.stack(r["body_q"]), cloth=np.stack(r["cloth"]), haus_mm=np.array(r["dist"]),
                fold_err_mm=np.array(r["err"]), tri_moving=np.zeros((0, 3), np.int32),
                tri_stationary=np.zeros((0, 3), np.int32),
                plate_names=np.array([pl.name for pl in sh.plates]),
                # in metres at this env's own size: render_recording rescales uniformly by the sheet's longest side,
                # which is exact only when the outline already has the sheet's aspect ratio
                plate_polys=np.array([np.asarray(pl.polygon, np.float32) for pl in fs.sized(
                    sh.name, float(b.env_size_np[e]), float(b.env_slab_np[e]), width=float(b.env_width_np[e])).plates],
                    dtype=object),
                plate_q=np.stack(r["plate_q"]), plate_thickness=float(b.env_slab_np[e]), plate_polys_metres=True)
            return path

        obs, _ = env.reset()
        for e in range(n):
            recs[e] = fresh(e)
        found, fresh_start = 0, torch.ones(n, dtype=torch.bool)   # an env's first episode may start mid-way: skip it
        fresh_start[:] = False
        for step in range(args.max_steps):
            action = player.get_action(obs["policy"], deterministic=False)
            obs, _r, terminated, truncated, extras = env.step(action)
            ended = (terminated.bool() | truncated.bool()).cpu()
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0].to(inner.device))
            final = extras.get("episode_final", {})
            held = final.get("done_fold_held")
            for e in ended.nonzero(as_tuple=True)[0].tolist():
                if held is not None and bool(held[e]) and len(recs[e]["body_q"]) > 5:
                    found += 1
                    path = write(e, found)
                    print(f"[record] success {found}: {path} ({len(recs[e]['body_q'])} steps)", flush=True)
                recs[e] = fresh(e)   # the state read now is the next episode's
            if found >= args.want:
                break
            record_all()
            if step % 200 == 0:
                print(f"[record] step {step}: {found} successes so far", flush=True)
        print(f"[record] done: {found} successes in {step + 1} steps", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
