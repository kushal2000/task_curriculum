"""Render a point-cloud policy on the rigid-cloth evaluation world (PhysX plates, eval/rigid_cloth.yaml) to MP4.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras \
        --checkpoint pretrained_policy/play_pc_rigidclothRL_64live.pth --episodes 4 --out outputs/renders/rigid_pin_64live

The controlled protocol of eval_pinned_rigid_cloth.sbatch: pinned start (scripts/evaluation/protocol.py
disable_randomization), sampled actions. Env 0 is filmed for --episodes consecutive episodes (each a pinned
reset); every frame is labelled with the step and the Hausdorff distance to the goal configuration of the
cloth (aligned, layered), the clip ends on the episode's outcome.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="pretrained_policy/play_pc_rigidclothRL_64live.pth")
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/eval/rigid_cloth.yaml")
    p.add_argument("--label", default="PhysX rigid plates, pinned")
    p.add_argument("--num_envs", type=int, default=2)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--out", default="outputs/renders/rigid_pin")
    p.add_argument("--keep_randomization", action="store_true",
                   help="the recipe's own episodes (starts, materials, goal_random problems), not the pinned protocol")
    p.add_argument("--mean_action", action="store_true", help="film the policy mean instead of sampled actions")
    p.add_argument("--cycle_buckets", action="store_true",
                   help="goal_random recipes: env 0 runs every bucket it may draw once, in turn (one clip per bucket, "
                        "named after it); --episodes is ignored")
    p.add_argument("--bucket_shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"),
                   help="--cycle_buckets: only every N-th of those buckets, from the I-th (one job per shard)")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    args.enable_cameras = True
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.distillation.student_player import EnvCloudStudentPlayer
    from isaacsimenvs.scripts.evaluation.eval import _check_student_cloud, _student_checkpoint
    from isaacsimenvs.scripts.evaluation.protocol import disable_randomization
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    student = _student_checkpoint(args.checkpoint)
    torch.manual_seed(args.seed)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env_cfg.sim.device = "cuda:0"
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.resolution = (args.width, args.height)
        if not args.keep_randomization:
            disable_randomization(env_cfg)  # the pinned start, no observation / action DR
        _check_student_cloud(env_cfg, student["env"])
        env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
        inner = env.unwrapped
        player = EnvCloudStudentPlayer(inner, student, "cuda:0")
        fps = int(round(1.0 / float(inner.step_dt)))
        origin = inner.scene.env_origins[0]
        point_cloud_success = bool(getattr(inner.task, "ordered", False))  # ordered / hausdorff / ordered_sym
        tol_mm = (1000 * inner.task.success_tolerance() if point_cloud_success
                  else 1000 * float(inner.task.surface_tolerance()[0]))

        def success_dist_mm() -> float:
            return 1000 * float(inner.task.ordered_dist[0] if point_cloud_success else inner.task.surface_dist[0])

        def problem() -> str:
            gr = getattr(inner, "goal_random", None)
            if gr is None:
                return ""
            if int(gr.case[0]) == 1:
                return (f"move {100 * float(gr.offset_dist[0]):.1f} cm, turn "
                        f"{math.degrees(float(gr.offset_yaw[0])):+.0f} deg")
            return "fold in place"

        def aim() -> None:
            c = (inner.cloth_points_w()[0].mean(0) - origin).tolist()
            inner.viewport_camera_controller.update_view_location(
                eye=(c[0] + 0.22, c[1] - 0.30, c[2] + 0.22), lookat=(c[0], c[1], c[2]))

        def label(img, step, dist_mm, best_mm, outcome=None):
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, im.width, 66), fill=(0, 0, 0))
            d.text((10, 5), args.label, fill=(255, 255, 255), font=font)
            ok = best_mm < tol_mm
            d.text((10, 36), f"step {step} | Hausdorff {dist_mm:.0f} mm (best {best_mm:.0f})"
                   + (f" | {outcome.replace('_', ' ')}" if outcome else ""), fill=(120, 230, 120) if ok else (220, 220, 220), font=font)
            return np.asarray(im)

        names = list(inner.robot.body_names)
        rec = {"body_q": [], "cloth": [], "haus": [], "err": [], "plate_q": [], "goal": []}
        ep_problem = [""]
        # The plates themselves (each its own colour in render_recording): their names, polygons [m, in each
        # plate's body frame = the sheet frame at rest] and per step their poses.
        b = inner.backend
        pool = b.pool
        shape_i = int(pool.active[0])
        shape = b.shapes[shape_i]
        art = b.arts[shape_i]
        body_names = list(art.body_names)
        plate_names = [pl.name for pl in shape.plates]
        plate_idx = torch.tensor([body_names.index(f"slat_{n}") for n in plate_names], device=inner.device)
        row = int((pool.members(shape_i) == 0).nonzero()[0, 0])
        # The polygons in sheet units (L = half the side); render_recording scales them to the recorded sheet.
        plate_polys = [np.asarray(pl.polygon, np.float32) for pl in shape.plates]
        plate_thickness = float(shape.thickness)
        # ...and the plates as env 0 actually has them [m]: its own design (variant groups), length, width and slab --
        # a rectangular sheet scaled uniformly from the nominal square would be drawn too wide (2026-12-01).
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as _fs
        _dn = (b.designs[int(b.env_design_np[0])].name if getattr(b, "variant_names", None) is not None else shape.name)
        _sz = _fs.sized(_dn, float(b.env_size_np[0]), float(b.env_slab_np[0]), width=float(b.env_width_np[0]))
        _by = {pl.name: np.asarray(pl.polygon, np.float32) for pl in _sz.plates}
        plate_polys_m = [_by[n] for n in plate_names]
        plate_thickness = float(b.env_slab_np[0])

        def record(dist_mm: float) -> None:
            """Env 0's bodies (position, quaternion xyzw) and the sheet's 7 x 7 grid, env-relative, plus the table."""
            pos = (inner.robot.data.body_pos_w[0] - origin).cpu().numpy()
            wxyz = inner.robot.data.body_quat_w[0].cpu().numpy()
            tpos = (inner.table.data.root_pos_w[0] - origin).cpu().numpy()
            twxyz = inner.table.data.root_quat_w[0].cpu().numpy()
            q = np.concatenate([np.concatenate([pos, wxyz[:, 1:], wxyz[:, :1]], 1),
                                np.concatenate([tpos, twxyz[1:], twxyz[:1]])[None]], 0)
            rec["body_q"].append(q.astype(np.float32))
            view = inner.fold_view()
            rec["cloth"].append((view.points_w[0] - origin).cpu().numpy().astype(np.float32))
            rec["goal"].append((inner.task.goal_now_w(view)[0] - origin).cpu().numpy().astype(np.float32))
            rec["haus"].append(dist_mm)
            ppos, pquat = pool._pose(art)  # (instances, bodies, 3 / 4 wxyz)
            pp = (ppos[row, plate_idx] - origin).cpu().numpy()
            pq = pquat[row, plate_idx].cpu().numpy()
            rec["plate_q"].append(np.concatenate([pp, pq[:, 1:], pq[:, :1]], 1).astype(np.float32))
            rec["err"].append(1000 * float(inner.fold_error()[0]))

        def write_record(path: Path, outcome: str) -> None:
            np.savez_compressed(
                path, outcome=outcome, seed=args.seed, env=0, policy_dt=float(inner.step_dt), checkpoint=args.checkpoint,
                protocol=args.experiment, sim="physx",
                label=f"{args.label} | {shape.name} | {ep_problem[0]}" if ep_problem[0] else f"{args.label} | {shape.name}",
                goal=np.stack(rec["goal"]),
                table_size=np.array([2 * float(v) for v in inner.cfg.termination.table_half_extents]
                                    + [2 * float(inner.cfg.reset.table_half_height)], np.float32),
                body_label=np.array([f"/World/envs/env_0/Robot/{b}" for b in names] + ["/World/envs/env_0/Table/box"]),
                body_q=np.stack(rec["body_q"]), cloth=np.stack(rec["cloth"]), haus_mm=np.array(rec["haus"]),
                fold_err_mm=np.array(rec["err"]), tri_moving=np.zeros((0, 3), np.int32), tri_stationary=np.zeros((0, 3), np.int32),
                plate_names=np.array(plate_names), plate_polys=np.array(plate_polys, dtype=object), plate_polys_m=np.array(plate_polys_m, dtype=object),
                plate_q=np.stack(rec["plate_q"]), plate_thickness=float(b.env_slab_np[0]))
            for k in rec:
                rec[k] = []

        # --cycle_buckets: env 0's next episode runs the first of its buckets not filmed yet (the other envs draw as
        # usual). The bucket is forced where goal_random draws it (pre_reset -> sampler.draw).
        gr = getattr(inner, "goal_random", None)
        todo, bucket_name, ep_bucket = [], [], [-1]
        if args.cycle_buckets:
            if gr is None:
                raise SystemExit("[render] --cycle_buckets needs a goal_random recipe (goal_task.placement: random)")
            K, bucket_name = gr.K, gr.bucket_names()
            todo = gr._allowed(torch.zeros(1, dtype=torch.long, device=inner.device))[0].nonzero(as_tuple=True)[0].tolist()
            todo = todo[args.bucket_shard[0]::args.bucket_shard[1]]
            args.episodes = 10**9   # the loop ends when every bucket has its clip
            print(f"[render] cycling env 0 through {len(todo)} buckets: {[bucket_name[k] for k in todo]}", flush=True)
            sp, _draw, _pre = gr.sampler, gr.sampler.draw, gr.pre_reset

            def pre_reset(ids):
                hit = ids == 0
                if bool(hit.any()) and todo:
                    # the episode that just ended is still in todo (its clip is written after this reset): not again
                    running = int(gr.bucket[0]) % K if int(gr.bucket[0]) >= 0 else -1
                    nxt = [k for k in todo if k != running] or todo

                    def draw(groups, allowed=None, _hit=hit, _b=nxt[0]):
                        k = _draw(groups, allowed)
                        k[_hit] = (k[_hit] // K) * K + _b
                        return k
                    sp.draw = draw
                else:
                    sp.draw = _draw
                _pre(ids)
            gr.pre_reset = pre_reset

        # Sampled actions: EnvCloudStudentPlayer.get_action returns the policy MEAN whatever `deterministic` says, so
        # the noise is added here with the checkpoint's own log-std (the last SAPG block, the one the evaluations
        # use). 2026-12-01: until this fix every clip of this script was filmed with the mean action.
        action_std = None
        if not args.mean_action:
            raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            raw = raw[0] if isinstance(raw, dict) and 0 in raw else raw
            sig = raw.get("model", {}).get("a2c_network.sigma") if isinstance(raw, dict) else None
            if sig is None:
                print("[render] WARNING the checkpoint has no a2c_network.sigma: filming the MEAN action", flush=True)
            else:
                action_std = torch.exp(sig[-1].float() if sig.dim() == 2 else sig.float()).to(inner.device)
                print(f"[render] sampled actions: std mean {float(action_std.mean()):.3f} (the checkpoint's last SAPG block)", flush=True)
        else:
            print("[render] MEAN action (--mean_action)", flush=True)
        obs, _ = env.reset()
        aim()
        frames, ep_step, best, clip = [], 0, float("inf"), 0
        for _ in range(args.max_steps):
            action = player.get_action(obs["policy"])
            if action_std is not None:   # sampled, as in training and in the evaluations (the player returns the mean)
                action = (action + action_std * torch.randn_like(action)).clamp(-1.0, 1.0)
            obs, _r, terminated, truncated, extras = env.step(action)
            ended = terminated.bool() | truncated.bool()
            if bool(ended.any()):
                player.reset_rnn(ended.nonzero(as_tuple=True)[0])
            ep_step += 1
            if not bool(ended[0]):
                if ep_step == 1:
                    ep_problem[0] = problem()
                    if args.cycle_buckets:
                        ep_bucket[0] = int(gr.bucket[0]) % gr.K
                        ep_problem[0] = f"{bucket_name[ep_bucket[0]]} (c {100 * float(gr.env.backend.material_fixed['c'][0]):.2f} cm)"
                dist = success_dist_mm()
                if np.isfinite(dist):
                    best = min(best, dist)
                record(dist)
                raw = env.render()
                last = (ep_step, dist)
                frames.append(label(raw, ep_step, dist, best))
                continue
            final = extras["episode_final"]
            outcome = next((k[5:] for k in ("done_fold_held", "done_fold", "done_off_table", "done_finger_penetration",
                                            "done_fall", "done_hand_far", "done_timeout")
                            if k in final and bool(final[k][0])), "timeout" if bool(truncated[0]) else "?")
            if frames:
                frames += [label(raw, last[0], last[1], best, outcome)] * fps
                clip += 1
                tag = f"_{bucket_name[ep_bucket[0]].replace('/', '-')}" if args.cycle_buckets else ""
                if args.cycle_buckets and ep_bucket[0] in todo:
                    todo.remove(ep_bucket[0])
                path = out / f"rigid_seed{args.seed}_ep{clip}{tag}_{outcome}.mp4"
                imageio.mimwrite(path, frames, fps=fps, quality=8, macro_block_size=8)
                write_record(path.with_suffix(".npz"), outcome)
                print(f"[render] wrote {path} ({len(frames)} frames, best Hausdorff {best:.1f} mm, {outcome})", flush=True)
            if clip >= args.episodes or (args.cycle_buckets and not todo):
                break
            frames, ep_step, best = [], 0, float("inf")
            for k in rec:
                rec[k] = []
            aim()
        env.close()

    run()
    os._exit(0)  # Isaac Sim can hang in its plugin shutdown after the clips are written


if __name__ == "__main__":
    main()
