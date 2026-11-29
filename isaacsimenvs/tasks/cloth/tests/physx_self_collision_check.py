"""PhysX check of ``rigid_cloth.self_collision`` (thin plate-plate colliders): hinges keep their full range, and
stacked layers rest apart instead of passing through each other. Needs Isaac Sim (not a pytest test):

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        isaacsimenvs/tasks/cloth/tests/physx_self_collision_check.py --headless \
        --experiment isaacsimenvs/tasks/cloth/config/eval/rigid_towel/strips4.yaml [--self_collision 0|1]

The sheet is lifted 0.5 m clear of the table and the robot, gravity is off, its root pose is held, and every
hinge is driven by a stiff position servo (the experiment's hinge spring and damping replaced). Phases:

  sweep   each hinge alone to +179 deg and then -179 deg (the others at 0): the angle it reaches. Without
          self collision every hinge reaches its target; with it a hinge stops only where a folded layer
          actually meets another plate (no plate in the way -> the full range).
  stack   every hinge to +179 deg at once, then held: the angles reached and the smallest distance between
          the plates' mid-planes where they overlap (layers resting apart: about plate thickness + 2 x the
          self-collision rest offset; without self collision they pass through: ~0).
  settle  joint speed at the end of the stack (jitter).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="isaacsimenvs/tasks/cloth/config/eval/rigid_towel/strips4.yaml")
    p.add_argument("--self_collision", type=int, default=1)
    p.add_argument("--steps", type=int, default=180, help="sim steps per phase")
    p.add_argument("--out", default=None)
    p.add_argument("--sequential", type=int, default=0,
                   help="stack phase: fold the hinges one after another (in joint order) instead of all at once")
    p.add_argument("--video", default=None, help="also save the plates' motion as an mp4 here")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.scripts.evaluation.protocol import disable_randomization
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = 1
        env_cfg.sim.device = "cuda:0"
        env_cfg.sim.gravity = (0.0, 0.0, 0.0)
        env_cfg.rigid_cloth.self_collision = bool(args.self_collision)
        disable_randomization(env_cfg)
        env = gym.make(task, cfg=env_cfg)
        inner = env.unwrapped
        env.reset()
        b = inner.backend
        k = int(b.pool.active[0])
        art = b.arts[k]
        shape = b.shapes[k]
        sim = inner.sim
        dt = float(sim.get_physics_dt())
        dev = inner.device
        jn = list(art.joint_names)
        nj = len(jn)
        lift = inner.scene.env_origins[0] + torch.tensor([0.6, 0.6, 0.5], device=dev)
        pose0 = art.data.root_pose_w.clone() if hasattr(art.data, "root_pose_w") else torch.cat(
            [art.data.root_pos_w, art.data.root_quat_w], -1).clone()
        pose0[:, :3] = lift
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
        pose0[:, 3:7] = ident
        n_inst = pose0.shape[0]
        art.write_joint_stiffness_to_sim(torch.full((n_inst, nj), 0.05, device=dev))
        art.write_joint_damping_to_sim(torch.full((n_inst, nj), 0.002, device=dev))
        art.write_joint_state_to_sim(torch.zeros(n_inst, nj, device=dev), torch.zeros(n_inst, nj, device=dev))
        zeros_v = torch.zeros(n_inst, 6, device=dev)

        state = {"tgt": np.zeros(nj)}
        frames, phase_label = [], {"text": ""}
        pnames = [pl.name for pl in shape.plates]
        polys = [np.asarray(pl.polygon, float) for pl in shape.plates]

        def snap():
            if not args.video or (len(frames) and state.get("k", 0) % 3):
                state["k"] = state.get("k", 0) + 1
                return
            state["k"] = state.get("k", 0) + 1
            bn = list(art.body_names)
            pos = art.data.body_pos_w[0].cpu().numpy()
            qw = art.data.body_quat_w[0].cpu().numpy()
            out = []
            for nm, poly in zip(pnames, polys):
                i = bn.index(f"slat_{nm}")
                w, x, y, z = qw[i]
                R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                pts = np.c_[poly, np.full(len(poly), shape.hinge_z)]
                out.append((pts @ R.T + pos[i] - lift.cpu().numpy()) * 100.0)  # cm, sheet-centred
            frames.append((out, phase_label["text"], np.degrees(art.data.joint_pos[0].cpu().numpy())))

        def hold_and_step(target_deg: np.ndarray, steps: int):
            """Ramp the hinge targets to ``target_deg`` at <= 1 deg per step (a fast servo snap tunnels a 2 mm
            plate through another), then hold for ``steps``."""
            start = state["tgt"].copy()
            n_ramp = int(np.ceil(np.abs(np.asarray(target_deg) - start).max() / 1.0))
            for i in range(1, n_ramp + 1):
                t_ = start + (np.asarray(target_deg) - start) * i / n_ramp
                tg = torch.tensor(np.radians(t_), dtype=torch.float32, device=dev).expand(n_inst, -1).contiguous()
                art.write_root_pose_to_sim(pose0)
                art.write_root_velocity_to_sim(zeros_v)
                art.set_joint_position_target(tg)
                art.write_data_to_sim()
                sim.step(render=False)
                art.update(dt)
                snap()
            state["tgt"] = np.asarray(target_deg, float).copy()
            tgt = torch.tensor(np.radians(target_deg), dtype=torch.float32, device=dev).expand(n_inst, -1).contiguous()
            for _ in range(steps):
                art.write_root_pose_to_sim(pose0)
                art.write_root_velocity_to_sim(zeros_v)
                art.set_joint_position_target(tgt)
                art.write_data_to_sim()
                sim.step(render=False)
                art.update(dt)
                snap()
            row = 0
            return (np.degrees(art.data.joint_pos[row].cpu().numpy()),
                    np.degrees(art.data.joint_vel[row].cpu().numpy()))

        res = dict(experiment=args.experiment, self_collision=bool(args.self_collision), joints=jn,
                   plate_thickness_mm=1000 * float(shape.thickness),
                   self_rest_offset_mm=1000 * float(env_cfg.rigid_cloth.self_collision_rest_offset))
        sweep = {}
        for j in range(nj):
            reached = []
            for sgn in (+1, -1):
                t = np.zeros(nj)
                hold_and_step(t, args.steps // 2)  # back to flat
                t[j] = sgn * 179.0
                phase_label["text"] = f"sweep: {jn[j]} to {sgn * 179:+.0f} deg"
                q, _ = hold_and_step(t, args.steps)
                reached.append(round(float(q[j]), 1))
            sweep[jn[j]] = reached
        res["sweep_reached_deg"] = sweep
        phase_label["text"] = "back to flat"
        hold_and_step(np.zeros(nj), args.steps // 2)
        if args.sequential:
            t = np.zeros(nj)
            for j in range(nj):
                t[j] = 179.0
                phase_label["text"] = f"stack, one at a time: {jn[j]} to +179 deg"
                q, v = hold_and_step(t.copy(), args.steps)
        else:
            phase_label["text"] = "stack: every hinge to +179 deg"
            q, v = hold_and_step(np.full(nj, 179.0), 2 * args.steps)
        res["stack_reached_deg"] = {n: round(float(a), 1) for n, a in zip(jn, q)}
        res["stack_joint_speed_deg_s_max"] = round(float(np.abs(v).max()), 2)
        # Smallest mid-plane gap between overlapping plates: each plate's polygon centre (body frame = sheet frame
        # at rest) mapped to world; for every pair of plates whose centres are within a plate width in the sheet's
        # plane, the distance along the root's normal.
        names = list(art.body_names)
        pos = art.data.body_pos_w[0].cpu().numpy()
        quat = art.data.body_quat_w[0].cpu().numpy()  # wxyz

        def rot(qw):
            w, x, y, z = qw
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

        cents = {}
        for pl in shape.plates:
            i = names.index(f"slat_{pl.name}")
            c = np.mean(np.asarray(pl.polygon, float), 0)
            cents[pl.name] = pos[i] + rot(quat[i]) @ np.array([c[0], c[1], shape.hinge_z])
        width = min(max(np.ptp(np.asarray(pl.polygon)[:, 0]), 1e-6) for pl in shape.plates)
        gaps = []
        pl_names = list(cents)
        for a in range(len(pl_names)):
            for c in range(a + 1, len(pl_names)):
                d = cents[pl_names[a]] - cents[pl_names[c]]
                if math.hypot(d[0], d[1]) < 0.5 * width:
                    gaps.append((pl_names[a], pl_names[c], round(1000 * abs(float(d[2])), 2)))
        res["stack_overlapping_pairs_gap_mm"] = gaps
        print("[self_collision_check] " + json.dumps(res), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
        if args.video:
            _write_video(frames, args.video, f"{Path(args.experiment).stem} | self collision "
                         f"{'ON' if args.self_collision else 'OFF'}", jn)
        env.close()

    run()
    os._exit(0)


def _write_video(frames, path, title, jn):
    """The plates as coloured slabs in a fixed 3D view (matplotlib), the phase and hinge angles on top."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    cols = ["#d9534f", "#5bc0de", "#f0ad4e", "#5cb85c", "#9b59b6", "#34495e", "#e67e22", "#1abc9c",
            "#c0392b", "#2980b9", "#8e44ad", "#16a085", "#d35400", "#7f8c8d", "#27ae60", "#f1c40f"]
    w = imageio.get_writer(path, fps=30)
    fig = plt.figure(figsize=(8, 6), dpi=100)
    for polys, label, q in frames:
        fig.clf()
        ax = fig.add_subplot(111, projection="3d")
        for k, pts in enumerate(polys):
            ax.add_collection3d(Poly3DCollection([pts], facecolor=cols[k % len(cols)], edgecolor="k", alpha=0.85))
        ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_zlim(-6, 6)
        ax.view_init(elev=18, azim=-60)
        ax.set_xlabel("x [cm]"); ax.set_ylabel("y [cm]"); ax.set_zlabel("z [cm]")
        fig.suptitle(f"{title}\n{label}\n" + ", ".join(f"{n.replace('slat_joint_', '')} {a:+.0f}" for n, a in zip(jn, q)),
                     fontsize=10)
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    w.close()
    plt.close(fig)


if __name__ == "__main__":
    main()
