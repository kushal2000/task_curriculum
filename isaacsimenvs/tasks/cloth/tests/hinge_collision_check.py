"""Which hinge + collider setups let a box2 sheet bend both ways AND stack flat when folded? (Isaac Sim; run directly.)

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python -m isaacsimenvs.tasks.cloth.tests.hinge_collision_check \
        --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --shape box2-top-both \
        [env.rigid_cloth.filter_hinged=false] [env.rigid_cloth.hinge_collider_gap=0.005]

1. Range sweep, in free air (0.5 m off the table's far edge): the hinge is set to each angle via the reset path,
   three physics steps run, and the angle read back. "holds" = within 2 deg: nothing (no contact) pushed it.
   Positive = the direction that lifts the child UP over the parent (measured from the particles, not assumed).
2. Folded stack, on the table: the sheet placed folded (up) just above its table, settled 1 s. The folded ply's
   height above the bottom ply (should be one slab) and its tilt (max - min height of the folded ply).
"""

from __future__ import annotations

import argparse
import math
import os
import sys


def main() -> None:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--num_envs", type=int, default=12)
    p.add_argument("--tag", default="")
    p.add_argument("--recipe_sheets", action="store_true", help="the recipe's own sheet sizes and slabs")
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.cloth.backends.rigid import checks
    from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        fp = env_cfg.fold_pool
        fp.shapes = [args.shape]
        if not args.recipe_sheets:
            fp.length_range = [0.10, 0.10]
            fp.width_range = [0.10, 0.10]
            fp.thickness_range = [0.001, 0.005]
        fp.goal_task.mode = "off"
        fp.goal_task.on_table = False
        fp.goal_task.placement = "live"
        env_cfg.termination.success = "fold_error"
        env_cfg.obs.object = "keypoints"
        pc_dr = env_cfg.domain_randomization.pointcloud    # no camera here: its noise must be off
        pc_dr.delay_max, pc_dr.depth_noise_std_range, pc_dr.drop_prob_range = 0, (0.0, 0.0), (0.0, 0.0)
        env = gym.make(args.task, cfg=env_cfg)
        e = env.unwrapped
        env.reset()
        b = e.backend
        art = b.arts[0]
        n, dev, dt = e.num_envs, e.device, float(b.cfg.sim.dt)
        rows = b.pool.members(0)
        slab = np.asarray(b.env_slab_np)[rows.cpu().numpy()]
        res = int(e.task.geometry.layout.resolution)
        x_idx = torch.arange(res * res, device=dev) // res          # grid row i: x from -1 (root) to +1 (child)
        child_pts, root_pts = x_idx > res // 2, x_idx < res // 2

        def set_and_step(q_deg: float, steps: int = 3, dy: float = -0.5, z=None):
            q = torch.full((n, art.num_joints), math.radians(q_deg), device=dev)
            checks._reset_all_to(b, 0, q, dy=dy)
            if z is not None:
                pose = b.scene.env_origins[:, :2].clone()
                b.pool.place(torch.arange(n, device=dev), pose, torch.zeros(n, device=dev), z=z)
            for i_ in range(steps):
                if steps > 3 and i_ % int(e.cfg.decimation) == 0:
                    b.plasticity.step()
                b.sim.step(render=False)
                b.scene.update(dt)
            pts = b.read_points()[0]
            return to_torch(art.data.joint_pos)[:, 0], pts

        # The sweep measures contact only: no hinge spring or damping pulling the angle back meanwhile.
        k0 = to_torch(art.data.joint_stiffness).clone()
        d0 = to_torch(art.data.joint_damping).clone()
        art.write_joint_stiffness_to_sim(torch.zeros_like(k0))
        art.write_joint_damping_to_sim(torch.zeros_like(d0))

        # Which joint sign lifts the child up (PhysX's joint frame decides).
        _, pts = set_and_step(20.0, steps=1)
        up_sign = 1.0 if float((pts[rows][:, child_pts, 2].mean(1) - pts[rows][:, root_pts, 2].mean(1)).mean()) > 0 else -1.0
        print(f"[hinge] {args.shape} {args.tag}: +joint lifts the child {'UP' if up_sign > 0 else 'DOWN'}", flush=True)

        print(f"[hinge] sweep (deg, + = up): commanded -> read back, envs holding within 2 deg / {rows.numel()}", flush=True)
        held = {}
        for deg in [-170, -150, -120, -90, -60, -30, -15, -5, 5, 15, 30, 60, 90, 120, 150, 170, 178]:
            q, _ = set_and_step(up_sign * deg)
            got = up_sign * torch.rad2deg(q[rows])
            ok = (got - deg).abs() < 2.0
            held[deg] = int(ok.sum())
            print(f"[hinge]   {deg:+5d} -> median {float(got.median()):+7.1f}  holds {int(ok.sum()):2d}/{rows.numel()}", flush=True)
        fwd = max([d for d in held if d > 0 and held[d] == rows.numel()] or [0])
        rev = min([d for d in held if d < 0 and held[d] == rows.numel()] or [0])
        print(f"[hinge] RANGE {args.shape} {args.tag}: every env holds from {rev:+d} to {fwd:+d} deg", flush=True)

        art.write_joint_stiffness_to_sim(k0)  # the stack settles with the sheet's own material
        art.write_joint_damping_to_sim(d0)
        # Folded stack on the table: placed folded just above each env's table, settled 1 s.
        top = e._table_top_w(torch.arange(n, device=dev))
        slab_t = torch.as_tensor(np.asarray(b.env_slab_np), device=dev, dtype=torch.float32)
        settle = int(round(1.0 / dt))
        shell = b.physics_dr.sample["contact_radius"].to(dev, torch.float32)   # a padded slab rests that far above the table
        q, pts = set_and_step(up_sign * 179.0, steps=settle, dy=0.0, z=top + 0.5 * slab_t + shell + 0.0005)
        pts = pts[rows]
        cz, rz = pts[:, child_pts, 2], pts[:, root_pts, 2]
        sep = (cz.mean(1) - rz.mean(1)) * 1000
        tilt = (cz.amax(1) - cz.amin(1)) * 1000
        got = up_sign * torch.rad2deg(q[rows])
        print("[hinge] folded stack on the table (1 s): slab mm | ply height above bottom ply mm | folded ply tilt mm | hinge deg", flush=True)
        for k in range(rows.numel()):
            print(f"[hinge]   {1000 * slab[k]:5.2f} | {float(sep[k]):6.2f} | {float(tilt[k]):6.2f} | {float(got[k]):7.1f}", flush=True)
        err = (sep / (1000 * torch.as_tensor(slab, device=dev)) - 1).abs()
        print(f"[hinge] STACK {args.shape} {args.tag}: ply height / slab median {float((sep / (1000 * torch.as_tensor(slab, device=dev))).median()):.2f}, "
              f"tilt median {float(tilt.median()):.2f} mm, flat-and-one-slab-up (height within 20% of a slab, tilt < 1 mm) "
              f"{int(((err < 0.2) & (tilt < 1.0)).sum())}/{rows.numel()}", flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
