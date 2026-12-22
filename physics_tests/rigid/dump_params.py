"""What PhysX really holds for a recipe: ranges over envs of the plates' and the robot's parameters, read back after resets.

    <isaac sim python> dump_params.py --headless --experiment <recipe> --out x.json [hydra overrides]

Runs unchanged in this tree and in Yibo's (../task_curriculum_yibo), to prove yibo.yaml is his physics. compare: --diff a.json b.json
"""
import argparse
import json
import os
import sys
from pathlib import Path


def diff(a, b):
    A, B = (json.loads(Path(p).read_text()) for p in (a, b))
    bad = 0
    for k in sorted(set(A) | set(B)):
        x, y = A.get(k), B.get(k)
        if k == "name":
            continue
        if k.startswith("cfg.") or k.startswith("exact."):
            same = x == y or (isinstance(x, float) and isinstance(y, float) and abs(x - y) <= 1e-6 * max(abs(x), abs(y), 1e-12))
        else:   # randomized: [min, median, max]; the extremes of ~2000 draws, medians within 15%
            same = x is not None and y is not None and all(abs(p - q) <= 0.15 * max(abs(p), abs(q), 1e-9) + 5e-4 * (k.endswith("_m"))
                                                           for p, q in zip(x, y))
        bad += not same
        print(f"{'  ' if same else '!!'} {k:44} {x}   {y}")
    print(f"{bad} differ")


def main():
    if "--diff" in sys.argv:
        i = sys.argv.index("--diff")
        return diff(*sys.argv[i + 1:i + 3])
    root = Path(__file__).resolve().parents[2] if (Path.cwd() / "isaacsimenvs").exists() is False else Path.cwd()
    sys.path[:0] = [str(root), str(root / "rl_games")]
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--resets", type=int, default=8)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)
    import gymnasium as gym
    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    task = "Isaacsimenvs-RigidCloth-Direct-v0"

    @hydra_task_config_with_yaml(task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg):
        env_cfg.scene.num_envs = args.num_envs
        env = gym.make(task, cfg=env_cfg)
        e, out, acc = env.unwrapped, {}, {}
        b, c = e.backend, e.cfg
        sz = np.asarray(b.env_size_np if hasattr(b, "env_size_np") else b.env_size.cpu().numpy())
        for _ in range(args.resets):
            env.reset()
            v = b.arts[0].root_physx_view
            env.step(torch.zeros(e.num_envs, int(c.action_space), device=e.device))
            g = lambda t: t.cpu().numpy().astype(np.float64)  # noqa: E731
            rest, cont = g(v.get_rest_offsets()), g(v.get_contact_offsets())
            row = {"areal_density_kgm2": g(v.get_masses()).sum(1) / sz ** 2, "hinge_stiffness": g(v.get_dof_stiffnesses()),
                   "hinge_damping": g(v.get_dof_dampings()), "shell_m": rest, "contact_minus_rest_m": cont - rest,
                   "hinge_yield_deg": np.degrees(g(b.plasticity.yield_angle)) if hasattr(b, "plasticity") else np.zeros(1)}
            for k, x in row.items():
                acc.setdefault(k, []).append(np.ravel(x))
        for k, x in acc.items():
            x = np.concatenate(x)
            out[k] = [float(f"{q:.5g}") for q in (x.min(), np.median(x), x.max())]
        lim, mat = g(v.get_dof_limits()), g(v.get_material_properties())
        out["exact.hinge_armature"] = float(f"{g(v.get_dof_armatures()).max():.4g}")
        out["exact.hinge_limits_deg"] = [round(float(np.degrees(lim[..., 0].min())), 1), round(float(np.degrees(lim[..., 1].max())), 1)]
        out["exact.plate_friction"] = [round(float(mat[..., 0].min()), 4), round(float(mat[..., 0].max()), 4)]
        r = e.robot.root_physx_view
        n = list(e.robot.joint_names)
        out["exact.robot_friction"] = sorted(set(np.round(g(r.get_material_properties())[0, :, 0], 4).tolist()))
        for k, f in (("stiffness", r.get_dof_stiffnesses), ("damping", r.get_dof_dampings), ("armature", r.get_dof_armatures),
                     ("max_force", r.get_dof_max_forces)):
            for j, x in zip(n, g(f())[0]):
                out[f"exact.robot.{k}.{j}"] = float(f"{x:.4g}")
        out["exact.robot_mass"] = float(f"{g(r.get_masses())[0].sum():.5g}")
        out["exact.robot_contact_offset"] = float(f"{g(r.get_contact_offsets()).max():.4g}")
        out["exact.table_friction"] = round(float(g(e.table.root_physx_view.get_material_properties())[0, 0, 0]), 4)
        out["cfg.dt"], out["cfg.decimation"] = float(c.sim.dt), int(c.decimation)
        out["cfg.pos_iters"], out["cfg.vel_iters"] = int(c.physx_chain.solver_position_iterations), int(c.physx_chain.solver_velocity_iterations)
        out["cfg.friction_model"], out["cfg.robot_self_collision"] = str(c.physx_chain.friction_model), bool(c.robot_self_collision)
        out["cfg.hand_sysid"], out["cfg.bounce"] = bool(c.hand_sysid), float(c.sim.physx.bounce_threshold_velocity)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
        print("[dump]", json.dumps({k: v for k, v in out.items() if ".robot." not in k}), flush=True)

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
