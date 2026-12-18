"""Check of the pinched reset and of the goal angle, through the env's own reset path.

The recipe's env with every episode starting pinched; the hand's targets held where the reset put them
(the action that keeps them) for --hold seconds. Reports: how many envs the env ended (and on what), how
far the hinge moved, and the fold error against the chord predicted from the hinge and the goal angle.

    .venv_isaacsim/bin/python experiments/dec15_plate2_hold/tools/check_bank.py --bank <bank.npz>
"""
import argparse, math, sys
import numpy as np
TASK = "Isaacsimenvs-RigidCloth-Direct-v0"


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(); p.add_argument("--bank", required=True); p.add_argument("--n", type=int, default=1024)
    p.add_argument("--hold", type=float, default=2.0); p.add_argument("--recipe", default="experiments/dec15_plate2_hold/plate2_hold_pinched.yaml")
    AppLauncher.add_app_launcher_args(p); args = p.parse_args()
    args.headless = True; args.device = "cuda:0"
    sys.argv = [sys.argv[0]]
    app = AppLauncher(args).app
    import gymnasium as gym, torch
    import isaacsimenvs  # noqa
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(TASK, "rl_games_sapg_cfg_entry_point", experiment=args.recipe)
    def run(cfg, _agent):
        n = args.n
        cfg.scene.num_envs = n; cfg.sim.device = args.device
        cfg.fold_pool.grasp_start_prob = 1.0; cfg.fold_pool.grasp_start_bank = args.bank
        env = gym.make(TASK, cfg=cfg)
        inner = env.unwrapped; rb = inner.backend; dev = inner.device; task = inner.task; lay = inner.robot_layout
        art = rb.arts[0]
        to_t = lambda v: v if isinstance(v, torch.Tensor) else torch.as_tensor(np.asarray(v), device=dev)
        env.reset()
        g = rb.grasp
        on = g.active.clone()
        q0 = to_t(art.data.joint_pos)[:, 0].clone(); want = g.hinge[g.entry]
        print(f"[check] pinched {int(on.sum())}/{n}; hinge written vs stored max diff {float((q0 - want)[on].abs().max()):.2e} rad; "
              f"rest offset vs stored {float((rb.physics_dr.sample['contact_margin'] - g.contact_margin[g.entry])[on].abs().max()):.2e} m; "
              f"table z vs stored {float((task.table_z - g.table_z[g.entry])[on].abs().max()):.2e} m", flush=True)
        # The goal angle's geometry: fold error = the chord between the hinge angle and the goal angle at the far corners.
        view = inner.fold_view(); goal = task.geometry.goal_angle
        half = 0.5 * task.sheet_size()
        chord = 2.0 * half * torch.sin(0.5 * (goal - q0).abs())
        print(f"[check] goal angle {math.degrees(float(goal.min())):.0f}-{math.degrees(float(goal.max())):.0f} deg; fold error vs chord: "
              f"max |diff| {float((view.fold_error - chord).abs().max()) * 1e3:.2f} mm (errors {float(view.fold_error.min())*1e3:.0f}-{float(view.fold_error.max())*1e3:.0f} mm)", flush=True)
        # The action that keeps the targets: arm velocity 0, hand at its target.
        tgt = inner.controller.targets.clone()
        act_lab = torch.zeros(n, lay.num_joints, device=dev)
        hand = tgt[:, lay.hand_joint_ids]
        n_arm = len(lay.arm_joint_ids)
        act_lab[:, n_arm:] = (2.0 * (hand - lay.hand_lower) / (lay.hand_upper - lay.hand_lower) - 1.0).clamp(-1, 1)
        act = torch.zeros_like(act_lab); act[:, lay.perm_canon_to_lab] = act_lab       # process(): actions[:, perm] is Lab order
        ended = {}; alive = torch.ones(n, dtype=torch.bool, device=dev); first = torch.full((n,), -1, device=dev)
        steps = int(round(args.hold / float(inner.step_dt))); q_last = q0.clone()
        for k in range(steps):
            q_before = to_t(art.data.joint_pos)[:, 0].clone()
            _o, _r, term, trunc, _i = env.step(act)
            done = (term | trunc) & alive
            for name, v in task.termination_reasons.items():
                c = int((v & done).sum())
                if c: ended[name] = ended.get(name, 0) + c
            q_last = torch.where(done, q_before, q_last)
            first = torch.where(done, torch.full_like(first, k), first)
            alive &= ~done
        q_last = torch.where(alive, to_t(art.data.joint_pos)[:, 0], q_last)
        d = torch.rad2deg(q_last - q0).abs()
        print(f"[check] {args.hold:g} s holding the targets: {int(alive.sum())}/{n} still running; ended on {ended}; "
              f"hinge moved median {float(d.median()):.1f} deg, 90% {float(d.quantile(0.9)):.1f}, max {float(d.max()):.1f}; "
              f"moved > 15 deg: {int((d > 15).sum())}", flush=True)
        fe = first[first >= 0]
        if fe.numel(): print(f"[check] ends at step: min {int(fe.min())}, median {int(fe.median())}", flush=True)
        env.close()
    run(); app.close()


if __name__ == "__main__":
    main()
