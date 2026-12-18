"""What a hold policy does with its fingers: one episode per env through the recipe's env, the policy's
mean action, and per step the contact force of every finger on each plate, the hinge angle and its rest
angle, the sheet's height over the table and whether the fold is within tolerance.

    .venv_isaacsim/bin/python experiments/dec15_plate2_hold/tools/eval_contacts.py --ckpt <pth> --recipe <yaml> --out <npz>
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TASK = "Isaacsimenvs-RigidCloth-Direct-v0"
TOUCH = 0.05   # N: a finger touches a plate


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--recipe", required=True)
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=1024); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--policy_config", default="pretrained_policy/config.yaml")
    AppLauncher.add_app_launcher_args(p); args = p.parse_args()
    args.headless = True; args.device = "cuda:0"
    sys.argv = [sys.argv[0]]
    app = AppLauncher(args).app
    import gymnasium as gym, torch
    import isaacsimenvs  # noqa
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml
    from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer
    from make_bank import Contacts, FINGERS

    @hydra_task_config_with_yaml(TASK, "rl_games_sapg_cfg_entry_point", experiment=args.recipe)
    def run(cfg, _agent):
        n = args.n
        cfg.scene.num_envs = n; cfg.sim.device = args.device; cfg.seed = args.seed
        env = gym.make(TASK, cfg=cfg)
        inner = env.unwrapped; rb = inner.backend; dev = inner.device; task = inner.task
        art = rb.arts[0]; pl = rb.plasticity
        to_t = lambda v: v if isinstance(v, torch.Tensor) else torch.as_tensor(np.asarray(v), device=dev)
        player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=args.ckpt, num_envs=n, device=args.device,
                                  num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=0.0)
        obs, _ = env.reset()
        contacts = Contacts(inner)
        mv = contacts.plates[0].index("right"); st = 1 - mv
        goal = task.geometry.goal_angle.clone()
        pinched = rb.grasp.active.clone() if rb.grasp is not None else torch.zeros(n, dtype=torch.bool, device=dev)
        table_top = task.table_z.clone() + float(cfg.cloth.table_half_thickness)
        margin = rb.physics_dr.sample["contact_margin"].clone()
        yield_angle = pl.yield_angle.clone() if pl is not None and pl.enabled else torch.zeros(n, device=dev)
        q0 = to_t(art.data.joint_pos)[:, 0].clone()
        T = int(inner.max_episode_length) + 1
        rec = dict(F=torch.zeros(T, n, 5, 2), q=torch.zeros(T, n), rest=torch.zeros(T, n), z=torch.zeros(T, n, 2),
                   hold=torch.zeros(T, n, dtype=torch.long), valid=torch.zeros(T, n, dtype=torch.bool))
        alive = torch.ones(n, dtype=torch.bool, device=dev); length = torch.zeros(n, dtype=torch.long, device=dev)
        reason = {}
        bodies = [i for i, nm in enumerate(art.body_names) if nm.endswith("left") or nm.endswith("right")]
        order = [next(i for i in bodies if art.body_names[i].endswith(s)) for s in ("right", "left")]   # moving, stationary
        for k in range(T):
            action = player.get_action(obs["policy"], deterministic=True)
            obs, _r, term, trunc, _i = env.step(action)
            ended = term.bool() | trunc.bool(); done = ended & alive
            for name, v in task.termination_reasons.items():
                reason.setdefault(name, torch.zeros(n, dtype=torch.bool, device=dev)).__ior__(v.bool() & done)
            ok = alive & ~ended                       # an env that ended this step shows its reset state: not recorded
            rec["F"][k] = contacts.read()[:, :, [mv, st]].cpu(); rec["q"][k] = to_t(art.data.joint_pos)[:, 0].cpu()
            if pl is not None and pl.enabled: rec["rest"][k] = pl.rest[0][:, 0].cpu()
            rec["z"][k] = (to_t(art.data.body_pos_w)[:, order, 2] - table_top.unsqueeze(1)).cpu()
            rec["hold"][k] = task.fold_hold.cpu(); rec["valid"][k] = ok.cpu()
            length += ok.long(); alive &= ~done
            if bool(ended.any()): player.reset_rnn(ended.nonzero(as_tuple=True)[0])
            if not bool(alive.any()): break
        c = lambda v: v.cpu().numpy()
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, fingers=np.array(FINGERS), goal=c(goal), pinched=c(pinched), q0=c(q0), margin=c(margin),
                            yield_angle=c(yield_angle), size=rb.env_size_np, length=c(length), dt=float(inner.step_dt),
                            success_steps=int(cfg.termination.success_steps),
                            **{f"reason_{k_}": c(v) for k_, v in reason.items()}, **{k_: v.numpy() for k_, v in rec.items()})
        print("[contacts] wrote", out, flush=True)
        report(np.load(out))
        env.close()
    run(); app.close()


def report(d):
    """The numbers of one recorded evaluation (also: python eval_contacts.py --report <npz>)."""
    F, q, rest, z, hold, valid = d["F"], d["q"], d["rest"], d["z"], d["hold"], d["valid"]
    n = q.shape[1]; L = d["length"]; goal = d["goal"]; pinched = d["pinched"]; dt = float(d["dt"]); S = int(d["success_steps"])
    fold = d["reason_fold"]
    names = [k[7:] for k in d.files if k.startswith("reason_")]
    print(f"[contacts] {n} episodes; ended on: " + ", ".join(f"{k} {d['reason_' + k].mean() * 100:.0f}%" for k in names if d['reason_' + k].any()))
    third = np.clip(((np.degrees(goal) - 30.0) / 50.0).astype(int), 0, 2)
    for nm, m in (("pinched start", pinched), ("flat start", ~pinched)):
        if m.any():
            print(f"[contacts] {nm}: {int(m.sum())} episodes, fold {fold[m].mean() * 100:.0f}% "
                  f"(goal 30-80 / 80-130 / 130-180: " + " / ".join(f"{fold[m & (third == t)].mean() * 100:.0f}%" for t in range(3)) + ")")
    touch = F > TOUCH                                            # (T, n, 5 fingers, 2 plates: moving, stationary)
    w = np.zeros_like(valid)                                     # the hold window: the last S recorded steps of a successful episode
    for e in np.nonzero(fold)[0]: w[max(0, L[e] - S + 1):L[e], e] = True
    cnt = w.sum(0).clip(min=1)
    frac = (touch & w[:, :, None, None]).sum(0) / cnt[:, None, None]      # (n, 5, 2) share of the hold a finger touches a plate
    used = frac > 0.5
    for nm, m in (("pinched start", fold & pinched), ("flat start", fold & ~pinched)):
        if not m.any(): continue
        u = used[m]; any_plate = u.any(2)
        print(f"[contacts] --- {nm}, the {int(m.sum())} successful episodes, over the {S}-step hold (a finger counts when it touches > half of the hold, > {TOUCH} N)")
        print("[contacts] finger on moving plate / stationary plate / either: " +
              "; ".join(f"{f} {u[:, i, 0].mean() * 100:.0f}/{u[:, i, 1].mean() * 100:.0f}/{any_plate[:, i].mean() * 100:.0f}%" for i, f in enumerate(d["fingers"])))
        k = any_plate.sum(1)
        print("[contacts] fingers touching the sheet: " + ", ".join(f"{j}: {(k == j).mean() * 100:.0f}%" for j in range(6)))
        both = u[:, :, 0].any(1) & u[:, :, 1].any(1)
        print(f"[contacts] no finger at all {100 * (k == 0).mean():.0f}%; thumb + >= 3 others {100 * (any_plate[:, 0] & (any_plate[:, 1:].sum(1) >= 3)).mean():.0f}%; "
              f"both plates touched {100 * both.mean():.0f}%")
        ww = w[:, m]; c_ = ww.sum(0).clip(min=1)
        mean = lambda a: (a * ww).sum(0) / c_
        zm, zs = mean(z[:, m, 0]), mean(z[:, m, 1]); qq = np.degrees(mean(q[:, m])); rr = np.degrees(mean(rest[:, m])); g = np.degrees(goal[m])
        force = (F[:, m].sum(2) * ww[:, :, None]).sum(0) / c_[:, None]
        pct = lambda a: f"{np.percentile(a, 10):.1f} / {np.median(a):.1f} / {np.percentile(a, 90):.1f}"
        print(f"[contacts] plate centre height over the table top, cm (10% / median / 90%): stationary {pct(zs * 100)}, moving {pct(zm * 100)}")
        print(f"[contacts] hinge - goal, deg: {pct(qq - g)}; hinge - rest angle, deg: {pct(qq - rr)} (yield {np.degrees(d['yield_angle'][m]).min():.0f}-{np.degrees(d['yield_angle'][m]).max():.0f})")
        print(f"[contacts] total finger force, N: moving plate {pct(force[:, 0])}, stationary plate {pct(force[:, 1])}")
        on_table = zs < 0.02
        print(f"[contacts] stationary plate within 2 cm of the table {100 * on_table.mean():.0f}%; sheet in the air (both plate centres > 2 cm) {100 * ((zs > 0.02) & (zm > 0.02)).mean():.0f}%")
        vel = np.abs(np.diff(q[:, m], axis=0)) / dt; vv = valid[1:, m] & valid[:-1, m]
        peak = np.degrees((vel * vv).max(0))
        print(f"[contacts] peak hinge speed over the episode, deg/s: {pct(peak)}; steps to the fold (episode length): {pct(L[m].astype(float))}")
        start = np.degrees(d["q0"][m])
        print(f"[contacts] hinge at the start, deg: {pct(start)}; |goal - start| : {pct(np.abs(g - start))}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report": report(np.load(sys.argv[2]))
    else: main()
