"""What a checkpoint does from each kind of start: every env resets as the training does (reset.bank; --home_share sets
home's share here), the policy acts --steps policy steps, the first episode of each env is counted. Per family: how many fold,
the largest crease angle reached (median, and the share that ever passes 10 / 45 / 90 deg), and how the episodes end. For the
starts from home and from the flat sheet also per fold direction; and how hard the fingers press down on the finished fold.

    cluster/submit.sh --time=00:40:00 --job-name=bank_policy_probe experiments/dec27_agentReset/run_probe.sh --checkpoint <pth> --out <dir> [hydra overrides of the run]
"""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/bank_keypoint.yaml")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--policy_config", default="pretrained_policy/config.yaml")
parser.add_argument("--expl_coef", type=float, default=0.0, help="the SAPG block the policy is run at (0: the leader)")
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--home_share", type=float, default=0.1)
parser.add_argument("--out", required=True)
parser.add_argument("--record", type=int, default=0, help="first episodes to save per kind of start (home / flat / low / lifted) for "
                    "experiments/dec21_progress_goal/render_episode.py, in <out>/episodes/<kind>_<i>.pkl")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if not Path(args.checkpoint).is_file():       # the player goes on with untrained weights; periodic_* files are rotated away, snap_* stay
    sys.exit(f"[probe] no checkpoint at {args.checkpoint}")
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from fold_direction import fold_direction  # noqa: E402  this folder's

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402


class Recorder:
    """The first episode of a few envs per kind of start, in record_episodes.py's format (meshes once, body poses every 2nd step)."""

    def __init__(self, inner, family, names, per_kind):
        from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene

        self.inner, self.scene, self.names, self.family = inner, PhysxScene(inner), names, family
        kind = ["home" if nm == "home" else nm.rsplit(" ", 1)[-1] for nm in names]
        self.kind = {}
        for k in ("home", "flat", "low", "lifted"):
            on = torch.tensor([x == k for x in kind], device=family.device)[family]
            for w in torch.nonzero(on).flatten()[:: max(1, int(on.sum()) // per_kind)][:per_kind].tolist():
                self.kind[w] = k
        self.envs = sorted(self.kind)
        self.frames = {w: [] for w in self.envs}
        self.start, self.goal, self.t, self.saved = {}, {}, 0, 0
        self.idx = [(k, torch.as_tensor([inst[w] for w in self.envs if w in inst], device=inner.device, dtype=torch.long),
                     {w: j for j, w in enumerate(x for x in self.envs if x in inst)}) for k, (_a, _r, inst, _b) in enumerate(self.scene.assets)]

    def step(self, ended, done, folded, first, best, out):
        import pickle

        import numpy as np

        inner, sc = self.inner, self.scene
        org = inner.scene.env_origins.cpu().numpy()
        active = inner.backend.pool.active.cpu().numpy()
        live = [w for w in self.envs if w in self.frames and not bool(ended[w]) and not bool(done[w])]
        if self.t == 0:                                                           # where the sheet starts and where its moving half belongs
            pts, goal = inner._step_state[1].points_w, inner.folded_half_w()
            moving = torch.as_tensor(inner.task.geometry.moving_idx).cpu().numpy()
            for w in live:
                self.start[w] = pts[w].cpu().numpy() - org[w]
                self.goal[w] = self.start[w].copy()
                self.goal[w][moving] = goal[w].cpu().numpy() - org[w]
        if self.t % 2 == 0:
            pose = {k: torch.cat([sc.assets[k][0].data.body_pos_w[idx], sc.assets[k][0].data.body_quat_w[idx]], dim=-1).cpu().numpy() for k, idx, _m in self.idx}
            for w in live:
                f = {}
                for k, _idx, m in self.idx:
                    root = sc.assets[k][1]
                    if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in m:
                        continue
                    p = pose[k][m[w]].copy()
                    p[:, :3] -= org[w]
                    f[k] = p.astype(np.float32)
                self.frames[w].append(f)
        self.t += 1
        out.mkdir(parents=True, exist_ok=True)
        for w in [w for w in self.envs if w in self.frames and bool(done[w])]:
            root = f"FoldPool{int(active[w])}/"
            shapes = [s for s in sc.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(root)]
            episode = {"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], "frames": self.frames.pop(w),
                       "start": self.start[w], "goal": self.goal[w], "stride": 2, "shape": self.names[int(self.family[w])],
                       "kind": self.kind[w], "fold": bool(folded[w]), "start_deg": float(first[w]), "best_deg": float(best[w]),
                       "side": float(inner.task.sheet_size()[w]),
                       "reason": [k for k, v in inner.task.termination_reasons.items() if bool(v[w]) and not k.startswith("shape_")]}
            with open(out / f"{self.kind[w]}_{self.saved:03d}.pkl", "wb") as h:
                pickle.dump(episode, h)
            self.saved += 1
            print(f"[rec] {self.kind[w]} {episode['shape']} start {episode['start_deg']:.1f} deg best {episode['best_deg']:.1f} fold {episode['fold']} {episode['reason']}", flush=True)


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.reset.bank.home_share = args.home_share
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    bank, n, dev = inner.reset_bank, inner.num_envs, inner.device
    player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=args.checkpoint, num_envs=n, device=str(dev),
                              num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=args.expl_coef)
    obs = env.reset()[0]["policy"]
    player.reset_rnn()
    family = bank.family.clone()
    ended = torch.zeros(n, dtype=torch.bool, device=dev)
    folded = torch.zeros_like(ended)
    best = torch.zeros(n, device=dev)
    length = torch.zeros(n, device=dev)
    reasons = {}
    first = None
    rec = Recorder(inner, family, bank.names, args.record) if args.record else None
    # Does the hand keep hold of the moving half while it folds? Per env, over the steps before the crease passes 150 deg:
    pen = inner.backend.penetration
    print(f"[hold] finger force measured: {pen.measure_force}", flush=True)
    hold = {k: torch.zeros(n, device=dev) for k in ("steps", "touch", "two", "pinch", "last_step", "release_deg", "pinch_end_deg", "gap", "gap_max")}
    direction = None                                                             # 0 / 1 / 2 / 3: the fold travels towards 0 / 90 / 180 / 270 deg
    press = {k: torch.zeros(n, device=dev) for k in ("steps", "total", "peak")}   # downward finger force on the folded half [N]
    # Which digits lift: per env, the steps with the crease at 5-60 deg and those where the thumb / a finger presses the moving half's outer face.
    moving = inner.task.geometry.moving_idx
    rest = torch.as_tensor(inner.backend.sheet_layout().rest_local, device=dev, dtype=torch.float32)[moving]
    rest = rest - rest.mean(0)
    digits = [name.removeprefix("r_").replace("_finger", "").replace("_distal", "") for name in inner.backend.robot_spec.fingertip_link_names]
    thumb_id = inner.task.thumb
    lift = {k: torch.zeros(n, device=dev) for k in ("steps", "only_thumb", "only_fingers", "both", *digits)}
    for _ in range(args.steps):
        with torch.no_grad():
            action = player.get_action(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action.to(dev))
        obs = obs_d["policy"]
        done = (term | trunc) & ~ended                                           # the first episode's end
        if direction is None:                                                    # the sheet has not moved yet
            direction = fold_direction(inner.task, inner._step_state[1])
        for name, value in inner.task.termination_reasons.items():
            if name.startswith("shape_"):
                continue
            reasons[name] = reasons.get(name, torch.zeros_like(ended)) | (value & done)
        folded |= inner.task.termination_reasons["fold"] & done
        # The reset has already run for the envs that ended: their angle now is the next episode's.
        best = torch.where(ended | done, best, torch.maximum(best, torch.rad2deg(inner.backend.crease_angle())))
        if first is None:
            first = torch.rad2deg(inner.backend.crease_angle())                  # the angle the episode starts at
        if rec is not None:
            rec.step(ended, done, folded, first, best, Path(args.out) / "episodes")
        angle = torch.rad2deg(inner.backend.crease_angle())
        live = ~ended & ~done & (angle < 150.0)
        force, force_z = pen.finger_force[..., 0], pen.finger_force_z             # (N, 5) on the moving half; z > 0: the finger presses down
        on = force > 0.1
        touch, two = on.any(-1) & live, (on.sum(-1) >= 2) & live
        pinch = (on & (force_z > 0.05)).any(-1) & (on & (force_z < -0.05)).any(-1) & live
        hold["steps"] += live.float()
        hold["touch"] += touch.float()
        hold["two"] += two.float()
        hold["pinch"] += pinch.float()
        hold["last_step"] = torch.where(touch, hold["steps"], hold["last_step"])
        hold["release_deg"] = torch.where(touch, angle, hold["release_deg"])
        hold["pinch_end_deg"] = torch.where(pinch, angle, hold["pinch_end_deg"])
        hold["gap"] = torch.where(touch | ~live, torch.zeros_like(angle), hold["gap"] + 1)
        hold["gap_max"] = torch.where(touch, torch.maximum(hold["gap_max"], hold["gap"]), hold["gap_max"])   # gaps that end in a new touch
        vector = inner.task.finger_force_vector
        if vector is not None:
            points = inner._step_state[1].points_w[:, moving]
            points = points - points.mean(1, keepdim=True)
            up = torch.linalg.cross(torch.einsum("m,nmd->nd", rest[:, 0], points), torch.einsum("m,nmd->nd", rest[:, 1], points))   # the inner face's side
            up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            lifts = torch.einsum("nfd,nd->nf", vector, up) < -0.1                 # [N] the half pushes the finger away from its outer face
            low = ~ended & ~done & (angle > 5.0) & (angle < 60.0)
            lifts &= low.unsqueeze(-1)
            thumb, fingers = lifts[:, thumb_id], lifts[:, [i for i in range(len(digits)) if i != thumb_id]].any(-1)
            for key, value in (("steps", low), ("only_thumb", thumb & ~fingers), ("only_fingers", fingers & ~thumb), ("both", thumb & fingers),
                               *((digit, lifts[:, i]) for i, digit in enumerate(digits))):
                lift[key] += value.float()
        holding = inner.task.fold_in_tolerance & ~ended & ~done
        down = force_z.clamp(min=0.0).sum(-1) * holding
        press["steps"] += holding.float()
        press["total"] += down
        press["peak"] = torch.maximum(press["peak"], down)
        length += (~ended).float()
        ended |= done
        if bool(done.any()):
            player.reset_rnn(torch.nonzero(done).flatten())
    rows = []
    for f, name in enumerate(bank.names):
        on = family == f
        m = int(on.sum())
        if m == 0:
            continue
        row = dict(family=name, envs=m, fold=float(folded[on].float().mean()), best_median=float(best[on].median()),
                   over={str(a): float((best[on] > a).float().mean()) for a in (10, 45, 90, 150)}, length=float(length[on].mean()),
                   reasons={r: round(float(v[on].float().mean()), 3) for r, v in reasons.items() if bool((v & on).any())})
        rows.append(row)
        print(f"[probe] {name:42s} envs {m:5d} fold {row['fold']:5.1%} best angle {row['best_median']:5.1f} over 10/45/90/150 deg "
              f"{' '.join(f'{v:4.0%}' for v in row['over'].values())} steps {row['length']:4.0f} {row['reasons']}", flush=True)
    names = bank.names
    start_kinds = ["home" if nm == "home" else nm.rsplit(" ", 1)[-1] for nm in names]
    by_start = []
    for kind in ("home", "flat", "lifted"):
        on = torch.tensor([k == kind for k in start_kinds], device=dev)[family]
        if not bool(on.any()):
            continue
        rate = lambda x, sel: float(x[sel].float().mean()) if bool(sel.any()) else float("nan")  # noqa: E731
        held = on & folded & (press["steps"] > 0)
        row = dict(start=kind, envs=int(on.sum()), fold=rate(folded, on), over10=rate(best > 10, on), over45=rate(best > 45, on),
                   press_mean=rate(press["total"] / press["steps"].clamp(min=1), held), press_peak=rate(press["peak"], held),
                   fold_by_direction=None if kind == "lifted" else [rate(folded, on & (direction == d)) for d in range(4)],
                   reasons={r: round(rate(v, on), 3) for r, v in reasons.items() if bool((v & on).any())})
        by_start.append(row)
        by_direction = "" if kind == "lifted" else ", at 0/90/180/270 deg " + " / ".join(f"{v:.1%}" for v in row["fold_by_direction"])
        print(f"[start] {kind:6s} envs {row['envs']:5d} fold {row['fold']:.1%}{by_direction}; ever over 10 / 45 deg {row['over10']:.0%} / {row['over45']:.0%}; "
              f"pressing down on the fold {row['press_mean']:.1f} N mean, {row['press_peak']:.1f} N peak; {row['reasons']}", flush=True)
    # who lifts, in the folds from home, per direction: the mean share of the 5-60 deg steps
    lift_digits = {}
    for d in range(4):
        on = (family == 0) & folded & (direction == d) & (lift["steps"] > 0)
        if bool(on.any()):
            lift_digits[90 * d] = dict(folds=int(on.sum()), **{k: float((lift[k] / lift["steps"].clamp(min=1))[on].mean()) for k in lift if k != "steps"})
            print(f"[lift] home {90 * d:3d} deg: " + " ".join(f"{k} {v if k == 'folds' else format(v, '.0%')}" for k, v in lift_digits[90 * d].items()), flush=True)
    # the bank's low and lifted starts together, by the angle they start at
    held = torch.tensor([nm.endswith(("low", "lifted")) for nm in names], device=dev)[family]
    by_angle = []
    for lo_, hi_ in ((0, 1), (1, 2), (2, 4), (4, 7), (7, 12), (12, 20), (20, 200)):
        on = held & (first >= lo_) & (first < hi_)
        if bool(on.any()):
            by_angle.append(dict(start=[lo_, hi_], envs=int(on.sum()), fold=float(folded[on].float().mean()), over10=float((best[on] > 10).float().mean())))
            print(f"[probe] low + lifted starts at {lo_:3d}-{hi_:3d} deg: envs {int(on.sum()):5d} fold {by_angle[-1]['fold']:5.1%} ever over 10 deg {by_angle[-1]['over10']:5.1%}", flush=True)
    holds = []
    kinds = ["home" if nm == "home" else nm.rsplit(" ", 1)[-1] for nm in names]
    kind_of = lambda k: torch.tensor([x == k for x in kinds], device=dev)[family]  # noqa: E731
    med = lambda x: float(x.median()) if x.numel() else float("nan")  # noqa: E731
    for k in ("low", "lifted"):
        for label, sel in (("pinch", torch.tensor(["|" in nm and nm.split("|")[1] != "" for nm in names], device=dev)[family]),
                           ("lift", torch.tensor(["||" in nm for nm in names], device=dev)[family])):
            on = kind_of(k) & sel & folded & (first >= 4.0)
            if int(on.sum()) < 5:
                continue
            row = dict(kind=k, group=label, envs=int(on.sum()),
                       touch_share=med((hold["touch"] / hold["steps"].clamp(min=1))[on]), two_share=med((hold["two"] / hold["steps"].clamp(min=1))[on]),
                       pinch_share=med((hold["pinch"] / hold["steps"].clamp(min=1))[on]),
                       touch_until_release=med((hold["touch"] / hold["last_step"].clamp(min=1))[on]),
                       release_deg=[float(v) for v in torch.quantile(hold["release_deg"][on], torch.tensor([0.1, 0.5, 0.9], device=dev))],
                       pinch_end_deg=[float(v) for v in torch.quantile(hold["pinch_end_deg"][on], torch.tensor([0.1, 0.5, 0.9], device=dev))],
                       regrasp=float((hold["gap_max"][on] >= 3).float().mean()), steps=med(hold["steps"][on]))
            holds.append(row)
            print(f"[hold] {k:6s} {label:5s} folds {row['envs']:4d}: touching {row['touch_share']:.0%} of the steps before 150 deg (2+ fingers {row['two_share']:.0%}, "
                  f"top+bottom {row['pinch_share']:.0%}); until the last touch {row['touch_until_release']:.0%}; last touch at {row['release_deg'][1]:.0f} deg "
                  f"(10-90 %: {row['release_deg'][0]:.0f}-{row['release_deg'][2]:.0f}); top+bottom ends at {row['pinch_end_deg'][1]:.0f} deg; "
                  f"lets go and touches again in {row['regrasp']:.0%}; {row['steps']:.0f} steps", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, steps=args.steps, rows=rows, by_start=by_start, lift_digits=lift_digits, by_angle=by_angle, hold=holds)))
    env.close()


main()
app.close()
