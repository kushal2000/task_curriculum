"""How long a checkpoint keeps the moving half pinched while it folds. Every env resets as the training does, the policy acts
--steps policy steps, the first episode of each env is counted. Pinched = the pinch reward's test (thumb and k other fingers
press >= pinch_force from opposite faces), counted for k >= 1, 2 and 3. Per kind of start: how many episodes pinch at all, the
longest pinch, the pinched share of the steps by crease angle, the share of the fold's angle gained while pinched, and the fold
rate / slide of the episodes grouped by the largest angle they were still pinched at.

    cluster/submit.sh --time=00:40:00 --job-name=pinch_probe experiments/dec27_agentReset/run_probe_pinch.sh <run>:<job>:<epoch>
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec27_agentReset/strips_diag_keypoint.yaml")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--policy_config", default="pretrained_policy/config.yaml")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--home_share", type=float, default=0.5)
parser.add_argument("--out", required=True)
parser.add_argument("--record", type=int, default=0, help="first home / flat episodes to save for render_episode.py, with the pinch per frame")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if not Path(args.checkpoint).is_file():
    sys.exit(f"[pinch] no checkpoint at {args.checkpoint}")
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.player import PretrainedPlayer  # noqa: E402
from isaacsimenvs.tasks.cloth.mdp.task import OPPOSITE_FACES_MAX_COS  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

BINS = (0, 10, 30, 60, 90, 120, 150, 181)          # crease angle [deg]
HELD = ((-1, 0), (0, 30), (30, 90), (90, 181))     # groups by the largest angle an episode was still pinched at; (-1, 0): never


class Recorder:
    """The first episode of a few envs, in record_episodes.py's format plus ``pinch`` (fingers against the thumb, per frame)."""

    def __init__(self, inner, envs: dict[int, str]):
        from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene

        self.inner, self.scene, self.kind = inner, PhysxScene(inner), envs
        self.envs = sorted(envs)
        self.frames, self.pinch = {w: [] for w in self.envs}, {w: [] for w in self.envs}
        self.angle = {w: [] for w in self.envs}
        self.start, self.goal, self.t, self.saved = {}, {}, 0, 0
        self.idx = [(k, torch.as_tensor([inst[w] for w in self.envs if w in inst], device=inner.device, dtype=torch.long),
                     {w: j for j, w in enumerate(x for x in self.envs if x in inst)}) for k, (_a, _r, inst, _b) in enumerate(self.scene.assets)]

    def step(self, live, done, folded, fingers, angle, names, family, out):
        inner, sc = self.inner, self.scene
        org = inner.scene.env_origins.cpu().numpy()
        active = inner.backend.pool.active.cpu().numpy()
        on = [w for w in self.envs if w in self.frames and bool(live[w])]
        if self.t == 0:
            pts, goal = inner._step_state[1].points_w, inner.folded_half_w()
            moving = torch.as_tensor(inner.task.geometry.moving_idx).cpu().numpy()
            for w in on:
                self.start[w] = pts[w].cpu().numpy() - org[w]
                self.goal[w] = self.start[w].copy()
                self.goal[w][moving] = goal[w].cpu().numpy() - org[w]
        if self.t % 2 == 0:
            pose = {k: torch.cat([sc.assets[k][0].data.body_pos_w[idx], sc.assets[k][0].data.body_quat_w[idx]], dim=-1).cpu().numpy() for k, idx, _m in self.idx}
            for w in on:
                f = {}
                for k, _idx, m in self.idx:
                    root = sc.assets[k][1]
                    if (root.startswith("FoldPool") and root != f"FoldPool{int(active[w])}") or w not in m:
                        continue
                    p = pose[k][m[w]].copy()
                    p[:, :3] -= org[w]
                    f[k] = p.astype(np.float32)
                self.frames[w].append(f)
                self.pinch[w].append(int(fingers[w]))
                self.angle[w].append(float(angle[w]))
        self.t += 1
        out.mkdir(parents=True, exist_ok=True)
        for w in [w for w in self.envs if w in self.frames and bool(done[w])]:
            root = f"FoldPool{int(active[w])}/"
            shapes = [s for s in sc.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(root)]
            episode = {"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], "frames": self.frames.pop(w),
                       "pinch": self.pinch[w], "angle": self.angle[w], "start": self.start[w], "goal": self.goal[w], "stride": 2,
                       "shape": names[int(family[w])], "kind": self.kind[w], "fold": bool(folded[w]),
                       "reason": [k for k, v in inner.task.termination_reasons.items() if bool(v[w]) and not k.startswith("shape_")]}
            with open(out / f"{self.kind[w]}_{self.saved:03d}.pkl", "wb") as h:
                pickle.dump(episode, h)
            self.saved += 1
            print(f"[rec] {self.kind[w]} fold {episode['fold']} pinched frames {sum(p >= 1 for p in episode['pinch'])}/{len(episode['pinch'])} "
                  f"best {max(episode['angle']):.0f} deg {episode['reason']}", flush=True)


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.reset.bank.home_share = args.home_share
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    task, pen, bank, n, dev = inner.task, inner.backend.penetration, inner.reset_bank, inner.num_envs, inner.device
    assert pen.measure_force, "finger forces are measured only with env.reward.pinch_rew > 0"
    player = PretrainedPlayer(config_path=args.policy_config, checkpoint_path=args.checkpoint, num_envs=n, device=str(dev),
                              num_observations=int(inner.cfg.observation_space), num_actions=int(inner.cfg.action_space), expl_coef=0.0)
    obs = env.reset()[0]["policy"]
    player.reset_rnn()
    family = bank.family.clone()
    kinds = ["home" if nm == "home" else nm.rsplit(" ", 1)[-1] for nm in bank.names]
    kind_of = lambda k: torch.tensor([x == k for x in kinds], device=dev)[family]  # noqa: E731
    rec = None
    if args.record:
        rec = Recorder(inner, {w: k for k in ("home", "flat") for w in torch.nonzero(kind_of(k)).flatten()[: args.record].tolist()})

    zeros = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
    ended, folded, off_table = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(3))
    steps, slide_max, best = zeros(), zeros(), zeros()
    count = zeros(3)                                    # steps pinched with >= 1 / 2 / 3 fingers against the thumb
    run, longest = zeros(3), zeros(3)                   # the pinch that lasts now, the longest one [steps]
    first_deg, held_deg = torch.full((n,), float("nan"), device=dev), torch.full((n,), -1.0, device=dev)   # of the k >= 1 pinch
    bin_steps, bin_pinch = zeros(len(BINS) - 1), zeros(len(BINS) - 1, 3)
    gain, gain_pinched = zeros(), zeros(3)              # crease angle gained [deg], and the part gained on pinched steps
    slide, slide_steps = zeros(2), zeros(2)             # the stationary half's slide [m] on steps not pinched / pinched (k >= 1), 5-150 deg
    touch = zeros(3)                                    # steps with: any finger on the moving half, the thumb on it, fingers but no thumb
    last_angle = torch.rad2deg(inner.backend.crease_angle())
    last_slide = task.drift.clone()
    edges = torch.tensor(BINS[1:-1], device=dev, dtype=torch.float)
    for _ in range(args.steps):
        with torch.no_grad():
            action = player.get_action(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action.to(dev))
        obs = obs_d["policy"]
        done = (term | trunc) & ~ended
        folded |= task.termination_reasons["fold"] & done
        off_table |= task.termination_reasons["off_table"] & done
        live = ~ended & ~done                           # an env that ended this step already shows its next episode
        angle = torch.rad2deg(inner.backend.crease_angle())
        force = pen.finger_force_vector                 # (N, 5, 3) the moving half's force on each finger
        pressing = force.norm(dim=-1) >= float(task.cfg.reward.pinch_force)
        against = pressing & (torch.cosine_similarity(force, force[:, task.thumb].unsqueeze(1), dim=-1) <= OPPOSITE_FACES_MAX_COS)
        fingers = against.sum(-1) * pressing[:, task.thumb]                      # fingers against the thumb; 0 without the thumb
        pinched = (fingers.unsqueeze(-1) >= torch.arange(1, 4, device=dev)) & live.unsqueeze(-1)   # (N, 3)
        if rec is not None:
            rec.step(live, done, folded, fingers, angle, bank.names, family, Path(args.out) / "episodes")

        steps += live.float()
        count += pinched.float()
        run = torch.where(pinched, run + 1, torch.zeros_like(run))
        longest = torch.maximum(longest, run)
        first_deg = torch.where(pinched[:, 0] & torch.isnan(first_deg), angle, first_deg)
        held_deg = torch.where(pinched[:, 0], torch.maximum(held_deg, angle), held_deg)
        b = torch.bucketize(angle.clamp(0.0, 180.0), edges)
        bin_steps.scatter_add_(1, b.unsqueeze(1), live.float().unsqueeze(1))
        bin_pinch.scatter_add_(1, b.view(n, 1, 1).expand(n, 1, 3), pinched.float().unsqueeze(1))
        rise = (angle - last_angle).clamp(min=0.0) * live
        gain += rise
        gain_pinched += rise.unsqueeze(-1) * pinched
        folding = live & (angle > 5.0) & (angle < 150.0)
        moved = (task.drift - last_slide).clamp(min=0.0) * folding
        which = pinched[:, 0].long()
        slide.scatter_add_(1, which.unsqueeze(1), moved.unsqueeze(1))
        slide_steps.scatter_add_(1, which.unsqueeze(1), folding.float().unsqueeze(1))
        slide_max = torch.where(live, torch.maximum(slide_max, task.drift), slide_max)
        best = torch.where(live, torch.maximum(best, angle), best)
        others = pressing.clone()
        others[:, task.thumb] = False
        touch += torch.stack([pressing.any(-1), pressing[:, task.thumb], others.any(-1) & ~pressing[:, task.thumb]], dim=-1) * live.unsqueeze(-1)
        last_angle, last_slide = angle, task.drift.clone()
        ended |= done
        if bool(done.any()):
            player.reset_rnn(torch.nonzero(done).flatten())

    dt = float(inner.step_dt)
    rate = lambda x, sel: float(x[sel].float().mean()) if bool(sel.any()) else float("nan")  # noqa: E731
    med = lambda x, sel: float(x[sel].median()) if bool(sel.any()) else float("nan")  # noqa: E731
    paid = int(task.cfg.reward.pinch_steps)
    rows = []
    for kind in ("home", "flat", "lifted"):
        for label, sel in ((kind, kind_of(kind)), (kind + ", folded", kind_of(kind) & folded)):
            m = int(sel.sum())
            if m < 20:
                continue
            row = dict(start=label, envs=m, fold=rate(folded, sel), steps=med(steps, sel), slide_cm=100 * med(slide_max, sel),
                       pinch_ever=[rate(longest[:, k] >= paid, sel) for k in range(3)],          # a pinch the reward would pay, k >= 1 / 2 / 3
                       pinch_share=[float(count[sel, k].sum() / steps[sel].sum()) for k in range(3)],
                       longest_s=[dt * med(longest[:, k], sel & (longest[:, k] >= paid)) for k in range(3)],
                       first_deg=med(first_deg, sel & ~torch.isnan(first_deg)), held_deg=[float(v) for v in torch.quantile(held_deg[sel & (held_deg >= 0)], torch.tensor([0.1, 0.5, 0.9], device=dev))] if bool((sel & (held_deg >= 0)).any()) else None,
                       held_past_90=rate(held_deg >= 90.0, sel),
                       by_angle=[[float(bin_pinch[sel, j, k].sum() / bin_steps[sel, j].sum().clamp(min=1)) for k in range(3)] for j in range(len(BINS) - 1)],
                       steps_by_angle=[float(bin_steps[sel, j].sum() / steps[sel].sum()) for j in range(len(BINS) - 1)],
                       gain_pinched=[float(gain_pinched[sel, k].sum() / gain[sel].sum().clamp(min=1e-6)) for k in range(3)],
                       touch=[float(touch[sel, j].sum() / steps[sel].sum()) for j in range(3)],
                       slide_mm_per_s=[1000 * float(slide[sel, j].sum() / slide_steps[sel, j].sum().clamp(min=1)) / dt for j in range(2)],
                       folding_steps_pinched=float(slide_steps[sel, 1].sum() / slide_steps[sel].sum().clamp(min=1)))
            if label == kind:
                row["by_held"] = [dict(held=list(h), envs=int(g.sum()), fold=rate(folded, g), off_table=rate(off_table, g), over_150=rate(best > 150.0, g),
                                       slide_cm=100 * med(slide_max, g), slide_cm_folded=100 * med(slide_max, g & folded))
                                  for h in HELD for g in [sel & (held_deg >= h[0]) & (held_deg < h[1])]]
            rows.append(row)
            print(f"[pinch] {label:15s} envs {m:5d} fold {row['fold']:5.1%} | ever pinched >= {paid} steps (1 / 2 / 3 fingers) "
                  + " / ".join(f"{v:.0%}" for v in row["pinch_ever"]) + " | share of steps " + " / ".join(f"{v:.1%}" for v in row["pinch_share"])
                  + " | longest [s] " + " / ".join(f"{v:.2f}" for v in row["longest_s"]) + f" | first at {row['first_deg']:.0f} deg, held to {row['held_deg']} deg, past 90: {row['held_past_90']:.0%}"
                  + " | angle gained pinched " + " / ".join(f"{v:.0%}" for v in row["gain_pinched"]), flush=True)
            print("        by angle " + "  ".join(f"{BINS[j]}-{BINS[j + 1]}: {row['by_angle'][j][0]:.0%} ({row['by_angle'][j][1]:.0%})" for j in range(len(BINS) - 1))
                  + f" | touching {row['touch'][0]:.0%}, thumb {row['touch'][1]:.0%}, fingers only {row['touch'][2]:.0%} | slide not pinched / pinched "
                  f"{row['slide_mm_per_s'][0]:.1f} / {row['slide_mm_per_s'][1]:.1f} mm/s", flush=True)
            for g in row.get("by_held", []):
                print(f"        pinched up to {g['held']} deg: envs {g['envs']:5d} fold {g['fold']:5.1%} over 150 deg {g['over_150']:5.1%} off table {g['off_table']:5.1%} slide {g['slide_cm']:.1f} cm", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pinch.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, steps=args.steps, step_s=dt, bins=BINS, rows=rows)))
    env.close()


main()
app.close()
