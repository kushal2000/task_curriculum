"""Equivalence of the compiled env math (``env.torch_compile``, ``isaacsimenvs/tasks/cloth/compiled.py``).

    # one run per setting, same seed, the same fixed action sequence; each writes its trajectory
    python -m isaacsimenvs.scripts.evaluation.compile_equivalence --headless --experiment <recipe> \
        --num_envs 1024 --steps 300 --out a.pt env.torch_compile=false
    CLOTH_COMPILE_VERIFY=1 python -m ... --out b.pt env.torch_compile=true
    python -m isaacsimenvs.scripts.evaluation.compile_equivalence --compare a.pt b.pt [--reference a2.pt]

A run records per step the policy and critic observations, the reward and the dones. With
``CLOTH_COMPILE_VERIFY=1`` every compiled call is also run eagerly on the same (real) inputs and the largest
difference per function is stored. Every step it also fits the stationary half's frame and the keypoint
quaternion of the live sheet with the SVD (the former arithmetic) and the SVD-free fit
(``mdp/geometry/rotfit.py``), on the sheet as it is and on crumpled / collapsed copies of it.
``--compare`` reports the largest differences between two runs; ``--reference`` (a second run with the
same setting as the first) gives the run-to-run floor of the physics itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _rot_checks(inner, torch) -> dict:
    """Largest |R_svd - R_horn| (and quaternion difference up to sign) on the live sheet and perturbed copies."""
    from isaacsimenvs.tasks.cloth.mdp import fold as fold_mod
    from isaacsimenvs.tasks.cloth.mdp.geometry import rotfit

    geo = inner.task.geometry
    points, _ = inner.backend.read_points()
    gen = torch.Generator(device=points.device).manual_seed(7)
    centroid = points.mean(dim=1, keepdim=True)
    cases = {
        "live": points,
        "crumpled_1cm": points + 0.01 * torch.randn(points.shape, device=points.device, generator=gen),
        "crumpled_5cm": points + 0.05 * torch.randn(points.shape, device=points.device, generator=gen),
        "squashed_to_line": centroid + (points - centroid) * torch.tensor([1.0, 1e-4, 1e-4], device=points.device),
    }
    out = {}
    for name, p in cases.items():
        res = {}
        for use_svd in (True, False):
            rotfit.USE_SVD = use_svd
            r, _ = fold_mod._stationary_frame(p, geo.stationary_idx, geo.st_rest_centred)
            q = fold_mod.kabsch_quat_wxyz(geo.corner_rest, p[:, geo.keypoint_idx, :])
            res[use_svd] = (r, q)
        rotfit.USE_SVD = False
        dr = (res[True][0] - res[False][0]).abs().amax(dim=(1, 2))
        dq = torch.minimum((res[True][1] - res[False][1]).abs().amax(dim=1), (res[True][1] + res[False][1]).abs().amax(dim=1))
        out[name] = {"frame_max": float(dr.max()), "frame_p999": float(dr.quantile(0.999)),
                     "frame_n_gt_1e-4": int((dr > 1e-4).sum()), "quat_max": float(dq.max()),
                     "quat_p999": float(dq.quantile(0.999)), "quat_n_gt_1e-4": int((dq > 1e-4).sum())}
    pen = getattr(inner.backend, "penetration", None)
    if pen is not None and getattr(pen, "_packed", None):
        fast, counted = pen.read(), pen._read_counted()   # both idempotent on episode_max
        out["finger_penetration_sync_free_vs_counted"] = {"max_abs": float((fast - counted).abs().max()),
                                                           "max_depth": float(counted.max())}
    return out


def compare(a_path: str, b_path: str, ref_path: str | None) -> None:
    import torch

    def load(p):
        return torch.load(p, map_location="cpu", weights_only=False)

    def diffs(a, b):
        rows = {}
        for key in ("policy", "critic", "reward"):
            x, y = a[key].double(), b[key].double()
            d = (x - y).abs()
            per_step = d.flatten(1).amax(dim=1)
            rows[key] = {"max_abs": float(d.max()), "max_rel": float((d / y.abs().clamp(min=1e-3)).max()),
                         "first_step_over_1e-4": int((per_step > 1e-4).nonzero()[0]) if bool((per_step > 1e-4).any()) else None,
                         "env_steps_over_1e-4": int((d.reshape(d.shape[0], d.shape[1], -1).amax(dim=-1) > 1e-4).sum())}
        for key in ("terminated", "truncated"):
            rows[key] = {"mismatches": int((a[key] != b[key]).sum()), "of": int(a[key].numel())}
        return rows

    a, b = load(a_path), load(b_path)
    print(json.dumps({"a": a["meta"], "b": b["meta"]}, indent=1))
    print("[compare] a vs b:", json.dumps(diffs(a, b), indent=1))
    if ref_path:
        print("[compare] a vs reference (same setting as a: the physics' run-to-run floor):",
              json.dumps(diffs(a, load(ref_path)), indent=1))
    for name, run in (("a", a), ("b", b)):
        if run.get("verify"):
            print(f"[compare] {name}: compiled vs eager on the same inputs, per function:", json.dumps(run["verify"], indent=1))
        if run.get("rot"):
            print(f"[compare] {name}: SVD vs SVD-free rotation fits (worst over the run):", json.dumps(run["rot"], indent=1))


def main() -> None:
    if "--compare" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--compare", nargs=2, required=True)
        p.add_argument("--reference", default=None)
        args = p.parse_args()
        compare(*args.compare, args.reference)
        return

    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
    p.add_argument("--experiment", required=True)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rot_every", type=int, default=10, help="SVD vs SVD-free fit check every this many steps (0: off)")
    p.add_argument("--out", required=True)
    AppLauncher.add_app_launcher_args(p)
    args, extra = p.parse_known_args()
    os.chdir(ROOT)
    sys.argv = [sys.argv[0], *extra]
    AppLauncher(args)

    import gymnasium as gym
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.tasks.cloth import compiled
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml

    @hydra_task_config_with_yaml(args.task, "rl_games_sapg_cfg_entry_point", experiment=args.experiment)
    def run(env_cfg, agent_cfg) -> None:
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.device = "cuda:0"
        env_cfg.seed = args.seed
        torch.manual_seed(args.seed)
        env = gym.make(args.task, cfg=env_cfg)
        inner = env.unwrapped
        obs, _ = env.reset()
        n, act = int(inner.num_envs), int(inner.cfg.action_space)
        gen = torch.Generator(device="cpu").manual_seed(1234)   # the actions: not the env's random stream
        rec = {k: [] for k in ("policy", "critic", "reward", "terminated", "truncated")}
        worst_rot: dict = {}
        for t in range(args.steps):
            a = (torch.rand(n, act, generator=gen) * 2.0 - 1.0).to(inner.device)
            obs, rew, term, trunc, _ = env.step(a)
            rec["policy"].append(obs["policy"].float().cpu())
            rec["critic"].append(obs["critic"].float().cpu())
            rec["reward"].append(rew.float().cpu())
            rec["terminated"].append(term.cpu())
            rec["truncated"].append(trunc.cpu())
            if args.rot_every and t % args.rot_every == 0:
                for case, row in _rot_checks(inner, torch).items():
                    w = worst_rot.setdefault(case, {})
                    for k, v in row.items():
                        w[k] = max(w.get(k, v), v)
        out = {k: torch.stack(v) for k, v in rec.items()}
        out["meta"] = {"torch_compile": bool(getattr(env_cfg, "torch_compile", False)), "num_envs": n, "steps": args.steps,
                       "seed": args.seed, "verify": compiled._VERIFY, "derive_once": compiled.DERIVE_ONCE}
        out["verify"] = compiled.verify_report() if compiled._VERIFY else None
        out["rot"] = worst_rot
        torch.save(out, args.out)
        print("[compile_equivalence] wrote", args.out, json.dumps(out["meta"]), flush=True)
        if out["verify"]:
            print("[compile_equivalence] verify:", json.dumps(out["verify"]), flush=True)
        print("[compile_equivalence] rot:", json.dumps(worst_rot), flush=True)
        env.close()

    run()
    os._exit(0)


if __name__ == "__main__":
    main()
