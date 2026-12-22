"""Can the split sheet close to 180 deg, at every contact shell (rest offset)? And does the crease angle the
backend reads (``RigidBackend.crease_angle``, ``reward.fold_progress: angle``) match the sheet?

No policy: the robot holds its reset pose, every termination is ignored, and the half-fold hinges are set by
hand. Phases, every env at once:

    settle     40 steps flat
    sign       hinges pinned at +20 deg: which joint sign lifts the moving half (the angle from the grid
               points, far corner about the near one, in the stationary half's frame)
    pinned     hinges pinned at 30 / 90 / 150 / 180 deg: the backend's angle against the grid's
    driven     from 180 deg, the pin off, a stiff drive (--drive_stiffness) towards 180 deg for 90 steps: where
               the plates' contacts let the fold rest, the fold error there against the tolerance

    experiments/dec21_angle_progress/run_probe.sh [--out <json>] [hydra overrides]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec21_angle_progress/split_angle.yaml")
parser.add_argument("--num_envs", type=int, default=600)
parser.add_argument("--drive_stiffness", type=float, default=0.5, help="N m/rad, the driven phase")
parser.add_argument("--out", default="experiments/dec21_angle_progress/results/closure_probe.json")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    n = int(args.num_envs)
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    dev = inner.device
    task, backend = inner.task, inner.backend
    arts = backend.arts
    members = [backend.pool.members(s) for s in range(len(arts))]

    # The robot holds its reset pose; no episode ends.
    inner.controller.process = lambda actions, start: None
    compute_dones = task.compute_dones
    flagged = torch.zeros(n, dtype=torch.bool, device=dev)

    def no_dones(*a, **k):
        terminated, truncated = compute_dones(*a, **k)
        for name in ("finger_penetration", "off_table", "airborne", "nonfinite", "fall"):
            if name in task.termination_reasons:
                flagged.__ior__(task.termination_reasons[name])
        return torch.zeros_like(terminated), torch.zeros_like(truncated)
    task.compute_dones = no_dones

    pin = {"q": None}                       # per shape (rows, J) hinge angles held every physics step; None: free
    apply_action = inner._apply_action

    def apply_action_pinned():
        apply_action()
        if pin["q"] is not None:
            for art, q in zip(arts, pin["q"]):
                view = art.root_physx_view
                rows = torch.arange(view.count, device=dev, dtype=torch.int32)
                view.set_dof_positions(q, rows)
                view.set_dof_velocities(torch.zeros_like(q), rows)
    inner._apply_action = apply_action_pinned

    def hinges(angle_per_shape):
        return [torch.full((a.num_instances, a.num_joints), float(v), device=dev) for a, v in zip(arts, angle_per_shape)]

    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step(k):
        for _ in range(k):
            env.step(zero)

    def grid_angle():
        """(N, 2) [rad] each side's far corner about its near corner, in the stationary half's frame."""
        view = task.derive(inner.sim_state())
        kp = view.keypoints_w                                           # near-left, near-right, far-left, far-right
        v = kp[:, 2:4] - kp[:, 0:2]
        local = torch.einsum("nji,nkj->nki", view.frame_r, v)
        axis = 0 if inner.cfg.cloth.fold_axis == "x" else 1
        return torch.atan2(local[..., 2], local[..., axis]), view

    def stats(x):
        x = x.float()
        return {"min": float(x.min()), "median": float(x.median()), "max": float(x.max())}

    deg = lambda t: torch.rad2deg(t)  # noqa: E731
    out = {"args": vars(args), "hydra": hydra_args, "shapes": [sh.name for sh in backend.shapes], "phases": {}}
    env.reset()
    step(40)
    margin = backend.physics_dr.sample["contact_margin"].clone()
    size = torch.as_tensor(backend.env_size_np, device=dev, dtype=torch.float32)
    goal = task.geometry.goal_angle.clone() if task.geometry.goal_angle is not None else torch.full((n,), math.pi, device=dev)
    tolerance = task.goal_angle_tolerance() if task.geometry.goal_angle is not None else torch.full((n,), float(inner.cfg.cloth.keypoint_tolerance), device=dev)
    ga, view = grid_angle()
    out["self_collisions"] = float(env_cfg.rigid_cloth.contact_margin) <= 0.0
    out["phases"]["settle"] = {
        "crease_deg": stats(deg(backend.crease_angle())), "grid_deg": stats(deg(ga)),
        "fold_error_over_side": stats(view.fold_error / size), "goal_deg": stats(deg(goal)),
        "margin_mm": stats(margin * 1e3), "size_cm": stats(size * 1e2),
    }
    print("[probe] settle", json.dumps(out["phases"]["settle"]), flush=True)

    # --- sign: +20 deg on every half-fold hinge
    pin["q"] = hinges([math.radians(20.0)] * len(arts))
    step(2)
    ga, _ = grid_angle()
    sign = []
    for s, m in enumerate(members):
        up = float((ga[m] > 0).float().mean())
        sign.append(1.0 if up > 0.5 else -1.0)
        print(f"[probe] sign {backend.shapes[s].name}: +20 deg on the joints reads {float(deg(ga[m]).median()):+.1f} deg on the grid "
              f"(up in {up * 100:.0f}% of {m.numel()} envs)", flush=True)
    out["joint_sign"] = dict(zip(out["shapes"], sign))

    # --- pinned angles: the backend's readout against the grid's
    for a in (30.0, 90.0, 150.0, 180.0):
        pin["q"] = hinges([sg * math.radians(a) for sg in sign])
        step(5)
        ga, view = grid_angle()
        crease = backend.crease_angle()
        out["phases"][f"pinned_{a:g}"] = {
            "crease_deg": stats(deg(crease)), "grid_deg_lagging_side": stats(deg(ga.amin(dim=1))),
            "crease_minus_grid_deg": stats(deg(crease - ga.amin(dim=1))),
            "fold_error_mm": stats(view.fold_error * 1e3),
            "in_tolerance": float(task.fold_in_tolerance.float().mean()),
        }
        print(f"[probe] pinned {a:g}", json.dumps(out["phases"][f"pinned_{a:g}"]), flush=True)
    in_tol_pinned = task.fold_in_tolerance.clone()
    err_pinned = view.fold_error.clone()

    # --- driven: the pin off, a stiff drive towards 180 deg
    pin["q"] = None
    flagged.zero_()
    for art, sg in zip(arts, sign):
        k = torch.full((art.num_instances, art.num_joints), float(args.drive_stiffness), device=dev)
        art.write_joint_stiffness_to_sim(k)
        art.write_joint_damping_to_sim(0.05 * k)
        art.set_joint_position_target(torch.full_like(k, sg * math.pi))
    step(90)
    ga, view = grid_angle()
    crease = backend.crease_angle()
    in_tol = task.fold_in_tolerance.clone()
    rows = []
    for i in range(n):
        rows.append({"shape": backend.shapes[int(backend.pool.active[i])].name, "size_cm": float(size[i]) * 1e2,
                     "margin_mm": float(margin[i]) * 1e3, "goal_deg": float(deg(goal[i])),
                     "crease_deg": float(deg(crease[i])), "grid_deg": float(deg(ga[i].amin())),
                     "fold_error_mm": float(view.fold_error[i]) * 1e3, "tolerance_mm": float(tolerance[i]) * 1e3,
                     "in_tolerance": bool(in_tol[i]), "in_tolerance_pinned_180": bool(in_tol_pinned[i]),
                     "fold_error_pinned_180_mm": float(err_pinned[i]) * 1e3, "flagged": bool(flagged[i])})
    out["phases"]["driven_180"] = {
        "crease_deg": stats(deg(crease)), "grid_deg_lagging_side": stats(deg(ga.amin(dim=1))),
        "fold_error_mm": stats(view.fold_error * 1e3), "in_tolerance": float(in_tol.float().mean()),
        "flagged": float(flagged.float().mean()),
    }
    print("[probe] driven 180", json.dumps(out["phases"]["driven_180"]), flush=True)
    # By contact shell: where the fold rests, and whether the episode's goal (the closable-angle formula) is met there.
    edges = [0.0, 2.5, 5.0, 7.5, 10.01]
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        on = (margin * 1e3 >= lo) & (margin * 1e3 < hi)
        if not bool(on.any()):
            continue
        table.append({"margin_mm": [lo, hi], "envs": int(on.sum()), "goal_deg": stats(deg(goal[on])),
                      "rest_crease_deg": stats(deg(crease[on])), "rest_grid_deg": stats(deg(ga[on].amin(dim=1))),
                      "in_tolerance_at_rest": float(in_tol[on].float().mean()),
                      "in_tolerance_pinned_180": float(in_tol_pinned[on].float().mean())})
        print("[probe] by shell", json.dumps(table[-1]), flush=True)
    out["by_margin"] = table
    out["envs"] = rows
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"[probe] wrote {path}", flush=True)
    env.close()


main()
app.close()
