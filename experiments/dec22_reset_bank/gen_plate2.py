"""Scripted initial states for the fold: plate2 (15 cm, one hinge) already folded to an angle, the moving half
resting on non-thumb fingers, for each of the four fold directions. No policy.

Per angle (15, 30, 45, 60, 75 deg: the moving half leans on the fingers by its weight) and direction:
  1. solve   all 27 joints at once (Adam, the real limits through a sigmoid; the solver of dec21_nothumb_lift/
             lift_ik.py): the distal links of `--n_fingers` different non-thumb fingers on the moving half's
             underside, 4-25 mm in from the outer edge; no robot point in the plate (grown by its contact shell)
             or the table; the thumb clear of the moving half; the arm pulled weakly towards home.
  2. place   the sheet at that angle (root and hinge written), the robot at the solution, joint targets = solution.
  3. check   let go, hold the targets for 10 policy steps. Kept: no termination, the angle within 5 deg of the one
             asked for, the stationary half moved under 1 cm, a non-thumb finger pressing the moving half
             (>= 0.02 N; the half weighs little), the thumb not on it.
  4. store   the state AFTER those 10 steps: joint positions / velocities, joint targets (so the load the fingers
             carry is kept), the sheet's root pose / velocity and hinge angle / velocity.

    cluster/submit.sh --time=01:00:00 --job-name=reset_bank experiments/dec22_reset_bank/run_gen.sh
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec21_nothumb_lift/lift_probe.yaml")
parser.add_argument("--angles", type=float, nargs="+", default=[15.0, 30.0, 45.0, 60.0, 75.0])
parser.add_argument("--n_fingers", type=int, default=2, help="non-thumb fingers under the moving half")
parser.add_argument("--restarts", type=int, default=1024, help="solves per direction, angle and round")
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--per_cell", type=int, default=512, help="solutions checked in the sim per direction and angle")
parser.add_argument("--contact_margin", type=float, default=0.005, help="the plates' contact shell [m]")
parser.add_argument("--show", type=int, default=8, help="kept states per cell written with link frames, for the page")
parser.add_argument("--out", default="experiments/dec22_reset_bank/results/plate2_15cm")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils import math as lm  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

DIRECTIONS = {  # the moving half's direction m (robot base at +y, facing -y)
    "top_to_bottom": (0.0, -1.0),
    "bottom_to_top": (0.0, 1.0),
    "left_to_right": (1.0, 0.0),
    "right_to_left": (-1.0, 0.0),
}
FINGERS = ("index_finger", "middle_finger", "ring_finger", "pinky")
HALF_SIDE, HALF_THICK = 0.075, 0.0005
GAP = 0.001               # the contact this far off the plate's shell
EDGE_ZONE = (0.004, 0.025)
FLOOR_MM = 0.5
THUMB_GAP = 0.003
ARM_HOME_W = 10.0         # mm^2 per rad^2 of the arm off home
FORCE_N = 0.02
TABLE_HALF = (0.30, 0.20)
PIN_STEPS, HOLD_STEPS, LONG_STEPS = 3, 10, 30
MAX_ANGLE_ERR, MAX_SHIFT = 5.0, 0.01


def fold_angle_deg(env) -> torch.Tensor:
    fold_error = env._step_state[1].fold_error
    return torch.rad2deg(2.0 * torch.acos((fold_error / env.task.flat_fold_err).clamp(0.0, 1.0)))


class UrdfTree:
    """Batched torch FK of a URDF tree: every link's world frame from the movable joints' angles."""

    def __init__(self, urdf: str, joint_names: list[str], root: str, device) -> None:
        by_parent: dict[str, list] = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        self.order = []
        frontier = [root]
        while frontier:
            link = frontier.pop(0)
            for j in by_parent.get(link, []):
                R, t = robot_surface._origin(j)
                axis = j.find("axis")
                axis = [float(v) for v in axis.get("xyz").split()] if axis is not None else [0.0, 0.0, 1.0]
                qi = joint_names.index(j.get("name")) if j.get("type") != "fixed" else -1
                self.order.append((link, j.find("child").get("link"), torch.tensor(R, dtype=torch.float32, device=device),
                                   torch.tensor(t, dtype=torch.float32, device=device), torch.tensor(axis, device=device), qi))
                frontier.append(j.find("child").get("link"))
        self.root = root

    def forward(self, q, R_base, t_base) -> dict:
        B = q.shape[0]
        out = {self.root: (R_base.expand(B, 3, 3), t_base.expand(B, 3))}
        for parent, child, R0, t0, axis, qi in self.order:
            Rp, tp = out[parent]
            R = Rp @ R0
            t = tp + (Rp @ t0[:, None])[..., 0]
            if qi >= 0:
                R = R @ lm.matrix_from_quat(lm.quat_from_angle_axis(q[:, qi], axis.expand(B, 3)))
            out[child] = (R, t)
        return out


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    D, P = len(DIRECTIONS), args.per_cell
    n = D * P
    margin = float(args.contact_margin)
    PH = HALF_THICK + margin                 # the plate's half thickness with its shell
    env_cfg.scene.num_envs = n
    env_cfg.seed = 0
    env_cfg.rigid_cloth.contact_margin = margin
    disable_randomization(env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    dev = inner.device
    robot, task, backend, layout = inner.robot, inner.task, inner.backend, inner.robot_layout
    names = list(robot.data.joint_names)
    J = len(names)
    lo, hi = layout.joint_pos_limits[0, :, 0], layout.joint_pos_limits[0, :, 1]
    q_home = layout.default_joint_pos[0].clone()
    body_names = list(robot.body_names)
    tree = UrdfTree(env_cfg.assets.robot_urdf, names, "base_link", dev)
    up1 = torch.tensor([0.0, 0.0, 1.0], device=dev)

    dir_of_env = torch.arange(n, device=dev) // P
    m_all = torch.tensor(list(DIRECTIONS.values()), device=dev)
    sheet_yaw = torch.atan2(m_all[dir_of_env, 1], m_all[dir_of_env, 0])
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2], sheet_yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    plate_view = backend.pool._arts[0].root_physx_view
    rows = torch.arange(plate_view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in plate_view.prim_paths], device=dev)
    assert sorted(row_env.tolist()) == list(range(n)), "one plate articulation per env"
    env_row = torch.argsort(row_env)         # env -> its row
    pin = {"root": None, "hinge": None}
    apply_action = inner._apply_action

    def apply_action_pinned():
        apply_action()
        if pin["root"] is not None:
            plate_view.set_root_transforms(pin["root"], rows)
            plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        if pin["hinge"] is not None:
            plate_view.set_dof_positions(pin["hinge"], rows)
            plate_view.set_dof_velocities(torch.zeros_like(pin["hinge"]), rows)
    inner._apply_action = apply_action_pinned
    targets = inner.controller.targets
    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step_env(q):
        targets[:] = q
        inner.controller.prev_targets = targets.clone()
        return env.step(zero)

    env.reset()
    for _ in range(30):
        step_env(q_home.expand(n, J))
    root0 = plate_view.get_root_transforms().clone()
    origin = inner.scene.env_origins
    stat = inner.cloth_points_w()[:, task.geometry.stationary_idx]
    mov0 = inner.cloth_points_w()[:, task.geometry.moving_idx] - origin[:, None]
    hinge_env = (mov0.mean(1) + (stat - origin[:, None]).mean(1)) / 2
    hinge_z = float(stat[..., 2].mean())
    hinge_env[:, 2] = hinge_z
    table_top = hinge_z - PH
    hinge_dir = torch.stack([hinge_env[dir_of_env == d].mean(0) for d in range(D)])
    stat_c0 = (stat - origin[:, None]).mean(1)
    print(f"[bank] table top {table_top:.4f}, hinge z {hinge_z:.4f}, shell {margin * 1e3:.1f} mm; hinge (env frame) "
          f"{hinge_dir.cpu().numpy().round(4).tolist()}", flush=True)

    # the robot's base in the env frame, the URDF FK checked against the sim
    bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(bq[0:1, b1]), bp[0:1, b1] - origin[0:1]
    eye, z3 = torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev)
    R1_0, t1_0 = tree.forward(robot.data.joint_pos[0:1], eye, z3)["link1"]
    R_base = R1 @ R1_0.transpose(1, 2)
    t_base = t1 - (R_base @ t1_0[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (bp[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    print(f"[bank] URDF FK vs sim: {err * 1e3:.3f} mm", flush=True)
    assert err < 2e-3

    # surface points by group
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname = np.array([body_names[b] for b in surf["body"]])
    finger_of = np.full(len(sname), -1)
    for k, f in enumerate(FINGERS):
        finger_of[np.char.startswith(sname, f"r_{f}_")] = k

    def pick(mask, count):
        idx = np.nonzero(mask)[0]
        return idx[:: max(1, len(idx) // count)]
    groups = {
        "finger": pick(finger_of >= 0, 1600),
        "thumb": pick(np.char.startswith(sname, "r_thumb_"), 300),
        "palm": pick((finger_of < 0) & ~np.char.startswith(sname, "r_thumb_") & (np.char.startswith(sname, "r_") | (sname == "link7")), 400),
        "arm": pick(np.isin(sname, ["link3", "link4", "link5", "link6"]), 400),
    }
    sel = np.concatenate(list(groups.values()))
    kind = np.concatenate([np.full(len(v), i) for i, v in enumerate(groups.values())])
    pt_body_names = sorted(set(sname[sel]))
    pt_body = torch.as_tensor([pt_body_names.index(b) for b in sname[sel]], device=dev)
    pt_off = torch.as_tensor(surf["offset"][sel], device=dev)
    pt_kind = torch.as_tensor(kind, device=dev)
    pt_finger = torch.as_tensor(finger_of[sel], device=dev)
    pt_distal = torch.as_tensor(np.char.endswith(sname[sel], "_distal") & (finger_of[sel] >= 0), device=dev)
    is_thumb = pt_kind == 1
    hand_other = (pt_kind == 0) | (pt_kind == 2)
    finger_masks = [pt_distal & (pt_finger == f) for f in range(4)]

    def world_points(q):
        f = tree.forward(q, R_base, t_base)
        R = torch.stack([f[b][0] for b in pt_body_names], 1)[:, pt_body]
        t = torch.stack([f[b][1] for b in pt_body_names], 1)[:, pt_body]
        return t + (R @ pt_off[None, :, :, None])[..., 0]

    R_ = args.restarts
    B = D * R_
    dir_of = torch.arange(B, device=dev) // R_
    m = torch.cat((m_all[dir_of], torch.zeros(B, 1, device=dev)), -1)
    up = up1.expand(B, 3)
    lat = torch.cross(up, m, dim=-1)
    h = hinge_dir[dir_of]
    K = args.n_fingers

    def terms(q, theta):
        p = world_points(q)
        rel = p - h[:, None]
        m_t = math.cos(theta) * m + math.sin(theta) * up
        n_t = -math.sin(theta) * m + math.cos(theta) * up
        a = (rel * m_t[:, None]).sum(-1)
        b = (rel * lat[:, None]).sum(-1)
        c = (rel * n_t[:, None]).sum(-1)
        inside = (a > 0.0) & (a < HALF_SIDE + margin) & (b.abs() < HALF_SIDE + margin)
        plate = (PH + GAP - c.abs()).clamp(min=0.0) * inside
        a0 = (rel * m[:, None]).sum(-1)
        on_stat = (a0 < 0.0) & (a0 > -HALF_SIDE - margin) & (b.abs() < HALF_SIDE + margin)
        floor_z = table_top + 2 * PH * on_stat
        xy = p[..., :2]
        on_table = (xy[..., 0].abs() < TABLE_HALF[0]) & (xy[..., 1].abs() < TABLE_HALF[1])
        floor = (floor_z - p[..., 2]).clamp(min=0.0) * on_table
        thumb = (THUMB_GAP - (c.abs() - PH)).clamp(min=0.0) * inside * is_thumb
        d2 = ((HALF_SIDE - EDGE_ZONE[1]) - a).clamp(min=0.0) ** 2 + (a - (HALF_SIDE - EDGE_ZONE[0])).clamp(min=0.0) ** 2 \
            + (c + PH + GAP) ** 2 + (b.abs() - (HALF_SIDE - 0.010)).clamp(min=0.0) ** 2
        per = torch.stack([torch.where(fm, d2, torch.full_like(d2, 1.0)).amin(-1) for fm in finger_masks], -1)   # (B, 4)
        best, _ = per.sort(-1)
        contact2 = best[:, :K].sum(-1)
        loss = 1e6 * contact2 + ((1e3 * plate) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1) + ((1e3 * thumb) ** 2).sum(-1) \
            + ARM_HOME_W * ((q[:, :7] - q_home[:7]) ** 2).sum(-1)
        into_plate = ((PH - c.abs()).clamp(min=0.0) * inside).amax(-1)
        above = (inside & (c > PH + GAP)).float()
        below = (inside & (c < -PH - GAP)).float()
        z = torch.zeros(B, len(pt_body_names), device=dev)
        idx = pt_body.expand(B, -1)
        crossing = (z.scatter_reduce(1, idx, above, "amax") * z.scatter_reduce(1, idx, below, "amax")).amax(-1) > 0
        thumb_gap = torch.where(inside & is_thumb, c.abs() - PH, torch.full_like(c, 1.0)).amin(-1)
        checks = dict(contact_mm=1e3 * best[:, K - 1].sqrt(), plate_mm=1e3 * into_plate, crossing=crossing,
                      floor_mm=1e3 * floor.amax(-1), thumb_mm=1e3 * thumb_gap, fingers=per.sqrt() < 1.5e-3)
        return loss, checks, p

    thumb_idx = torch.nonzero(is_thumb).flatten()[::3]
    other_idx = torch.nonzero(hand_other).flatten()[::3]

    def to_q(x):
        return lo + (hi - lo) * torch.sigmoid(x)

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))

    g = torch.Generator(device=dev).manual_seed(0)
    thumb = task.thumb
    tip_names = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
    others = [i for i in range(5) if i != thumb]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(meta=dict(angles=args.angles, n_fingers=K, restarts=R_ * args.rounds, per_cell=P, contact_margin=margin,
                             hold_steps=HOLD_STEPS, long_steps=LONG_STEPS, max_angle_err=MAX_ANGLE_ERR, max_shift_m=MAX_SHIFT,
                             plate_half_side=HALF_SIDE, table_top=table_top, hinge_z=hinge_z, joint_names=names,
                             fingertips=tip_names, experiment=args.experiment),
                   cells=[])
    bank = {}

    for deg in args.angles:
        theta = math.radians(deg)
        q_list, ok_list, fing_list = [], [], []
        for _round in range(args.rounds):
            x = torch.randn(B, J, device=dev, generator=g)
            x[:, :7] = from_q(q_home.expand(B, J))[:, :7] + 0.7 * torch.randn(B, 7, device=dev, generator=g)
            x.requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05)
            for _ in range(args.iters):
                loss, _, _ = terms(to_q(x), theta)
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                q_r = to_q(x)
                _, ck, p = terms(q_r, theta)
                self_mm = 1e3 * torch.cdist(p[:, thumb_idx], p[:, other_idx]).amin(-1).amin(-1)
                ok_r = (ck["contact_mm"] < 1.5) & (ck["plate_mm"] < 0.2) & ~ck["crossing"] & (ck["floor_mm"] < FLOOR_MM) \
                    & (ck["thumb_mm"] > 2.5) & (self_mm > 2.0)
            q_list.append(q_r.detach())
            ok_list.append(ok_r)
            del x, opt, loss, p
        q, ok = torch.cat(q_list), torch.cat(ok_list)
        dir_all = dir_of.repeat(args.rounds)
        feas = [int(ok[dir_all == d].sum()) for d in range(D)]
        print(f"[bank] {deg:.0f} deg: solved {feas} of {R_ * args.rounds} per direction", flush=True)

        # the sim check: up to P solutions per direction, one env each
        env_sol = torch.full((n,), -1, device=dev, dtype=torch.long)
        for d in range(D):
            cand = torch.nonzero(ok & (dir_all == d)).flatten()
            cand = cand[torch.randperm(len(cand), device=dev, generator=g)][:P]
            env_sol[d * P: d * P + len(cand)] = cand
        active = env_sol >= 0
        q_env = torch.where(active[:, None], q[env_sol.clamp(min=0)], q_home.expand(n, J))
        env.reset()
        hinge_rows = torch.full((n, plate_view.max_dofs), theta, device=dev)
        pin["root"], pin["hinge"] = root0, hinge_rows
        plate_view.set_root_transforms(root0, rows)
        plate_view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        plate_view.set_dof_positions(hinge_rows, rows)
        plate_view.set_dof_velocities(torch.zeros_like(hinge_rows), rows)
        robot.write_joint_state_to_sim(q_env, torch.zeros_like(q_env))
        dead = torch.zeros(n, dtype=torch.bool, device=dev)
        reason = [""] * n

        def step_checked():
            _, _, term, trunc, _ = step_env(q_env)
            done = (term | trunc) & ~dead
            for e in torch.nonzero(done).flatten().tolist():
                reason[e] = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e])) or "timeout"
            dead.__ior__(done)
        for _ in range(PIN_STEPS):
            step_checked()
        angle_pin = fold_angle_deg(inner)
        pin["root"], pin["hinge"] = None, None
        for _ in range(HOLD_STEPS):
            step_checked()
        dead10 = dead.clone()
        angle10 = fold_angle_deg(inner)
        stat_c = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1)
        shift10 = (stat_c - stat_c0)[:, :2].norm(dim=-1)
        force = backend.finger_contact_force()                      # (n, 5, [moving, stationary])
        pressing = force[..., 0] >= FORCE_N
        state = dict(
            joint_pos=robot.data.joint_pos.clone(), joint_vel=robot.data.joint_vel.clone(), joint_targets=targets.clone(),
            sheet_root=plate_view.get_root_transforms()[env_row].clone(), sheet_root_vel=plate_view.get_root_velocities()[env_row].clone(),
            hinge_pos=plate_view.get_dof_positions()[env_row].clone(), hinge_vel=plate_view.get_dof_velocities()[env_row].clone(),
            env_origin=origin.clone(),
        )
        frames = tree.forward(robot.data.joint_pos, R_base, t_base)
        shift_vec = (stat_c - stat_c0).clone()
        for _ in range(LONG_STEPS - HOLD_STEPS):
            step_checked()
        angle30 = fold_angle_deg(inner)
        kept = active & ~dead10 & ((angle10 - deg).abs() <= MAX_ANGLE_ERR) & (shift10 <= MAX_SHIFT) \
            & pressing[:, others].any(-1) & ~pressing[:, thumb]
        stable = kept & ~dead & ((angle30 - angle10).abs() <= MAX_ANGLE_ERR)
        print(f"[bank] {deg:.0f} deg: placed angle {float(angle_pin[active].mean()):.1f}; after {HOLD_STEPS} steps kept "
              f"{[int(kept[dir_of_env == d].sum()) for d in range(D)]} of {[int(active[dir_of_env == d].sum()) for d in range(D)]}; "
              f"still there at {LONG_STEPS} steps {[int(stable[dir_of_env == d].sum()) for d in range(D)]}", flush=True)
        bank[f"{deg:.0f}"] = dict(**{k: v.cpu() for k, v in state.items()}, direction=dir_of_env.cpu(), kept=kept.cpu(), stable=stable.cpu(),
                                  angle=angle10.cpu(), angle_long=angle30.cpu(), shift=shift10.cpu(), finger_force=force.cpu())
        for d, dname in enumerate(DIRECTIONS):
            e_d = dir_of_env == d
            act = active & e_d
            why = {}
            for e in torch.nonzero(act & ~kept).flatten().tolist():
                if bool(dead10[e]):
                    w = "terminated: " + reason[e]
                elif abs(float(angle10[e]) - deg) > MAX_ANGLE_ERR:
                    w = "angle fell" if float(angle10[e]) < deg else "angle rose"
                elif float(shift10[e]) > MAX_SHIFT:
                    w = "sheet moved"
                elif bool(pressing[e, thumb]):
                    w = "thumb on the moving half"
                else:
                    w = "no finger pressing"
                why[w] = why.get(w, 0) + 1
            ks = torch.nonzero(kept & e_d).flatten()
            fing = {tip_names[i]: int(pressing[ks, i].sum()) for i in others}
            n_press = pressing[ks][:, others].sum(-1)
            shown = []
            for e in ks[: args.show].tolist():
                shown.append(dict(
                    angle=round(float(angle10[e]), 1), angle_long=round(float(angle30[e]), 1), shift_mm=round(1e3 * float(shift10[e]), 1),
                    shift=[round(float(v), 4) for v in shift_vec[e, :2]], stable=bool(stable[e]),
                    force={tip_names[i]: round(float(force[e, i, 0]), 2) for i in range(5)},
                    q=[round(float(v), 4) for v in state["joint_pos"][e]],
                    frames={link: [round(float(v), 5) for v in R[e].flatten()] + [round(float(v), 5) for v in (t[e] - hinge_dir[d])]
                            for link, (R, t) in frames.items()}))
            summary["cells"].append(dict(
                direction=dname, m=[float(v) for v in m_all[d]], angle=deg, solved=feas[d], checked=int(act.sum()), kept=int(len(ks)),
                stable=int((stable & e_d).sum()), rejected=why, pressing_fingers=fing,
                n_pressing_hist={str(k): int((n_press == k).sum()) for k in range(1, 5)},
                angle_mean=round(float(angle10[ks].mean()), 1) if len(ks) else None,
                shift_mm_median=round(1e3 * float(shift10[ks].median()), 1) if len(ks) else None,
                arm_off_home_rad=round(float((state["joint_pos"][ks, :7] - q_home[:7]).abs().amax(-1).median()), 2) if len(ks) else None,
                shown=shown))
    torch.save(bank, out_dir / "bank.pt")
    (out_dir / "summary.json").write_text(json.dumps(summary))
    print(f"[bank] wrote {out_dir}/bank.pt and summary.json", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
