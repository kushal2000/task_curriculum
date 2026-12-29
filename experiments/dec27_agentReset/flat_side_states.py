"""New FLAT starts: the side digits touch the side of the moving half and push it lightly, the sheet still flat, nothing lifted, no press.

A sample for looking at, in its own file (--out/states.pt); the reset bank is only read. The poses and the push are side_push_variants.py's
(--variant name:push:low:0 [mm]), without the way up. Kept: no termination, every piece at most 2 deg, a side digit loaded, the sheet at rest
and at most --max_slid from where it lay. Every kept state is then restored and held 45 steps; the bank's present flat starts, drawn for the
same sheets, go through the same test (``old``). Episodes of the same sheet, old and new, are saved for rendering.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

SHORT = ("index", "middle", "ring", "pinky", "thumb")
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec22_reset_bank/multi_world.yaml")
parser.add_argument("--design", default="split_d0_a100", help="also a sheet whose moving half bends (strips_d2_a100)")
parser.add_argument("--side", nargs="+", choices=SHORT, default=["index", "middle"])
parser.add_argument("--press", choices=("none", "stat", "inner"), default="none")
parser.add_argument("--press_digits", nargs="+", choices=SHORT, default=["thumb"])
parser.add_argument("--push", type=float, nargs="+", default=[0.0, 15.0, 30.0, 45.0, 60.0], help="[mm] the side targets this far inside the edge, one drawn per env")
parser.add_argument("--press_mm", type=float, nargs="+", default=[5.0, 20.0, 40.0], help="[mm] the pressing targets this far into the face, one drawn per env")
parser.add_argument("--contact_height", type=float, nargs=2, default=[-3.0, 2.0], help="[mm] the contact (the digit's nearest point to the edge) above the plate's middle, uniform")
parser.add_argument("--arc", type=float, default=30.0, help="[deg]")
parser.add_argument("--lift_steps", type=int, nargs="+", default=[15, 45, 120], help="policy steps the way up takes, one drawn per env")
parser.add_argument("--hold_steps", type=int, default=30, help="a sheet that bends sags for seconds: 240")
parser.add_argument("--per_dir", type=int, default=512)
parser.add_argument("--rounds", type=int, default=8)
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--record", type=int, default=3, help="episodes to save of the lifted and of the not lifted, for dec21_progress_goal/render_episode.py")
parser.add_argument("--variant", nargs="+", required=True, help="name:push:low:in [mm]")
parser.add_argument("--push_steps", type=int, default=60)
parser.add_argument("--film", type=int, default=64, help="solved envs filmed, the saved episodes come from them")
parser.add_argument("--bank", default="experiments/dec22_reset_bank/bank/merged.pt")
parser.add_argument("--max_slid", type=float, default=10.0, help="[mm]")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
assert not set(args.side) & set(args.press_digits) or args.press == "none", "a digit cannot push and press"
DESIGN = args.design
sys.argv = [sys.argv[0]] + hydra_args + [f"env.fold_pool.shapes=[{DESIGN}]"]
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from isaaclab.utils import math as lm  # noqa: E402

import isaacsimenvs  # noqa: E402,F401  gym.register side effects
from isaacsimenvs.scripts.evaluation.protocol import disable_randomization  # noqa: E402
from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene  # noqa: E402
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402
from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml  # noqa: E402

DIRECTIONS = {"top_to_bottom": (0.0, -1.0), "bottom_to_top": (0.0, 1.0), "left_to_right": (1.0, 0.0), "right_to_left": (-1.0, 0.0)}
DIGITS = ("index_finger", "middle_finger", "ring_finger", "pinky", "thumb")
HALF_THICK, GAP = 0.0005, 0.001
SIDE_IN, SLIT_CLEAR = 0.012, 0.004      # the contacts at least this far from the half's side edges / from the slit
PAD_CONE, FACE_SIDE, FACE_DOWN = 0.6, 0.2, 0.5      # cos: which surface points are pad; how squarely a pad must face its place
HEADROOM = math.radians(12.0)           # the rest of the hand off the moving half turned up this far (wanted, not required)
PIN, PRESS, PUSH, HOLD = 3, 30, args.push_steps, args.hold_steps          # policy steps of each phase
WAYPOINTS = 12
LIFT_DEG = 5.0


class UrdfTree:
    """Batched FK of the URDF: every link's frame from the movable joints (as gen_multi.py)."""

    def __init__(self, urdf, joint_names, root, dev):
        by_parent = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        self.order, frontier, self.root = [], [root], root
        while frontier:
            link = frontier.pop(0)
            for j in by_parent.get(link, []):
                R, t = robot_surface._origin(j)
                axis = j.find("axis")
                axis = [float(v) for v in axis.get("xyz").split()] if axis is not None else [0.0, 0.0, 1.0]
                qi = joint_names.index(j.get("name")) if j.get("type") != "fixed" else -1
                f = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
                self.order.append((link, j.find("child").get("link"), f(R), f(t), f(axis), qi))
                frontier.append(j.find("child").get("link"))

    def forward(self, q, R_base, t_base):
        B = q.shape[0]
        out = {self.root: (R_base.expand(B, 3, 3), t_base.expand(B, 3))}
        for parent, child, R0, t0, axis, qi in self.order:
            Rp, tp = out[parent]
            R, t = Rp @ R0, tp + (Rp @ t0[:, None])[..., 0]
            if qi >= 0:
                R = R @ lm.matrix_from_quat(lm.quat_from_angle_axis(q[:, qi], axis.expand(B, 3)))
            out[child] = (R, t)
        return out


def box(v, lo, hi):
    return (lo - v).clamp(min=0.0) ** 2 + (v - hi).clamp(min=0.0) ** 2


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    D, P = len(DIRECTIONS), args.per_dir
    n = D * P
    design = yaml.safe_load(next((Path(isaacsimenvs.__file__).parent / "tasks/cloth/config/designs").rglob(f"{DESIGN}.yaml")).read_text())
    fold = next(iter(design["folds"].values()))[0]
    moving = {k: v for k, v in design["plates"].items() if min(p[0] for p in v) >= 0.0}
    bends = any(c not in fold for c in design["hinges"])          # hinges inside the moving half, no slit
    slit_u = 0.0 if bends else sorted(max(p[1] for p in v) for v in moving.values())[0] * float(design.get("aspect", 1.0))
    margin = float(env_cfg.rigid_cloth.contact_margin)
    PH = HALF_THICK + margin
    env_cfg.scene.num_envs, env_cfg.seed = n, args.seed
    disable_randomization(env_cfg)
    env = gym.make(args.task, cfg=env_cfg)
    inner = env.unwrapped
    dev = inner.device
    robot, task, backend, layout = inner.robot, inner.task, inner.backend, inner.robot_layout
    names, J = list(robot.data.joint_names), len(robot.data.joint_names)
    lo, hi = layout.joint_pos_limits[0, :, 0], layout.joint_pos_limits[0, :, 1]
    q_home = layout.default_joint_pos[0].clone()
    body_names = list(robot.body_names)
    tree = UrdfTree(env_cfg.assets.robot_urdf, names, "base_link", dev)
    dir_of = torch.arange(n, device=dev) // P
    m = torch.cat((torch.tensor(list(DIRECTIONS.values()), device=dev)[dir_of], torch.zeros(n, 1, device=dev)), -1)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
    lat = torch.cross(up, m, dim=-1)
    yaw = torch.atan2(m[:, 1], m[:, 0])
    backend.write_sheet = lambda env_ids, pose_w: backend.pool.place(env_ids, pose_w[:, :2], yaw[env_ids])
    inner.controller.process = lambda actions, start: None
    art = backend.pool._arts[0]
    view = art.root_physx_view
    rows = torch.arange(view.count, device=dev, dtype=torch.int32)
    row_env = torch.tensor([int(p.split("/env_")[1].split("/")[0]) for p in view.prim_paths], device=dev)
    env_row = torch.argsort(row_env)
    full = torch.tensor([math.radians(fold.get(next(c for c in design["hinges"] if nm.endswith(c)), 0.0)) for nm in art.joint_names], device=dev)
    is_mov = torch.tensor([any(nm.endswith(c) for c in moving) for nm in art.joint_names], device=dev)
    pin = {"root": None}
    apply_action = inner._apply_action

    def angles():
        """(n, 2) [deg] each moving piece's crease angle; on a sheet that bends (the far edge's rise, the highest point's rise) as angles of the half."""
        if not bends:
            return torch.rad2deg((view.get_dof_positions()[env_row] * torch.sign(full))[:, is_mov])
        mi = task.geometry.moving_idx
        rise = inner.cloth_points_w()[:, mi, 2] - origin[:, None, 2] - pts0[:, mi, 2]
        along = ((pts0[:, mi] - h[:, None]) * m[:, None]).sum(-1)
        edge = (along > along.amax(-1, keepdim=True) - 1e-3).float()
        two = torch.stack(((rise * edge).sum(-1) / edge.sum(-1), rise.amax(-1)), 1)
        return torch.rad2deg(torch.asin((two / L[:, None]).clamp(-1.0, 1.0)))

    def apply_pinned():
        apply_action()
        if pin["root"] is not None:
            view.set_root_transforms(pin["root"], rows)
            view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
            view.set_dof_positions(torch.zeros(n, len(full), device=dev), rows)
            view.set_dof_velocities(torch.zeros(n, len(full), device=dev), rows)
    inner._apply_action = apply_pinned
    zero = torch.zeros(n, inner.cfg.action_space, device=dev)

    def step(q):
        inner.controller.targets[:] = q
        inner.controller.prev_targets = inner.controller.targets.clone()
        return env.step(zero)

    env.reset()
    for _ in range(30):
        step(q_home.expand(n, J))
    root0 = view.get_root_transforms().clone()
    origin = inner.scene.env_origins
    pts0 = inner.cloth_points_w() - origin[:, None]
    stat0 = pts0[:, task.geometry.stationary_idx].mean(1)
    h = (pts0[:, task.geometry.moving_idx].mean(1) + stat0) / 2             # the crease's middle
    h[:, 2] = float(pts0[..., 2].mean())
    table = float(h[0, 2]) - PH
    L = torch.as_tensor(backend.env_size_np, dtype=torch.float32, device=dev) / 2
    mass = view.get_masses().to(dev)[env_row].sum(-1)
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(robot.data.body_quat_w[0:1, b1]), robot.data.body_pos_w[0:1, b1] - origin[0:1]
    eye, z3 = torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev)
    R10, t10 = tree.forward(robot.data.joint_pos[0:1], eye, z3)["link1"]
    R_base = R1 @ R10.transpose(1, 2)
    t_base = t1 - (R_base @ t10[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (robot.data.body_pos_w[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    assert err < 2e-3, f"URDF FK is {err * 1e3:.1f} mm off the sim"
    print(f"[side] sheets {2e2 * float(L.min()):.1f}-{2e2 * float(L.max()):.1f} cm, table {table:.4f}, FK error {err * 1e3:.2f} mm", flush=True)

    # surface points
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname, off = np.array([body_names[b] for b in surf["body"]]), surf["offset"]
    digit_of = np.full(len(sname), -1)
    for k, f in enumerate(DIGITS):
        digit_of[np.char.startswith(sname, f"r_{f}_")] = k
    radial = off.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True).clip(1e-9)
    is_pad = np.char.endswith(sname, "_distal") & (digit_of >= 0) & (radial[:, 1] > PAD_CONE)
    pick = lambda mask, c: np.nonzero(mask)[0][:: max(1, int(mask.sum()) // c)]  # noqa: E731
    sel = np.concatenate([pick(is_pad, 1500), pick((digit_of >= 0) & ~is_pad, 1700), pick((digit_of < 0) & (np.char.startswith(sname, "r_") | (sname == "link7")), 400),
                          pick(np.isin(sname, ["link4", "link5", "link6"]), 300)])
    pt_names = sorted(set(sname[sel]))
    pt_body = torch.as_tensor([pt_names.index(b) for b in sname[sel]], device=dev)
    pt_off = torch.as_tensor(off[sel], device=dev, dtype=torch.float32)
    pt_digit = torch.as_tensor(digit_of[sel], device=dev)
    pt_distal = torch.as_tensor(np.char.endswith(sname[sel], "_distal"), device=dev)
    pt_pad = torch.as_tensor(is_pad[sel], device=dev)
    distal_of = [pt_distal & (pt_digit == f) for f in range(5)]
    pads_of = [pt_pad & (pt_digit == f) for f in range(5)]
    distal = [f"r_{f}_distal" for f in DIGITS]
    pad_n = torch.tensor([0.0, 1.0, 0.0], device=dev)

    def world(q):
        f = tree.forward(q, R_base, t_base)
        R, t = torch.stack([f[b][0] for b in pt_names], 1), torch.stack([f[b][1] for b in pt_names], 1)
        p = t[:, pt_body] + (R[:, pt_body] @ pt_off[None, :, :, None])[..., 0]
        return p, torch.stack([f[b][0] @ pad_n for b in distal], 1)

    role = ["free"] * 5
    for s in args.side:
        role[SHORT.index(s)] = "side"
    if args.press != "none":
        for s in args.press_digits:
            role[SHORT.index(s)] = args.press
    side_i = [i for i in range(5) if role[i] == "side"]
    press_i = [i for i in range(5) if role[i] in ("stat", "inner")]
    g = torch.Generator(device=dev).manual_seed(args.seed)
    rnd = lambda choices: torch.tensor(choices, device=dev)[torch.randint(len(choices), (n,), device=dev, generator=g)] * 1e-3  # noqa: E731
    push, press = rnd(args.push), rnd(args.press_mm)
    lift_steps = (rnd(args.lift_steps) * 1e3).round()
    height = (args.contact_height[0] + (args.contact_height[1] - args.contact_height[0]) * torch.rand(n, device=dev, generator=g)) * 1e-3
    print(f"[side] roles {dict(zip(SHORT, role))}", flush=True)
    Lp, slit = L[:, None], slit_u * L

    def terms(q, hard=1.0):
        p, pads = world(q)
        rel = p - h[:, None]
        a, b, c = (rel * m[:, None]).sum(-1), (rel * lat[:, None]).sum(-1), rel[..., 2]
        across = box(b, -Lp + SIDE_IN, Lp - SIDE_IN)
        to_edge = ((a - Lp) ** 2 + c ** 2 + 1e-10).sqrt()          # from the plate's far edge: its shell is round there, the nearest point of a digit touches first
        cost = dict(
                    stat=box(a, -Lp + 0.012, torch.full_like(Lp, -0.010)) + across + (c - PH - GAP) ** 2,
                    inner=box(a, torch.full_like(Lp, 0.010), torch.maximum(0.4 * Lp, torch.full_like(Lp, 0.025))) + across + (c - PH - GAP) ** 2)
        over = (b.abs() < Lp + margin) & (a.abs() < Lp + margin)
        mine = torch.zeros_like(pt_distal)
        for f in side_i + press_i:
            mine |= pt_distal & (pt_digit == f)
        # out of the sheet's shell and the table; the rest of the hand clear of the moving half turned up a little
        inside = (PH + GAP - c).clamp(min=0.0) * over                       # nothing may be under the flat sheet either
        floor = (table - p[..., 2]).clamp(min=0.0)
        room = (PH + a * math.tan(HEADROOM) - c).clamp(min=0.0) * (over & (a > 0) & ~mine)
        d2, bb, aa, face, idx = [], [], [], [], []
        for f in range(5):
            if role[f] == "free":
                d2.append(torch.zeros(n, device=dev)), bb.append(d2[-1]), aa.append(d2[-1]), face.append(torch.ones(n, device=dev)), idx.append(torch.zeros(n, dtype=torch.long, device=dev))
                continue
            if role[f] == "side":
                i = torch.where(distal_of[f], to_edge, torch.full_like(c, 1.0)).argmin(-1)
                at = lambda t: t.gather(1, i[:, None])[:, 0]  # noqa: B023,E731
                v = (at(to_edge) - (margin + HALF_THICK + GAP)) ** 2 + (at(c) - height) ** 2 + at(across) + (at(a) - L - 0.002).clamp(max=0.0) ** 2
            else:
                v, i = torch.where(pads_of[f], cost[role[f]], torch.full_like(c, 1.0)).min(-1)
            d2.append(v), bb.append(b.gather(1, i[:, None])[:, 0]), aa.append(a.gather(1, i[:, None])[:, 0]), idx.append(i)
            face.append(-(pads[:, f] * m).sum(-1) if role[f] == "side" else -pads[:, f, 2])
        d2, bb, aa, face, idx = (torch.stack(x, 1) for x in (d2, bb, aa, face, idx))
        s = bb[:, side_i] - slit[:, None]
        both = torch.zeros(n, device=dev)
        if len(side_i) > 1 and not bends:             # one pushing digit at least on each moving piece
            both = (SLIT_CLEAR - s.amax(-1)).clamp(min=0.0) + (SLIT_CLEAR + s.amin(-1)).clamp(min=0.0)
        want = torch.tensor([FACE_SIDE if r == "side" else FACE_DOWN for r in role], device=dev)
        loss = 1e6 * (d2.sum(-1) + both ** 2) + 900.0 * ((want + 0.05 - face).clamp(min=0.0) ** 2).sum(-1) \
            + hard * (((1e3 * inside) ** 2).sum(-1) + ((1e3 * floor) ** 2).sum(-1) + 0.02 * ((1e3 * room) ** 2).sum(-1)) \
            + 6.0 * ((q[:, :7] - q_home[:7]) ** 2).sum(-1)
        checks = dict(contact=1e3 * d2.amax(-1).sqrt() < 1.5, clear=(1e3 * (PH - c).clamp(min=0.0) * over).amax(-1) < 0.3, floor=1e3 * floor.amax(-1) < 0.5,
                      face=(face > want - 0.03).all(-1), both=1e3 * both < 1.0)
        return loss, checks, p, idx, dict(b=bb, a=aa, room=1e3 * room.amax(-1))

    to_q = lambda x: lo + (hi - lo) * torch.sigmoid(x)  # noqa: E731

    def from_q(q):
        s = ((q - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        return torch.log(s / (1 - s))
    thumb_pts, other_pts = torch.nonzero(pt_digit == 4).flatten()[::3], torch.nonzero((pt_digit >= 0) & (pt_digit < 4)).flatten()[::3]
    x = torch.randn(n, J, device=dev, generator=g)
    x[:, :7] = from_q(q_home.expand(n, J))[:, :7] + 0.7 * torch.randn(n, 7, device=dev, generator=g)
    for r in range(args.rounds):
        x = x.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05 if r == 0 else 0.02)
        for it in range(args.iters):
            loss = terms(to_q(x), 0.02 if r == 0 and it < args.iters // 2 else 1.0)[0]
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            q = to_q(x)
            loss, ck, p, idx, where = terms(q)
            ck["self"] = 1e3 * torch.cdist(p[:, thumb_pts], p[:, other_pts]).amin(-1).amin(-1) > 2.0
            ok = torch.stack(list(ck.values())).all(0)
            print(f"[side] round {r}: solved {[int(ok[dir_of == d].sum()) for d in range(D)]} of {P}; " + ", ".join(f"{k} {float(v.float().mean()):.2f}" for k, v in ck.items()), flush=True)
            if r < args.rounds - 1:
                xn, score = x.detach().clone(), loss + 1e4 * (~ok)
                for d in range(D):      # the sheets differ in size: a restart starts from a good solve of its direction
                    rows_d = torch.nonzero(dir_of == d).flatten()
                    bad = rows_d[~ok[rows_d]]
                    best = rows_d[torch.argsort(score[rows_d])][: P // 4]
                    if len(bad):
                        par = best[(L[best][None] - L[bad][:, None]).abs().add(0.02 * torch.rand(len(bad), len(best), device=dev, generator=g)).argmin(-1)]
                        xn[bad] = x.detach()[par] + torch.randn(len(bad), J, device=dev, generator=g) * torch.where(torch.arange(J, device=dev) < 7, 0.08, 0.25)
                x = xn
    q0 = torch.where(ok[:, None], q.detach(), q_home)

    # the joint targets: each used digit's contact point is led along its path, the pads keep their orientation
    pt_of = lambda p: p.gather(1, idx[..., None].expand(-1, -1, 3))  # noqa: E731  (n, 5, 3)
    p0, pads0 = world(q0)
    p0, pads0 = pt_of(p0).detach(), pads0.detach()
    is_side = torch.tensor([r == "side" for r in role], device=dev)
    is_press = torch.tensor([r in ("stat", "inner") for r in role], device=dev)
    used = is_side | is_press

    def goal_points(push, pushed, pressed, phi, down=0.0, more=0.0):
        """The contacts with the press / push in force (0..1) and the edge led to ``phi`` about the crease."""
        out = p0.clone()
        out[:, is_press] -= (pressed * press)[:, None, None] * up[:, None]
        r = (((p0 - h[:, None]) * m[:, None]).sum(-1) - pushed * push[:, None] - more)               # (n, 5) from the crease, that far inside the edge
        z = p0[..., 2] - h[:, None, 2] - down
        moved = h[:, None] + ((p0 - h[:, None]) * lat[:, None]).sum(-1, keepdim=True) * lat[:, None] \
            + (r * math.cos(phi) - z * math.sin(phi))[..., None] * m[:, None] + (r * math.sin(phi) + z * math.cos(phi))[..., None] * up[:, None]
        return torch.where(is_side[None, :, None], moved, out)

    stay = torch.where(torch.arange(J, device=dev) < 7, 1.0, 40.0)

    def follow(q_from, goal):
        x = from_q(q_from).clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.01)
        for _ in range(300):
            q_ = to_q(x)
            pw, pads = world(q_)
            miss = ((pt_of(pw) - goal) ** 2).sum(-1) * used
            loss = 1e7 * miss.sum(-1) + 50.0 * (((pads - pads0) ** 2).sum(-1) * used).sum(-1) + (((q_ - q0) ** 2) * stay).sum(-1) \
                + 10.0 * ((1e3 * (table - pw[..., 2]).clamp(min=0.0)) ** 2).sum(-1)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        return to_q(x).detach(), 1e3 * miss.detach().amax(-1).sqrt()
    def run(name, push, low, more):
        path = [q0]
        # the arm does the pushing: the fingers alone are too soft for the newtons a policy pushes with (5 - 6 N, probe_liftoff_contact.py)
        q_p, _ = follow(q0, goal_points(push, 0.0, 1.0, 0.0))
        path.append(q_p)
        q_p, miss_push = follow(q_p, goal_points(push, 1.0, 1.0, 0.0, low))
        path.append(q_p)
        miss_arc = miss_push.clone()
        for k in range(1, WAYPOINTS + 1):
            q_p, mm = follow(q_p, goal_points(push, 1.0, 1.0, math.radians(args.arc) * k / WAYPOINTS, low, more * k / WAYPOINTS))
            miss_arc = torch.maximum(miss_arc, mm)
            path.append(q_p)
        print(f"[side] path: targets off their points by {float(miss_push[ok].median()):.1f} mm (push), {float(miss_arc[ok].median()):.1f} / {float(miss_arc[ok].quantile(0.9)):.1f} mm (arc, median / 90 %)", flush=True)

        # the sim
        env.reset()
        view.set_root_transforms(root0, rows)
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        pin["root"] = root0
        dead, why, frames = torch.zeros(n, dtype=torch.bool, device=dev), [""] * n, []
        track = {k: [] for k in ("angle", "shift", "force")}

        def sim(tg):
            _, _, term, trunc, _ = step(tg)
            for e in torch.nonzero((term | trunc) & ~dead).flatten().tolist():
                why[e] = ",".join(r for r, v in task.termination_reasons.items() if bool(v[e]) and not r.startswith("shape_")) or "timeout"
            dead.__ior__(term | trunc)
            track["angle"].append(angles().cpu())
            st = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1)
            track["shift"].append((st - stat0)[:, :2].norm(dim=-1).cpu())
            track["force"].append(backend.finger_contact_force().clone().cpu())
            if len(track["angle"]) % 2 == 1:
                frames.append([torch.cat([a.data.body_pos_w, a.data.body_quat_w], -1)[rows_of[k]].cpu() for k, (a, *_) in enumerate(scene.assets)])
        for _ in range(PIN):
            sim(q0)
        pin["root"] = None
        for steps, i, j in ((PRESS, 0, 1), (PUSH, 1, 2)):
            for k in range(steps):
                sim(path[i] + (k + 1) / steps * (path[j] - path[i]))
        arc, each = torch.stack(path[2:]), torch.arange(n, device=dev)            # (WAYPOINTS + 1, n, J)
        for k in range(max(args.lift_steps)):
            at = ((k + 1) / lift_steps).clamp(max=1.0) * WAYPOINTS                  # each env at its own pace
            i = at.long().clamp(max=WAYPOINTS - 1)
            sim(arc[i, each] + (at - i)[:, None] * (arc[i + 1, each] - arc[i, each]))
        for _ in range(HOLD):
            sim(path[-1])
        T = {k: torch.stack(v) for k, v in track.items()}
        t_push = PIN + PRESS + PUSH - 1
        alive, ok_c, dirs = ~dead.cpu(), ok.cpu(), dir_of.cpu()
        end = T["angle"][-1]
        lifted = ok_c & alive & (end.amin(-1) >= LIFT_DEG)
        one = ok_c & alive & (end.amax(-1) >= LIFT_DEG)
        one_ever = ok_c & (T["angle"].amax(-1).amax(0) >= LIFT_DEG)      # at some step, even if it fell back or the episode ended
        ever = ok_c & (T["angle"].amin(-1).amax(0) >= LIFT_DEG)
        tips = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
        side_sim, press_sim = [i for i, t in enumerate(tips) if role[DIGITS.index(t)] == "side"], [i for i, t in enumerate(tips) if role[DIGITS.index(t)] in ("stat", "inner")]
        f_side = T["force"][t_push][:, side_sim, 0].sum(-1)
        f_press = T["force"][t_push][:, press_sim, 1 if args.press == "stat" else 0].sum(-1) if press_sim else torch.zeros(n)
        med = lambda v: round(float(v.median()), 2) if v.numel() else None  # noqa: E731

        def row(mask):
            k = mask & ok_c
            c = max(int(k.sum()), 1)
            return dict(solved=int(k.sum()), of=int(mask.sum()), lifted=round(int((k & lifted).sum()) / c, 3), one_piece=round(int((k & one).sum()) / c, 3), ever=round(int((k & ever).sum()) / c, 3), one_ever=round(int((k & one_ever).sum()) / c, 3),
                        side_N=med(f_side[k]), press_N=med(f_press[k]), slid_mm=med(1e3 * T["shift"][-1][k & alive]), slid_mm_lifted=med(1e3 * T["shift"][-1][k & lifted]))
        size, pmm, prmm, hmm, kg = 2e2 * L.cpu(), (1e3 * push.cpu()).round(), (1e3 * press.cpu()).round(), 1e3 * height.cpu(), mass.cpu()
        out = dict(args={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, list, bool))}, overrides=hydra_args, all=row(torch.ones(n, dtype=torch.bool)),
                   direction={d: row(dirs == i) for i, d in enumerate(DIRECTIONS)}, size_cm={f"{a}-{b}": row((size >= a) & (size < b)) for a, b in ((10, 15), (15, 20), (20, 26))},
                   push_mm={f"{v:g}": row(pmm == v) for v in args.push}, press_mm={f"{v:g}": row(prmm == v) for v in args.press_mm},
                   lift_steps={f"{v}": row(lift_steps.cpu() == v) for v in args.lift_steps},
                   height_mm={f"{a}..{b}": row((hmm >= a) & (hmm < b)) for a, b in ((-3, -1), (-1, 0), (0, 1), (1, 4))})
        reasons = {}
        for e in torch.nonzero(ok_c & dead.cpu()).flatten().tolist():
            reasons[why[e]] = reasons.get(why[e], 0) + 1
        out["ended"] = reasons
        folder = Path(args.out) / name
        (folder / "episodes").mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(out, indent=1))
        torch.save(dict(ok=ok_c, lifted=lifted, angle=T["angle"], shift=T["shift"], force=T["force"], size=size, push=pmm, press=prmm, height=hmm, lift_steps=lift_steps.cpu(), one_ever=one_ever, direction=dirs, mass=kg, dead=dead.cpu(), why=why, contact={k: v.cpu() for k, v in where.items()},
                        joint_start=q0.cpu(), joint_path=torch.stack(path).cpu(), tips=tips, roles=role), folder / "envs.pt")
        for key in ("all", "direction", "size_cm", "push_mm", "press_mm", "lift_steps", "height_mm"):
            for k, v in ({"": out[key]} if key == "all" else out[key]).items():
                print(f"[side] {key:9s} {k:14s} solved {v['solved']:4d}/{v['of']:4d} lifted {v['lifted']:6.1%} (ever {v['ever']:.1%}); one piece {v['one_piece']:.1%} (ever {v['one_ever']:.1%}); side {v['side_N']} N press {v['press_N']} N slid {v['slid_mm']} mm, lifted ones {v['slid_mm_lifted']} mm", flush=True)
        print(f"[side] ended: {reasons}", flush=True)

        hold_shift = T["shift"][-20:].amax(0) - T["shift"][-20:].amin(0)
        load = T["force"][-10:, :, side_sim, 0].median(0).values                  # (n, side digits) [N]
        kept = ok_c & alive & (end.abs().amax(-1) <= 2.0) & (load.amax(-1) >= 0.05) & (hold_shift <= 5e-4) & (T["shift"][-1] <= 1e-3 * args.max_slid)
        root = view.get_root_transforms()[env_row].clone()
        root[:, :3] -= origin
        print(f"[flat] {name}: kept {int(kept.sum())} of {int(ok_c.sum())} solved; not flat {int((ok_c & (end.abs().amax(-1) > 2.0)).sum())}, no load {int((ok_c & (load.amax(-1) < 0.05)).sum())}, "
              f"still sliding {int((ok_c & (hold_shift > 5e-4)).sum())}, slid too far {int((ok_c & (T['shift'][-1] > 1e-3 * args.max_slid)).sum())}", flush=True)
        return dict(kept=kept, load=load, state=dict(joint_pos=robot.data.joint_pos.clone().cpu(), joint_targets=path[-1].cpu(), sheet_root=root.cpu(),
                    hinge_pos=view.get_dof_positions()[env_row].clone().cpu()), slid=T["shift"][-1])

    scene = PhysxScene(inner)
    solved = torch.nonzero(ok.cpu()).flatten()
    film = solved[torch.linspace(0, len(solved) - 1, min(args.film, len(solved))).long()].tolist()
    rows_of = [torch.as_tensor([inst[e] for e in film if e in inst], device=dev, dtype=torch.long) for _a, _p, inst, _b in scene.assets]
    row_in = [{e: i for i, e in enumerate([e for e in film if e in inst])} for _a, _p, inst, _b in scene.assets]
    runs = {}
    for v in args.variant:
        name, *mm = v.split(":")
        a_, b_, c_ = (1e-3 * float(x) for x in mm)
        print(f"[side] === {name}: push {mm[0]} low {mm[1]} in {mm[2]} mm", flush=True)
        push = torch.minimum(torch.full_like(L, a_), 0.7 * L)
        runs[name] = run(name, push, b_, c_)

    def restore(st, has):
        """Put the stored states back and hold their targets 45 steps."""
        env.reset()
        c = lambda k: st[k].to(dev)  # noqa: E731
        root = c("sheet_root").clone()
        root[:, :3] += origin
        root = torch.where(has.to(dev)[:, None], root, root0[env_row])
        q, tg = (torch.where(has.to(dev)[:, None], c(k), q_home.expand(n, J)) for k in ("joint_pos", "joint_targets"))
        view.set_root_transforms(root[row_env], rows)
        view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
        view.set_dof_positions((c("hinge_pos") * has.to(dev)[:, None])[row_env], rows)
        view.set_dof_velocities(torch.zeros(n, len(full), device=dev), rows)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        dead, frames = torch.zeros(n, dtype=torch.bool, device=dev), []
        for k in range(45):
            _, _, term, trunc, _ = step(tg)
            dead |= term | trunc
            if k % 2 == 0:
                frames.append([torch.cat([a.data.body_pos_w, a.data.body_quat_w], -1)[rows_of[k_]].cpu() for k_, (a, *_) in enumerate(scene.assets)])
        ang = angles().abs().amax(-1).cpu()
        slid = (view.get_root_transforms()[env_row][:, :2] - root[:, :2]).norm(dim=-1).cpu()
        load = backend.finger_contact_force()[..., 0].amax(-1).cpu()
        return dict(ok=has & ~dead.cpu(), angle=ang, slid=slid, load=load, frames=frames)

    def report(name, has, t):
        g = has & t["ok"]
        q_ = lambda v: "/".join(f"{float(x):.2f}" for x in v[g].quantile(torch.tensor([0.1, 0.5, 0.9])))  # noqa: E731
        sz = 2e2 * L.cpu()
        print(f"[flat] restored {name}: {int(has.sum())} states, ended {int((has & ~t['ok']).sum())}; touching {float((t['load'][g] >= 0.05).float().mean()):.0%}, "
              f"flat {float((t['angle'][g] <= 2).float().mean()):.0%}; load N 10/50/90 % {q_(t['load'])}, moved mm {q_(1e3 * t['slid'])}; "
              f"per direction {[int((has & (dir_of.cpu() == d)).sum()) for d in range(D)]}, per size 10-15/15-20/20-25 cm {[int((has & (sz >= a) & (sz < b)).sum()) for a, b in ((0, 15), (15, 20), (20, 99))]}", flush=True)

    bank, g_r = torch.load(args.bank, weights_only=False, map_location="cpu"), torch.Generator().manual_seed(args.seed)
    is_flat = (bank["family"] >= 0) & (bank["stage"] < 0)
    pick = torch.full((n,), -1, dtype=torch.long)
    for e in range(n):
        cand = torch.nonzero(is_flat & (bank["direction"] == int(dir_of[e])) & ((bank["size"] - 2 * float(L[e])).abs() <= 0.003)).flatten()
        if len(cand):
            pick[e] = cand[torch.randint(len(cand), (1,), generator=g_r)]
    tests = {"old": restore({k: bank[k][pick.clamp(min=0)] for k in ("joint_pos", "joint_targets", "sheet_root", "hinge_pos")}, pick >= 0)}
    report("old", pick >= 0, tests["old"])
    for name, r_ in runs.items():
        tests[name] = restore(r_["state"], r_["kept"])
        report(name, r_["kept"], tests[name])
    held = {k: r_["kept"] & tests[k]["ok"] & (tests[k]["angle"] <= 2) & (tests[k]["load"] >= 0.05) & (tests[k]["slid"] <= 0.002) for k, r_ in runs.items()}
    print("[flat] kept and still good after the restore: " + ", ".join(f"{k} {int(v.sum())}" for k, v in held.items()), flush=True)
    torch.save(dict(shape=DESIGN, size=2 * L.cpu(), direction=dir_of.cpu(), height=height.cpu(), side=args.side, runs={k: dict(r_["state"], load=r_["load"], slid=r_["slid"], good=held[k]) for k, r_ in runs.items()},
                    tests={k: {x: v for x, v in t.items() if x != "frames"} for k, t in tests.items()}, old_row=pick), Path(args.out) / "states.pt")
    active, org = backend.pool.active.cpu().numpy(), origin.cpu().numpy()
    is_m = torch.as_tensor(task.geometry.moving_idx).cpu().numpy()
    start = pts0.cpu().numpy()
    best = max(held, key=lambda k: int(held[k].sum()))
    chosen = [e for e in film if bool(held[best][e]) and int(pick[e]) >= 0]
    for e in [chosen[i] for i in np.unique(np.linspace(0, len(chosen) - 1, min(args.record, len(chosen))).astype(int))] if chosen else []:
        goal = start[e].copy()          # the moving half turned over the crease
        goal[is_m] -= 2 * ((goal[is_m] - h[e].cpu().numpy()) @ m[e].cpu().numpy())[:, None] * m[e].cpu().numpy()
        shapes = [s for s in scene.shapes(e) if s.kind in ("robot", "table") or s.label.startswith(f"FoldPool{int(active[e])}/")]
        for name in ("old", best):
            fr = []
            for f in tests[name]["frames"]:
                d = {}
                for k, (_a, prim, inst, _b) in enumerate(scene.assets):
                    if e in inst and not (prim.startswith("FoldPool") and prim != f"FoldPool{int(active[e])}"):
                        q_ = f[k][row_in[k][e]].numpy().copy()
                        q_[:, :3] -= org[e]
                        d[k] = q_
                fr.append(d)
            (Path(args.out) / name / "episodes").mkdir(parents=True, exist_ok=True)
            with open(Path(args.out) / name / "episodes" / f"{e:04d}.pkl", "wb") as fh:
                pickle.dump({"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], "frames": fr, "start": start[e], "goal": goal, "stride": 2, "shape": DESIGN, "kind": name,
                             "fold": False, "start_deg": 0.0, "best_deg": 0.0, "side": float(L[e]) * 2, "reason": [""]}, fh)
    env.close()


main()
app.close()
