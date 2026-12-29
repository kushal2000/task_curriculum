"""What decides whether side fingers get a flat sheet up? Many factors drawn at random per env, force-controlled, no policy, no training.

The poses come from side_push.py's solver (--press none | stat | inner: where the thumb stands). The robot is then led in closed loop: every
step the contact points' real positions and the measured forces give a Cartesian step, mapped to the joints through the simulator's Jacobian, so
the thumb presses with the force asked for and the side digits go where they are asked to (at most --max_side N each).
Phases: 1. press until the force stands; 2. push the side digits in at a contact height; 3. a pause; 4. move them up (and further in); 5. hold.
Each of --trials redraws, for every env on its own, from the same poses on the same sheets:
  press_N   the thumb's force              height  the side digits' contact point over the plate's middle while pushing [mm]
  push      how far in [mm]                up      how far up afterwards [mm]        more  further in on the way up [mm]
All of them are independent, so each one's effect is its marginal average. Saves trials.pt (a row per env and trial: what was asked, what was
measured, what the sheet did) and film.pkl (a few envs, every trial).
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
parser.add_argument("--debug", action="store_true", help="save every step's forces and position errors of the first trial")
parser.add_argument("--trials", type=int, default=14)
parser.add_argument("--press_N", type=float, nargs="+", default=[1.0, 3.0, 6.0, 10.0])
parser.add_argument("--heights", type=float, nargs="+", default=[-3.0, -1.0, 1.0, 3.0])
parser.add_argument("--pushes", type=float, nargs="+", default=[5.0, 10.0, 20.0, 30.0, 45.0])
parser.add_argument("--ups", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0, 40.0])
parser.add_argument("--mores", type=float, nargs="+", default=[0.0, 10.0, 20.0])
parser.add_argument("--max_side", type=float, default=8.0, help="[N] a side digit is not driven further in above this")
parser.add_argument("--thumb_up", type=float, default=0.0, help="[mm] the pose with the pressing digit, but that digit raised this far instead of pressing: no press, the same hand")
parser.add_argument("--push_steps", type=int, default=60)
parser.add_argument("--film", type=int, default=64, help="solved envs filmed, the saved episodes come from them")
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

    # closed loop: the contact points (body-fixed) of the used digits
    is_side = torch.tensor([r == "side" for r in role], device=dev)
    is_press = torch.tensor([r in ("stat", "inner") for r in role], device=dev)
    used = torch.nonzero(is_side | is_press).flatten().tolist()
    link_of = [body_names.index(f"r_{f}_distal") for f in DIGITS]
    off_of = torch.stack([pt_off[idx[:, f]] for f in range(5)], 1)                       # (n, 5, 3) in the distal frame
    on_distal = torch.stack([torch.tensor([pt_names[int(b)] == f"r_{DIGITS[f]}_distal" for b in pt_body[idx[:, f]]], device=dev) for f in used], 1).all(-1)
    ok = ok & on_distal
    tips = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
    sim_of = [tips.index(f) for f in DIGITS]
    pv = robot.root_physx_view
    jac0 = pv.get_jacobians()
    jac_shift = len(body_names) - jac0.shape[1]                                            # 1 on a fixed base: no row for the root
    print(f"[fac] jacobian {tuple(jac0.shape)}, bodies {len(body_names)}, joints {J}", flush=True)
    scene = PhysxScene(inner)
    solved = torch.nonzero(ok.cpu()).flatten()
    film = solved[torch.linspace(0, len(solved) - 1, min(args.film, len(solved))).long()].tolist() if len(solved) else []
    rows_of = [torch.as_tensor([inst[e] for e in film if e in inst], device=dev, dtype=torch.long) for _a, _p, inst, _b in scene.assets]
    row_in = [{e: i for i, e in enumerate([e for e in film if e in inst])} for _a, _p, inst, _b in scene.assets]
    k3 = 3 * len(used)
    wj = torch.where(torch.arange(J, device=dev) < 7, 1.0, 1.0)
    side_u = [i for i, f in enumerate(used) if role[f] == "side"]
    press_u = [i for i, f in enumerate(used) if role[f] != "side"]
    STEPS = dict(press=60, push=90, pause=20, up=60, hold=90)
    draw = lambda choices: torch.tensor(choices, device=dev)[torch.randint(len(choices), (n,), device=dev, generator=g)]  # noqa: E731

    def points():
        p, q_ = robot.data.body_pos_w[:, link_of] - origin[:, None], robot.data.body_quat_w[:, link_of]
        R = lm.matrix_from_quat(q_)
        arm = (R @ off_of[..., None])[..., 0]
        return p + arm, arm

    def target_points(tg):
        f_ = tree.forward(tg, R_base, t_base)
        return torch.stack([f_[b][1] + (f_[b][0] @ off_of[:, i, :, None])[..., 0] for i, b in enumerate(distal)], 1)

    def lead(tg, dx, arm):
        """The joint targets a Cartesian step ``dx`` (n, used, 3) further on (damped least squares), drifting back to the solved pose."""
        jac = pv.get_jacobians().to(dev)[..., -J:]
        rows_ = []
        for i, f in enumerate(used):
            Jl = jac[:, link_of[f] - jac_shift]
            Jv, Jw = Jl[:, :3], Jl[:, 3:]
            rows_.append(Jv - lm.skew_symmetric_matrix(arm[:, f]) @ Jw)
        A = torch.cat(rows_, 1)                                                            # (n, 3 used, J)
        AW = A * wj
        G = torch.linalg.inv(AW @ A.transpose(1, 2) + 1e-4 * torch.eye(k3, device=dev))
        pinv = AW.transpose(1, 2) @ G
        back = 0.02 * (q0 - tg)
        dq = (pinv @ dx.reshape(n, k3, 1))[..., 0] + back - (pinv @ (A @ back[..., None]))[..., 0]
        out = tg + dq / (dq.abs().amax(-1, keepdim=True) / 0.05).clamp(min=1.0)          # one scale for all joints: the direction stays
        now = robot.data.joint_pos
        return torch.minimum(torch.maximum(out, now - 0.5), now + 0.5).clamp(lo, hi)       # no wind-up

    def edge_height():
        """(n, 5) [m] over the plate's middle: the point of each distal nearest the (moved) far edge, and (n, 5) its distance from it."""
        p, _ = world(robot.data.joint_pos)
        st = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1) - stat0
        rel = p - (h + st * torch.tensor([1.0, 1.0, 0.0], device=dev))[:, None]
        aa, cc = (rel * m[:, None]).sum(-1), rel[..., 2]
        d_ = ((aa - L[:, None]) ** 2 + cc ** 2 + 1e-10).sqrt()
        out, dist = [], []
        for f in range(5):
            v, i = torch.where(distal_of[f], d_, torch.full_like(d_, 1.0)).min(-1)
            out.append(cc.gather(1, i[:, None])[:, 0]), dist.append(v)
        return torch.stack(out, 1), torch.stack(dist, 1)

    table_rows, films, dbg = [], [], []
    for trial in range(args.trials):
        ask = dict(press_N=draw(args.press_N), height=draw(args.heights), push=torch.minimum(draw(args.pushes), 700.0 * L), up=draw(args.ups), more=draw(args.mores))
        env.reset()
        view.set_root_transforms(root0, rows)
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        pin["root"] = root0
        tg = q0.clone()
        dead, frames, t, log = torch.zeros(n, dtype=torch.bool, device=dev), [], 0, {}
        track = {k: [] for k in ("angle", "slid", "side", "press")}

        def sim(tg):
            nonlocal t
            _, _, term, trunc, _ = step(tg)
            dead.__ior__(term | trunc)
            F = backend.finger_contact_force()[:, sim_of]                                  # (n, 5 DIGITS, moving | stationary)
            st = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1) - stat0
            track["angle"].append(angles().cpu()), track["slid"].append(1e3 * st[:, :2].norm(dim=-1).cpu())
            track["side"].append(F[:, is_side, 0].cpu())
            track["press"].append((F[:, is_press, 1 if args.press == "stat" else 0].sum(-1)).cpu())
            if t % 3 == 0:
                frames.append([torch.cat([a.data.body_pos_w, a.data.body_quat_w], -1)[rows_of[k]].cpu() for k, (a, *_) in enumerate(scene.assets)])
            t += 1
            return F
        for _ in range(PIN):
            F = sim(tg)
        pin["root"] = None
        p_start, _ = points()
        z_mid = h[:, None, 2]
        c0 = p_start[..., 2] - z_mid                                                        # the solved contact height of each point
        f_slow = F.clone()
        want, shift, back_off = p_start.clone(), torch.zeros_like(p_start), torch.zeros(n, 5, device=dev)
        for name, steps in STEPS.items():
            base = want.clone()
            for k in range(steps):
                s = (k + 1) / steps
                want = base.clone()
                if args.thumb_up: want[..., 2] = torch.where(is_press, p_start[..., 2] + min((t - PIN) / 30, 1.0) * 1e-3 * args.thumb_up, want[..., 2])
                if name == "push":
                    want -= (1e-3 * ask["push"] * s)[:, None, None] * m[:, None] * is_side[None, :, None]
                    want[..., 2] = torch.where(is_side, z_mid + c0 + min(3 * s, 1.0) * (1e-3 * ask["height"][:, None] - c0), want[..., 2])
                elif name == "up":
                    want -= (1e-3 * ask["more"] * s)[:, None, None] * m[:, None] * is_side[None, :, None]
                    want[..., 2] += 1e-3 * ask["up"][:, None] * s * is_side
                now, arm = points()
                f_slow = 0.7 * f_slow + 0.3 * F
                if k % 5 == 0:
                    pw, _ = world(robot.data.joint_pos)
                    low = torch.stack([torch.where(distal_of[f], pw[..., 2], torch.full_like(pw[..., 2], 9.0)).amin(-1) for f in range(5)], 1) - table
                # ``shift``: where the targets' own contact points must lie off ``want`` so that the real ones reach it (slow: the arm answers late)
                err = (0.04 * (want - now)).clamp(-5e-4, 5e-4)
                err[..., 2] = torch.where((low < 5e-4) & (err[..., 2] < 0), torch.zeros_like(low), err[..., 2])        # on the table: no further down
                over = f_slow[..., 0] - args.max_side
                back_off = (back_off + (2e-4 * over).clamp(-3e-4, 1.5e-3)).clamp(min=0.0) * is_side                     # [m] given way to the force
                inward = (err * m[:, None]).sum(-1) < 0
                err = err - ((err * m[:, None]).sum(-1) * (inward & (back_off > 0)))[..., None] * m[:, None]
                if press_u and args.thumb_up:
                    lift = min((t - PIN) / 30, 1.0) * 1e-3 * args.thumb_up
                    err[..., 2] = torch.where(is_press, (0.04 * (p_start[..., 2] + lift - now[..., 2])).clamp(-5e-4, 5e-4), err[..., 2])
                elif press_u:
                    force = f_slow[..., 1 if args.press == "stat" else 0]
                    err[..., 2] = torch.where(is_press, -(1.5e-4 * (ask["press_N"][:, None] - force)).clamp(-6e-4, 6e-4), err[..., 2])
                shift = (shift + err).clamp(-0.05, 0.05)
                led = target_points(tg)
                dx = (want + shift + back_off[..., None] * m[:, None] - led).clamp(-6e-3, 6e-3)
                tg = lead(tg, dx[:, used], arm)
                F = sim(tg)
                if args.debug and trial == 0:
                    dbg.append(dict(F=F.cpu(), miss=(want - now).cpu(), lag=(tg - robot.data.joint_pos).cpu(), dx=dx.cpu(), root=view.get_root_transforms()[env_row].cpu(), thumb=points()[0][:, 4].cpu()))
            log[name] = t - 1
            if name == "push":
                hh, dd = edge_height()
                contact_h, contact_d = 1e3 * hh[:, is_side].cpu(), 1e3 * dd[:, is_side].cpu()
                now, _ = points()
                miss = 1e3 * (want - now)[:, is_side].norm(dim=-1).amax(-1).cpu()
                thumb_off = 1e3 * (want - now)[:, is_press, :2].norm(dim=-1).sum(-1).cpu()
        T = {k: torch.stack(v) for k, v in track.items()}
        w = lambda k, a_, b_: T[k][a_:b_].mean(0)  # noqa: E731
        A = T["angle"]
        row = dict({k: v.cpu() for k, v in ask.items()}, env=torch.arange(n), trial=torch.full((n,), trial), ok=ok.cpu(), dead=dead.cpu(), size=2e2 * L.cpu(), mass=mass.cpu(), direction=dir_of.cpu(),
                   press_real=w("press", log["press"], log["push"]), press_up=w("press", log["pause"], log["up"]),
                   side_push=T["side"][log["press"]:log["pause"]].amax(0), side_up=w("side", log["pause"], log["up"]), side_end=w("side", -20, t),
                   contact_h=contact_h, contact_d=contact_d, miss=miss, thumb_off=thumb_off, slid_press=T["slid"][log["press"]], slid_push=T["slid"][log["pause"]], slid=T["slid"][-1],
                   angle_push=A[log["press"]:log["pause"]].amax(0), angle_max=A.amax(0), angle_up=A[log["up"]], angle_end=A[-20:].mean(0))
        table_rows.append(row)
        films.append(frames)
        k_ = row["ok"] & ~row["dead"]
        med = lambda v: "/".join(f"{float(x):.1f}" for x in v.quantile(torch.tensor([0.1, 0.5, 0.9])))  # noqa: E731
        by = " ".join(f"{int(v)}N->{med(row['press_real'][k_ & (row['press_N'] == v)])}" for v in args.press_N) if press_u else "-"
        print(f"[fac] trial {trial}: solved {int(ok.sum())}, ended {int((row['ok'] & row['dead']).sum())}; press asked->real {by}; side N max {med(row['side_push'][k_].amax(-1))}; "
              f"point off {med(miss[k_])} mm, thumb off {med(thumb_off[k_])}; slid pressing {med(row['slid_press'][k_])}, pushing {med(row['slid_push'][k_])}, end {med(row['slid'][k_])} mm; highest >= 5 deg at the end {float((row['angle_end'][k_].amax(-1) >= 5).float().mean()):.1%}, ever {float((row['angle_max'][k_].amax(-1) >= 5).float().mean()):.1%}", flush=True)
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    if args.debug:
        torch.save(dict({k: torch.stack([d_[k] for d_ in dbg]) for k in dbg[0]}, m=m.cpu(), ok=ok.cpu(), log=log, q0=q0.cpu(), names=names, root0=root0[env_row].cpu(), origin=origin.cpu(), ask={k: v.cpu() for k, v in ask.items()}), folder / "debug.pt")
    torch.save(dict({k: torch.cat([r_[k] for r_ in table_rows]) for k in table_rows[0]}, meta=dict(args={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, list, bool))}, overrides=hydra_args, bends=bends, steps=STEPS)), folder / "trials.pt")
    active, org = backend.pool.active.cpu().numpy(), origin.cpu().numpy()
    start, out = pts0.cpu().numpy(), {}
    is_m = torch.as_tensor(task.geometry.moving_idx).cpu().numpy()
    for e in film:
        goal = start[e].copy()
        goal[is_m] -= 2 * ((goal[is_m] - h[e].cpu().numpy()) @ m[e].cpu().numpy())[:, None] * m[e].cpu().numpy()
        shapes = [s for s in scene.shapes(e) if s.kind in ("robot", "table") or s.label.startswith(f"FoldPool{int(active[e])}/")]
        tr = []
        for frames in films:
            fr = []
            for f in frames:
                d = {}
                for k, (_a, prim, inst, _b) in enumerate(scene.assets):
                    if e in inst and not (prim.startswith("FoldPool") and prim != f"FoldPool{int(active[e])}"):
                        q_ = f[k][row_in[k][e]].numpy().copy()
                        q_[:, :3] -= org[e]
                        d[k] = q_
                fr.append(d)
            tr.append(fr)
        out[e] = {"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], "trials": tr, "start": start[e], "goal": goal, "stride": 3, "shape": DESIGN, "side": float(L[e]) * 2}
    with open(folder / "film.pkl", "wb") as fh:
        pickle.dump(out, fh)
    env.close()


main()
app.close()
