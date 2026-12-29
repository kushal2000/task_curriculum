"""Can a script take the flat sheet to the bank's lifted pinch state with the bank state's own hand? No policy, no training; bank only read.

Every env gets one of the bank's lifted states (--angle deg, same direction, size within --tol); q1 = its joint positions. One body-fixed
point per digit is followed (under the half: the pad point nearest it; over it: the nearest point). All five points move as ONE rigid hand
in the vertical plane of the fold (a = along the fold direction from the centre crease, c = height), about the under points' middle:
  setup (sheet pinned flat)  the hand turns `tilt` deg tips down about that middle, goes out past the far edge and down beside it
  wedge                      it goes in at that height until the middle is `push` mm past the edge (given way above --max_side N)
  arc                        the middle turns about the crease to its place in the lifted state while the tilt is taken back;
                             the points over the half stay `hover` mm higher until the last part
  final, hold                the joint targets go to the bank state's own targets and stay
(flat_to_lifted.py: the same without the tilt. flat_to_lifted2.py: a separately solved side-push posture first.)
Each of --trials redraws the bank state and the factors per env. Saves trials.pt and episodes/ (render_episode.py).
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="Isaacsimenvs-RigidCloth-Direct-v0")
parser.add_argument("--experiment", default="experiments/dec22_reset_bank/multi_world.yaml")
parser.add_argument("--design", default="strips_d2_a100")
parser.add_argument("--bank", nargs="+", required=True, help="bank.pt files of gen_multi.py (fingers under, thumb on top)")
parser.add_argument("--angle", default="15")
parser.add_argument("--tol", type=float, default=0.005, help="[m] the bank state's sheet size off the env's by at most this")
parser.add_argument("--per_dir", type=int, default=512)
parser.add_argument("--trials", type=int, default=6)
parser.add_argument("--out_mm", type=float, nargs="+", default=[12.0, 20.0], help="how far past the far edge the under points' middle starts")
parser.add_argument("--tilts", type=float, nargs="+", default=[0.0, 15.0, 25.0, 35.0], help="[deg] the hand turned tips down at the start")
parser.add_argument("--heights", type=float, nargs="+", default=[4.0, 8.0, 12.0], help="[mm] the under points' middle over the plate's middle while going in (the table stops it earlier)")
parser.add_argument("--pushes", type=float, nargs="+", default=[0.0, 5.0, 10.0, 20.0])
parser.add_argument("--hovers", type=float, nargs="+", default=[0.0, 10.0], help="[mm] the points over the half this much higher until the last part of the arc")
parser.add_argument("--press_N", type=float, nargs="+", default=[], help="[N] if given: the thumb presses the moving half's face with this force while the hand goes in and during the first part of the arc")
parser.add_argument("--thumb_ins", type=float, nargs="+", default=[0.15, 0.3, 0.45], help="pressing: this share of L further in than the thumb's place in the lifted state")
parser.add_argument("--max_side", type=float, default=8.0, help="[N] a digit is not driven further in above this")
parser.add_argument("--hold_root", action="store_true", help="the stationary root piece stays where it is (cannot slide): a diagnostic")
parser.add_argument("--hold_steps", type=int, default=90)
parser.add_argument("--record", type=int, default=6, help="episodes saved of the reached and of the not reached (first trial)")
parser.add_argument("--film", type=int, default=96)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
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
HALF_THICK = 0.0005
PAD_CONE = 0.6
STEPS = dict(out=50, down=50, settle=40 if args.press_N else 10, wedge=90, arc=150, **(dict(thumb=80) if args.press_N else {}), final=20, hold=args.hold_steps)
PIN = ("out", "down")               # the sheet is pinned flat during these: the setup
COUNT_N = 0.1                       # the bank's rule: a digit counts from this force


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


@hydra_task_config_with_yaml(args.task, "", experiment=args.experiment)
def main(env_cfg, _agent_cfg) -> None:
    D, P = len(DIRECTIONS), args.per_dir
    n = D * P
    design = yaml.safe_load(next((Path(isaacsimenvs.__file__).parent / "tasks/cloth/config/designs").rglob(f"{DESIGN}.yaml")).read_text())
    fold = next(iter(design["folds"].values()))[0]
    moving = {k: v for k, v in design["plates"].items() if min(p[0] for p in v) >= 0.0}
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
    art_joints = list(art.joint_names)
    full = torch.tensor([math.radians(fold.get(next(c for c in design["hinges"] if nm.endswith(c)), 0.0)) for nm in art_joints], device=dev)
    in_moving = torch.tensor([any(nm.endswith(c) for c in moving) and full[i] == 0 for i, nm in enumerate(art_joints)], device=dev)   # hinges inside the moving half
    pin = {"root": None, "flat": False}
    apply_action = inner._apply_action

    def apply_pinned():
        apply_action()
        if pin["root"] is not None:
            view.set_root_transforms(pin["root"], rows)
            view.set_root_velocities(torch.zeros(n, 6, device=dev), rows)
            if pin["flat"]:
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
    b1 = body_names.index("link1")
    R1, t1 = lm.matrix_from_quat(robot.data.body_quat_w[0:1, b1]), robot.data.body_pos_w[0:1, b1] - origin[0:1]
    eye, z3 = torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev)
    R10, t10 = tree.forward(robot.data.joint_pos[0:1], eye, z3)["link1"]
    R_base = R1 @ R10.transpose(1, 2)
    t_base = t1 - (R_base @ t10[..., None])[..., 0]
    fk = tree.forward(robot.data.joint_pos[0:1], R_base, t_base)
    err = max(float((fk[b][1] - (robot.data.body_pos_w[0:1, i] - origin[0:1])).norm()) for i, b in enumerate(body_names) if b in fk)
    assert err < 2e-3, f"URDF FK is {err * 1e3:.1f} mm off the sim"

    # the bank's lifted states
    bank = {}
    for f in args.bank:
        b = torch.load(f, weights_only=False)[args.angle]
        k = b["kept"]
        for key in ("joint_pos", "joint_targets", "hinge_pos", "direction", "angle", "size", "used", "finger_force", "sheet_root", "env_origin"):
            bank.setdefault(key, []).append(b[key][k])
    bank = {k: torch.cat(v) for k, v in bank.items()}
    off_c = ((bank["sheet_root"][:, :2] - bank["env_origin"][:, :2]) - (root0[env_row][0, :2] - origin[0, :2]).cpu()).norm(dim=-1)
    print(f"[f2l] sheets {2e2 * float(L.min()):.1f}-{2e2 * float(L.max()):.1f} cm, table {table:.4f}, FK error {err * 1e3:.2f} mm; bank states {len(bank['size'])} "
          f"({2e2 * float(bank['size'].min()) / 2:.1f}-{2e2 * float(bank['size'].max()) / 2:.1f} cm), their sheet centre off this world's by median {1e3 * float(off_c.median()):.1f} mm (root piece, direction dependent)", flush=True)

    # surface points of the digits
    surf = robot_surface.load(env_cfg.assets.robot_urdf, body_names)
    sname, off = np.array([body_names[b] for b in surf["body"]]), surf["offset"]
    digit_of = np.full(len(sname), -1)
    for k, f in enumerate(DIGITS):
        digit_of[np.char.startswith(sname, f"r_{f}_")] = k
    radial = off.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True).clip(1e-9)
    is_distal = np.char.endswith(sname, "_distal") & (digit_of >= 0)
    sel = np.nonzero(is_distal)[0][:: max(1, int(is_distal.sum()) // 4000)]
    pt_off = torch.as_tensor(off[sel], device=dev, dtype=torch.float32)
    pt_digit = torch.as_tensor(digit_of[sel], device=dev)
    pt_pad = torch.as_tensor(radial[sel, 1] > PAD_CONE, device=dev)
    distal = [f"r_{f}_distal" for f in DIGITS]
    link_of = [body_names.index(b) for b in distal]

    def world(q):
        """(n, points, 3) the distal surface points of joint positions ``q``"""
        f = tree.forward(q, R_base, t_base)
        R, t = torch.stack([f[b][0] for b in distal], 1), torch.stack([f[b][1] for b in distal], 1)
        return t[:, pt_digit] + (R[:, pt_digit] @ pt_off[None, :, :, None])[..., 0]

    tips = [nm[2:-7] for nm in layout.spec.fingertip_link_names]
    sim_of = [tips.index(f) for f in DIGITS]
    pv = robot.root_physx_view
    jac_shift = len(body_names) - pv.get_jacobians().shape[1]                              # 1 on a fixed base: no row for the root
    scene = PhysxScene(inner)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    g_c = torch.Generator().manual_seed(args.seed)
    draw = lambda choices: torch.tensor(choices, device=dev)[torch.randint(len(choices), (n,), device=dev, generator=g)]  # noqa: E731
    k3 = 15

    def plane(p):
        rel = p - h[:, None]
        return (rel * m[:, None]).sum(-1), (rel * lat[:, None]).sum(-1), rel[..., 2]

    def angles():
        """(n, 2) [deg] the far edge's rise and the highest point's rise of the moving half, as angles of the half"""
        mi = task.geometry.moving_idx
        rise = inner.cloth_points_w()[:, mi, 2] - origin[:, None, 2] - pts0[:, mi, 2]
        along = ((pts0[:, mi] - h[:, None]) * m[:, None]).sum(-1)
        edge = (along > along.amax(-1, keepdim=True) - 1e-3).float()
        two = torch.stack(((rise * edge).sum(-1) / edge.sum(-1), rise.amax(-1)), 1)
        return torch.rad2deg(torch.asin((two / L[:, None]).clamp(-1.0, 1.0)))

    size_cpu, dir_cpu = (2 * L).cpu(), dir_of.cpu()
    table_rows, saved = [], 0
    (Path(args.out) / "episodes").mkdir(parents=True, exist_ok=True)
    for trial in range(args.trials):
        # a bank state per env
        pick = torch.full((n,), -1, dtype=torch.long)
        for d in range(D):
            cand = torch.nonzero(bank["direction"] == d).flatten()
            if not len(cand): continue
            for e in torch.nonzero(dir_cpu == d).flatten().tolist():
                c = cand[(bank["size"][cand] - size_cpu[e]).abs() <= args.tol]
                if len(c):
                    pick[e] = c[torch.randint(len(c), (1,), generator=g_c)]
        has = (pick >= 0).to(dev)
        idx = pick.clamp(min=0)
        q1 = torch.where(has[:, None], bank["joint_pos"][idx].to(dev), q_home.expand(n, J))
        tg1 = torch.where(has[:, None], bank["joint_targets"][idx].to(dev), q_home.expand(n, J))
        hinge1 = bank["hinge_pos"][idx].to(dev)
        th1 = torch.deg2rad(bank["angle"][idx].to(dev).clamp(min=5.0))
        used1 = bank["used"][idx].to(dev)
        ask = dict(out=draw(args.out_mm), height=draw(args.heights), push=draw(args.pushes), tilt=draw(args.tilts), hover=draw(args.hovers))
        if args.press_N: ask.update(press=draw(args.press_N), thumb_in=draw(args.thumb_ins))

        # the followed point of every digit and its place in the lifted state
        with torch.no_grad():
            p1 = world(q1)
            a1, _, c1 = plane(p1)
            dist = c1 * torch.cos(th1)[:, None] - a1 * torch.sin(th1)[:, None]            # over (+) or under (-) the line from the crease to the lifted far edge
            under, sel_i = [], []
            for f in range(5):
                mine = pt_digit == f
                near = torch.where(mine, dist.abs(), torch.full_like(dist, 9.0)).argmin(-1)
                u = (dist.gather(1, near[:, None])[:, 0] < 0) & used1[:, f] if f < 4 else torch.zeros(n, dtype=torch.bool, device=dev)
                best_u = torch.where(mine & pt_pad & (dist < 0), -dist, torch.full_like(dist, 9.0)).argmin(-1)   # under: the pad point nearest the half
                under.append(u), sel_i.append(torch.where(u, best_u, near))
            under, sel_i = torch.stack(under, 1), torch.stack(sel_i, 1)                   # (n, 5)
            off_of = pt_off[sel_i]                                                         # (n, 5, 3) in the distal frame
            X1 = p1.gather(1, sel_i[..., None].expand(n, 5, 3))
            A1, B1, C1 = plane(X1)
        ok = has & (under.sum(-1) >= 2)
        r1, phi1 = (A1 ** 2 + C1 ** 2).sqrt(), torch.atan2(C1, A1)

        def at(a, c):
            return h[:, None] + a[..., None] * m[:, None] + B1[..., None] * lat[:, None] + c[..., None] * up[:, None]

        def points():
            p, q_ = robot.data.body_pos_w[:, link_of] - origin[:, None], robot.data.body_quat_w[:, link_of]
            arm = (lm.matrix_from_quat(q_) @ off_of[..., None])[..., 0]
            return p + arm, arm

        def target_points(tg):
            f_ = tree.forward(tg, R_base, t_base)
            return torch.stack([f_[b][1] + (f_[b][0] @ off_of[:, i, :, None])[..., 0] for i, b in enumerate(distal)], 1)

        def lead(tg, dx, arm):
            """The joint targets a Cartesian step ``dx`` (n, 5, 3) further on (damped least squares), drifting back to the lifted pose."""
            jac = pv.get_jacobians().to(dev)[..., -J:]
            rows_ = []
            for f in range(5):
                Jl = jac[:, link_of[f] - jac_shift]
                rows_.append(Jl[:, :3] - lm.skew_symmetric_matrix(arm[:, f]) @ Jl[:, 3:])
            A = torch.cat(rows_, 1)
            G = torch.linalg.inv(A @ A.transpose(1, 2) + 1e-4 * torch.eye(k3, device=dev))
            pinv = A.transpose(1, 2) @ G
            back = 0.02 * (q1 - tg)
            dq = (pinv @ dx.reshape(n, k3, 1))[..., 0] + back - (pinv @ (A @ back[..., None]))[..., 0]
            out = tg + dq / (dq.abs().amax(-1, keepdim=True) / 0.05).clamp(min=1.0)
            now = robot.data.joint_pos
            return torch.minimum(torch.maximum(out, now - 0.5), now + 0.5).clamp(lo, hi)

        # the path: one rigid motion of the five points in the (a, c) plane about the under points' middle
        nu = under.sum(-1, keepdim=True).clamp(min=1)
        a_p, c_p = (A1 * under).sum(-1, keepdim=True) / nu, (C1 * under).sum(-1, keepdim=True) / nu
        dA, dC = A1 - a_p, C1 - c_p
        tilt0 = torch.deg2rad(ask["tilt"])[:, None]
        a_out = torch.maximum(a_p, L[:, None]) + 1e-3 * ask["out"][:, None]
        c_low = 1e-3 * ask["height"][:, None]
        a_in = L[:, None] - 1e-3 * ask["push"][:, None]
        hov = 1e-3 * ask["hover"][:, None] * (~under)

        def rigid(a_m, c_m, beta, extra):
            return at(a_m + dA * torch.cos(beta) - dC * torch.sin(beta), c_m + dA * torch.sin(beta) + dC * torch.cos(beta) + extra)

        def rigid_at(name, s):
            if name == "out":
                return rigid(a_p + s * (a_out - a_p), c_p, s * tilt0, s * hov)
            if name == "down":
                return rigid(a_out, c_p + s * (c_low - c_p), tilt0, hov)
            if name in ("settle", "wedge"):
                w = s if name == "wedge" else 0.0
                return rigid(a_out + w * (a_in - a_out), c_low, tilt0, hov)
            r0, phi0 = (a_in ** 2 + c_low ** 2).sqrt(), torch.atan2(c_low, a_in)               # arc: the middle turns about the crease
            r1_, phi1_ = (a_p ** 2 + c_p ** 2).sqrt(), torch.atan2(c_p, a_p)
            rr, ph = r0 + s * (r1_ - r0), phi0 + s * (phi1_ - phi0)
            return rigid(rr * torch.cos(ph), rr * torch.sin(ph), (1 - s) * tilt0, (1 - min(max((s - 0.6) / 0.3, 0.0), 1.0)) * hov)

        pressing = bool(args.press_N)
        if pressing:
            a_tf = ((A1[:, 4] ** 2 + C1[:, 4] ** 2).sqrt() - ask["thumb_in"] * L).clamp(min=0.02)
            a_tf = torch.minimum(a_tf, L - 0.012)
            flat_th = h + a_tf[:, None] * m + B1[:, 4, None] * lat + (PH + 0.002) * up      # the thumb's point just over the flat moving half

        def want_at(name, s):
            """pressing: the thumb stays on the moving half's face through the whole arc; only then (phase thumb) it goes up and over to its place in the lifted state"""
            w = rigid_at("arc" if name == "thumb" else name, 1.0 if name == "thumb" else s)
            if pressing:
                k_ = dict(out=0.0, down=s, thumb=1.0 - s).get(name, 1.0)
                w = w.clone()
                w[:, 4] = w[:, 4] + k_ * (flat_th + (0.003 if name == "down" else 0.0) * up - w[:, 4]) + (0.010 * math.sin(math.pi * s) if name == "thumb" else 0.0) * up
            return w

        env.reset()
        view.set_root_transforms(root0, rows)
        view.set_dof_positions(torch.zeros(n, len(full), device=dev), rows)
        robot.write_joint_state_to_sim(q1, torch.zeros_like(q1))
        pin["root"], pin["flat"] = root0, True
        tg = q1.clone()
        dead, frames, t, log = torch.zeros(n, dtype=torch.bool, device=dev), [], 0, {}
        track = {k: [] for k in ("angle", "slid", "force", "hinge")}

        def sim(tg):
            nonlocal t
            _, _, term, trunc, _ = step(tg)
            dead.__ior__(term | trunc)
            F = backend.finger_contact_force()[:, sim_of]                                  # (n, 5 DIGITS, moving | stationary)
            st = (inner.cloth_points_w()[:, task.geometry.stationary_idx] - origin[:, None]).mean(1) - stat0
            track["angle"].append(angles().cpu()), track["slid"].append(1e3 * st[:, :2].norm(dim=-1).cpu()), track["force"].append(F.cpu())
            track["hinge"].append(torch.rad2deg(view.get_dof_positions()[env_row]).cpu())
            if t % 3 == 0 and trial == 0:
                frames.append([torch.cat([a.data.body_pos_w, a.data.body_quat_w], -1).cpu() for a, *_ in scene.assets])
            t += 1
            return F
        F = sim(tg)
        f_slow = F.clone()
        shift, back_off = torch.zeros(n, 5, 3, device=dev), torch.zeros(n, 5, device=dev)
        miss_at = {}
        for name, steps in STEPS.items():
            if name == "settle":
                pin["root"], pin["flat"] = (root0 if args.hold_root else None), False
            if name in ("final", "hold"):
                tg0 = tg.clone()
                for k in range(steps):
                    if name == "final":
                        tg = tg0 + (k + 1) / steps * (tg1 - tg0)
                    F = sim(tg)
                log[name] = t - 1
                continue
            for k in range(steps):
                want = want_at(name, (k + 1) / steps)
                now, arm = points()
                f_slow = 0.7 * f_slow + 0.3 * F
                if k % 5 == 0:
                    pw = world(robot.data.joint_pos)
                    low = torch.stack([torch.where(pt_digit == f, pw[..., 2], torch.full_like(pw[..., 2], 9.0)).amin(-1) for f in range(5)], 1) - table
                err = (0.04 * (want - now)).clamp(-5e-4, 5e-4)
                err[..., 2] = torch.where((low < 5e-4) & (err[..., 2] < 0), torch.zeros_like(low), err[..., 2])        # on the table: no further down
                if name == "wedge":
                    over_f = f_slow[..., 0] - args.max_side
                    back_off = (back_off + (2e-4 * over_f).clamp(-3e-4, 1.5e-3)).clamp(min=0.0).amax(-1, keepdim=True).expand(n, 5)      # the whole hand gives way
                    inward = (err * m[:, None]).sum(-1) < 0
                    err = err - ((err * m[:, None]).sum(-1) * (inward & (back_off > 0)))[..., None] * m[:, None]
                if pressing and name in ("settle", "wedge", "arc"):                                       # the thumb by force
                    err[:, 4, 2] = -(3e-4 * (ask["press"] - f_slow[:, 4].sum(-1))).clamp(-1e-3, 1e-3)
                shift = (shift + err).clamp(-0.05, 0.05)
                dx = (want + shift + back_off[..., None] * m[:, None] - target_points(tg)).clamp(-6e-3, 6e-3)
                tg = lead(tg, dx, arm)
                F = sim(tg)
            log[name] = t - 1
            now, _ = points()
            miss_at[name] = 1e3 * (want_at(name, 1.0) - now).norm(dim=-1).cpu()
            if name == "settle":
                a_s, _, c_s = plane(now)
                start_a, start_c, touch0 = 1e3 * (a_s - L[:, None]).cpu(), 1e3 * c_s.cpu(), F.sum(-1).amax(-1).cpu()
        T = {k: torch.stack(v) for k, v in track.items()}
        A, Hd, Ff = T["angle"], T["hinge"], T["force"]
        end = slice(-20, None)
        hinge_end = Hd[end].mean(0)
        mov_h = in_moving.cpu()
        f_end = Ff[end].mean(0)                                                           # (n, 5, 2)
        q_err = (robot.data.joint_pos - q1).abs().amax(-1).cpu()
        hinge_bank = torch.rad2deg(hinge1).cpu()
        row = dict({k: v.cpu() for k, v in ask.items()}, env=torch.arange(n), trial=torch.full((n,), trial), ok=ok.cpu(), dead=dead.cpu(), size=2e2 * L.cpu(), direction=dir_of.cpu(),
                   bank_angle=bank["angle"][idx], bank_idx=pick, n_under=under.sum(-1).cpu(), under=under.cpu(),
                   start_a=start_a, start_c=start_c, touch0=touch0, miss_setup=miss_at["down"].amax(-1), miss_wedge=miss_at["wedge"].amax(-1), miss_arc=miss_at["arc"].amax(-1),
                   angle_wedge=A[log["wedge"]], angle_arc=A[log["arc"]], angle_max=A[log["settle"]:].amax(0), angle_end=A[end].mean(0),
                   slid_wedge=T["slid"][log["wedge"]], slid_arc=T["slid"][log["arc"]], slid=T["slid"][-1],
                   force_wedge=Ff[log["settle"]:log["wedge"]].amax(0), press_real=Ff[log["settle"] + 30:log["wedge"], :, 4].sum(-1).mean(0), press_arc=Ff[log["wedge"]:log["arc"], :, 4].sum(-1).mean(0), press_min=Ff[log["settle"]:log["arc"], :, 4].sum(-1).unfold(0, 10, 10).mean(-1).amin(0), thumb_on_stat=Ff[log["settle"] + 30:log["wedge"], :, 4, 1].mean(0), force_end=f_end, hinge_end=hinge_end, hinge_bank=hinge_bank,
                   fold_max=(Hd[end].mean(0)[:, mov_h]).abs().amax(-1), q_err=q_err)
        pinch = (f_end[:, 4, 0] >= COUNT_N) & ((f_end[:, :4, 0] >= COUNT_N).sum(-1) >= 2)
        lifted = row["angle_end"][:, 0] >= 10.0
        clean = (row["fold_max"] <= 60.0) & (row["angle_end"][:, 1] - row["angle_end"][:, 0] < 3.0)
        alike = ((row["angle_end"][:, 0] - row["bank_angle"]).abs() <= 4.0) & ((hinge_end - hinge_bank).abs().mean(-1) <= 8.0) & (row["slid"] <= 10.0)
        row.update(pinch=pinch, lifted=lifted, clean=clean, alike=alike, reached=lifted & pinch & clean & alike)
        table_rows.append(row)
        k_ = row["ok"] & ~row["dead"]
        pc = lambda v: f"{100 * float(v[k_].float().mean()):.1f}%" if int(k_.sum()) else "n/a"  # noqa: E731
        med = lambda v: "/".join(f"{float(x):.1f}" for x in v[k_].float().quantile(torch.tensor([0.1, 0.5, 0.9]))) if int(k_.sum()) else "n/a"  # noqa: E731
        print(f"[f2l] trial {trial}: with a bank state {int(has.sum())}, usable {int(ok.sum())}, ended early {int((row['ok'] & row['dead']).sum())}; touching at the start {pc(row['touch0'] > 0.05)}; "
              f"points off at setup/wedge/arc {med(row['miss_setup'])} | {med(row['miss_wedge'])} | {med(row['miss_arc'])} mm; edge deg after wedge {med(row['angle_wedge'][:, 0])}, arc {med(row['angle_arc'][:, 0])}, end {med(row['angle_end'][:, 0])}; "
              f"slid {med(row['slid'])} mm; lifted {pc(lifted)}, pinched {pc(pinch)}, clean {pc(clean)}, like the bank {pc(alike)}, ALL {pc(row['reached'])}", flush=True)
        if trial == 0:
            active, org = backend.pool.active.cpu().numpy(), origin.cpu().numpy()
            start_np = pts0.cpu().numpy()
            is_m = torch.as_tensor(task.geometry.moving_idx).cpu().numpy()
            good = torch.nonzero(k_ & row["reached"]).flatten().tolist()
            part = torch.nonzero(k_ & ~row["reached"] & lifted).flatten().tolist()
            bad = torch.nonzero(k_ & ~row["reached"] & ~lifted).flatten().tolist()
            spread = lambda v, c: [v[i] for i in np.linspace(0, len(v) - 1, min(c, len(v))).astype(int)] if v else []  # noqa: E731
            for tag, es in (("reached", spread(good, args.record)), ("lifted_only", spread(part, args.record)), ("not_lifted", spread(bad, args.record))):
                for e in es:
                    goal = start_np[e].copy()
                    goal[is_m] -= 2 * ((goal[is_m] - h[e].cpu().numpy()) @ m[e].cpu().numpy())[:, None] * m[e].cpu().numpy()
                    shapes = [s for s in scene.shapes(e) if s.kind in ("robot", "table") or s.label.startswith(f"FoldPool{int(active[e])}/")]
                    fr = []
                    for f_ in frames:
                        d_ = {}
                        for k, (_a, prim, inst, _b) in enumerate(scene.assets):
                            if e in inst and not (prim.startswith("FoldPool") and prim != f"FoldPool{int(active[e])}"):
                                q_ = f_[k][inst[e]].numpy().copy()
                                q_[:, :3] -= org[e]
                                d_[k] = q_
                        fr.append(d_)
                    info = {k: (v[e].tolist() if hasattr(v[e], "tolist") else v[e]) for k, v in row.items()}
                    with open(Path(args.out) / "episodes" / f"{tag}_{2e2 * float(L[e]):.0f}cm_{list(DIRECTIONS)[int(dir_of[e])]}_env{e}.pkl", "wb") as fh:
                        pickle.dump({"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes], "frames": fr, "start": start_np[e], "goal": goal, "stride": 3,
                                     "shape": DESIGN, "side": float(L[e]) * 2, "reason": tag, "info": info, "phase_end": dict(log)}, fh)
                    saved += 1
        del frames
    torch.save(dict({k: torch.cat([r_[k] for r_ in table_rows]) for k in table_rows[0]},
                    meta=dict(args={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, list, bool))}, overrides=hydra_args, steps=STEPS, hinges=art_joints,
                              in_moving=in_moving.cpu(), fold_sign=torch.sign(full).cpu())), Path(args.out) / "trials.pt")
    print(f"[f2l] saved {sum(len(r_['ok']) for r_ in table_rows)} rows, {saved} episodes to {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
