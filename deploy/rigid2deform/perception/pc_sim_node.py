"""The point-cloud perception node for the physics sim: what pc_node.py sends from the cameras, from the
sim world's sheet instead (robot.arm=sim, robot.hand=sim, robot.sim.sheet.enabled=true).

    .venv_deploy/bin/python deploy/rigid2deform/perception/main.py perception.source=sim robot.sim.sheet.enabled=true [mode=pc_goal]
    .venv_deploy/bin/python deploy/rigid2deform/run.py robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true [mode=pc_goal] ...

robot.py holds the world (deploy/sim/robot_sim.py) and, with a sheet, publishes its state (sim_state:
every qpos, on robot.sim.state_port). This node builds the same world from the same config and, at each
new state, as training's point cloud (isaacsimenvs tasks/cloth perception/pointcloud.py):
  1. the sheet's points: a grid on each plate's mid-plane (robot.sim.sheet.cloud_spacing_m), moved with it;
     the cloth (kind=cloth): its vertex grid filled in bilinearly to that spacing
  2. what the cameras see: from each camera of perception.pointcloud.cameras (where its extrinsics file
     puts the real one), a ray to each point; hidden if something else is more than 2 cm nearer (the hand
     and the arm hide the sheet). Robot points are never sent (manipuland_only)
  3. depth noise along the ray (robot.sim.sheet.depth_noise_m), a share dropped (drop_frac), training's
     box (pc_obs), at most pc_obs.N_POINTS at random
and, in every message, what the mode needs, from the sheet as it lies at the first state (as pc_ref_goal.py
takes it from the flat cloth at the start):
  label: ref_xyz (N_REF of its points), ref_moving (on sheet/moving), ref_corners
  goal:  goal_xyz: N_REF points of the stationary plate (the moving one folded over lands there, in its
         plane: training's goal), goal_corners (that plate's: S far A, S far B, fold line B, fold line A)
Every robot.sim.sheet.report_s: the fold angle (the hinge, or between the cloth's halves; 180 = folded over),
how far the moving half's corners are from their fold targets, hand-sheet contacts, (plates) the nearest
hand-sheet gap, how far the sheet slid.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))    # repo root, for deploy.*
from deploy.rigid2deform.mode import cloud_mode, resolve                     # noqa: E402
from deploy.rigid2deform.pc_obs import BOX_HI_BASE, BOX_LO_BASE, N_POINTS, N_REF, config_cameras   # noqa: E402
from deploy.utils.config import load_config, repo_path                       # noqa: E402
from deploy.utils.link import CLOUD_PORT, open_publisher, open_subscriber, recv_latest, send_cloud   # noqa: E402

CONFIG = HERE.parent / "config.yaml"
STATE_TOPIC = "sim_state"
HIDDEN_M = 0.02          # training: hidden if another surface is this much nearer the camera


class SheetCloud:
    """The sheet's mid-plane samples in the world, and which of them the cameras see. kind plates: a grid
    on each plate, moved with it; kind cloth: the flex's vertex grid, filled in bilinearly to the same
    spacing (its triangles' surface, near enough)."""

    def __init__(self, cfg) -> None:
        import mujoco
        from deploy.sim.robot_sim import build_world, cloth_layout

        self._mj = mujoco
        sc = cfg.robot.sim
        self.kind = sc.sheet.kind
        self.model, _ = build_world(sc, sc.table)
        self.data = mujoco.MjData(self.model)
        m = self.model
        spacing = float(sc.sheet.cloud_spacing_m)
        bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("hand/")]
        self.hand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g]}
        self.start_xy = None
        if self.kind == "plates":
            geoms, local, moving = [], [], []
            for name in ("sheet/stationary", "sheet/moving"):
                g = m.geom(name).id
                hx, hy = m.geom_size[g][:2]
                nx, ny = (max(int(np.ceil(2 * h / spacing)), 1) for h in (hx, hy))
                gx, gy = np.meshgrid((np.arange(nx) + 0.5) / nx * 2 * hx - hx, (np.arange(ny) + 0.5) / ny * 2 * hy - hy,
                                     indexing="ij")
                local.append(np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)])
                geoms.append(np.full(gx.size, g))
                moving.append(np.full(gx.size, name == "sheet/moving"))
            self.geom, self.local, self.moving = np.concatenate(geoms), np.concatenate(local), np.concatenate(moving)
            self.hinge = m.jnt_qposadr[m.joint("sheet/hinge").id]
            self.sheet_geom_ids, self.flex = {m.geom("sheet/stationary").id, m.geom("sheet/moving").id}, -1
            # the moving plate's corners (its body frame; the hinge on its y axis) and their fold targets (the
            # stationary body frame: mirrored across the hinge), training's keypoints
            hx, hy = m.geom_size[m.geom("sheet/moving").id][:2]
            x0 = m.geom_pos[m.geom("sheet/moving").id][0]
            self.kp_moving = np.array([[x0 + sx * hx, sy * hy, 0.0] for sx in (-1, 1) for sy in (-1, 1)])
            self.kp_target = self.kp_moving * [-1.0, 1.0, 1.0]
            self.size = 4 * hx                           # across the fold
            self.b_st, self.b_mv = m.body("sheet/stationary").id, m.body("sheet/moving").id
            return
        if self.kind in ("beanie", "washcloth"):
            c = cloth_layout(m)
            vol_cfg = sc.sheet[self.kind]
            scan = np.load(repo_path(vol_cfg.scan))
            pts = np.asarray(scan["pts"], dtype=float)
            faces = np.asarray(scan["faces"], dtype=int)
            idx = np.asarray(scan["idx"], dtype=int)            # (nx, ny, 2)
            nx, ny = int(idx.shape[0]), int(idx.shape[1])
            self.grid = c.vert_body[idx[:, :, 1]]               # top surface grid for fold_deg / keypoints
            self.size = float(scan["L"])
            # Sample top + side boundary triangles (skip flat floor faces where all 3 verts are k=0)
            vis_faces = faces[~((faces % 2 == 0).all(axis=1))]
            cb_list, w_list, mv_list = [], [], []
            for a, b_, c_ in vis_faces:
                pa, pb, pc = pts[a], pts[b_], pts[c_]
                area = 0.5 * float(np.linalg.norm(np.cross(pb - pa, pc - pa)))
                nsub = max(2, int(np.ceil(np.sqrt(max(area, 1e-8)) / spacing)))
                tri_b = c.vert_body[[a, b_, c_]]
                for iu in range(nsub):
                    for iv in range(nsub - iu):
                        u = (iu + 1.0 / 3.0) / nsub
                        v = (iv + 1.0 / 3.0) / nsub
                        w = 1.0 - u - v
                        if w >= 0.0:
                            p_s = u * pa + v * pb + w * pc
                            cb_list.append(tri_b)
                            w_list.append([u, v, w])
                            mv_list.append(p_s[0] > 0.0)
            self.corner_bodies = np.asarray(cb_list, dtype=int)
            self.weights = np.asarray(w_list, dtype=float)
            self.moving = np.asarray(mv_list, dtype=bool)
            mid = (nx - 1) // 2
            st_idx = idx[:mid + 1, :, :].ravel()
            self.st_bodies = c.vert_body[st_idx]
            self.st_rest = pts[st_idx].copy()
            self.kp_bodies = np.array([self.grid[mid, 0], self.grid[mid, -1], self.grid[-1, 0], self.grid[-1, -1]])
            kp_idx = [int(idx[mid, 0, 1]), int(idx[mid, -1, 1]), int(idx[-1, 0, 1]), int(idx[-1, -1, 1])]
            self.kp_target = pts[kp_idx] * [-1.0, 1.0, 1.0]
            # When the moving half folds 180 deg onto the stationary half, its top face rests on top of the
            # stationary top profile at its landing y coordinate + 2*flex_radius contact separation
            stat_top = pts[idx[0, :, 1]]
            r_sep = 2.0 * float(vol_cfg.radius)
            self.kp_target[2, 2] = float(np.interp(self.kp_target[2, 1], stat_top[:, 1], stat_top[:, 2])) + r_sep
            self.kp_target[3, 2] = float(np.interp(self.kp_target[3, 1], stat_top[:, 1], stat_top[:, 2])) + r_sep
            self.all_bodies = c.vert_body
            self.flex, self.sheet_geom_ids = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet/cloth"), set()
            return
        # cloth: the vertices on their grid (i across the fold, j along it), from their rest x, y
        c = cloth_layout(m)
        nx, ny = (int(v) for v in sc.sheet.cloth.count)
        if nx % 2 == 0:
            raise SystemExit(f"[pc_sim_node] robot.sim.sheet.cloth.count={list(sc.sheet.cloth.count)}: an odd count "
                             "across the fold, so a column of vertices lies on the fold line")
        lo, hi = c.local.min(0), c.local.max(0)
        ij = np.rint((c.local - lo) / (hi - lo) * [nx - 1, ny - 1]).astype(int)
        self.grid = np.full((nx, ny), -1)
        self.grid[ij[:, 0], ij[:, 1]] = c.vert_body
        assert (self.grid >= 0).all(), "cloth vertices not on a grid"
        self.size = float(hi[0] - lo[0])
        # samples: (u, v) in grid units, cell-centred at about `spacing`; bilinear weights of 4 vertices
        nu, nv = (max(int(np.ceil(e / spacing)), 1) for e in (hi - lo))
        u, v = np.meshgrid((np.arange(nu) + 0.5) / nu * (nx - 1), (np.arange(nv) + 0.5) / nv * (ny - 1), indexing="ij")
        u, v = u.ravel(), v.ravel()
        i0, j0 = np.minimum(u.astype(int), nx - 2), np.minimum(v.astype(int), ny - 2)
        fu, fv = u - i0, v - j0
        self.corner_bodies = np.stack([self.grid[i0, j0], self.grid[i0 + 1, j0], self.grid[i0, j0 + 1],
                                       self.grid[i0 + 1, j0 + 1]], axis=1)
        self.weights = np.stack([(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv], axis=1)
        mid = (nx - 1) // 2                              # the fold line's column; + i: the half that folds over
        self.moving = u > mid
        self.st_bodies = self.grid[:mid + 1].ravel()     # the stationary half, its rest x, y about the sheet
        rest = {b: np.r_[c.local[k], 0.0] for k, b in enumerate(c.vert_body)}
        self.st_rest = np.array([rest[b] for b in self.st_bodies])
        # keypoints: the moving half's corners (outer and on the fold line); targets: mirrored across it
        self.kp_bodies = np.array([self.grid[mid, 0], self.grid[mid, -1], self.grid[-1, 0], self.grid[-1, -1]])
        self.kp_target = np.array([rest[b] for b in self.kp_bodies]) * [-1.0, 1.0, 1.0]
        self.all_bodies = c.vert_body
        self.flex, self.sheet_geom_ids = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet/cloth"), set()

    def _stationary_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """(R, c): the stationary half's rotation and centre (cloth: fitted to its vertices, Kabsch, as
        training's stationary_frame), so that rest x, y about the sheet -> world: R @ (p - rest centre) + c."""
        d = self.data
        if self.kind == "plates":
            return d.xmat[self.b_st].reshape(3, 3), d.xpos[self.b_st]
        cur, rest = d.xpos[self.st_bodies], self.st_rest
        cc, rc = cur.mean(0), rest.mean(0)
        u, _, vt = np.linalg.svd((cur - cc).T @ (rest - rc))
        r = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
        return r, cc - r @ rc

    def fold_score(self, pts: np.ndarray) -> tuple[float, float]:
        """Training's fold test (isaacsimenvs cloth mdp/fold.py, the half fold): the largest distance of the
        moving half's corners from their targets (m), and the footprint: the sheet's extent along the
        stationary half's x (across the fold) / its unfolded size. pts: the sheet's points (points())."""
        d = self.data
        r_s, c_s = self._stationary_frame()
        if self.kind == "plates":
            r_m, c_m = d.xmat[self.b_mv].reshape(3, 3), d.xpos[self.b_mv]
            kp = self.kp_moving @ r_m.T + c_m
        else:
            kp = d.xpos[self.kp_bodies]
        err = np.linalg.norm(kp - (self.kp_target @ r_s.T + c_s), axis=1).max()
        coord = pts @ r_s[:, 0]
        return float(err), float((coord.max() - coord.min()) / self.size)

    def contact_text(self) -> str:
        """Hand-sheet contacts now (MuJoCo's: within the sheet's margin), the nearest hand geom's gap to the
        sheet's surface (plates), and how far the stationary half has slid from its start."""
        m, d = self.model, self.data
        self._mj.mj_fwdPosition(m, d)                  # the flex's vertex positions too, then collisions
        n, gap = 0, np.inf
        for c in d.contact[:d.ncon]:
            geoms = {int(c.geom[0]), int(c.geom[1])}
            on_sheet = bool(geoms & self.sheet_geom_ids) or self.flex in (int(c.flex[0]), int(c.flex[1]))
            if on_sheet and geoms & self.hand_geoms:
                n += 1
        text = f"hand-sheet contacts {n}"
        if self.kind == "plates":
            fromto = np.zeros(6)
            for g in self.hand_geoms:
                for s in self.sheet_geom_ids:
                    gap = min(gap, self._mj.mj_geomDistance(m, d, g, s, 0.2, fromto))
            text += f", nearest hand-sheet gap {1000 * gap:5.1f} mm"
        xy = self._stationary_frame()[1][:2].copy()
        if self.start_xy is None:
            self.start_xy = xy
        return text + f", sheet slid {1000 * np.linalg.norm(xy - self.start_xy):4.1f} mm"

    def set_state(self, qpos) -> None:
        self.data.qpos[:] = qpos
        self._mj.mj_kinematics(self.model, self.data)

    def fold_deg(self) -> float:
        """The hinge (plates); the cloth's: the angle between the halves' normals (nan if unfolded flat ...)."""
        if self.kind == "plates":
            return float(np.degrees(self.data.qpos[self.hinge]))
        x = self.data.xpos
        def normal(i0, i1):
            a, b, c = x[self.grid[i0, 0]], x[self.grid[i1, 0]], x[self.grid[i0, -1]]
            n = np.cross(b - a, c - a)
            return n / np.linalg.norm(n)
        mid = (self.grid.shape[0] - 1) // 2
        n_s, n_m = normal(0, mid), normal(mid, -1)
        return float(np.degrees(np.arccos(np.clip(n_s @ n_m, -1.0, 1.0))))

    def points(self) -> np.ndarray:
        """(N, 3) every sample now, world (= robot base) frame."""
        d = self.data
        if self.kind == "plates":
            rot = d.geom_xmat[self.geom].reshape(-1, 3, 3)
            return d.geom_xpos[self.geom] + np.einsum("nij,nj->ni", rot, self.local)
        return np.einsum("nk,nki->ni", self.weights, d.xpos[self.corner_bodies])

    def seen_from(self, origin: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """(N,) the points a camera at `origin` sees: nothing more than HIDDEN_M nearer along the ray."""
        vec = pts - origin
        dist = np.linalg.norm(vec, axis=1)
        dirs = np.ascontiguousarray(vec / dist[:, None]).ravel()
        n = len(pts)
        geomid, hit = np.zeros(n, np.int32), np.zeros(n)
        self._mj.mj_multiRay(self.model, self.data, origin.astype(float), dirs, None, True, -1, geomid, hit, None, n,
                             float(dist.max()) + 1.0)
        return (geomid < 0) | (hit > dist - HIDDEN_M)


def taken_fields(mode: str, pts: np.ndarray, sheet: SheetCloud, rng: np.random.Generator) -> tuple[dict, str]:
    """The reference / goal from the sheet as it lies now (the start)."""
    c = corners(pts, sheet)
    if mode == "label":
        pick = rng.choice(len(pts), min(N_REF, len(pts)), replace=False)
        return {"ref_xyz": pts[pick], "ref_moving": sheet.moving[pick].tolist(), "ref_corners": c}, \
            f"reference {len(pick)} ({int(sheet.moving[pick].sum())} moving)"
    idx = np.flatnonzero(~sheet.moving)
    pick = rng.choice(idx, min(N_REF, len(idx)), replace=False)
    goal_xyz = pts[pick].copy()
    if sheet.kind in ("beanie", "washcloth"):
        # Match real-world pc_ref_goal.py: goal is a flat horizontal stationary-half plane on the table
        # (training's goal_fixed representation); live cloud stays the exact 3D scanned surface
        goal_xyz[:, 2] = float(pts[:, 2].min())
    return {"goal_xyz": goal_xyz, "goal_corners": np.array([c[0], c[1], (c[1] + c[2]) / 2, (c[0] + c[3]) / 2])}, \
        f"goal {len(pick)} (the folded sheet: the stationary plate)"


def corners(pts: np.ndarray, sheet: SheetCloud) -> np.ndarray:
    """(4, 3) the flat sheet's corners: S far A, S far B, M far B, M far A (u: stationary -> moving centre;
    v: along the fold line, A at -v)."""
    s, mv = pts[~sheet.moving].mean(0), pts[sheet.moving].mean(0)
    u = (mv - s) / np.linalg.norm(mv - s)
    v = np.cross([0.0, 0.0, 1.0], u)
    c = pts.mean(0)
    a, b = (pts - c) @ u, (pts - c) @ v
    return np.array([c + a.min() * u + b.min() * v, c + a.min() * u + b.max() * v,
                     c + a.max() * u + b.max() * v, c + a.max() * u + b.min() * v])


def main() -> None:
    cfg = load_config(path=CONFIG)
    mode = cloud_mode(resolve(cfg))
    if mode is None:
        raise SystemExit(f"[pc_sim_node] mode={cfg.mode} is not a point-cloud mode (pc_label | pc_goal)")
    if not cfg.robot.sim.sheet.enabled:
        raise SystemExit("[pc_sim_node] robot.sim.sheet.enabled=false: the sim world has no sheet to see "
                         "(give robot.sim.sheet.enabled=true here and to run.py)")
    sc = cfg.robot.sim.sheet
    cameras = config_cameras(cfg)
    origins = [np.asarray(json.load(open(repo_path(cfg.perception.pointcloud.extrinsics[n])))["T_base_cam"])[:3, 3]
               for n in cameras]
    sheet = SheetCloud(cfg)
    rng = np.random.default_rng(int(sc.seed))
    sub = open_subscriber(cfg.bus.host, int(cfg.robot.sim.state_port), STATE_TOPIC)
    ctrl_port = cfg.robot.sim.get("control_port")
    sub_ctrl = open_subscriber(cfg.bus.host, int(ctrl_port), "sim_control", latest_only=False) if ctrl_port else None
    pub = open_publisher(cfg.bus[CLOUD_PORT])
    hz, noise, drop = float(cfg.perception.pointcloud.rate_hz), float(sc.depth_noise_m), float(sc.drop_frac)
    print(f"[pc_sim_node] the sim sheet ({sheet.kind}, {len(sheet.moving)} points) seen from {list(cameras)}; waiting for robot.py's "
          f"sim_state on port {cfg.robot.sim.state_port} (run.py robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true)",
          flush=True)
    fields, seq, last, said = None, 0, None, 0.0
    flex_cfg = sc[sc.kind] if sc.kind in ("cloth", "beanie", "washcloth") else None
    tol = float(flex_cfg.get("success_tolerance_m") if flex_cfg is not None and flex_cfg.get("success_tolerance_m") is not None
                else sc.success_tolerance_m)
    max_footprint = float(sc.max_folded_footprint)
    folded_at, episode = None, 0
    try:
        while True:
            while sub_ctrl is not None and (ctrl := recv_latest(sub_ctrl)) is not None:
                if ctrl.get("action") == "perception":
                    if "depth_noise_m" in ctrl:
                        noise = max(0.0, float(ctrl["depth_noise_m"]))
                    if "drop_frac" in ctrl:
                        drop = float(np.clip(ctrl["drop_frac"], 0.0, 0.95))
            state = recv_latest(sub)
            if state is None or state["seq"] == last:
                time.sleep(0.002)
                continue
            last = state["seq"]
            t = time.time()
            sheet.set_state(np.asarray(state["qpos"], float))
            pts = sheet.points()
            if state.get("episode", 0) != episode:       # robot.py's sim_reset: a new sheet pose, a new goal
                episode, fields, folded_at, sheet.start_xy = state["episode"], None, None, None
            if fields is None:
                pose = state.get("sheet_pose")
                x, y, yaw = (np.nan,) * 3 if pose is None else (float(v) for v in pose)
                print(f"[pc_sim_node] episode {episode}: the sheet at x {x:+.3f}, y {y:+.3f}, fold direction "
                      f"{yaw:+.0f} deg", flush=True)
                fields, what = taken_fields(mode, pts, sheet, rng)
                print(f"[pc_sim_node] taken from the sheet at the start: {what}; point_cloud on port "
                      f"{cfg.bus[CLOUD_PORT]} at <= {hz:g} Hz", flush=True)
            cams = np.zeros(len(pts), np.uint8)
            for i, origin in enumerate(origins):
                cams[sheet.seen_from(origin, pts)] |= 1 << i
            seen = cams > 0
            xyz, src = pts[seen], cams[seen]
            if noise > 0 and len(xyz):                   # along the ray from the (first) camera that sees it
                o = np.where((src & 1)[:, None] > 0, origins[0], origins[-1])
                xyz = xyz + (xyz - o) / np.linalg.norm(xyz - o, axis=1, keepdims=True) * rng.normal(0.0, noise, (len(xyz), 1))
            keep = (xyz >= BOX_LO_BASE).all(-1) & (xyz <= BOX_HI_BASE).all(-1) & (rng.random(len(xyz)) >= drop)
            xyz, src = xyz[keep], src[keep]
            if len(xyz) > N_POINTS:
                pick = rng.choice(len(xyz), N_POINTS, replace=False)
                xyz, src = xyz[pick], src[pick]
            err, footprint = sheet.fold_score(pts)       # training's success test, on the sheet's true pose
            if folded_at is None and err < tol and footprint <= max_footprint:
                folded_at = float(state["t"])
                print(f"[pc_sim_node] sim t {folded_at:6.1f} s: FOLDED (training's test: corners within "
                      f"{100 * err:.1f} cm of the targets, footprint {footprint:.2f})", flush=True)
            send_cloud(pub, seq, t, xyz, cams=src, depth="sim", t_cams=[t] * len(cameras), cameras=list(cameras),
                       manipuland_only=True, sim_fold_error=err, sim_footprint=footprint,
                       sim_folded=folded_at is not None, sim_episode=episode, **fields)
            seq += 1
            if t - said >= float(sc.report_s):
                print(f"[pc_sim_node] sim t {state['t']:6.1f} s: fold {sheet.fold_deg():6.1f} deg (corners "
                      f"{100 * err:4.1f} cm off), {sheet.contact_text()}, "
                      f"{int(seen.sum())} of {len(pts)} points seen", flush=True)
                said = t
            time.sleep(max(0.0, 1.0 / hz - (time.time() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        pub.close(linger=0)
        sub.close(linger=0)
        if sub_ctrl is not None:
            sub_ctrl.close(linger=0)


if __name__ == "__main__":
    main()
