"""The point-cloud perception node for the physics sim: what pc_node.py sends from the cameras, from the
sim world's sheet instead (robot.arm=sim, robot.hand=sim, robot.sim.sheet.enabled=true).

    .venv_deploy/bin/python deploy/rigid2deform/perception/main.py perception.source=sim robot.sim.sheet.enabled=true [mode=pc_goal]
    .venv_deploy/bin/python deploy/rigid2deform/run.py robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true [mode=pc_goal] ...

robot.py holds the world (deploy/sim/robot_sim.py) and, with a sheet, publishes its state (sim_state:
every qpos, on robot.sim.state_port). This node builds the same world from the same config and, at each
new state, as training's point cloud (isaacsimenvs tasks/cloth perception/pointcloud.py):
  1. the sheet's points: a grid on each plate's mid-plane (robot.sim.sheet.cloud_spacing_m), moved with it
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
Every robot.sim.sheet.report_s: the fold angle (the hinge; 180 = folded over), hand-sheet contacts, the
nearest hand-sheet gap, how far the sheet slid.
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
    """The sheet's mid-plane samples in the world, and which of them the cameras see."""

    def __init__(self, cfg) -> None:
        import mujoco
        from deploy.sim.robot_sim import build_world

        self._mj = mujoco
        sc = cfg.robot.sim
        self.model, _ = build_world(sc, sc.table)
        self.data = mujoco.MjData(self.model)
        m = self.model
        spacing = float(sc.sheet.cloud_spacing_m)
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
        self.sheet_geom_ids = {m.geom("sheet/stationary").id, m.geom("sheet/moving").id}
        bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("hand/")]
        self.hand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g]}
        self.start_xy = None

    def contact_text(self) -> str:
        """Hand-sheet contacts now (MuJoCo's: within the sheet's margin), the nearest hand geom's gap to the
        sheet's surface, and how far the stationary plate has slid from its start."""
        m, d = self.model, self.data
        self._mj.mj_collision(m, d)
        n, gap = 0, np.inf
        for c in d.contact[:d.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            if pair & self.sheet_geom_ids and pair & self.hand_geoms:
                n += 1
        fromto = np.zeros(6)
        for g in self.hand_geoms:
            for s in self.sheet_geom_ids:
                gap = min(gap, self._mj.mj_geomDistance(m, d, g, s, 0.2, fromto))
        xy = d.xpos[m.body("sheet/stationary").id][:2].copy()
        if self.start_xy is None:
            self.start_xy = xy
        slid = 1000 * np.linalg.norm(xy - self.start_xy)
        return f"hand-sheet contacts {n}, nearest hand-sheet gap {1000 * gap:5.1f} mm, sheet slid {slid:4.1f} mm"

    def set_state(self, qpos) -> None:
        self.data.qpos[:] = qpos
        self._mj.mj_kinematics(self.model, self.data)

    def fold_deg(self) -> float:
        return float(np.degrees(self.data.qpos[self.hinge]))

    def points(self) -> np.ndarray:
        """(N, 3) every sample now, world (= robot base) frame."""
        d = self.data
        rot = d.geom_xmat[self.geom].reshape(-1, 3, 3)
        return d.geom_xpos[self.geom] + np.einsum("nij,nj->ni", rot, self.local)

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
    return {"goal_xyz": pts[pick], "goal_corners": np.array([c[0], c[1], (c[1] + c[2]) / 2, (c[0] + c[3]) / 2])}, \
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
    pub = open_publisher(cfg.bus[CLOUD_PORT])
    hz, noise, drop = float(cfg.perception.pointcloud.rate_hz), float(sc.depth_noise_m), float(sc.drop_frac)
    print(f"[pc_sim_node] the sim sheet ({len(sheet.local)} points) seen from {list(cameras)}; waiting for robot.py's "
          f"sim_state on port {cfg.robot.sim.state_port} (run.py robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true)",
          flush=True)
    fields, seq, last, said = None, 0, None, 0.0
    try:
        while True:
            state = recv_latest(sub)
            if state is None or state["seq"] == last:
                time.sleep(0.002)
                continue
            last = state["seq"]
            t = time.time()
            sheet.set_state(np.asarray(state["qpos"], float))
            pts = sheet.points()
            if fields is None:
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
            send_cloud(pub, seq, t, xyz, cams=src, depth="sim", t_cams=[t] * len(cameras), cameras=list(cameras),
                       manipuland_only=True, **fields)
            seq += 1
            if t - said >= float(sc.report_s):
                print(f"[pc_sim_node] sim t {state['t']:6.1f} s: fold {sheet.fold_deg():6.1f} deg, {sheet.contact_text()}, "
                      f"{int(seen.sum())} of {len(pts)} points seen", flush=True)
                said = t
            time.sleep(max(0.0, 1.0 / hz - (time.time() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        pub.close(linger=0)
        sub.close(linger=0)


if __name__ == "__main__":
    main()
