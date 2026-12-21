"""The move home, planned around the table: a straight joint-space line if that is clear, else RRT-Connect
in the arm's 7 joints, then shortcut. A plan is only made if the whole path keeps the robot clear of the scene.

The scene (env frame, as the spec's): each of the spec's table boxes (table_boxes: the real lab table's
1.5 x 1.0 m slab, bare top z 0.291, and the black foam pad on it, top z 0.327) as a column, everything
inside its x-y extent from its top down; and the floor the robot stands on, z < robot.home_floor_z_env. Robot geometry: points
sampled on the URDF's collision meshes, link3 on (base_link, link1, link2 stand at the base mount).
Not modelled: the object, the cameras and their mounts, self-collision.

Clearance needed along the whole path: robot.home_margin_m, or, when the robot already starts closer than
that (fingers at the table after a run), 3 mm less than where it starts: it may never get closer to the
table than it already is. Opening the hand where it is (after a run) needs only robot.home_hand_open_margin_m
(the fingers straighten toward the table; they are slow and current-limited). A start already 1 cm or more
inside the model is refused (the scene is off).

Shortest: the straight joint-space line home whenever it is clear (the old move home, and the shortest
path); only if it is blocked a detour: RRT-Connect, shortcut, repeated for robot.home_plan_improve_s after
the first one is found, the shortest kept (shortest of those found, not a proven optimum).

The path: hand_first (after a run) the hand first lifts robot.home_lift_m straight up, still closed (so the
fingers do not open into the table), opens there, then the arm moves (hand open);
else (before a run) the arm moves with the hand as it is, then the hand goes home. Every segment is a
straight line in all 27 joints, timed by one jerk-limited profile per segment, so the robot follows exactly
the line that was checked: the arm at robot.move_speed (acceleration 2x, jerk 10x), the hand at
robot.hand_move_speed.

    plan = await plan_in_subprocess(request)      # robot.py: never in its own process (the torque loop)
    timed = TimedPath(plan["waypoints"], v_arm, v_hand); timed.at(t)

    .venv_deploy/bin/python -m deploy.utils.home_plan --q '[27 angles]' [--hand_first]   # try it offline
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

ARM, HAND = slice(0, 7), slice(7, 27)
REPO = Path(__file__).resolve().parents[2]
MESH_DIR = REPO / "assets" / "flexiv_wuji"
ARM_LINKS = [f"link{i}" for i in range(1, 8)]
SKIP = {"base_link", "link1", "link2"}       # at the base mount, below the table top always
N_ARM_PTS, N_HAND_PTS = 400, 40               # surface points per link
REACH_M = 1.3                                 # no robot point is further than this from any arm joint axis
EDGE_RES_M = 0.01                             # an edge is checked so that no point moves more than this between checks
START_SLACK_M = 0.003                         # starting inside the margin: may come this much closer, no more
START_INSIDE_MAX_M = 0.01                     # starting further inside the model than this: refuse


# ------------------------------------------------------------------------------------------ scene

def scene_from(rc, spec) -> dict:
    """The obstacles and margin, from the spec's table boxes and robot.home_* (with defaults).
    boxes: [xmin, xmax, ymin, ymax, ztop] per table box (a column: from its top all the way down)."""
    from .spec import table_boxes
    boxes = [[float(c[0] - s[0] / 2), float(c[0] + s[0] / 2), float(c[1] - s[1] / 2), float(c[1] + s[1] / 2),
              float(c[2] + s[2] / 2)] for c, s in table_boxes(spec)]
    return {"boxes": boxes,
            "floor_z": float(rc.get("home_floor_z_env", 0.0)),
            "margin": float(rc.get("home_margin_m", 0.03)),
            "hand_open_margin": float(rc.get("home_hand_open_margin_m", 0.01)),
            "lift": float(rc.get("home_lift_m", 0.03))}


def clearance(p: np.ndarray, scene: dict) -> np.ndarray:
    """Signed distance (m) of points p (..., 3) to the scene: < 0 inside a table box's column or the floor."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    out = z - scene["floor_z"]
    for xmin, xmax, ymin, ymax, ztop in scene["boxes"]:
        dx, dy, dz = np.maximum(xmin - x, x - xmax), np.maximum(ymin - y, y - ymax), z - ztop
        outside = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2 + np.maximum(dz, 0) ** 2)
        inside = np.maximum(np.maximum(dx, dy), dz)          # <= 0 inside: minus the depth to the nearest face
        out = np.minimum(out, np.where((dx > 0) | (dy > 0) | (dz > 0), outside, inside))
    return out


# ------------------------------------------------------------------------------------------ robot

def _rot(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(B, 3, 3) rotations about one unit axis by B angles (Rodrigues)."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class RobotPoints:
    """The robot as points on its collision meshes. Arm forward kinematics batched by hand (numpy);
    the hand's points in link7's frame for a given hand pose (yourdfpy), cached."""

    def __init__(self, spec: dict):
        import trimesh
        import yourdfpy
        self.urdf = yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_scene_graph=True,
                                       build_collision_scene_graph=False, load_meshes=False)
        names = list(spec["joint_names"])
        self.order = [names.index(j) for j in self.urdf.actuated_joint_names]   # urdf cfg <- spec q
        self.root = np.eye(4)
        w, x, y, z = spec["robot_root_quat_wxyz"]
        self.root[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        self.root[:3, 3] = spec["robot_root_pos_env"]
        by_child = {j.child: j for j in self.urdf.joint_map.values()}
        self.chain = []                               # (origin 4x4, axis) of joint1..joint7
        for link in ARM_LINKS:
            j = by_child[link]
            if j.type != "revolute":
                raise ValueError(f"{j.name}: expected revolute")
            self.chain.append((np.asarray(j.origin if j.origin is not None else np.eye(4)), np.asarray(j.axis, float)))
        rng = np.random.default_rng(0)
        self.local = {}                               # link -> (n, 4) homogeneous points in its own frame
        for name, link in self.urdf.link_map.items():
            if name in SKIP:
                continue
            acc = []
            for geo in (link.collisions or link.visuals):
                g = geo.geometry
                if g.mesh is None:
                    continue
                m = trimesh.load(MESH_DIR / g.mesh.filename, force="mesh")
                if g.mesh.scale is not None:
                    m.apply_scale(np.asarray(g.mesh.scale))
                n = N_ARM_PTS if name in ARM_LINKS else N_HAND_PTS
                pts, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 30)))
                pts = np.r_[pts, m.vertices[np.linspace(0, len(m.vertices) - 1, min(n, len(m.vertices))).astype(int)]]
                T = geo.origin if geo.origin is not None else np.eye(4)
                acc.append(np.c_[pts, np.ones(len(pts))] @ T.T)
            if acc:
                self.local[name] = np.concatenate(acc)
        self.arm_links = [l for l in ARM_LINKS if l in self.local]
        self.hand_links = [l for l in self.local if l not in ARM_LINKS]
        self._hand_cache = {}
        self._cfg = np.zeros(len(self.order))

    def _hand_in_link7(self, q_hand: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """(n, 4) the hand's points (everything past link7) in link7's frame, and each point's link."""
        key = tuple(np.round(q_hand, 5))
        if key not in self._hand_cache:
            if len(self._hand_cache) > 64:
                self._hand_cache.clear()
            q = np.zeros(27)
            q[HAND] = q_hand
            self.urdf.update_cfg(q[self.order])
            T7 = np.linalg.inv(self.urdf.get_transform("link7", self.urdf.base_link))
            pts, who = [], []
            for name in self.hand_links:
                T = T7 @ self.urdf.get_transform(name, self.urdf.base_link)
                pts.append(self.local[name] @ T.T)
                who += [name] * len(self.local[name])
            self._hand_cache[key] = (np.concatenate(pts), who)
        return self._hand_cache[key]

    def link_frames(self, q_arm: np.ndarray) -> np.ndarray:
        """(B, 7, 4, 4) env-frame transforms of link1..link7 for B arm poses (B, 7)."""
        q_arm = np.atleast_2d(q_arm)
        B = len(q_arm)
        T = np.broadcast_to(self.root, (B, 4, 4)).copy()
        out = np.empty((B, 7, 4, 4))
        for i, (origin, axis) in enumerate(self.chain):
            R = np.zeros((B, 4, 4))
            R[:, :3, :3] = _rot(axis, q_arm[:, i])
            R[:, 3, 3] = 1.0
            T = T @ origin @ R
            out[:, i] = T
        return out

    def clearance(self, q: np.ndarray, scene: dict) -> tuple[np.ndarray, list[str]]:
        """Clearance (B,) of B poses (B, 27) that share one hand pose (q[0]'s), and the closest link of each."""
        q = np.atleast_2d(q)
        frames = self.link_frames(q[:, ARM])
        hand_pts, hand_who = self._hand_in_link7(q[0, HAND])
        best = np.full(len(q), np.inf)
        link = [""] * len(q)
        for i, name in enumerate(ARM_LINKS):
            if name in self.local:
                c = clearance(np.einsum("bij,nj->bni", frames[:, i, :3], self.local[name]), scene).min(axis=1)
                for b in np.flatnonzero(c < best):
                    link[b] = name
                best = np.minimum(best, c)
        c = clearance(np.einsum("bij,nj->bni", frames[:, 6, :3], hand_pts), scene)
        k = c.argmin(axis=1)
        cm = c[np.arange(len(q)), k]
        for b in np.flatnonzero(cm < best):
            link[b] = hand_who[k[b]]
        return np.minimum(best, cm), link

    def wrist(self, q: np.ndarray) -> np.ndarray:
        """(B, 3) env position of the hand's wrist (l_/r_wrist, else link7) for poses (B, 27)."""
        q = np.atleast_2d(q)
        frames = self.link_frames(q[:, ARM])[:, 6]
        name = next((l for l in self.hand_links if l.endswith("_wrist")), None)
        off = np.r_[0.0, 0.0, 0.0, 1.0]
        if name is not None:
            self.urdf.update_cfg(np.zeros(len(self.order)))
            off = np.linalg.inv(self.urdf.get_transform("link7", self.urdf.base_link)) \
                @ self.urdf.get_transform(name, self.urdf.base_link) @ off
        return (frames @ off)[:, :3]


def lift_path(robot: RobotPoints, q_arm: np.ndarray, dz: float, lower, upper, step: float = 0.005) -> list | None:
    """Arm poses every `step` of the way up a straight vertical lift of dz (orientation kept), start
    excluded: the joint-space lines between them stay within ~0.1 mm of the vertical line. None if any
    is out of reach."""
    out, q = [], np.asarray(q_arm, float)
    n = max(1, int(np.ceil(dz / step)))
    for k in range(1, n + 1):
        q = lift_ik(robot, q, dz / n, lower, upper)
        if q is None:
            return None
        out.append(q)
    return out


def lift_ik(robot: RobotPoints, q_arm: np.ndarray, dz: float, lower, upper, iters: int = 100) -> np.ndarray | None:
    """Arm pose that moves link7 (and so the whole hand) dz straight up in the env frame, keeping its
    orientation: damped least squares from q_arm on a numeric Jacobian. None if not reached within
    0.5 mm / 0.2 deg, or outside lower / upper."""
    T0 = robot.link_frames(q_arm)[0, 6]
    target_p, R_t = T0[:3, 3] + np.array([0.0, 0.0, dz]), T0[:3, :3]

    def error(q):
        T = robot.link_frames(q)[0, 6]
        dR = R_t @ T[:3, :3].T                       # rotation still to do, as an axis-angle vector
        w = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        return np.r_[target_p - T[:3, 3], w]

    q = np.asarray(q_arm, float).copy()
    for _ in range(iters):
        e = error(q)
        if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < np.radians(0.2):
            break
        J = np.empty((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-6
            J[:, j] = (e - error(q + dq)) / 1e-6
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    e = error(q)
    if np.linalg.norm(e[:3]) > 5e-4 or np.linalg.norm(e[3:]) > np.radians(0.2):
        return None
    if np.any(q < lower) or np.any(q > upper):
        return None
    return q


# ------------------------------------------------------------------------------------------ planning

class Planner:
    def __init__(self, robot: RobotPoints, scene: dict, lower: np.ndarray, upper: np.ndarray):
        self.robot, self.scene = robot, scene
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.threshold = scene["margin"]
        self.checks = 0
        self.worst = (np.inf, "")                    # the lowest clearance on the returned path

    def _clear(self, qs: np.ndarray) -> np.ndarray:
        self.checks += len(qs)
        c, _ = self.robot.clearance(qs, self.scene)
        return c >= self.threshold

    def _line(self, a: np.ndarray, b: np.ndarray, hand_moves: bool = False) -> np.ndarray:
        """Poses along a -> b, close enough that no robot point moves more than EDGE_RES_M between them."""
        n = int(np.ceil(REACH_M * np.abs(b[ARM] - a[ARM]).sum() / EDGE_RES_M))
        if hand_moves:
            n = max(n, int(np.ceil(np.abs(b[HAND] - a[HAND]).max() / np.radians(3.0))))
        s = np.linspace(0.0, 1.0, max(n, 1) + 1)
        return a + s[:, None] * (b - a)

    def edge_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        """The arm moving a -> b (one hand pose) keeps the clearance. Checked in chunks, middle first."""
        qs = self._line(a, b)
        idx = np.argsort(np.abs(np.linspace(-1, 1, len(qs))), kind="stable")   # the middle first: fails sooner
        for chunk in np.array_split(qs[idx], max(1, len(qs) // 64)):
            if not self._clear(chunk).all():
                return False
        return True

    def hand_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        """The hand moving a -> b at a fixed arm pose (the hand's points change: one pose at a time)."""
        return all(self._clear(q[None])[0] for q in self._line(a, b, hand_moves=True))

    def rrt_connect(self, start: np.ndarray, goal: np.ndarray, hand: np.ndarray, rng, deadline: float,
                    step: float = 0.25) -> list[np.ndarray] | None:
        """Arm path start -> goal (7-vectors), hand fixed, or None by the deadline."""
        def full(qa):
            return np.r_[qa, hand]

        trees = [([start], [-1]), ([goal], [-1])]

        def nearest(tree, q):
            return int(np.argmin(np.linalg.norm(np.asarray(tree[0]) - q, axis=1)))

        def extend(tree, q):
            """One step from tree's nearest node toward q: 'reached' | 'advanced' | 'trapped'."""
            i = nearest(tree, q)
            near = tree[0][i]
            d = q - near
            dist = np.linalg.norm(d)
            new = q if dist <= step else near + d * (step / dist)
            if not self.edge_free(full(near), full(new)):
                return "trapped", None
            tree[0].append(new)
            tree[1].append(i)
            return ("reached" if dist <= step else "advanced"), len(tree[0]) - 1

        def branch(tree, i):
            out = []
            while i != -1:
                out.append(tree[0][i])
                i = tree[1][i]
            return out

        a, b = 0, 1
        while time.time() < deadline:
            q_rand = rng.uniform(self.lower, self.upper)
            status, ia = extend(trees[a], q_rand)
            if status != "trapped":
                q_new = trees[a][0][ia]
                while True:                          # connect: the other tree straight toward q_new
                    status_b, ib = extend(trees[b], q_new)
                    if status_b != "advanced":
                        break
                if status_b == "reached":
                    pa, pb = branch(trees[a], ia), branch(trees[b], ib)
                    path = pa[::-1] + pb[1:] if a == 0 else pb[::-1] + pa[1:]
                    return path
            a, b = b, a
        return None

    def shortcut(self, path: list[np.ndarray], hand: np.ndarray, rng, deadline: float) -> list[np.ndarray]:
        """Drop waypoints where a straight line between two farther ones is clear."""
        def full(qa):
            return np.r_[qa, hand]
        path = list(path)
        i = 0
        while i < len(path) - 2 and time.time() < deadline:      # greedy: from each, the farthest reachable
            for j in range(len(path) - 1, i + 1, -1):
                if self.edge_free(full(path[i]), full(path[j])):
                    path = path[:i + 1] + path[j:]
                    break
            i += 1
        for _ in range(300):                                       # then random pairs, cut mid-segment
            if len(path) < 3 or time.time() > deadline:
                break
            i, j = sorted(rng.choice(len(path) - 1, 2, replace=False))
            if j - i < 1:
                continue
            si, sj = rng.uniform(), rng.uniform()
            qi = path[i] + si * (path[i + 1] - path[i])
            qj = path[j] + sj * (path[j + 1] - path[j])
            if self.edge_free(full(qi), full(qj)):
                path = path[:i + 1] + [qi, qj] + path[j + 1:]
        return path


def path_length(path) -> float:
    """Joint-space length (rad) of a path of arm poses."""
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


def plan_home(robot: RobotPoints, scene: dict, q_start, q_home, lower, upper, hand_first: bool,
              seed: int = 0, budget_s: float = 20.0, improve_s: float = 8.0) -> dict:
    """The home move from q_start (27). Returns a JSON-able dict: ok, why, waypoints (27-vectors, start
    first), threshold, min_clearance and its link, and how it was found."""
    t0 = time.time()
    q0, home = np.asarray(q_start, float), np.asarray(q_home, float)
    pl = Planner(robot, scene, lower, upper)
    c0, link0 = robot.clearance(q0[None], scene)
    c0, link0 = float(c0[0]), link0[0]
    result = {"ok": False, "hand_first": hand_first, "start_clearance": c0, "start_link": link0,
              "margin": scene["margin"], "scene": scene}
    if c0 < -START_INSIDE_MAX_M:
        result["why"] = (f"the robot already starts {100 * -c0:.1f} cm inside the table / floor model ({link0}): "
                         "the scene or the calibration is off")
        return result
    pl.threshold = min(scene["margin"], c0 - START_SLACK_M)
    result["threshold"] = pl.threshold
    hand_now = q0[HAND]
    # the parts that are fixed: hand_first, the hand lifts (closed), then opens there; else the hand goes
    # home at the end
    if hand_first:
        # lift straight up (hand closed), as little as lets the hand open clear of the table: the first of
        # robot.home_lift_m, then 5 and 8 cm
        lift0 = float(scene.get("lift", 0.0))
        lifts = [lift0] + [l for l in (0.05, 0.08) if l > lift0] if lift0 > 0 else [0.0]
        why, chosen = None, None
        for lift in lifts:
            pl.threshold = min(scene["margin"], c0 - START_SLACK_M)
            path = [] if lift == 0 else lift_path(robot, q0[ARM], lift, lower, upper)
            if path is None:
                why = f"cannot lift the hand {100 * lift:.0f} cm straight up from here (reach / joint limits)"
                continue
            lifted = [np.r_[qa, q0[HAND]] for qa in path]
            if not all(pl.edge_free(a, b) for a, b in zip([q0] + lifted[:-1], lifted)):
                why = f"lifting the hand {100 * lift:.0f} cm would come closer to the table / floor"
                continue
            q_lift = lifted[-1] if lifted else q0
            c_lift, _ = robot.clearance(q_lift[None], scene)
            q_open = np.r_[q_lift[ARM], home[HAND]]
            pl.threshold = min(scene.get("hand_open_margin", scene["margin"]), float(c_lift[0]) - START_SLACK_M)
            if not pl.hand_free(q_lift, q_open):
                why = (f"opening the hand after a {100 * lift:.0f} cm lift would come within "
                       f"{100 * pl.threshold:.1f} cm of the table / floor")
                continue
            chosen = (lift, lifted, q_open)
            break
        if chosen is None:
            result["why"] = why
            return result
        lift, lifted, q_a = chosen
        result["lift_m"] = lift
        lowest_allowed = min(scene["margin"], c0 - START_SLACK_M, pl.threshold)
        c_open, _ = robot.clearance(q_a[None], scene)
        pl.threshold = min(scene["margin"], c0 - START_SLACK_M, float(c_open[0]) - START_SLACK_M)
        result["threshold"] = pl.threshold
        lowest_allowed = min(lowest_allowed, pl.threshold)
        hand_during = home[HAND]
    else:
        q_a = q0
        lowest_allowed = pl.threshold
        if not pl.hand_free(np.r_[home[ARM], hand_now], home):
            result["why"] = "the hand going home at the home pose would hit the table / floor"
            return result
        hand_during = hand_now
    if not pl._clear(np.r_[home[ARM], hand_during][None])[0]:
        result["why"] = "the home pose itself is not clear of the table / floor model"
        return result

    rng = np.random.default_rng(seed)
    straight = float(np.linalg.norm(home[ARM] - q_a[ARM]))
    if pl.edge_free(q_a, np.r_[home[ARM], hand_during]):
        arm_path, how = [q_a[ARM], home[ARM]], "straight joint-space line (the shortest)"
    else:
        # the straight line is blocked: search, shorten, and repeat while improve_s lasts; keep the shortest
        deadline = t0 + budget_s
        arm_path, tries = None, 0
        while True:
            found = pl.rrt_connect(q_a[ARM], home[ARM], hand_during, rng, deadline)
            if found is None:
                break
            tries += 1
            found = pl.shortcut(found, hand_during, rng, time.time() + 5.0)
            if arm_path is None:
                deadline = min(t0 + budget_s, time.time() + improve_s)   # found one: look for shorter ones
            if arm_path is None or path_length(found) < path_length(arm_path):
                arm_path = found
        if arm_path is None:
            result["why"] = f"no collision-free path found in {budget_s:.0f} s ({pl.checks} poses checked)"
            return result
        how = (f"around the table: {len(arm_path) - 2} via points, {path_length(arm_path) / straight:.2f}x the "
               f"straight line's joint-space length (the shortest of {tries} searches)")

    waypoints = ([q0] + lifted if hand_first else []) \
        + [np.r_[qa, hand_during] for qa in arm_path] + ([] if hand_first else [home])
    through = list(range(1, len(lifted))) if hand_first else []   # the lift: one smooth move, no stops
    # the whole path once more, densely, for the record
    dense = np.concatenate([pl._line(a, b, hand_moves=True) for a, b in zip(waypoints[:-1], waypoints[1:])])
    cs = [robot.clearance(q[None], scene) for q in dense] if len(dense) < 4000 else \
        [robot.clearance(q[None], scene) for q in dense[::max(1, len(dense) // 4000)]]
    k = int(np.argmin([c[0][0] for c in cs]))
    result.update(ok=True, why=how, waypoints=[w.tolist() for w in waypoints], through=through,
                  min_clearance=float(cs[k][0][0]), min_link=cs[k][1][0],
                  checks=pl.checks, plan_s=round(time.time() - t0, 2))
    if result["min_clearance"] < lowest_allowed - 0.002:    # never: every segment was checked
        result.update(ok=False, why=f"final check: {result['min_link']} {100 * result['min_clearance']:.1f} cm")
    return result


# ------------------------------------------------------------------------------------------ timing

class TimedPath:
    """The waypoints (27-vectors) as one motion. Between two stops (every waypoint not in `through`) the
    path is the polyline through the waypoints between them, each piece a straight line, its progress one
    1-D jerk-limited profile (rest to rest at the stops), scaled so no arm joint passes v_arm (accel 2x,
    jerk 10x) and no hand joint v_hand. `through`: waypoint indices passed without stopping (the lift's
    intermediate poses)."""

    def __init__(self, waypoints, v_arm: float, v_hand: float, through=()):
        from ruckig import InputParameter, Result, Ruckig, Trajectory
        self.waypoints = [np.asarray(w, float) for w in waypoints]
        through = set(int(i) for i in through)
        self.segments = []                       # (t_start, points, cumulative D at each point, D, trajectory)
        t, i = 0.0, 0
        while i < len(self.waypoints) - 1:
            j = i + 1
            while j in through and j < len(self.waypoints) - 1:
                j += 1
            pts = self.waypoints[i:j + 1]
            cum = np.r_[0.0, np.cumsum([max(np.abs(b[ARM] - a[ARM]).max() / v_arm,
                                            np.abs(b[HAND] - a[HAND]).max() / v_hand)
                                        for a, b in zip(pts[:-1], pts[1:])])]
            i = j
            D = float(cum[-1])
            if D < 1e-6:
                continue
            inp = InputParameter(1)
            inp.current_position, inp.target_position = [0.0], [D]
            inp.max_velocity, inp.max_acceleration, inp.max_jerk = [1.0], [2.0], [10.0]
            traj = Trajectory(1)
            if Ruckig(1).calculate(inp, traj) not in (Result.Working, Result.Finished):
                raise RuntimeError("ruckig could not time the home path")
            self.segments.append((t, pts, cum, D, traj))
            t += traj.duration
        self.duration = t

    def at(self, t: float) -> np.ndarray:
        if not self.segments:
            return self.waypoints[-1].copy()
        for t0, pts, cum, D, traj in self.segments:
            if t < t0 + traj.duration:
                s = min(max(traj.at_time(max(t - t0, 0.0))[0][0], 0.0), D)
                k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(pts) - 2)
                f = (s - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
                return pts[k] + min(max(f, 0.0), 1.0) * (pts[k + 1] - pts[k])
        return self.segments[-1][1][-1].copy()

    def samples(self, hz: float) -> np.ndarray:
        return np.array([self.at(t) for t in np.arange(0.0, self.duration + 1.0 / hz, 1.0 / hz)])


# ------------------------------------------------------------------------------------------ subprocess

def _serve(request: dict) -> dict:
    from .spec import load_spec
    spec = load_spec(Path(request["spec_path"]))
    robot = RobotPoints(spec)
    plan = plan_home(robot, request["scene"], request["q"], request.get("home", spec["default_q"]), request["lower"],
                     request["upper"], request["hand_first"], request.get("seed", 0), request.get("budget_s", 20.0),
                     request.get("improve_s", 8.0))
    if plan["ok"]:
        timed = TimedPath(plan["waypoints"], request["v_arm"], request["v_hand"], plan["through"])
        hz = 10.0
        qs = timed.samples(hz)
        plan.update(duration_s=timed.duration, preview_hz=hz, preview_q=np.round(qs, 4).tolist(),
                    preview_wrist=np.round(robot.wrist(qs), 4).tolist())
    return plan


async def plan_in_subprocess(request: dict, timeout_s: float = 60.0) -> dict:
    """plan_home in its own Python process: planning is CPU-bound for seconds, and robot.py's event loop
    also runs the arm's ~1 kHz torque loop, which must not wait for it (nor for its GIL)."""
    proc = await asyncio.create_subprocess_exec(sys.executable, "-m", "deploy.utils.home_plan", "--stdin",
                                                cwd=str(REPO), stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(json.dumps(request).encode()), timeout_s)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
        raise
    lines = [l for l in out.decode().splitlines() if l.startswith("{")]
    if proc.returncode != 0 or not lines:
        return {"ok": False, "why": f"planner failed (exit code {proc.returncode})"}
    return json.loads(lines[-1])


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stdin", action="store_true", help="read one JSON request from stdin (robot.py)")
    p.add_argument("--config", default="deploy/simtoolreal/config.yaml")
    p.add_argument("--q", help="start pose, 27 angles (rad), spec order, as JSON")
    p.add_argument("--hand_first", action="store_true")
    args = p.parse_args()
    if args.stdin:
        request = json.loads(sys.stdin.read())
    else:
        from omegaconf import OmegaConf
        from .config import repo_path
        from .spec import load_spec
        cfg = OmegaConf.load(REPO / args.config)
        spec_path = repo_path(OmegaConf.to_container(cfg, resolve=True)["spec_path"])
        spec = load_spec(spec_path)
        request = {"spec_path": str(spec_path), "q": json.loads(args.q), "hand_first": args.hand_first,
                   "scene": scene_from(cfg.robot, spec), "lower": spec["joint_lower"][ARM].tolist(),
                   "upper": spec["joint_upper"][ARM].tolist(), "v_arm": float(cfg.robot.move_speed),
                   "v_hand": float(cfg.robot.hand_move_speed)}
    plan = _serve(request)
    if not args.stdin:
        plan = {k: v for k, v in plan.items() if not k.startswith("preview")}
    print(json.dumps(plan), flush=True)


if __name__ == "__main__":
    main()
