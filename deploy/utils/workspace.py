"""The safe workspace: the hand over the table, no part of the robot below the table top. A test on joint
angles, by forward kinematics of the robot's surface samples (the ones perception uses, robot_points.py).

    ws = Workspace(spec, cfg.workspace)
    depth, why = ws.check(q)                    # depth: how far out (m), 0 = inside; why: which link, which rule
    depth, why = ws.check(target, press=True)   # a joint target: the hand may go press_m below the table top
    for q in ws.path(q0, q1): ...               # joint-space samples of a move, to check it before it starts

Rules (robot base frame, config `workspace`):
  - table: a sample over the table (its x-y area grown by edge_m) at least clearance_m above its top
           (the arm: link1-7, r_mount), hand_clearance_m the hand (negative: it may press that far into
           the foam on the table); with press=True (a target, not a measured pose) the hand's another
           press_m lower: to press on the cloth, a policy sends finger targets the table stops short of
  - hand:  every sample of the hand (not link1-7 / r_mount, robot_points.ARM_LINKS) within the table's
           x-y area shrunk by hand_inset_m, and at most ceiling_m above the table top
The arm near the base is not over the table: only the table rule can apply to it.

Used by deploy/nodes/robot.py (policy, openloop: each new target, and the measured pose then) and
deploy/basic_control.py (each move's path, before it starts). One check takes ~0.6 ms (own matrix forward kinematics over samples thinned to one per voxel_m): it runs in
the arm's event loop, whose 1 kHz torque loop a slower one would stall (robot_model.link_poses: ~2 ms).
"""

from __future__ import annotations

import numpy as np

from .robot_model import load_robot_model
from .robot_points import RobotSurface


class Workspace:
    def __init__(self, spec: dict, wc) -> None:
        self.top = float(wc.table_top_z)
        (x0, x1), (y0, y1) = map(float, wc.table_x), map(float, wc.table_y)
        e, i = float(wc.edge_m), float(wc.hand_inset_m)
        self.over_lo, self.over_hi = np.array([x0 - e, y0 - e]), np.array([x1 + e, y1 + e])
        self.hand_lo, self.hand_hi = np.array([x0 + i, y0 + i]), np.array([x1 - i, y1 - i])
        self.press = float(wc.press_m)
        self.ceiling = self.top + float(wc.ceiling_m)

        surf = RobotSurface(spec, wc.surface_urdf)
        keep = _one_per_voxel(surf.link, surf.offset, float(wc.voxel_m))
        self.links = surf.links
        self.link, self.offset = surf.link[keep], surf.offset[keep]
        self.hand = ~surf.arm[keep]
        # (P,) each sample's lowest height: the arm's clearance, the hand's own
        self.floor = self.top + np.where(self.hand, float(wc.hand_clearance_m), float(wc.clearance_m))
        self.fk = _MatrixFK(load_robot_model(spec), self.links)

    def points(self, q: np.ndarray) -> np.ndarray:
        """(P, 3) the (thinned) surface samples at joint angles q, base frame."""
        rot, pos = self.fk.poses(np.asarray(q, dtype=np.float64))
        return np.einsum("pij,pj->pi", rot[self.link], self.offset) + pos[self.link]

    def check(self, q: np.ndarray, press: bool = False) -> tuple[float, str | None]:
        """(depth, why): how far the robot is out of the workspace (m; 0 inside), and the worst sample's
        link and rule (None inside). press: q is a target, the hand may be press_m lower."""
        p = self.points(q)
        rules = self._rules(p, press)
        r, k = np.unravel_index(int(np.argmax(rules)), rules.shape)
        depth = float(rules[r, k])
        if depth <= 0.0:
            return 0.0, None
        what = ("below the table top (+ clearance" + (", - press_m for the hand)" if press else ")"),
                "hand off the table's area", "hand above the ceiling")[r]
        return depth, f"{self.links[self.link[k]]} {100 * depth:.1f} cm {what} at {np.round(p[k], 3).tolist()}"

    def sample_depths(self, q: np.ndarray, press: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(P, 3) the samples at q, and (P,) how far each is out (m; <= 0 inside): to show where."""
        p = self.points(q)
        return p, self._rules(p, press).max(axis=0)

    def _rules(self, p: np.ndarray, press: bool) -> np.ndarray:
        """(3, P) how far each sample breaks each rule (m; <= 0 or -inf: it does not): table, hand area, ceiling."""
        xy, z = p[:, :2], p[:, 2]
        over = ((xy >= self.over_lo) & (xy <= self.over_hi)).all(axis=1)
        floor = np.where(self.hand, self.floor - self.press, self.floor) if press else self.floor
        below = np.where(over, floor - z, -np.inf)
        side = np.maximum(self.hand_lo - xy, xy - self.hand_hi).max(axis=1)
        side = np.where(self.hand, side, -np.inf)
        high = np.where(self.hand, z - self.ceiling, -np.inf)
        return np.stack([below, side, high])

    @staticmethod
    def path(q0: np.ndarray, q1: np.ndarray, step_deg: float = 2.0) -> np.ndarray:
        """(N, n) the straight joint-space line q0 -> q1, at most step_deg apart, q1 included."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(int(np.ceil(np.degrees(np.abs(q1 - q0).max()) / step_deg)), 1)
        return q0 + np.linspace(0.0, 1.0, n + 1)[1:, None] * (q1 - q0)


def _one_per_voxel(link: np.ndarray, offset: np.ndarray, voxel: float) -> np.ndarray:
    """Indices: per link, the first sample in each voxel_m cube of its own frame."""
    cell = np.floor(offset / voxel).astype(np.int64)
    _, keep = np.unique(np.c_[link, cell], axis=0, return_index=True)
    return np.sort(keep)


class _MatrixFK:
    """robot_model.link_poses with 3x3 matrices, root = the robot base (identity), only for `links`."""

    def __init__(self, model: dict, links) -> None:
        self.index = {l: k for k, l in enumerate(links)}
        steps, seen = [], {}

        def add(link):                       # parents first; a link's slot: index in `links`, or a scratch one
            if link in seen:
                return seen[link]
            j = model["joints"].get(link)
            if j is None:                    # the root
                seen[link] = -1
                return -1
            parent = add(j["parent"])
            slot = self.index.get(link, len(links) + len(steps))
            moving = j["type"] in ("revolute", "continuous")
            steps.append((slot, parent, _quat_matrix(j["quat"]), np.asarray(j["xyz"], float), j["type"],
                          np.asarray(j["axis"], float), model["joint_index"][j["name"]] if moving or
                          j["type"] == "prismatic" else None))
            seen[link] = slot
            return slot

        for l in links:
            add(l)
        self.steps, self.n_links, self.n_slots = steps, len(links), len(links) + len(steps)

    def poses(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(L, 3, 3) rotations, (L, 3) positions of `links` at q."""
        rot = np.empty((self.n_slots + 1, 3, 3))
        pos = np.empty((self.n_slots + 1, 3))
        rot[-1], pos[-1] = np.eye(3), 0.0    # slot -1: the root
        for slot, parent, r_origin, xyz, kind, axis, qi in self.steps:
            r = rot[parent]
            p = pos[parent] + r @ xyz
            r = r @ r_origin
            if kind in ("revolute", "continuous"):
                r = r @ _axis_angle(axis, q[qi])
            elif kind == "prismatic":
                p = p + r @ (axis * q[qi])
            rot[slot], pos[slot] = r, p
        return rot[:self.n_links], pos[:self.n_links]


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)
