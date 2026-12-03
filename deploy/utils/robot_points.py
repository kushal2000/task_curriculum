"""The robot's own points in a point cloud, from its joint angles: for point-cloud policies whose live cloud
is the manipuland alone (training's obs.pointcloud.manipuland_only: the robot hides the cloth behind it,
but its own points are dropped, "as after segmenting the cloth out").

The robot's surface is the one training's camera model uses: the baked samples of the link meshes
(training's isaacsimenvs/tasks/cloth/perception/robot_surface.py, loaded by path; its file
<urdf stem>.surface.npz beside the URDF), each in its own link's frame, posed here by robot_model.py's
forward kinematics. A cloud point within `margin` of a sample is the robot's. numpy + scipy, no torch.

    surface = RobotSurface(spec, "assets/flexiv_wuji/rizon4s_right_wuji_real_limits.urdf")
    pts = surface.points(q)                      # (P, 3) robot base frame
    keep = surface.away(xyz, [q1, q2], 0.012)    # (N,) bool: farther than 1.2 cm from the robot at every q
    keep = surface.away(xyz, [q], 0.012, 0.03)   # 1.2 cm from the hand, 3 cm from the arm

The samples are ~5 mm apart on the arm (closer on the hand: robot_surface.bake's hand_boost), so a margin
of 1 cm and more leaves no gap between them. The margin also takes the cloth right under a finger (training
keeps it): keep it small. The arm (link1-7 and the hand's mount: ARM_LINKS) never touches the cloth, and
the real one's light parts (link7's flange) read up to ~3 cm off its samples: it can have a margin of its own.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .config import repo_path, training_module
from .quat import quat_apply
from .robot_model import link_poses, load_robot_model

ROBOT_SURFACE_PY = "isaacsimenvs/tasks/cloth/perception/robot_surface.py"
ARM_LINKS = ("link", "r_mount")   # name prefixes of the arm's links (+ the hand's mount): RobotSurface.arm


class RobotSurface:
    """The robot's surface samples, posed at joint angles q (spec["joint_names"] order), base frame."""

    def __init__(self, spec: dict, surface_urdf: str) -> None:
        robot_surface = training_module(ROBOT_SURFACE_PY, "_robot_surface")
        urdf = repo_path(surface_urdf)
        if not urdf.with_suffix(".surface.npz").exists():
            raise SystemExit(f"[robot_points] no {urdf.with_suffix('.surface.npz').name} beside {surface_urdf}: bake it "
                             f"with python -m isaacsimenvs.tasks.cloth.perception.robot_surface {surface_urdf} "
                             "(trimesh), as training does")
        model = load_robot_model(spec)
        # Forward kinematics from the base: the cloud is in the robot base frame.
        self.model = {**model, "root_pos": np.zeros(3), "root_quat": np.array([1.0, 0.0, 0.0, 0.0])}
        links = [str(v) for v in np.load(urdf.with_suffix(".surface.npz"))["links"]]
        missing = [l for l in links if l not in model["joints"]]
        if missing:
            raise SystemExit(f"[robot_points] links {missing} of {surface_urdf}'s surface are not in {spec['urdf_path']}")
        # Every link its own body: the samples stay in their own link's frame.
        surf = robot_surface.load(urdf, links)
        self.links = links
        self.link = surf["body"]                               # (P,) index into links
        self.offset = surf["offset"].astype(np.float64)        # (P, 3) in that link's frame
        self.n = len(self.offset)
        self.arm = np.array([l.startswith(ARM_LINKS) for l in links])[self.link]   # (P,) the arm's, not the hand's
        self.away(np.zeros((1, 3)), [spec["default_q"]], 0.01)  # the first call is ~100 ms: not on a live cloud

    def points(self, q: np.ndarray) -> np.ndarray:
        """(P, 3) the surface samples at joint angles q, robot base frame."""
        poses = link_poses(self.model, self.links, np.asarray(q, dtype=np.float64))
        pos = np.stack([poses[l][0] for l in self.links])
        quat = np.stack([poses[l][1] for l in self.links])
        return pos[self.link] + quat_apply(quat[self.link], self.offset)

    def away(self, xyz: np.ndarray, qs, margin: float, arm_margin: float | None = None) -> np.ndarray:
        """(N,) bool: the point is farther than `margin` from the robot's surface (`arm_margin` from the arm's,
        if given) at every joint state in `qs` (one per camera frame the cloud was built from: the robot may
        have moved in between)."""
        return self.away_test(qs, margin, arm_margin)(xyz)

    def away_test(self, qs, margin: float, arm_margin: float | None = None):
        """away(xyz, qs, margin, arm_margin) as a function of xyz, for several point sets at the same joint
        states: the robot is posed once, at the first call."""
        robot = []

        def test(xyz: np.ndarray) -> np.ndarray:
            if not robot:
                robot.append(np.concatenate([self.points(q) for q in qs]))
            xyz = np.asarray(xyz, dtype=np.float64)
            if arm_margin is None:
                return _away(xyz, robot[0], margin)
            arm = np.tile(self.arm, len(qs))
            return _away(xyz, robot[0][~arm], margin) & _away(xyz, robot[0][arm], arm_margin)

        return test


def _away(xyz: np.ndarray, robot: np.ndarray, margin: float) -> np.ndarray:
    """(N,) bool: farther than margin from every point of robot (P, 3)."""
    if len(xyz) == 0:
        return np.zeros(0, bool)
    lo, hi = xyz.min(axis=0) - margin, xyz.max(axis=0) + margin         # only the samples that can be near
    robot = robot[((robot >= lo) & (robot <= hi)).all(axis=1)]
    if len(robot) == 0:
        return np.ones(len(xyz), bool)
    dist, _ = cKDTree(robot).query(xyz, k=1, distance_upper_bound=float(margin))
    return ~np.isfinite(dist)
