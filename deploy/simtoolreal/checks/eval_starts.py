"""The fixed eraser start spots for zero-shot real-robot evaluation of the TinyVP eraser students (and the teacher), and a
live check of where the eraser is against one of them. Read only: never moves the robot.

    .venv_deploy/bin/python deploy/simtoolreal/checks/eval_starts.py            # the list
    .venv_deploy/bin/python deploy/simtoolreal/checks/eval_starts.py 03         # live: how far the eraser is from spot 03

Needs perception (deploy/simtoolreal/perception.py, FoundationPose) publishing object_pose. Spots: the eraser lies flat
on its broad face; (x, y) its bounding-box centre in the robot base frame (m; +x = left facing the robot, -y = away
from it), yaw the angle of its long axis from base +x (deg). All inside the student's trained start region (base
x 0.02..0.22, y -0.68..-0.34, yaw within +-90 deg) and on the measured foam pad (57 x 39 cm at (0.018, -0.512)).
Fixed 2026-12-16; keep them, the eraser and the pad placement the same across the policies compared.
"""

import sys
import time
from pathlib import Path

import numpy as np

SPOTS = {   # NN: (x, y, yaw_deg)
    "01": (0.118, -0.512, 0.0),
    "02": (0.048, -0.452, 0.0),
    "03": (0.198, -0.452, 0.0),
    "04": (0.048, -0.602, 0.0),
    "05": (0.198, -0.602, 0.0),
    "06": (0.118, -0.402, 45.0),
    "07": (0.118, -0.642, -45.0),
    "08": (0.078, -0.512, 90.0),
    "09": (0.178, -0.552, -90.0),
    "10": (0.148, -0.482, 30.0),
}
TOL_XY_M, TOL_YAW_DEG = 0.01, 5.0


def eraser_centre_yaw(pos, quat_wxyz, centre_mesh) -> tuple[np.ndarray, float]:
    """The eraser's bounding-box centre (base xy) and its long axis' yaw (deg, folded to (-90, 90]: the box is symmetric)."""
    w, x, y, z = quat_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    c = np.asarray(pos, float) + R @ centre_mesh
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))           # the mesh's x axis = the long axis
    yaw = (yaw + 90.0) % 180.0 - 90.0
    return c[:2], 90.0 if yaw == -90.0 else yaw


def main() -> None:
    if len(sys.argv) < 2:
        print("spot  x (m)    y (m)    yaw (deg)")
        for k, (x, y, yaw) in SPOTS.items():
            print(f"{k}    {x:+.3f}   {y:+.3f}   {yaw:+5.0f}")
        return
    spot = sys.argv[1]
    if spot not in SPOTS:
        raise SystemExit(f"spot {spot}: one of {list(SPOTS)}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from deploy.simtoolreal.goals import object_corners
    from deploy.utils.config import load_config, object_names, repo_path
    from deploy.utils.link import open_subscriber, recv_latest
    cfg = load_config(path=Path(__file__).resolve().parents[1] / "config.yaml")
    c = object_corners(repo_path(cfg.objects[object_names(cfg)[0]].mesh))
    centre_mesh = 0.5 * (c.min(0) + c.max(0))
    sub = open_subscriber(cfg.bus.host, cfg.bus.object_pose_port, "object_pose")
    tx, ty, tyaw = SPOTS[spot]
    print(f"spot {spot}: x {tx:+.3f}, y {ty:+.3f}, yaw {tyaw:+.0f} deg. Ctrl-C stops.", flush=True)
    while True:
        m = recv_latest(sub)
        if m is None:
            time.sleep(0.05)
            continue
        xy, yaw = eraser_centre_yaw(m["pos"], m["quat_wxyz"], centre_mesh)
        dx, dy = 100 * (tx - xy[0]), 100 * (ty - xy[1])
        dyaw = (tyaw - yaw + 90.0) % 180.0 - 90.0
        ok = np.hypot(dx, dy) <= 100 * TOL_XY_M and abs(dyaw) <= TOL_YAW_DEG
        print(f"{'OK ' if ok else 'FIX'} move {'left' if dx > 0 else 'right'} {abs(dx):4.1f} cm, "
              f"{'toward the robot' if dy > 0 else 'away from the robot'} {abs(dy):4.1f} cm, turn {dyaw:+5.1f} deg "
              f"(now x {xy[0]:+.3f} y {xy[1]:+.3f} yaw {yaw:+5.1f})", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
