"""Live plate placement check for the TinyVP fold student: reads perception's point_cloud and prints, twice a
second, how far the plates are from the pose and size the student was trained on. Never moves the robot.

    .venv_deploy/bin/python deploy/rigid2deform/checks/place_check.py

Target (TVP_FOLD_RUNSHEET.md, section 4): two-plate sheet 11.5-12.5 cm across the fold line, flat, the fold line's
centre at base (0.015, -0.514), fold direction -92 deg; the student works within +-3 cm and +-10 deg of that.
The sheet's centre is taken as the fold line's centre (two equal plates), its across-fold axis from the cloud's
principal axes (the one nearest the fold direction).
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deploy.utils.config import load_config  # noqa: E402
from deploy.utils.link import CLOUD_PORT, CLOUD_TOPIC, open_subscriber, recv_cloud  # noqa: E402

CENTRE, YAW_DEG, SIZE, TOL_XY, TOL_YAW = np.array([0.015, -0.514]), -92.0, (0.115, 0.125), 0.03, 10.0


def sheet_axis(p: np.ndarray, u0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the sheet's edge direction nearest u0, the sheet's centre) from the smallest-area bounding rectangle of the
    xy points (robust percentiles), so a near-square sheet still gives its edges, which principal axes do not."""
    best = None
    for th in np.radians(np.arange(0.0, 90.0, 0.5)):
        r = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        q = p @ r.T
        lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, r, (lo + hi) / 2)
    _, r, mid = best
    axes = np.vstack([r, -r])                             # the rectangle's four edge directions
    a = axes[int(np.argmax(axes @ u0))]
    return a, mid @ r


def main() -> None:
    cfg = load_config(path=Path(__file__).resolve().parents[1] / "config.yaml")
    sub = open_subscriber(cfg.bus.host, cfg.bus[CLOUD_PORT], CLOUD_TOPIC, latest_only=False)
    u0 = np.array([np.cos(np.radians(YAW_DEG)), np.sin(np.radians(YAW_DEG))])
    print("waiting for point_cloud (is perception running and its goal accepted?) ...", flush=True)
    while True:
        cloud = recv_cloud(sub, newest=True)
        if cloud is None:
            time.sleep(0.05)
            continue
        p = np.asarray(cloud["xyz"])[:, :2]
        a, c = sheet_axis(p, u0)
        s = (p - c) @ a
        t = (p - c) @ np.array([-a[1], a[0]])
        across = np.percentile(s, 99) - np.percentile(s, 1)
        along = np.percentile(t, 99) - np.percentile(t, 1)
        yaw = np.degrees(np.arctan2(a[1], a[0]))
        d = c - CENTRE
        dyaw = (yaw - YAW_DEG + 90) % 180 - 90           # the axis has no sign: compare mod 180
        ok_pos, ok_yaw = np.hypot(*d) <= TOL_XY, abs(dyaw) <= TOL_YAW
        ok_size = SIZE[0] - 0.01 <= across <= SIZE[1] + 0.01
        flag = "OK " if ok_pos and ok_yaw and ok_size else "FIX"
        print(f"{flag} move plates x {-d[0] * 100:+5.1f} cm, y {-d[1] * 100:+5.1f} cm, rotate {-dyaw:+5.1f} deg | "
              f"across fold {across * 100:4.1f} cm (want 11.5-12.5){'' if ok_size else ' WRONG SIZE'}, along "
              f"{along * 100:4.1f} cm | {len(p)} points", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
