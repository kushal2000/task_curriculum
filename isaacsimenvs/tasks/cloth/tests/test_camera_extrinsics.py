"""The cloud's cameras are the newest calibration of each camera (deploy/calibration/extrinsics/)."""

import json
from pathlib import Path

import numpy as np
import pytest

from isaacsimenvs.tasks.cloth.perception.pointcloud import PointCloudSetup

EXTRINSICS = Path(__file__).resolve().parents[4] / "deploy" / "calibration" / "extrinsics"


@pytest.mark.parametrize("side, pos, rot", [("left", "cam_a_base", "cam_a_rot"), ("right", "cam_b_base", "cam_b_rot")])
def test_cameras_are_the_newest_extrinsics(side, pos, rot):
    files = [json.loads(p.read_text()) for p in EXTRINSICS.glob(f"{side}_camera_*.json") if not p.stem.endswith("_prev")]
    if not files:
        pytest.skip(f"no {side} camera extrinsics in {EXTRINSICS}")
    T = np.array(max(files, key=lambda f: f["time"])["T_base_cam"])
    cfg = PointCloudSetup()
    np.testing.assert_allclose(getattr(cfg, pos), T[:3, 3], atol=1e-4)
    np.testing.assert_allclose(np.reshape(getattr(cfg, rot), (3, 3)), T[:3, :3], atol=1e-5)
