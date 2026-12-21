"""The robots' surface samples the cameras' occlusion test draws: baked from each URDF's visual
meshes and carried into the simulator's bodies (fixed-joint children merged into their parents)."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from isaacsimenvs.tasks.play.perception import robot_surface
from isaacsimenvs.tasks.play.robots import REPO_ROOT, ROBOTS, get_robot_spec


def _bodies(urdf) -> list[str]:
    root = ET.parse(urdf).getroot()
    merged = {j.find("child").get("link") for j in root.findall("joint") if j.get("type") == "fixed"}
    return [link.get("name") for link in root.findall("link") if link.get("name") not in merged]


@pytest.mark.parametrize("robot", ROBOTS)
def test_bake_and_load(robot, tmp_path):
    # Bake a copy, so the test neither needs nor changes the cached <urdf>.surface.npz.
    src = REPO_ROOT / get_robot_spec(robot).urdf
    urdf = tmp_path / src.name
    shutil.copy(src, urdf)
    for sub in ("flexiv_description", "wuji_hand2"):
        (tmp_path / sub).symlink_to(src.parent / sub)
    robot_surface.bake(urdf, n_points=4096)
    bodies = _bodies(urdf)
    s = robot_surface.load(urdf, bodies)
    assert len(s["body"]) >= 4096 * 0.95
    assert not any(k in s["links"] for k in robot_surface.SKIP_LINKS)
    # the forearm, the wrist and every finger's distal link carry points
    used = {bodies[b] for b in set(s["body"].tolist())}
    assert {"link7"} <= used and sum(b.endswith("_distal") for b in used) == 5
    # areas: the arm from link3 on and a hand are ~0.3-1.5 m^2
    assert 0.2 < float(s["weight"].sum()) < 2.0
    assert np.isfinite(s["offset"]).all() and np.abs(s["offset"]).max() < 0.5
