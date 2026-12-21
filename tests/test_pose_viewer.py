"""The Play HTML viewer draws the robot, table, object and goal it is given."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from isaacsimenvs.tasks.play.pose_viewer import build_pose_viewer_html, table_urdf_for_env

OBJECT_URDF = """<?xml version="1.0"?>
<robot name="object"><link name="object_root">
  <visual><geometry><cylinder radius="0.0147" length="0.153"/></geometry></visual>
</link></robot>"""
TABLE_URDF = """<?xml version="1.0"?>
<robot name="table"><link name="table_root">
  <visual><geometry><box size="1.0 1.0 0.3"/></geometry></visual>
</link></robot>"""
ROBOT_URDF = "assets/flexiv_wuji/flexiv_right_wuji.urdf"


def test_viewer_draws_robot_table_object_and_goal():
    pose = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    frame = {f"{name}_pose": pose for name in ("robot_base", "table", "object", "goal")}
    frame |= {"robot_joint_names": ["j0"], "robot_joint_pos": np.zeros(1)}
    html = build_pose_viewer_html(
        frames=[frame] * 3, object_urdf_text=OBJECT_URDF, table_urdf_text=TABLE_URDF,
        url_check="skip", robot_urdf_relative_path=ROBOT_URDF,
    )
    compact = html.replace(" ", "")
    for name in ("robot", "table", "object", "goal"):
        assert f'"name":"{name}"' in compact
    assert "<cylinder" in html and ROBOT_URDF in html


def test_viewer_draws_the_tasks_own_table():
    path = "assets/urdf/table_real_flexiv_foam.urdf"
    env = SimpleNamespace(cfg=SimpleNamespace(assets=SimpleNamespace(table_urdf=path)))
    assert table_urdf_for_env(env, 0)[1].name == "table_real_flexiv_foam.urdf"


@pytest.mark.parametrize("module_name, class_name, expected", [
    ("isaacsimenvs.tasks.play.pose_viewer", "PlayPoseViewerWrapper", True),
    ("isaacsimenvs.tasks.multilink_cartpole.pose_viewer", "CartpolePoseViewerWrapper", False),
])
def test_network_kwargs_are_offered_by_signature(module_name, class_name, expected):
    """train.py passes these two only to viewers whose signature takes them."""
    import importlib
    import inspect

    accepted = inspect.signature(getattr(importlib.import_module(module_name), class_name)).parameters
    assert ("github_raw_base" in accepted) is expected
    assert ("url_check" in accepted) is expected
