"""PlayFlexivWujiHumanLikeRealTable's table is where the real one was measured.

The reference is the 2026-12-11 measurement with both D415 cameras (khai/dev
deploy/simtoolreal/config.yaml, robot.sim.table and robot.sim.foam), in the robot base frame.
Training puts the robot base at env (0, 0.8, 0) with no rotation (scene_utils
build_robot_articulation_usd_cfg), so a box's base-frame position is its env position minus that.
Kit-free: reads the URDF and the task YAML.
"""

from __future__ import annotations

import pytest

from conftest import REPO_ROOT, load_module

yaml = pytest.importorskip("yaml")
tg = load_module("isaacsimenvs/tasks/play/utils/table_geometry.py", "table_geometry")

ROBOT_BASE_IN_ENV = (0.0, 0.8, 0.0)
CFG = yaml.safe_load((REPO_ROOT / "isaacsimenvs/cfg/task/PlayFlexivWujiHumanLikeRealTable.yaml").read_text())
URDF = REPO_ROOT / CFG["assets"]["table_urdf"]


def _boxes_in_base_frame():
    """[(x range, y range, (bottom z, top z)), ...] of the URDF's boxes at the nominal table pose."""
    link = (*CFG["reset"]["table_reset_xy"], CFG["reset"]["table_reset_z"])
    out = []
    for centre, size in tg.urdf_collision_boxes(URDF):
        c = [link[i] + centre[i] - ROBOT_BASE_IN_ENV[i] for i in range(3)]
        out.append(tuple((c[i] - size[i] / 2, c[i] + size[i] / 2) for i in range(3)))
    return out


def _by_area():
    return sorted(_boxes_in_base_frame(), key=lambda b: (b[0][1] - b[0][0]) * (b[1][1] - b[1][0]))


def test_table_is_the_measured_one():
    table = _by_area()[-1]
    assert table[0] == pytest.approx((-0.75, 0.75), abs=1e-6)
    assert table[1] == pytest.approx((-1.31, -0.31), abs=1e-6)   # near edge 0.31 m in front of the base
    assert table[2][1] == pytest.approx(0.291, abs=1e-6)          # bare table top


def test_foam_pad_is_the_measured_one():
    pad = _by_area()[0]
    centre = [(lo + hi) / 2 for lo, hi in pad]
    size = [hi - lo for lo, hi in pad]
    assert centre[:2] == pytest.approx([0.018, -0.512], abs=1e-6)
    assert size == pytest.approx([0.57, 0.39, 0.036], abs=1e-6)
    assert pad[2][1] == pytest.approx(0.327, abs=1e-6)            # pad top
    assert pad[2][0] == pytest.approx(_by_area()[-1][2][1], abs=1e-6)   # lies on the table


def test_goal_clearance_reads_the_pad_top():
    top = CFG["reset"]["table_reset_z"] + tg.urdf_table_top_offset(URDF) - ROBOT_BASE_IN_ENV[2]
    assert top == pytest.approx(0.327, abs=1e-6)


def test_objects_start_over_the_pad():
    pad = _by_area()[0]
    r = CFG["reset"]
    x0, y0 = r["table_reset_xy"][0] - ROBOT_BASE_IN_ENV[0], r["table_reset_xy"][1] - ROBOT_BASE_IN_ENV[1]
    assert pad[0][0] < x0 - r["reset_position_noise_x"] and x0 + r["reset_position_noise_x"] < pad[0][1]
    assert pad[1][0] < y0 - r["reset_position_noise_y"] and y0 + r["reset_position_noise_y"] < pad[1][1]
    assert r["table_reset_z"] + r["table_object_z_offset"] == pytest.approx(0.327 + 0.10)


def test_lowest_goal_is_7cm_above_the_pad_as_on_the_old_table():
    r = CFG["reset"]
    pad_top_env = r["table_reset_z"] + tg.urdf_table_top_offset(URDF)
    assert r["target_volume_mins"][2] - pad_top_env == pytest.approx(0.35 - 0.28)
    assert r["target_volume_maxs"][2] - r["target_volume_mins"][2] == pytest.approx(0.7 - 0.35)


def test_single_box_tables_keep_half_height():
    assert tg.urdf_table_top_offset(REPO_ROOT / "assets/urdf/table_narrow_flexiv.urdf") == pytest.approx(0.02)


def test_neighbouring_envs_clear_the_table():
    """Envs sit on a square grid env_spacing apart. The robot base one row behind (-y) must be
    behind the table's back edge, and neighbouring tables (+-x) must not overlap."""
    spacing = CFG["scene"]["env_spacing"]
    table = _by_area()[-1]
    assert table[1][0] > -spacing                      # neighbour's base at base-frame y = -spacing
    assert table[0][1] - table[0][0] < spacing         # tables side by side do not overlap
