"""assets/flexiv_wuji/ is self-consistent: each robot's params file agrees with its URDF.

Kit-free. At runtime only the joint set is checked, so a body name, limit or gain that drifted from
the URDF would otherwise go unnoticed until a policy trained badly.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from conftest import REPO_ROOT, load_module

robots = load_module("isaacsimenvs/tasks/play/robots.py", "play_robots")
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


@pytest.fixture(params=robots.ROBOTS)
def spec(request):
    return robots.get_robot_spec(request.param)


def _joints(spec) -> dict[str, ET.Element]:
    """Moving joints by name."""
    root = ET.parse(REPO_ROOT / spec.urdf).getroot()
    return {j.get("name"): j for j in root.findall("joint") if j.get("type") != "fixed"}


def test_the_four_files_are_the_only_robot_files():
    files = {p.name for p in robots.ASSET_DIR.rglob("*")
             if p.suffix.lower() in {".urdf", ".yaml", ".yml", ".xml", ".xacro"}}
    assert files == {f"{r}.{ext}" for r in robots.ROBOTS for ext in ("urdf", "yaml")}


def test_unknown_robot_is_rejected():
    with pytest.raises(ValueError, match="kuka"):
        robots.get_robot_spec("kuka_sharpa")


def test_params_cover_exactly_the_urdfs_joints(spec):
    assert spec.num_joints == 27 and len(spec.hand_joint_names) == 20
    assert set(spec.joint_names_canonical) == set(_joints(spec))


def test_meshes_exist(spec):
    urdf = REPO_ROOT / spec.urdf
    missing = [m.get("filename") for m in ET.parse(urdf).iter("mesh")
               if not (urdf.parent / m.get("filename")).is_file()]
    assert not missing


def test_reset_pose_is_within_the_limits(spec):
    for name, joint in _joints(spec).items():
        lo, hi = (float(joint.find("limit").get(k)) for k in ("lower", "upper"))
        assert lo <= spec.arm_default_joint_pos.get(name, 0.0) <= hi, name


def test_fingertips_and_filter_name_bodies_that_survive_the_merge(spec):
    """Fixed joints are merged on import: the bodies left are the base and moving joints' children."""
    bodies = {"base_link"} | {j.find("child").get("link") for j in _joints(spec).values()}
    assert spec.palm_body_name in bodies
    assert set(spec.fingertip_offsets) <= bodies and len(spec.fingertip_offsets) == 5
    assert set(spec.self_collision_filter) <= bodies


def test_thumb_has_its_own_pad_offset(spec):
    """Offsets are looked up by body name; the thumb's differs from the fingers'."""
    thumb = [v for k, v in spec.fingertip_offsets.items() if "thumb" in k]
    assert thumb == [(0.0, 0.0, -0.0229)]


def test_dynamics_are_physical(spec):
    for table in (spec.hand_stiffness, spec.hand_damping, spec.hand_effort_limit, spec.hand_armature):
        assert all(v > 0 for v in table.values())
    for table in (spec.hand_friction, spec.hand_viscous_friction, spec.hand_spring_stiffness):
        assert all(v >= 0 for v in table.values())


def test_self_collision_filter(spec):
    f = spec.self_collision_filter
    assert all(a in f[b] for a, partners in f.items() for b in partners)  # symmetric
    side = spec.name.split("_")[1][0]
    for finger in FINGERS:
        for link in ("proximal", "proximal_abd"):
            assert f"{side}_{finger}_{link}" in f[spec.palm_body_name]
    assert f"{side}_thumb_distal" not in f[spec.palm_body_name]  # a finger can still press the palm


def test_left_and_right_share_one_joint_order():
    left, right = map(robots.get_robot_spec, robots.ROBOTS)
    assert left.joint_names_canonical == tuple(
        "l_" + n[2:] if n.startswith("r_") else n for n in right.joint_names_canonical)
