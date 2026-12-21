"""The robots Play runs on, loaded from ``assets/flexiv_wuji/``.

Each robot is two files, and nothing about it is written down anywhere else:

    flexiv_<side>_wuji.urdf   links, joint limits, collision geometry
    flexiv_<side>_wuji.yaml   gains, identified hand dynamics, home pose, palm and fingertip points,
                              depth-camera extrinsics

``PlayEnvCfg.robot`` names one of :data:`ROBOTS`. Kit-free, so tests and scripts can read a spec
without booting Isaac.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_DIR = REPO_ROOT / "assets" / "flexiv_wuji"
ROBOTS = ("flexiv_left_wuji", "flexiv_right_wuji")

Vec3 = tuple[float, float, float]

ROBOT_ROOT_POS: Vec3 = (0.0, 0.8, 0.0)
"""Where every robot's base sits in the env frame (no rotation): env = base + this."""


@dataclass(frozen=True)
class RobotSpec:
    """One robot. Joint dicts are keyed by joint name, in the policy's order (arm, then hand)."""

    name: str
    urdf: str  # repo-relative
    palm_body_name: str
    palm_center_offset: Vec3  # palm centre, in the palm body's frame
    fingertip_offsets: dict[str, Vec3]  # fingertip body -> pad centre in its frame
    arm_stiffness: dict[str, float]
    arm_damping: dict[str, float]
    arm_default_joint_pos: dict[str, float]  # the hand resets to 0
    hand_stiffness: dict[str, float]
    hand_damping: dict[str, float]
    hand_effort_limit: dict[str, float]
    hand_velocity_limit: float
    hand_armature: dict[str, float]
    hand_friction: dict[str, float]  # Coulomb: static and dynamic alike
    hand_viscous_friction: dict[str, float]
    hand_spring_stiffness: dict[str, float]  # passive torque k * (ref - q), outside the PD
    hand_spring_ref: dict[str, float]
    self_collision_filter: dict[str, tuple[str, ...]]  # body -> bodies it never collides with
    cameras: dict[str, tuple[Vec3, tuple[float, ...]]]  # name -> (optical centre, 3x3 rotation row-major), base frame

    @property
    def arm_joint_names(self) -> tuple[str, ...]:
        return tuple(self.arm_stiffness)

    @property
    def hand_joint_names(self) -> tuple[str, ...]:
        return tuple(self.hand_stiffness)

    @property
    def joint_names_canonical(self) -> tuple[str, ...]:
        """Policy-facing joint order. Isaac Lab tensors are permuted to and from it."""
        return self.arm_joint_names + self.hand_joint_names

    @property
    def num_joints(self) -> int:
        return len(self.joint_names_canonical)


def _self_collision_filter(urdf: Path, palm: str) -> dict[str, tuple[str, ...]]:
    """Body pairs excluded from self-collision: the two sides of every joint, and the palm with both
    proximal links of every finger (they touch across the two-joint knuckle).

    Bodies are the ones left after the importer merges fixed joints into their parents.
    """
    joints = [
        (j.get("type"), j.find("parent").get("link"), j.find("child").get("link"))
        for j in ET.parse(urdf).getroot().findall("joint")
    ]
    merged_into = {child: parent for kind, parent, child in joints if kind == "fixed"}

    def body(link: str) -> str:
        while link in merged_into:
            link = merged_into[link]
        return link

    pairs = {(body(parent), child) for kind, parent, child in joints if kind != "fixed"}
    pairs |= {(palm, child) for _, child in pairs if child.endswith(("_proximal", "_proximal_abd"))}
    partners: dict[str, set[str]] = {}
    for a, b in pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    return {a: tuple(sorted(bs)) for a, bs in sorted(partners.items())}


@lru_cache(maxsize=None)
def get_robot_spec(name: str) -> RobotSpec:
    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}; one of {ROBOTS}")
    cfg = yaml.safe_load((ASSET_DIR / f"{name}.yaml").read_text())
    arm, hand, palm = cfg["arm"], cfg["hand"], cfg["palm"]

    def column(table: dict, key: str) -> dict[str, float]:
        return {joint: float(row[key]) for joint, row in table.items()}

    return RobotSpec(
        name=name,
        urdf=cfg["urdf"],
        palm_body_name=palm["body"],
        palm_center_offset=tuple(palm["offset"]),
        fingertip_offsets={body: tuple(xyz) for body, xyz in cfg["fingertip_offsets"].items()},
        arm_stiffness=column(arm, "kp"),
        arm_damping=column(arm, "kd"),
        arm_default_joint_pos=column(arm, "home"),
        hand_stiffness=column(hand, "kp"),
        hand_damping=column(hand, "kd"),
        hand_effort_limit={j: cfg["hand_current_limit"] * kt for j, kt in column(hand, "kt").items()},
        hand_velocity_limit=cfg["hand_velocity_limit"],
        hand_armature=column(hand, "armature"),
        hand_friction=column(hand, "friction"),
        hand_viscous_friction=column(hand, "viscous"),
        hand_spring_stiffness=column(hand, "spring_k"),
        hand_spring_ref=column(hand, "spring_ref"),
        self_collision_filter=_self_collision_filter(REPO_ROOT / cfg["urdf"], palm["body"]),
        cameras={name: (tuple(c["pos"]), tuple(c["rot"])) for name, c in cfg.get("cameras", {}).items()},
    )
