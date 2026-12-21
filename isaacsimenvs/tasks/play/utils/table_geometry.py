"""The table's collision boxes, read from its URDF (stdlib only, so tests load it without Isaac Lab).

Play's table (assets/flexiv_wuji/table.urdf) is one rigid link of collision boxes, each with an optional
``<origin>``. Goal clearance and the spawn height need the highest collision surface above the link frame.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


def urdf_collision_boxes(urdf_path: str | Path) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """``[(centre xyz, size xyz), ...]`` of every collision box, in the link frame.

    Only translation is supported: a box whose ``<origin>`` has a non-zero ``rpy`` is refused.
    """
    boxes = []
    for col in ET.parse(urdf_path).getroot().findall("link/collision"):
        box = col.find("geometry/box")
        if box is None:
            raise ValueError(f"{urdf_path}: every table collision must be a box")
        origin = col.find("origin")
        xyz = (0.0, 0.0, 0.0)
        if origin is not None:
            xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            if any(float(v) != 0.0 for v in origin.get("rpy", "0 0 0").split()):
                raise ValueError(f"{urdf_path}: rotated table boxes are not supported")
        boxes.append((xyz, tuple(float(v) for v in box.get("size").split())))
    if not boxes:
        raise ValueError(f"{urdf_path}: no collision box")
    return boxes


def urdf_table_top_offset(urdf_path: str | Path) -> float:
    """Height of the highest collision surface above the link frame [m]. For a single box centred
    on the link frame this is half its height, as before."""
    return max(c[2] + s[2] / 2 for c, s in urdf_collision_boxes(urdf_path))


__all__ = ["urdf_collision_boxes", "urdf_table_top_offset"]
