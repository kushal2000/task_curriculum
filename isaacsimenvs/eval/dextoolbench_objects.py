"""The 12 DexToolBench objects and the 24 (object, task) combinations (stdlib only).

From upstream SimToolReal (github.com/tylerlum/simtoolreal @ 313d5aea): ``dextoolbench/objects.py``
NAME_TO_OBJECT and ``dextoolbench/run_all_evals_isaacsim.py``. ``scale`` is the policy-facing
grasp-bbox scale, the metric bbox times 25 (upstream ``rescale_by_factor(..., factor=25)``), and
the eval loads the offline convex-decomposed URDF (``<name>_decomposed.urdf``) as upstream does.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DexToolBenchObject:
    category: str
    name: str
    bbox_m: tuple[float, float, float]

    @property
    def scale(self) -> tuple[float, float, float]:
        return tuple(25.0 * v for v in self.bbox_m)

    @property
    def decomposed_urdf(self) -> str:
        """Repo-relative path."""
        return f"assets/urdf/dextoolbench/{self.category}/{self.name}/{self.name}_decomposed.urdf"


_OBJECTS = (
    DexToolBenchObject("hammer", "mallet_hammer", (0.24, 0.03, 0.02)),
    DexToolBenchObject("hammer", "claw_hammer", (0.10, 0.0225, 0.015)),
    DexToolBenchObject("screwdriver", "long_screwdriver", (0.1, 0.03, 0.03)),
    DexToolBenchObject("screwdriver", "short_screwdriver", (0.07, 0.035, 0.035)),
    DexToolBenchObject("eraser", "handle_eraser", (0.09, 0.032, 0.01)),
    DexToolBenchObject("eraser", "flat_eraser", (0.10, 0.028, 0.05)),
    DexToolBenchObject("spatula", "flat_spatula", (0.2, 0.015, 0.0075)),
    DexToolBenchObject("spatula", "spoon_spatula", (0.12, 0.02, 0.02)),
    DexToolBenchObject("marker", "sharpie_marker", (0.085, 0.022, 0.022)),
    DexToolBenchObject("marker", "staples_marker", (0.12, 0.018, 0.018)),
    DexToolBenchObject("brush", "red_brush", (0.1, 0.02, 0.015)),
    DexToolBenchObject("brush", "blue_brush", (0.12, 0.035, 0.02)),
)
DEXTOOLBENCH_OBJECTS: dict[str, DexToolBenchObject] = {o.name: o for o in _OBJECTS}

_TASKS = {
    "hammer": ("swing_down", "swing_side"),
    "spatula": ("serve_plate", "flip_over"),
    "eraser": ("wipe_smile", "wipe_c"),
    "screwdriver": ("spin_vertical", "spin_horizontal"),
    "marker": ("draw_smile", "write_c"),
    "brush": ("sweep_forward", "sweep_right"),
}
_ORDER = (("hammer", ("claw_hammer", "mallet_hammer")), ("spatula", ("flat_spatula", "spoon_spatula")),
          ("eraser", ("flat_eraser", "handle_eraser")), ("screwdriver", ("long_screwdriver", "short_screwdriver")),
          ("marker", ("sharpie_marker", "staples_marker")), ("brush", ("blue_brush", "red_brush")))
#: Upstream run_all_evals order: (category, object, task).
COMBINATIONS: tuple[tuple[str, str, str], ...] = tuple(
    (cat, name, task) for cat, names in _ORDER for name in names for task in _TASKS[cat]
)
