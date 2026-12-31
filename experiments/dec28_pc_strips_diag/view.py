"""live_viser for the point-cloud policies: design, size, fold direction and slide limit are picked in the browser, every finger is marked
by its force on the moving half (dec27_agentReset/view_modes.py: red inner face, blue outer face, grey none), folds are counted per
policy and design. All starts are from home. A viewer nobody watches pauses (they share one GPU). Run by view.sh, view_deployed.sh.
First choices of the menus: VIEW_DESIGN=<d0..d4>, VIEW_DIRECTION=<0|90|180|270>, VIEW_SLIDE=<cm>."""
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from isaacsimenvs.scripts.visualization.live_viser import app, policies
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec27_agentReset"))
from view_modes import INNER, NONE, make_feature  # noqa: E402

DIRECTIONS = {"随机": None, "0° 侧向": 0, "90° 上->下": 1, "180° 侧向": 2, "270° 下->上": 3}
FIRST_DESIGN = int(os.environ.get("VIEW_DESIGN", "d0")[1:])
FIRST_DIRECTION = next(k for k in DIRECTIONS if k.startswith(os.environ.get("VIEW_DIRECTION", "随机")))
FIRST_SLIDE = float(os.environ.get("VIEW_SLIDE", 6.0))

SIZES = 5                     # sheets per design, evenly over the family's square sizes
NOTE = {"strips_d0": "：4 块", "strips_d1": "：6 块", "strips_d2": "：8 块（teacher 的）", "strips_d3": "：12 块", "strips_d4": "：16 块",
        "center_precise_diag_d1": "（只练这个）"}
DESIGNS = []                  # env w carries DESIGNS[w // SIZES]


def assign_in_order(families, num_envs, seed, designs=None, aspects=None):
    """In place of ``fold_families.assign``: design by design, small to large."""
    (name,) = families
    fam = fold_families.load_family(name)
    square = sorted((side, g) for g, (side, aspect) in enumerate(fam.geometries) if abs(aspect - 1.0) < 1e-9)
    picked = [square[k] for k in np.linspace(0, len(square) - 1, SIZES).round().astype(int)]
    rows = [(d, g, side, fam.shape_for(d, g)) for d in sorted(fam.designs) for side, g in picked]
    if len(rows) != num_envs:
        raise ValueError(f"--num_envs must be {len(rows)} ({len(fam.designs)} designs x {SIZES} sizes)")
    DESIGNS[:] = [f"{d}{NOTE.get(f'{name}_{d}', '')}" for d in sorted(fam.designs)]
    names = list(dict.fromkeys(r[3] for r in rows))
    return fold_families.FamilyAssignment(
        shape_names=names, env_shape=np.array([names.index(r[3]) for r in rows]), env_size=np.array([r[2] for r in rows]),
        env_family=np.zeros(num_envs, dtype=np.int64), env_design=[r[0] for r in rows],
        env_geometry=np.array([r[1] for r in rows]), families=[fam])


def make_view(Feature):
    class View(make_feature(Feature)):
        def __init__(self, viewer):
            super().__init__(viewer)
            self.max_slide = FIRST_SLIDE / 100.0
            self.direction = DIRECTIONS[FIRST_DIRECTION]
            viewer.world = FIRST_DESIGN * SIZES + SIZES // 2
            self.count = defaultdict(lambda: [0, 0])      # (policy, design) -> [folds, episodes]

        def _wrap_bank(self, bank):                       # from home only
            pass

        def scene_gui(self):
            gui, v = self.v.server.gui, self.v
            sizes = [f"{100 * v.pool.sizes[k]:.0f} cm" for k in range(SIZES)]
            design = gui.add_dropdown("板子设计", DESIGNS, initial_value=DESIGNS[FIRST_DESIGN])
            size = gui.add_dropdown("板子大小", sizes, initial_value=sizes[SIZES // 2])
            direction = gui.add_dropdown("折的方向", list(DIRECTIONS), initial_value=FIRST_DIRECTION)
            slide = gui.add_slider("允许滑 [cm]", 2.0, 30.0, 1.0, FIRST_SLIDE)

            def show(_e):
                v.world = DESIGNS.index(design.value) * SIZES + sizes.index(size.value)
                v.rebuild = True

            design.on_update(show)
            size.on_update(show)

            @direction.on_update
            def _(_e):
                self.direction = DIRECTIONS[direction.value]
                v.reset_all = True

            slide.on_update(lambda _e: setattr(self, "max_slide", float(slide.value) / 100.0))

        def after_step(self, ended):
            while not self.v.server.get_clients():
                time.sleep(0.2)
            self.update_fold_direction()
            fold = self.inner.task.termination_reasons["fold"]
            for w in ended.nonzero(as_tuple=True)[0].tolist():
                tally = self.count[self.v.active, DESIGNS[w // SIZES]]
                tally[0] += int(fold[w])
                tally[1] += 1

        def hud(self, w):
            task = self.inner.task
            rows = [("板子", f"**{DESIGNS[w // SIZES]}**，{100 * self.v.pool.sizes[w]:.0f} cm"),
                    ("折的方向", f"{90 * int(self.fold_direction[w])}°"),
                    ("折角", f"**{math.degrees(float(self.inner.backend.crease_angle()[w])):.0f}°**"),
                    ("滑了", f"**{100 * float(task.drift[w]):.1f} cm** / 允许 {100 * self.max_slide:.0f} cm"),
                    ("夹住（拇指 + 至少 1 指）", "**是**" if bool(task.pinched()[w]) else "否"),
                    *((name, "没发力" if colour == NONE else f"{'🔴 内侧' if colour == INNER else '🔵 外侧'} **{force:.1f} N**")
                      for name, (force, colour) in zip(self.finger_names, self.finger_state(w)))]
            return rows + [(policy, f"{design}：折成 {folds} / {episodes}") for (policy, design), (folds, episodes) in sorted(self.count.items())]

    return View


players_init = policies.Players.__init__


def players_init_with_view(self, *args, **kwargs):
    from isaacsimenvs.scripts.visualization.live_viser import viewer
    from isaacsimenvs.scripts.visualization.live_viser.feature import Feature

    viewer.OUTCOMES = (*viewer.OUTCOMES, "off_table", "finger_penetration", "airborne")
    build_gui = viewer.LiveViewer._gui

    def build_gui_with_view(self):
        self.features = [make_view(Feature)(self)] + [f for f in self.features if f is not self.pool]      # one design per env: no shape menu
        gui, add_dropdown = self.server.gui, self.server.gui.add_dropdown

        def add(label, *a, **k):
            menu = add_dropdown({"policy": "策略", "start pose": "起始位置"}.get(label, label), *a, visible=label != "show env", **k)
            if label == "start pose":
                @menu.on_update
                def _(_e):
                    time.sleep(0.2)                       # after the viewer's own callback has set the start
                    self.reset_all = True
            return menu

        gui.add_dropdown = add
        build_gui(self)
        gui.add_dropdown = add_dropdown

    viewer.LiveViewer._gui = build_gui_with_view
    players_init(self, *args, **kwargs)


if __name__ == "__main__":
    fold_families.assign = assign_in_order
    policies.Players.__init__ = players_init_with_view
    app.main()
