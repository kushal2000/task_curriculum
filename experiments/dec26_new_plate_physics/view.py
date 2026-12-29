"""live_viser for this study's policies: dec27_agentReset/view_modes.py (finger forces, fold direction, drift limit) for runs without a reset
bank. Every finger is marked by its force on the moving half: red on the inner face, blue on the outer face, grey for none.
Run by view.sh."""
import math
import sys
from pathlib import Path

import torch

from isaacsimenvs.scripts.visualization.live_viser import app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dec27_agentReset"))
run, app.main = app.main, lambda: None      # view_modes starts the viewer when it is imported
import view_modes as vm  # noqa: E402

app.main = run
DIRECTIONS = {"随机（和训练一样）": None, "上->下 90°": 1, "下->上 270°": 3, "侧向 0°": 0, "侧向 180°": 2}
base_feature = vm.make_feature


def make_feature(Feature):
    class Modes(base_feature(Feature)):
        def _wrap_bank(self, bank):
            pass

        def _wrap_place(self, inner):
            super()._wrap_place(inner)
            turned, half = inner.backend.pool.place, inner.backend.table_half
            origins, margin = inner.scene.env_origins, float(inner.cfg.reset.sheet_table_margin)

            def place(env_ids, centre_xy, yaw):
                if self.direction is not None:       # a turned sheet needs other room: back inside the table
                    size, origin = inner.task.sheet_size()[env_ids], origins[env_ids, :2]
                    reach = 0.5 * size * 2 ** 0.5 + margin
                    room = torch.stack([(h - reach).clamp(min=0.0) for h in half], dim=-1)
                    centre_xy = origin + torch.minimum(torch.maximum(centre_xy - origin, -room), room)
                turned(env_ids, centre_xy, yaw)

            inner.backend.pool.place = place

        def scene_gui(self):
            gui = self.v.server.gui
            with gui.add_folder("模式"):
                direction = gui.add_dropdown("折的方向", list(DIRECTIONS))
                slide = gui.add_slider("允许漂移 [cm]", 2.0, 30.0, 1.0, 12.0)

            @direction.on_update
            def _(_e):
                self.direction = DIRECTIONS[direction.value]
                self.v.reset_all = True

            @slide.on_update
            def _(_e):
                self.max_slide = float(slide.value) / 100.0

        def after_step(self, ended):
            while not self.v.server.get_clients():   # nobody watches: leave the GPU to the other viewer
                vm.time.sleep(0.2)
            fold = self.inner.task.termination_reasons["fold"]
            self.update_fold_direction()
            for w in range(self.v.n_env):
                if bool(ended[w]) and self.running[w] is not None:
                    tally = self.count[self.running[w]]
                    tally[0] += int(fold[w])
                    tally[1] += 1
                self.running[w] = (self.v.policy_name, 0)

        def hud(self, w):
            task = self.inner.task
            down = float(task.finger_force_vector[w, :, 2].sum())        # the half on the fingers: up = the fingers press down
            rows = [("折的方向", f"{90 * int(self.fold_direction[w])}°"),
                    ("折角", f"**{math.degrees(float(self.inner.backend.crease_angle()[w])):.0f}°**"),
                    ("五指合计向下压", f"**{down:.1f} N**"),
                    *((name, "没发力" if colour == vm.NONE else f"{'🔴 内侧' if colour == vm.INNER else '🔵 外侧'} **{force:.1f} N**")
                      for name, (force, colour) in zip(self.finger_names, self.finger_state(w))),
                    ("漂移", f"**{100 * float(task.drift[w]):.1f} cm** / 允许 {100 * self.max_slide:.0f} cm")]
            return rows + [(policy, f"折成 {folds} / {episodes}") for (policy, *_), (folds, episodes, _p) in sorted(self.count.items())]

    return Modes


vm.make_feature = make_feature
app.main()
