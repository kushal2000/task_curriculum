"""live_viser for the strips / diag policies, with the kind of start, the fold direction and the slide limit picked in the browser.

Every finger is marked by its force on the moving half: red on the inner face, blue on the outer face, grey for none; "夹住" is the
pinch reward's own test. Run by view_modes.sh. Nothing in the env's own code is changed: the choices wrap the bank's draw, the sheet's placement and the gate.
"""
import math
import time
from collections import defaultdict

import torch
from fold_direction import fold_direction  # this folder's

from isaacsimenvs.scripts.visualization.live_viser import app, policies

STARTS = {"home（手在远处）": "home", "平铺（手在板边）": "flat", "抬起（已夹住）": "lifted"}
DIRECTIONS = {"随机": None, "上到下（90°）": 1, "右到左（0°）": 0, "左到右（180°）": 2, "下到上（270°）": 3}
BANK_DIRECTION = {0: 3, 1: 0, 2: 2, 3: 1}   # the task's fold direction (quarter turns) -> the bank's number for it (from its sheets' headings)

FINGERS = {"thumb": "拇指", "index": "食指", "middle": "中指", "ring": "无名指", "pinky": "小指"}
INNER, OUTER, NONE = (230, 40, 40), (40, 90, 240), (150, 150, 150)
MIN_FORCE = 0.1   # N, as the pinch reward counts a finger


def make_feature(Feature):
    class Modes(Feature):
        def __init__(self, viewer):
            super().__init__(viewer)
            inner = self.inner = viewer.inner
            self.start, self.direction, self.max_slide = "home", None, 0.12
            self.fold_direction = torch.zeros(viewer.n_env, dtype=torch.long, device=inner.device)
            self.count = defaultdict(lambda: [0, 0, 0])       # (policy, start) -> [folds, episodes, folds with a pinch]
            self.running = [None] * viewer.n_env              # what each env's running episode was started as
            self.pinch_run = torch.zeros(viewer.n_env, dtype=torch.long, device=inner.device)       # steps in a row
            self.was_pinched = torch.zeros(viewer.n_env, dtype=torch.bool, device=inner.device)     # 5 in a row, this episode
            link_names = inner.backend.robot_spec.fingertip_link_names
            self.finger_names = [next((zh for en, zh in FINGERS.items() if en in name), name) for name in link_names]
            self.tip_ids = [inner.robot.body_names.index(name) for name in link_names]
            moving = inner.task.geometry.moving_idx
            rest = torch.as_tensor(inner.backend.sheet_layout().rest_local, device=inner.device, dtype=torch.float32)[moving]
            self.moving, self.rest = moving, rest - rest.mean(0)
            self.marks, self.labels = {}, {}
            self._wrap_bank(inner.reset_bank)
            self._wrap_place(inner)
            inner.task.gate = lambda: (self.max_slide, 0.0)

        def _wrap_bank(self, bank):
            kind_of = ["home"] + [name.rsplit(" ", 1)[-1] for name in bank.names[1:]]
            allowed = {k: torch.tensor([float(x == k) for x in kind_of], device=bank.fold_rate.device) for k in STARTS.values()}
            draw = bank.draw

            def weights(can_draw):
                weight = can_draw * allowed[self.start]
                none = weight.sum(-1) == 0                    # no such state for this size (and direction): from home
                weight[none, 0] = 1.0
                return weight

            def draw_direction(env_ids):
                if self.direction is None or self.start == "home":
                    return draw(env_ids)
                end_state = bank.end_state
                other = torch.arange(bank.num_directions, device=end_state.device) != BANK_DIRECTION[self.direction]
                bank.end_state = torch.where(other, bank.first_state, end_state)       # no states in the other directions
                try:
                    return draw(env_ids)
                finally:
                    bank.end_state = end_state

            bank._family_weights, bank.draw = weights, draw_direction

        def _wrap_place(self, inner):
            """A home start in the chosen direction: the drawn heading turned by quarter turns (the sheets are square)."""
            geometry, pool = inner.task.geometry, inner.backend.pool
            rest = torch.as_tensor(inner.backend.sheet_layout().rest_local, dtype=torch.float32).cpu()
            travel = rest[geometry.stationary_idx.cpu(), :2].mean(0) - rest[geometry.moving_idx.cpu(), :2].mean(0)
            travel_angle = math.atan2(float(travel[1]), float(travel[0]))
            place = pool.place

            def place_turned(env_ids, centre_xy, yaw):
                if self.direction is not None:
                    now = torch.round((yaw + travel_angle) / (0.5 * math.pi)).long() % 4
                    yaw = yaw + (self.direction - now) * 0.5 * math.pi
                place(env_ids, centre_xy, yaw)

            pool.place = place_turned

        def update_fold_direction(self):
            """Read while the sheet is flat, kept once it has landed (``drift_anchored``)."""
            now = fold_direction(self.inner.task, self.inner._step_state[1])
            self.fold_direction = torch.where(self.inner.task.drift_anchored, self.fold_direction, now)

        def scene_gui(self):
            gui = self.v.server.gui
            with gui.add_folder("模式"):
                start = gui.add_dropdown("起点", list(STARTS))
                direction = gui.add_dropdown("折的方向", list(DIRECTIONS))
                slide = gui.add_slider("允许滑 [cm]", 2.0, 30.0, 1.0, 12.0)

            @start.on_update
            def _(_e):
                self.start = STARTS[start.value]
                self.v.reset_all = True

            @direction.on_update
            def _(_e):
                self.direction = DIRECTIONS[direction.value]
                self.v.reset_all = True

            @slide.on_update
            def _(_e):
                self.max_slide = float(slide.value) / 100.0

        def after_step(self, ended):
            while not self.v.server.get_clients():            # nobody watches: leave the GPU to the other sheet's viewer
                time.sleep(0.2)
            task, family = self.inner.task, self.inner.reset_bank.start_kind(torch.arange(self.v.n_env, device=self.inner.device)).tolist()
            fold = task.termination_reasons["fold"]
            self.update_fold_direction()
            for w in range(self.v.n_env):
                if bool(ended[w]) and self.running[w] is not None:
                    tally = self.count[self.running[w]]
                    tally[0] += int(fold[w])
                    tally[1] += 1
                    tally[2] += int(fold[w]) * int(self.was_pinched[w])
                self.running[w] = (self.v.policy_name, list(STARTS)[family[w]])
            self.pinch_run = torch.where(task.pinched() & ~ended, self.pinch_run + 1, 0)
            self.was_pinched = (self.was_pinched | (self.pinch_run >= 5)) & (self.inner.episode_length_buf > 1)

        def finger_state(self, w):
            """Per finger ``(force [N], colour)``; the inner face is the one that ends up against the other half."""
            points = self.inner._step_state[1].points_w[w, self.moving]
            points = points - points.mean(0)
            up = torch.linalg.cross(self.rest[:, 0] @ points, self.rest[:, 1] @ points)     # the half's upper side when flat = inner
            force = self.inner.task.finger_force_vector[w]                                  # of the half on the finger
            strength, along = force.norm(dim=-1).tolist(), (force @ up).tolist()
            return [(f, NONE if f < MIN_FORCE else INNER if a > 0 else OUTER) for f, a in zip(strength, along)]

        def clear(self):
            self.marks, self.labels = {}, {}

        def draw(self, w):
            scene = self.v.server.scene
            tips = self.inner.robot.data.body_pos_w[w, self.tip_ids].cpu().numpy() - self.v.origins[w]
            for k, (force, colour) in enumerate(self.finger_state(w)):
                if k not in self.marks or self.marks[k][1] != colour:
                    self.marks[k] = (scene.add_icosphere(f"/w/finger{k}", radius=0.012, color=colour, position=tips[k]), colour)
                self.marks[k][0].position = tips[k]
                text = f"{self.finger_names[k]} {force:.1f} N" if colour != NONE else ""
                if self.labels.get(k) != text:
                    scene.add_label(f"/w/finger{k}/force", text, position=(0.0, 0.0, 0.03), visible=bool(text))
                    self.labels[k] = text

        def hud(self, w):
            task = self.inner.task
            rows = [("起点", f"**{self.running[w][1]}**" if self.running[w] else "-"),
                    ("折的方向", [name for name, turns in DIRECTIONS.items() if turns == int(self.fold_direction[w])][0]),
                    ("折角", f"**{math.degrees(float(self.inner.backend.crease_angle()[w])):.0f}°**"),
                    ("夹住（拇指 + 至少 1 指）", "**是**" if bool(task.pinched()[w]) else "否"),
                    *((name, "没发力" if colour == NONE else f"{'🔴 内侧' if colour == INNER else '🔵 外侧'} **{force:.1f} N**")
                      for name, (force, colour) in zip(self.finger_names, self.finger_state(w))),
                    ("滑了", f"**{100 * float(task.drift[w]):.1f} cm** / 允许 {100 * self.max_slide:.0f} cm")]
            for (policy, start), (folds, episodes, pinched_folds) in sorted(self.count.items()):
                rows.append((policy, f"{start}：折成 {folds} / {episodes}，其中夹过 {pinched_folds}"))
            return rows

    return Modes


players_init = policies.Players.__init__


def players_init_with_modes(self, *args, **kwargs):
    from isaacsimenvs.scripts.visualization.live_viser import viewer
    from isaacsimenvs.scripts.visualization.live_viser.feature import Feature

    viewer.OUTCOMES = (*viewer.OUTCOMES, "off_table", "finger_penetration", "airborne")
    build_gui = viewer.LiveViewer._gui

    labels = {"show env": "板子大小", "policy": "策略"}

    def build_gui_with_modes(self):
        self.features.insert(0, make_feature(Feature)(self))
        self.pool.env_label = lambda w: f"{100 * self.pool.sizes[w]:.1f} cm (#{w})"
        gui, add_dropdown = self.server.gui, self.server.gui.add_dropdown
        gui.add_dropdown = lambda label, *args, **kwargs: add_dropdown(labels.get(label, label), *args, **kwargs)
        build_gui(self)
        gui.add_dropdown = add_dropdown

    viewer.LiveViewer._gui = build_gui_with_modes
    players_init(self, *args, **kwargs)


if __name__ == "__main__":
    policies.Players.__init__ = players_init_with_modes
    app.main()
