"""Overlays for any policy: what the fold criterion measures."""

from __future__ import annotations

import numpy as np

from .feature import Feature

GOAL_RGB = (40, 200, 90)
KP_RGB = (255, 165, 25)
GHOST_RGB = (40, 200, 90)
GHOST_POINT_RGB = (20, 150, 60)
FROZEN_GOAL_RGB = (30, 170, 210)
FROZEN_GOAL_POINT_RGB = (15, 110, 150)


def sheet_grid_faces(num_points: int) -> np.ndarray:
    """``(F, 3)`` triangles of a square, row-major particle grid of ``num_points``: two per cell."""
    side = int(round(num_points ** 0.5))
    ij = np.arange(side * side).reshape(side, side)
    a, b, c, d = ij[:-1, :-1].ravel(), ij[:-1, 1:].ravel(), ij[1:, :-1].ravel(), ij[1:, 1:].ravel()
    return np.concatenate((np.stack((a, b, d), 1), np.stack((a, d, c), 1)))


class Keypoints(Feature):
    """The sheet's keypoints (orange) and their fold targets (green): the fold error is their distance."""

    def scene_gui(self) -> None:
        self.show = self.v.server.gui.add_checkbox("keypoints (orange) / fold targets (green)", False)

    def draw(self, w: int) -> None:
        if not self.show.value:
            self.hide("goal_kp", "kp")
            return
        o, inner = self.v.origins[w], self.v.inner
        self.points("goal_kp", inner.fold_targets_w()[w].detach().cpu().numpy() - o, GOAL_RGB, 0.007)
        self.points("kp", inner.cloth_keypoints_w()[w].detach().cpu().numpy() - o, KP_RGB, 0.005)


class GoalGhost(Feature):
    """Goal tasks (``fold_pool.goal_task``): a green ghost of the goal state the fold criterion matches
    best now (the task's own goal, or a look-alike with ``accept_lookalike``), and the task in the HUD."""

    def __init__(self, viewer) -> None:
        super().__init__(viewer)
        self._faces = None

    def scene_gui(self) -> None:
        self.show = self.v.server.gui.add_checkbox("goal tasks: matched goal state (green ghost)", False)

    def _info(self, w: int):
        geo = self.v.inner.task.geometry
        gt = geo.goal_tasks
        if gt is None or gt.task is None:
            return None
        view = self.v.inner.fold_view()
        grid, lookalike = geo.matched_goal_sheet(view)
        return {"name": gt.names[int(gt.task[w])], "des": float(view.designated_error[w]),
                "alt": float(view.lookalike_error[w]), "lookalike": bool(lookalike[w]),
                "grid": grid[w].detach().cpu().numpy()}

    def draw(self, w: int) -> None:
        info = self._info(w) if self.show.value else None
        if info is None:
            self.hide("ghost", "ghost_pts")
            return
        grid = info["grid"] - self.v.origins[w]
        if self._faces is None or self._faces[0] != len(grid):
            self._faces = (len(grid), sheet_grid_faces(len(grid)))
        self.mesh("ghost", grid, self._faces[1], GHOST_RGB, opacity=0.35)
        self.points("ghost_pts", grid, GHOST_POINT_RGB, 0.004)

    def hud(self, w: int) -> list[tuple[str, str]]:
        info = self._info(w)
        if info is None:
            return []
        alt = f"{info['alt'] * 1e3:.1f} mm" if np.isfinite(info["alt"]) else "none"
        matched = "look-alike" if info["lookalike"] else "designated"
        return [("goal task", f"**{info['name']}**, matched **{matched}** "
                              f"(designated {info['des'] * 1e3:.1f} mm, look-alike {alt})")]


class SurfaceGoal(Feature):
    """The surface criterion (``termination.success: surface``, ``mdp/surface_match.py``): the frozen goal
    sheet the criterion compares against (blue ghost, from ``surface.ref_step`` on; before that the live
    goal), and in the HUD this step's distances to it -- after the in-plane placement, layered
    (``surface.layered``, ``mdp/surface_layered.py``) and unlabelled, the criterion's against its tolerance,
    and where it is (the in-place gate's)."""

    def __init__(self, viewer) -> None:
        super().__init__(viewer)
        self._faces = None

    def scene_gui(self) -> None:
        self.show = self.v.server.gui.add_checkbox("surface criterion: frozen goal sheet (blue ghost)", False)

    def draw(self, w: int) -> None:
        if not self.show.value:
            self.hide("frozen_goal", "frozen_goal_pts")
            return
        task = self.v.inner.task
        goal_w = task.goal_reference_w(self.v.inner.fold_view())[w].detach().cpu().numpy()
        goal = goal_w - self.v.origins[w]
        if self._faces is None or self._faces[0] != len(goal):
            self._faces = (len(goal), sheet_grid_faces(len(goal)))
        self.mesh("frozen_goal", goal, self._faces[1], FROZEN_GOAL_RGB, opacity=0.35)
        self.points("frozen_goal_pts", goal, FROZEN_GOAL_POINT_RGB, 0.004)

    def hud(self, w: int) -> list[tuple[str, str]]:
        task = self.v.inner.task
        if not bool(task.goal_is_frozen[w]):
            return [("surface", f"goal freezes at step {int(task.cfg.termination.surface.ref_step)}")]
        tolerance_mm = float(task.surface_tolerance()[w]) * 1e3
        criterion_mm = float(task.surface_dist[w]) * 1e3
        aligned_mm = float(task.aligned_dist[w]) * 1e3
        in_place_mm = float(task.in_place_dist[w]) * 1e3
        verdict = "**within**" if criterion_mm < tolerance_mm else "outside"
        if task.surface_layered:
            return [("surface", f"layered **{criterion_mm:.1f} mm** ({verdict} {tolerance_mm:.1f} mm), "
                                f"unlabelled {aligned_mm:.1f} mm, in place {in_place_mm:.1f} mm")]
        return [("surface", f"aligned **{criterion_mm:.1f} mm** ({verdict} {tolerance_mm:.1f} mm), "
                            f"in place {in_place_mm:.1f} mm")]


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` with ``R @ src_i + t ~ dst_i`` (least squares, no reflection)."""
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cd - r @ cs


class TaskGoal(Feature):
    """The goal the task scores this episode, drawn as the sheet itself in its goal configuration: the same
    plates (slab thickness and all, same colours), posed by the design's kinematics at the goal's hinge angles
    and placed onto the goal sheet the ordered distance and the fold reward measure against
    (``ClothTask.goal_now_w``; rigid fit of the posed particle grid onto it). Its own panel (:meth:`top_gui`):
    shown or not, its opacity, and the current sheet shown or not."""

    def __init__(self, viewer) -> None:
        super().__init__(viewer)
        self.show = None
        self._ep = None   # (task, design, size, width, slab) the posed plates were built for
        self._posed = None

    def top_gui(self) -> None:
        gui = self.v.server.gui
        with gui.add_folder("Goal", expand_by_default=True):
            self.show_sheet = gui.add_checkbox("show current cloth", True)
            self.show = gui.add_checkbox("show goal cloth", True)
            self.opacity = gui.add_slider("goal opacity", 0.0, 1.0, 0.05, 0.5)

            @self.show_sheet.on_update
            def _(_e):
                self.apply_sheet_visibility()

            # While paused nothing steps, so the goal is redrawn on each change (the viewer's loop does it).
            for h in (self.show, self.opacity):
                h.on_update(lambda _e: setattr(self.v, "redraw", True))

    def sheet_visible(self) -> bool:
        return self.show is None or bool(self.show_sheet.value)

    def apply_sheet_visibility(self) -> None:
        for h in getattr(self.v, "object_handles", []):
            h.visible = self.sheet_visible()

    def clear(self) -> None:
        super().clear()
        self._ep = self._posed = None

    def _pose_plates(self, w: int):
        """``(grid (P, 3) sheet frame, {plate: (R, t)})`` of env ``w``'s sheet in its goal state, at its size."""
        from isaacsimenvs.tasks.cloth.backends.rigid.assets import JOINT_PREFIX
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_states as fst

        inner = self.v.inner
        b, geo = inner.backend, inner.task.geometry
        g = geo._active_goal_tasks()
        s = int(b.pool.active[w])
        # Variant groups: the env's own design (its group's articulation carries the group's joints).
        design = b.designs[int(b.env_design_np[w])].name if getattr(b, "variant_names", None) else b.shapes[s].name
        # Partial folds (goal_random fold_frac_edges, the families fold-fraction slider): the moving piece turned
        # frac x its fold about the crease, the rest flat; the fit then uses the points the fold leaves in place.
        frac = 1.0 if getattr(g, "frac", None) is None else round(float(g.frac[w]), 4)
        key = (int(g.task[w]), s, float(b.env_size_np[w]), float(b.env_width_np[w]), float(b.env_slab_np[w]), design, frac)
        if key != self._ep:
            shape = fs.sized(design, key[2], key[4], width=key[3])
            q = g.m_q_signed[key[0], 0].detach().cpu().numpy()
            names = list(b.arts[s].joint_names)
            ang = {h.child: float(q[names.index(f"{JOINT_PREFIX}{h.child}")]) for h in shape.hinges}
            grid = fst.state_grid(shape, [ang[h.child] for h in shape.hinges], int(geo.layout.resolution))
            tf, fit = shape.transforms(ang), None
            if frac < 1.0:
                from isaacsimenvs.scripts.visualization.wandb_viewer.cloth_viewer import partial_plate_transforms

                tf = partial_plate_transforms(shape, tf, frac)
                grid = fst.state_grid(shape, [0.0] * len(shape.hinges), int(geo.layout.resolution))
                fit = ~g.moving[key[0]].detach().cpu().numpy().astype(bool)
            self._ep, self._posed = key, (grid, tf, fit)
        return self._posed

    def draw(self, w: int) -> None:
        shapes = getattr(self.v, "object_shapes", [])
        names = [f"goal_plate{i}" for i in range(len(shapes))]
        geo = self.v.inner.task.geometry
        if self.show is None or not self.show.value or not shapes or geo._active_goal_tasks() is None:
            self.hide(*names)
            return
        inner = self.v.inner
        frozen = getattr(self.v, "frozen", None)  # paused on an ended episode's last frame: its goal
        goal_w = frozen["goal"] if frozen is not None else inner.task.goal_now_w(inner.fold_view())[w].detach().cpu().numpy()
        goal = goal_w - self.v.origins[w]
        grid, tf, fit = self._pose_plates(w)
        grid = np.asarray(grid, float)
        rk, tk = _kabsch(grid, goal) if fit is None else _kabsch(grid[fit], goal[fit])   # posed sheet onto the scored goal
        if getattr(self, "_fit_logged", None) != self._ep:  # once per episode: the posed sheet IS the goal
            self._fit_logged = self._ep
            sel = slice(None) if fit is None else fit   # partial folds: over the points the fold leaves in place
            res = np.linalg.norm(grid[sel] @ rk.T + tk - goal[sel], axis=1).max()
            print(f"[live] goal cloth: posed {len(tf)} plates, max fit residual to the scored goal {1000 * res:.2f} mm", flush=True)
        op = float(self.opacity.value)
        for name, (sh, plate) in zip(names, shapes):
            if plate not in tf:
                self.hide(name)
                continue
            r, t = tf[plate]
            rw, tw = rk @ r, rk @ t + tk
            self.mesh(name, sh.verts @ rw.T + tw, sh.faces, sh.rgb, opacity=op)
