"""Interactive HTML capture for cloth-folding training, logged to wandb.

Extends the Play pose viewer with the one thing a rigid-pose viewer cannot show: the sheet. A cloth
has no root transform -- its vertex positions *are* its state -- so it travels as a deformable
channel (static triangle indices plus a per-frame vertex trajectory) rather than as a (T, 7) pose.

**Nothing is uploaded to wandb as an asset.** The sheet is a procedural grid, so its geometry is
plain numbers in the payload: 81 vertices x 3 floats per frame, order 1 KB. The robot's ~41 MB of
STLs are fetched by the browser from the public repo via `--capture_viewer_github_raw_base`, exactly
as the Play viewer already does.

What is drawn that the Play viewer has no notion of:

* VBD cloth: the particle grid as one mesh, its moving half and its stationary half in the colours
  the renders use for them
* rigid plates (PhysX): every plate of the episode's shape as its own rigid mesh -- the collision
  prism read from the stage, moved by its body's pose, one hue per plate. NOT the grid of points the
  task samples on the plates: meshed, that grid bends smoothly across the creases and reads as a cloth
* the goal as a translucent ghost, from the same construction the success criterion uses: the
  frozen goal sheet (``termination.success: surface``), the matched goal state (goal tasks), or the
  folded half (the stage-1 half fold)

and two things are deliberately NOT drawn. The Play viewer renders the spawned rigid tool at
`object_pose` and a green copy of it at `goal_pose`. The cloth scene used to build that tool pool
(`handle_head_types: ["hammer"]`), the sheet replacing the spawned object, so both were hammers: one inert, one a green hammer sitting at a `goal_viz` marker that
`ClothEnv` moves every step. `draw_rigid_object=False` suppresses them.
This is the same confusion the offscreen renderer had before `_hide_goal_viz`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from isaacsimenvs.scripts.visualization.wandb_viewer.pose_viewer import (
    PlayPoseViewerWrapper,
    build_pose_viewer_html,
    capture_pose_viewer_frame,
)

__all__ = ["ClothPoseViewerWrapper", "capture_cloth_viewer_frame"]

#: Nothing here may be blue -- the table, floor and sky all are.
MOVING_COLOR = (0.95, 0.30, 0.10)      # vermilion: the half that must travel
STATIONARY_COLOR = (0.98, 0.78, 0.15)  # gold: the half that must not
GOAL_COLOR = (0.15, 0.85, 0.35)        # green: where the moving half must end up
GOAL_OPACITY = 0.45


def _goal_ghost(env, env_id: int) -> tuple[str, Any]:
    """``(kind, (M, 3) world points)`` of the goal the success criterion uses: ``sheet`` (the whole
    sheet's grid in its goal state) or ``half`` (the moving half, folded)."""
    task = env.task
    view = env.fold_view()
    if task.surface:
        return "sheet", task.goal_reference_w(view)[env_id]
    goal_tasks = task.geometry.goal_tasks
    if goal_tasks is not None and goal_tasks.task is not None:
        return "sheet", task.geometry.matched_goal_sheet(view)[0][env_id]
    return "half", env.folded_half_w()[env_id]


def capture_cloth_viewer_frame(env, env_id: int, plates=None) -> dict[str, Any]:
    """One frame: everything the Play viewer captures, plus the sheet and its goal.

    ``plates``: ``(PhysxScene, keys)`` on the rigid backend -- the frame then carries the plate
    bodies' poses; without it, the sheet's grid points (VBD)."""
    frame = capture_pose_viewer_frame(env, env_id)
    origin = env.scene.env_origins[env_id]

    if plates is None:
        parts = env.cloth_points_w()[env_id] - origin
        frame["cloth_vertices"] = parts.detach().cpu().numpy().tolist()
    else:
        scene, keys = plates
        poses = scene.poses(env_id, keys)
        o = origin.detach().cpu().numpy()
        frame["plate_poses"] = [(np.asarray(poses[k][0], dtype=np.float64) - o, np.asarray(poses[k][1], dtype=np.float64))
                                for k in keys]
    kind, ghost = _goal_ghost(env, env_id)
    frame["goal_kind"] = kind
    frame["goal_vertices"] = (ghost - origin).detach().cpu().numpy().tolist()
    # Reported so the HTML caption can carry the same numbers as the mp4 HUD.
    frame["fold_err"] = float(env.fold_error()[env_id])
    frame["footprint"] = float(env.footprint_ratio()[env_id])
    return frame


def _rotate_wxyz(quat: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``(T, 4)`` unit quaternions (w, x, y, z) applied to ``(V, 3)`` points -> ``(T, V, 3)``."""
    w, u = quat[:, None, :1], quat[:, None, 1:]
    v = v[None]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _grid_faces(num_points: int) -> list[int]:
    """Triangle indices of a square, row-major grid of ``num_points`` points: two per cell."""
    side = int(round(num_points ** 0.5))
    ij = np.arange(side * side).reshape(side, side)
    a, b, c, d = ij[:-1, :-1].ravel(), ij[:-1, 1:].ravel(), ij[1:, :-1].ravel(), ij[1:, 1:].ravel()
    return np.concatenate((np.stack((a, b, d), 1), np.stack((a, d, c), 1))).reshape(-1).tolist()


class ClothPoseViewerWrapper(PlayPoseViewerWrapper):
    """Play viewer plus the sheet (VBD: the particle mesh; rigid: its plates) and its goal."""

    def __init__(self, env, **kwargs) -> None:
        super().__init__(env, **kwargs)
        inner = self.env.unwrapped
        #: Rigid backend: the stage's collision shapes and body poses (built on the first frame, once
        #: the simulation runs), and the plates of the episode being recorded.
        self._rigid = hasattr(inner.backend, "pool")
        self._scene = None
        self._plates: list = []

    def _capture_frame(self):  # pragma: no cover - exercised in training
        inner = self.env.unwrapped
        if not self._rigid:
            return capture_cloth_viewer_frame(inner, self.env_id)
        if self._scene is None:
            from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene

            self._scene = PhysxScene(inner)
        if not self._frames:
            # The first frame of a rollout: the shape this episode drew. The pool's other shapes are
            # parked away from the table and not drawn.
            root = f"FoldPool{int(inner.backend.pool.active[self.env_id])}/"
            self._plates = [
                s for s in self._scene.shapes(self.env_id) if s.kind == "object" and s.label.startswith(root)
            ]
            if not self._plates:
                raise RuntimeError(f"[cloth_viewer] no plate shapes under {root} in env {self.env_id}")
        return capture_cloth_viewer_frame(inner, self.env_id, plates=(self._scene, [s.key for s in self._plates]))

    def _sheet_channels(self, frames: list[dict[str, Any]]) -> dict:
        """VBD: the particle grid, split by which half each triangle belongs to."""
        from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh, half_indices

        c = self.env.unwrapped.cfg.cloth
        _, sheet_tris = grid_mesh(float(c.size), int(c.resolution))
        sheet = np.asarray([f["cloth_vertices"] for f in frames], dtype=float)
        # By MAJORITY vertex. An all-three test leaves every triangle touching the excluded hinge
        # row unclassified -- a quarter of the sheet -- which reads as a third stripe.
        moving = set(half_indices(int(c.resolution), c.fold_axis, positive=True))
        tri = np.asarray(sheet_tris, dtype=int).reshape(-1, 3)
        in_moving = np.isin(tri, list(moving)).sum(axis=1) >= 2
        return {
            "cloth_moving": {"indices": tri[in_moving].reshape(-1).tolist(), "vertices": sheet, "color": MOVING_COLOR},
            "cloth_stationary": {
                "indices": tri[~in_moving].reshape(-1).tolist(), "vertices": sheet, "color": STATIONARY_COLOR,
            },
        }

    def _plate_channels(self, frames: list[dict[str, Any]]) -> dict:
        """Rigid: one channel per plate shape, its vertices carried by the body's pose every frame."""
        channels = {}
        for j, shape in enumerate(self._plates):
            pos = np.stack([f["plate_poses"][j][0] for f in frames])    # (T, 3)
            quat = np.stack([f["plate_poses"][j][1] for f in frames])   # (T, 4) wxyz
            verts = _rotate_wxyz(quat, np.asarray(shape.verts, dtype=np.float64)) + pos[:, None, :]
            channels[f"plate_{j:02d}_{shape.label.rsplit('/', 1)[-1]}"] = {
                "indices": np.asarray(shape.faces, dtype=int).reshape(-1).tolist(),
                "vertices": verts,
                "color": tuple(float(c) / 255.0 for c in shape.rgb),
            }
        return channels

    def _build_html(self, frames: list[dict[str, Any]]) -> str:
        inner = self.env.unwrapped
        ghost = np.asarray([f["goal_vertices"] for f in frames], dtype=float)
        if frames[0]["goal_kind"] == "sheet":
            ghost_tris = _grid_faces(ghost.shape[1])
        else:
            ghost_tris = inner.folded_half_topology()
        deformables = self._plate_channels(frames) if self._rigid else self._sheet_channels(frames)
        deformables["fold_goal"] = {
            "indices": ghost_tris, "vertices": ghost, "color": GOAL_COLOR, "opacity": GOAL_OPACITY,
        }
        return build_pose_viewer_html(
            frames=frames,
            object_urdf_text=self._object_urdf_text,
            table_urdf_text=self._table_urdf_text,
            object_urdf_path=self._object_urdf_path,
            table_urdf_path=self._table_urdf_path,
            github_raw_base=self.github_raw_base,
            url_check=self.url_check,
            # The sheet is the manipuland, not the spawned rigid tool -- see the note in
            # `build_pose_viewer_html`.
            draw_rigid_object=False,
            deformables=deformables,
            robot_urdf_relative_path=inner.cfg.assets.robot_urdf,
        )
