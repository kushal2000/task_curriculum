"""Interactive HTML capture for cloth-folding training, logged to wandb.

Extends the Play pose viewer with the one thing a rigid-pose viewer cannot show: the sheet. A cloth
has no root transform -- its vertex positions *are* its state -- so it travels as a deformable
channel (static triangle indices plus a per-frame vertex trajectory) rather than as a (T, 7) pose.

**Nothing is uploaded to wandb as an asset.** The sheet is a procedural grid, so its geometry is
plain numbers in the payload: 81 vertices x 3 floats per frame, order 1 KB. The robot's ~41 MB of
STLs are fetched by the browser from the public repo via `--capture_viewer_github_raw_base`, exactly
as the Play viewer already does.

Three things are drawn that the Play viewer has no notion of:

* the moving half, in the colour the renders use for it
* the stationary half, likewise
* the fold target as a translucent ghost -- the same `folded_half_w()` the reward and the success
  criterion are computed from, so what is on screen is what is being optimised

and two things are deliberately NOT drawn. The Play viewer renders the spawned rigid tool at
`object_pose` and a green copy of it at `goal_pose`. The cloth scene used to build that tool pool
(`handle_head_types: ["hammer"]`), the sheet replacing the spawned object, so both were hammers: one inert, one a green hammer sitting at a `goal_viz` marker that
`ClothEnv` moves every step. `draw_rigid_object=False` suppresses them.
This is the same confusion the offscreen renderer had before `_hide_goal_viz`.
"""

from __future__ import annotations

import math
from typing import Any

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
GOAL_OPACITY = 0.5
#: One colour per rigid plate (strip), none of them blue. Repeats after 8.
PLATE_COLORS = (
    (0.95, 0.30, 0.10), (0.98, 0.78, 0.15), (0.20, 0.78, 0.30), (0.85, 0.25, 0.60),
    (0.60, 0.38, 0.18), (0.98, 0.55, 0.05), (0.55, 0.78, 0.12), (0.70, 0.15, 0.20),
)


def _env_shape(b, env_id: int):
    """The env's OWN design: with design variants (``fold_pool.variant_groups``) each env has its own crease
    layout on its group's articulation; ``b.shapes[k]`` is only the group's first design (2026-11-30: the viewer drew
    that template's plates at every env's plate poses -- flaps looked attached by a corner)."""
    k = int(b.pool.active[env_id])
    if getattr(b, "variant_names", None) is not None and getattr(b, "env_design_np", None) is not None:
        return b.designs[int(b.env_design_np[env_id])]
    return b.shapes[k]


def _plate_slabs(env, env_id: int):
    """Rigid plates only: ``(names, slab vertices (P, V, 3) env frame, triangles per plate)`` -- each plate's
    polygon (at this env's length and width) extruded by this env's slab thickness, at its body's pose. ``None``
    on a backend without plates (VBD)."""
    import numpy as np
    import torch

    b = getattr(env, "backend", None)
    pool = getattr(b, "pool", None)
    if pool is None or not hasattr(b, "arts"):
        return None
    k = int(pool.active[env_id])
    shape, art = _env_shape(b, env_id), b.arts[k]
    row = int((pool.members(k) == env_id).nonzero()[0, 0])
    names = list(art.body_names)
    pos, quat = pool._pose(art)  # (instances, bodies, 3), wxyz
    xy = b.xy_scale[env_id].detach().cpu().numpy() if getattr(b, "xy_scale", None) is not None else np.ones(2)
    sx, sy = (float(xy), float(xy)) if np.ndim(xy) == 0 else (float(xy[0]), float(xy[1]))
    half_t = 0.5 * float(b.env_slab_np[env_id]) if getattr(b, "env_slab_np", None) is not None else 0.5 * shape.thickness
    origin = env.scene.env_origins[env_id].detach().cpu().numpy()
    out_names, out_verts, out_tris = [], [], []
    for pl in shape.plates:
        i = names.index(f"slat_{pl.name}")
        poly = np.asarray(pl.polygon, float) * np.array([sx, sy])
        n = len(poly)
        local = np.concatenate([np.c_[poly, np.full(n, -half_t)], np.c_[poly, np.full(n, half_t)]])
        w, x, y, z = (float(v) for v in quat[row, i].detach().cpu().numpy())
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        out_verts.append(local @ R.T + pos[row, i].detach().cpu().numpy() - origin)
        tris = [(0, j + 1, j) for j in range(1, n - 1)]                       # bottom
        tris += [(n, n + j, n + j + 1) for j in range(1, n - 1)]              # top
        for j in range(n):                                                    # sides
            a, c = j, (j + 1) % n
            tris += [(a, c, n + c), (a, n + c, n + a)]
        out_names.append(pl.name)
        out_tris.append(tris)
    return out_names, out_verts, out_tris


def _kabsch(src, dst):
    """``(R, t)`` with ``R @ src_i + t ~ dst_i`` (least squares, no reflection)."""
    import numpy as np

    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cd - r @ cs


def _goal_plate_slabs(env, env_id: int, cur_verts):
    """Each plate's slab at the GOAL the task scores (``ClothTask.goal_now_w``), as the Play viser draws it: the
    design posed by its own kinematics at the goal's hinge angles (``FoldShape.transforms``), then the whole posed
    grid fitted rigidly onto the goal grid. Per plate, a fit of its own points would be undetermined for a strip
    whose points lie on one line (it would copy the current plate's tilt). ``None`` when there is no goal."""
    import numpy as np

    from isaacsimenvs.tasks.cloth.backends.rigid.assets import JOINT_PREFIX
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_states as fst

    b = env.backend
    task = getattr(env, "task", None)
    if task is None or not hasattr(task, "goal_now_w"):
        return None
    geo = task.geometry
    g = geo._active_goal_tasks()
    if g is None:
        return None
    k = int(b.pool.active[env_id])
    L, W, t = float(b.env_size_np[env_id]), float(b.env_width_np[env_id]), float(b.env_slab_np[env_id])
    # Partial folds (goal_random fold_frac_edges): the goal is the moving piece turned frac x its fold about the crease.
    frac = 1.0 if getattr(g, "frac", None) is None else round(float(g.frac[env_id]), 4)
    key = (int(g.task[env_id]), k, _env_shape(b, env_id).name, L, W, t, frac)
    cache = getattr(b, "_viewer_goal_pose", None)
    if cache is None or cache[0] != key:
        shape = fs.sized(_env_shape(b, env_id).name, L, t, width=W)
        q = g.m_q_signed[key[0], 0].detach().cpu().numpy()
        names = list(b.arts[k].joint_names)
        ang = {h.child: float(q[names.index(f"{JOINT_PREFIX}{h.child}")]) for h in shape.hinges}
        grid = fst.state_grid(shape, [ang[h.child] for h in shape.hinges], int(geo.layout.resolution))
        tf = shape.transforms(ang)
        fit = None   # which grid points the goal fit uses (None: all)
        if frac < 1.0:
            # Each plate the full fold moves (a half turn about the crease: x -> R x + t, the crease where (I - R) x = t)
            # turned frac of it; the others flat. The fit then uses the points the fold leaves in place.
            flat = fst.state_grid(shape, [0.0] * len(shape.hinges), int(geo.layout.resolution))
            part = partial_plate_transforms(shape, tf, frac)
            tf, grid = part, flat
            fit = ~g.moving[key[0]].detach().cpu().numpy().astype(bool)
        h = 0.5 * t
        local = {}
        for pl in shape.plates:
            poly = np.asarray(pl.polygon, float)
            n = len(poly)
            local[pl.name] = np.concatenate([np.c_[poly, np.full(n, -h)], np.c_[poly, np.full(n, h)]])
        cache = b._viewer_goal_pose = (key, (grid, fit), tf, local)
    _, (grid, fit), tf, local = cache
    origin = env.scene.env_origins[env_id].detach().cpu().numpy()
    goal = task.goal_now_w(env.fold_view())[env_id].detach().cpu().numpy() - origin
    grid = np.asarray(grid, float)
    rk, tk = _kabsch(grid, goal) if fit is None else _kabsch(grid[fit], goal[fit])
    out = []
    for pl in _env_shape(b, env_id).plates:
        if pl.name not in tf or pl.name not in local:
            return None
        r, tt = tf[pl.name]
        out.append(local[pl.name] @ (rk @ r).T + (rk @ tt + tk))
    return out


def partial_plate_transforms(shape, tf, frac: float) -> dict:
    """Partial folds (goal_random ``fold_frac_edges``): ``{plate: (R, t)}`` of the goal at fold fraction ``frac``
    from ``tf``, the full fold's (``FoldShape.transforms``): each plate the full fold moves (a half turn about the
    crease: x -> R x + t, the crease where (I - R) x = t) turned ``frac`` of it, towards lifting; the others flat."""
    import numpy as np

    part = {}
    for pl in shape.plates:
        r, tt = tf[pl.name]
        if np.allclose(r, np.eye(3), atol=1e-6):
            part[pl.name] = (np.eye(3), np.zeros(3))
            continue
        u = r + np.eye(3)
        u = u[:, int(np.argmax(np.linalg.norm(u, axis=0)))]
        u = u / max(np.linalg.norm(u), 1e-12)
        a = 0.5 * tt
        a = a - u * float(a @ u)
        ru = _rodrigues_np(u, math.pi / 2)
        c = np.asarray(pl.polygon, float).mean(axis=0)
        if (ru @ (np.r_[c, 0.0] - a) + a)[2] < 0.0:
            u = -u
        rf = _rodrigues_np(u, frac * math.pi)
        part[pl.name] = (rf, a - rf @ a)
    return part


def _rodrigues_np(u, ang):
    import numpy as np

    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(ang) * k + (1.0 - math.cos(ang)) * (k @ k)


def _problem_label(env, env_id: int) -> str:
    """What this env is running: goal_random's case and bucket, the geometry, the material, the error now."""
    b = env.backend
    parts = []
    gr = getattr(env, "goal_random", None)
    if gr is not None:
        names = getattr(gr, "_viewer_bucket_names", None)
        if names is None:
            names = gr._viewer_bucket_names = gr.bucket_names()
        k = int(gr.bucket[env_id])
        parts.append(names[k % gr.K] if k >= 0 else "fold in place (a move with no feasible goal, not scored)")
        gtk = getattr(env.backend, "goal_tasks", None)
        if getattr(gtk, "frac", None) is not None and k >= 0 and not bool(gr._dec_all["move"][k % gr.K]):
            f = float(gtk.frac[env_id])
            parts.append("full fold" if f >= 1.0 else f"partial fold {100 * f:.0f}% ({180 * f:.0f} deg)")
    try:
        nm = _env_shape(b, env_id).name
        parts.append(f"{nm} {100 * float(b.env_size_np[env_id]):.1f}x{100 * float(b.env_width_np[env_id]):.1f} cm, "
                     f"slab {1000 * float(b.env_slab_np[env_id]):.1f} mm")
    except Exception:  # noqa: BLE001 - a backend without plates (VBD)
        pass
    mf = getattr(b, "material_fixed", None)
    if mf is not None:
        dens = float(env.cfg.rigid_cloth.density)
        parts.append(f"c {1000 * float(mf['c'][env_id]):.1f} mm, w {dens * float(mf['mass'][env_id]):.2f} kg/m2, "
                     f"tau {float(mf['tau'][env_id]):.2f} s")
    od = getattr(getattr(env, "task", None), "ordered_dist", None)
    if od is not None:
        parts.append(f"error {1000 * float(od[env_id]):.1f} mm")
    parts.append(f"step {int(env.episode_length_buf[env_id])}")
    return " | ".join(parts)


def capture_cloth_viewer_frame(env, env_id: int) -> dict[str, Any]:
    """One frame: everything the Play viewer captures, plus the sheet and its fold target."""
    frame = capture_pose_viewer_frame(env, env_id)
    origin = env.scene.env_origins[env_id]

    parts = env.cloth_points_w()[env_id] - origin
    frame["cloth_vertices"] = parts.detach().cpu().numpy().tolist()
    # The ghost is the goal, over every particle of the moving half rather than the four scored
    # keypoints -- `folded_half_w` shares its construction with `fold_targets_w`, so the drawing cannot
    # drift from the criterion.
    ghost = env.folded_half_w()[env_id] - origin
    frame["goal_vertices"] = ghost.detach().cpu().numpy().tolist()
    # Reported so the HTML caption can carry the same numbers as the mp4 HUD.
    slabs = _plate_slabs(env, env_id)
    if slabs is not None:
        frame["plate_names"], verts, frame["plate_tris"] = slabs
        frame["plate_vertices"] = [v.tolist() for v in verts]
        goal_slabs = _goal_plate_slabs(env, env_id, verts)
        if goal_slabs is not None:
            frame["goal_plate_vertices"] = [v.tolist() for v in goal_slabs]
    frame["problem"] = _problem_label(env, env_id)
    frame["fold_err"] = float(env.fold_error()[env_id])
    frame["footprint"] = float(env.footprint_ratio()[env_id])
    return frame


class ClothPoseViewerWrapper(PlayPoseViewerWrapper):
    """Play viewer plus the cloth sheet and its fold target. A capture starts at an episode start and runs
    ``capture_len`` frames, on through the episodes after it."""

    span_episodes = True

    def _capture_frame(self):  # pragma: no cover - exercised in training
        return capture_cloth_viewer_frame(self.env.unwrapped, self.env_id)

    def _build_html(self, frames: list[dict[str, Any]]) -> str:
        import numpy as np

        from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh, half_indices, half_mesh

        inner = self.env.unwrapped
        c = inner.cfg.cloth
        _, sheet_tris = grid_mesh(float(c.size), int(c.resolution))
        _, ghost_tris = half_mesh(float(c.size), int(c.resolution), c.fold_axis)

        sheet = np.asarray([f["cloth_vertices"] for f in frames], dtype=float)
        ghost = np.asarray([f["goal_vertices"] for f in frames], dtype=float)

        # Split the sheet by which half each triangle belongs to, by MAJORITY vertex. An
        # all-three test leaves every triangle touching the excluded hinge row unclassified --
        # a quarter of the sheet -- which reads as a third stripe rather than two halves.
        moving = set(half_indices(int(c.resolution), c.fold_axis, positive=True))
        tri = np.asarray(sheet_tris, dtype=int).reshape(-1, 3)
        in_moving = np.isin(tri, list(moving)).sum(axis=1) >= 2

        if frames and "plate_vertices" in frames[0]:
            # Rigid plates: each plate as the slab it is (its own thickness), one colour per plate.
            # Rigid plates: each plate as the slab it is, one colour per plate -- now ("current") and at the goal
            # the task scores ("goal"): the same plates, same colours, posed at the goal; the viewer toggles each
            # and sets the goal's opacity. The env's geometry is fixed, so frames of later episodes match.
            deformables = {}
            has_goal = all("goal_plate_vertices" in f for f in frames)
            for p_i, name in enumerate(frames[0]["plate_names"]):
                idx = np.asarray(frames[0]["plate_tris"][p_i], dtype=int).reshape(-1).tolist()
                col = PLATE_COLORS[p_i % len(PLATE_COLORS)]
                deformables[f"plate_{name}"] = {
                    "indices": idx, "vertices": np.asarray([f["plate_vertices"][p_i] for f in frames], dtype=float),
                    "color": col, "group": "current",
                }
                if has_goal:
                    deformables[f"goal_plate_{name}"] = {
                        "indices": idx,
                        "vertices": np.asarray([f["goal_plate_vertices"][p_i] for f in frames], dtype=float),
                        "color": col, "opacity": GOAL_OPACITY, "group": "goal",
                    }
            if not has_goal:
                deformables["fold_goal"] = {"indices": ghost_tris, "vertices": ghost, "color": GOAL_COLOR,
                                            "opacity": GOAL_OPACITY, "group": "goal"}
            return build_pose_viewer_html(
                frames=frames, object_urdf_text=self._object_urdf_text, table_urdf_text=self._table_urdf_text,
                object_urdf_path=self._object_urdf_path, table_urdf_path=self._table_urdf_path,
                github_raw_base=self.github_raw_base, url_check=self.url_check, draw_rigid_object=False,
                deformables=deformables, frame_labels=[f.get("problem", "") for f in frames],
            )
        return build_pose_viewer_html(
            frames=frames,
            object_urdf_text=self._object_urdf_text,
            table_urdf_text=self._table_urdf_text,
            object_urdf_path=self._object_urdf_path,
            table_urdf_path=self._table_urdf_path,
            github_raw_base=self.github_raw_base,
            url_check=self.url_check,
            # The sheet is the manipuland, not the spawned rigid tool -- see the note in
            # `build_pose_viewer_html`. Without this the viewer draws a hammer at `object_pose`
            # and a green hammer at `goal_pose`, on top of the three cloth channels below.
            draw_rigid_object=False,
            deformables={
                "cloth_moving": {
                    "indices": tri[in_moving].reshape(-1).tolist(),
                    "vertices": sheet,
                    "color": MOVING_COLOR,
                },
                "cloth_stationary": {
                    "indices": tri[~in_moving].reshape(-1).tolist(),
                    "vertices": sheet,
                    "color": STATIONARY_COLOR,
                },
                "fold_goal": {
                    "indices": ghost_tris,
                    "vertices": ghost,
                    "color": GOAL_COLOR,
                    "opacity": GOAL_OPACITY,
                },
            },
        )
