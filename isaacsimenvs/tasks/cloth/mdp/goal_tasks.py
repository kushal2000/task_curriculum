"""The pool's one-fold tasks as tensors, and the fold error against a goal state
(``fold_pool.goal_task``).

``geometry/fold_states.py`` enumerates, per shape, the reachable folded states, the single folds
between them and which states look alike from above. ``GoalTasks`` stacks every shape's tasks into
one table (a task = a global row), holds each env's current task (``task``, drawn by the backend
at every reset) and answers, for a batch of envs each on its own task:

* where the goal sheet is now (``goal_particles``): the goal state carried on the CURRENT pose of
  the particles the fold leaves in place -- the same construction as the stage-1 fold target, so
  the goal follows the sheet when it is dragged or turned;
* the designated fold error: the farthest any moved particle is from its place in that goal;
* the look-alike fold error (``accept_lookalike``): the minimum of that over the goal states that look the same from
  above. Only the designated goal and the ONE alternative whose hinge angles are nearest to the
  sheet's are fitted each step (two batched 3x3 SVDs, whatever the class size).

``FoldGeometry`` (``fold.py``) reads it to derive the fold. Torch only; lengths in metres; grids in the root plate's frame at the nominal sheet size, scaled
in-plane by each env's own factor at use.
"""

from __future__ import annotations

import math

import torch

from ..compiled import compiled
from .geometry import fold_states as ft
from .geometry import fold_states_cache as ftc
from .geometry import rotfit

__all__ = ["GoalTasks", "rigid_fit"]


def rigid_fit(src: torch.Tensor, cur: torch.Tensor, w: torch.Tensor):
    """Weighted least-squares rotation taking ``src`` ``(N, P, 3)`` onto ``cur`` ``(N, P, 3)``
    (weights ``w`` ``(N, P)``): ``(R (N, 3, 3), src centroid, cur centroid)``. A degenerate or
    non-finite fit falls back to the identity, never to NaN or a mirror."""
    w = w.to(src.dtype).unsqueeze(-1)
    total = w.sum(dim=1).clamp(min=1.0)
    cs, cc = (src * w).sum(dim=1) / total, (cur * w).sum(dim=1) / total
    h = torch.einsum("npi,npj->nij", (src - cs.unsqueeze(1)) * w, cur - cc.unsqueeze(1))
    h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
    h = h + 1e-8 * torch.eye(3, device=h.device, dtype=h.dtype).unsqueeze(0)
    r = rotfit.best_rotation(h)  # V diag(1, 1, det(V U^T)) U^T, SVD-free (geometry/rotfit.py)
    bad = ~torch.isfinite(r).all(dim=-1).all(dim=-1)
    r = torch.where(bad.view(-1, 1, 1), torch.eye(3, device=r.device, dtype=r.dtype), r)  # no sync
    return r, cs, cc


def planar_fit(src: torch.Tensor, cur: torch.Tensor, w: torch.Tensor):
    """Weighted least-squares yaw and xy translation taking ``src`` onto ``cur`` (both ``(N, P, 3)``,
    weights ``(N, P)``), closed form (the 2D Kabsch angle, no SVD): ``(R (N, 3, 3) about z, src centroid,
    cur centroid)``. Degenerate weights give yaw 0."""
    w = w.to(src.dtype).unsqueeze(-1)
    total = w.sum(dim=1).clamp(min=1.0)
    cs, cc = (src * w).sum(dim=1) / total, (cur * w).sum(dim=1) / total
    a = (src - cs.unsqueeze(1))[..., :2] * w
    b = torch.nan_to_num(cur - cc.unsqueeze(1), nan=0.0, posinf=0.0, neginf=0.0)[..., :2]
    s = (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(dim=1)
    c = (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]).sum(dim=1)
    yaw = torch.atan2(s, c)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(cy), torch.ones_like(cy)
    r = torch.stack((cy, -sy, zero, sy, cy, zero, zero, zero, one), dim=-1).view(-1, 3, 3)
    return r, cs, cc


def _turn_matrix(u: torch.Tensor, ang) -> torch.Tensor:
    """``(..., 3, 3)`` rotation by ``ang`` about unit ``u`` ``(..., 3)`` (Rodrigues)."""
    ang = torch.as_tensor(ang, dtype=u.dtype, device=u.device).expand(u.shape[:-1])
    z = torch.zeros_like(u[..., 0])
    k = torch.stack((z, -u[..., 2], u[..., 1], u[..., 2], z, -u[..., 0], -u[..., 1], u[..., 0], z), dim=-1)
    k = k.view(*u.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=u.dtype, device=u.device).expand_as(k)
    s, c = torch.sin(ang)[..., None, None], torch.cos(ang)[..., None, None]
    return eye + s * k + (1.0 - c) * (k @ k)


def _turn(x: torch.Tensor, u: torch.Tensor, ang) -> torch.Tensor:
    """``x`` ``(..., P, 3)`` turned by ``ang`` about the unit axis ``u`` ``(..., 3)`` through the origin."""
    return x @ _turn_matrix(u, ang).transpose(-1, -2)


class GoalTasks:
    """See the module doc. ``mode``: ``half_fold`` or ``any_fold`` (``GoalTaskCfg.mode``).
    ``joint_names[s]``: shape ``s``'s hinge joints in the simulator's order, each
    ``joint_prefix + <hinge child>``. ``read_hinge_abs``: ``() -> (N, J)`` |hinge angle| of each
    env's active shape (zero-padded), needed with ``accept_lookalike``."""

    def __init__(
        self, shapes, resolution: int, mode: str, joint_names, joint_prefix: str, device, *,
        accept_lookalike: bool = False, read_hinge_abs=None, on_table: bool = False,
    ) -> None:
        #: The goal on the table (``GoalTaskCfg.on_table``): planar pose only, at ``table_z``.
        self.on_table = bool(on_table)
        #: ``(N,)`` world height of the particles of a sheet lying flat on the table: the table top + half
        #: the slab (measured: to 0.01 mm). Set at every reset (:meth:`set_table_z`); NaN (unset): the goal
        #: follows the sheet's height.
        self.table_z: torch.Tensor | None = None
        #: goal_random (``placement: random``): each env's goal fixed at reset, as a rigid map of its goal grid
        #: (``p_goal x s3``, root plate frame) to the world: ``(N, 3, 3)`` / ``(N, 3)``; ``fixed_on`` ``(N,)``.
        self.fixed_R: torch.Tensor | None = None
        self.fixed_t: torch.Tensor | None = None
        self.fixed_on: torch.Tensor | None = None
        if mode not in ("half_fold", "any_fold"):
            raise ValueError(f"goal tasks: mode must be half_fold or any_fold, got {mode!r}")
        self.device, self.mode = device, mode
        #: ``any_fold``: the fold is scored against the goal state (keypoints, targets, frame and
        #: error all follow the task); ``half_fold`` keeps the stage-1 construction.
        self.any_fold = mode == "any_fold"
        self.accept_lookalike = bool(accept_lookalike)
        self.read_hinge_abs = read_hinge_abs
        #: ``(N,)`` each env's task (a row of the tables); ``None`` until the backend's first draw.
        self.task: torch.Tensor | None = None
        tasks, self.shape_rows, self.names = [], [], []
        self.sample_tbl, self.sample_cnt = [], []
        max_j = max(len(j) for j in joint_names)
        report = []
        # per design: its states and task rows -- cached on disk, missing ones filled in parallel (fold_states_cache)
        cached = ftc.tasks(shapes, resolution, only_half=(mode == "half_fold"), allow_surface=(mode == "half_fold"))
        for s, shape in enumerate(shapes):
            states, rows = cached[s]
            if not rows:
                raise ValueError(f"[goal_task] {shape.name}: no one-fold task on a {resolution}x{resolution} grid")
            order = [joint_names[s].index(f"{joint_prefix}{h.child}") for h in shape.hinges]
            first = len(tasks)
            for row in rows:
                q = torch.zeros(max_j)
                q[order] = torch.as_tensor(row["angles"], dtype=torch.float32)
                row = dict(row, shape=s, q=q)
                row["member_q"] = []
                for j, _grid, _frame in row["members"]:
                    g = torch.zeros(max_j)
                    g[order] = torch.as_tensor(states[j].angles, dtype=torch.float32)
                    row["member_q"].append(g)
                tasks.append(row)
            self.shape_rows.append((first, len(tasks)))
            starts = sorted({r["start"] for r in rows})
            per = [[first + k for k, r in enumerate(rows) if r["start"] == a] for a in starts]
            width = max(len(p) for p in per)
            tbl = torch.zeros((len(per), width), dtype=torch.long)
            for i, p in enumerate(per):
                tbl[i, : len(p)] = torch.tensor(p)
            self.sample_tbl.append(tbl.to(device))
            self.sample_cnt.append(torch.tensor([len(p) for p in per], device=device))
            sizes = [len(r["members"]) for r in rows]
            report.append(f"{shape.name}: {len(states)} states, {len(rows)} tasks from {len(starts)} starts, "
                          f"look-alike goals <= {max(sizes)}")
        self.num_tasks = t = len(tasks)
        p = resolution * resolution
        c = max(len(r["members"]) for r in tasks)
        f32 = dict(device=device, dtype=torch.float32)
        self.q_start = torch.stack([r["q"] for r in tasks]).to(device)                     # (T, J) signed
        self.p_start = torch.tensor([r["p_start"].tolist() for r in tasks], **f32)         # (T, P, 3)
        self.p_goal = torch.tensor([r["p_goal"].tolist() for r in tasks], **f32)
        self.moving = torch.tensor([r["moving"].tolist() for r in tasks], device=device, dtype=torch.bool)
        self.kp = torch.tensor([r["kp"].tolist() for r in tasks], device=device, dtype=torch.long)   # (T, 4)
        self.rot = torch.tensor([r["rot"].tolist() for r in tasks], **f32)                 # (T, 3, 3)
        self.direction = torch.tensor([r["direction"] for r in tasks], **f32)
        self.task_shape = torch.tensor([r["shape"] for r in tasks], device=device, dtype=torch.long)
        # Look-alike goals: member 0 is the task's own goal.
        self.m_goal = torch.zeros((t, c, p, 3), **f32)
        self.m_frame = torch.zeros((t, c, p), device=device, dtype=torch.bool)
        self.m_q = torch.zeros((t, c, max_j), **f32)
        self.m_q_signed = torch.zeros((t, c, max_j), **f32)   # the hinge angles that give each goal
        self.m_ok = torch.zeros((t, c), device=device, dtype=torch.bool)
        for i, r in enumerate(tasks):
            for k, ((_j, grid, frame), q) in enumerate(zip(r["members"], r["member_q"])):
                self.m_goal[i, k] = torch.as_tensor(grid, dtype=torch.float32)
                self.m_frame[i, k] = torch.as_tensor(frame)
                self.m_q[i, k] = q.abs()
                self.m_q_signed[i, k] = q
                self.m_ok[i, k] = True
        self.names = [f"{shapes[r['shape']].name}:{r['start']}->{r['goal']}({r['name']})" for r in tasks]
        #: goal_random partial folds: ``(N,)`` each env's fold fraction (1: the stored goal), or None (full folds).
        self.frac: torch.Tensor | None = None
        self._crease_axes()
        shown = report if len(report) <= 8 else report[:3] + [f"... ({len(report) - 3} more designs)"]
        print(f"[goal_task] mode {mode}: {t} tasks over {len(report)} designs; " + "; ".join(shown), flush=True)

    # ------------------------------------------------------------------ draws

    def draw(self, shape_ids: torch.Tensor) -> torch.Tensor:
        """A task per env: a start state uniformly among the shape's starts, then one of its folds."""
        out = torch.zeros_like(shape_ids)
        for s, (tbl, cnt) in enumerate(zip(self.sample_tbl, self.sample_cnt)):
            on = shape_ids == s
            n = int(on.sum())
            if n == 0:
                continue
            a = torch.randint(tbl.shape[0], (n,), device=self.device)
            k = (torch.rand(n, device=self.device) * cnt[a]).long().clamp(max=tbl.shape[1] - 1)
            k = torch.minimum(k, cnt[a] - 1)
            out[on] = tbl[a, k]
        return out

    # ------------------------------------------------------------------ each env's task

    def draw_envs(self, env_ids: torch.Tensor, shape_ids: torch.Tensor) -> None:
        """Draw the task of ``env_ids``, whose active shapes are ``shape_ids``. The first call
        (the backend's start) covers every env."""
        drawn = self.draw(shape_ids)
        if self.task is None:
            if drawn.shape[0] != env_ids.shape[0]:
                raise ValueError("goal tasks: the first draw must cover every env")
            self.task = drawn.clone()
        else:
            self.task[env_ids] = drawn

    def keypoint_idx(self) -> torch.Tensor:
        """``(N, 4)`` grid indices of each env's tracked points: on the piece its fold moves."""
        return self.kp[self.task]

    def keypoint_rest(self) -> torch.Tensor:
        """``(N, 4, 3)`` those points in the task's START state, nominal size (root plate frame)."""
        return torch.gather(self.p_start[self.task], 1, self.keypoint_idx().unsqueeze(-1).expand(-1, -1, 3))

    def lookalike_error(self, s3: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
        """``(N,)`` fold error against the look-alike goal nearest the sheet's hinge state; +inf
        where the task's goal has no look-alike."""
        task = self.task
        member, has = self.nearest_alternative(task, self.read_hinge_abs())
        err = self.error(task, s3, parts, member)
        return torch.where(has, err, torch.full_like(err, float("inf")))

    # ------------------------------------------------------------------ geometry

    @compiled("goal_tasks.goal_particles")  # pure tensor math of the task tables (compiled.py)
    def goal_particles(self, task: torch.Tensor, s3: torch.Tensor, parts: torch.Tensor, member=None):
        """``(N, P, 3)`` the goal sheet now, and the mask of particles that goal moves. ``member``
        ``(N,)``: which look-alike goal (default the task's own)."""
        if member is None:
            goal, frame = self.goal_rest(task, s3), ~self.moving[task]
        else:
            goal, frame = self.m_goal[task, member] * s3, self.m_frame[task, member]
        if member is None and self.fixed_on is not None:
            fixed = torch.einsum("nij,npj->npi", self.fixed_R, goal) + self.fixed_t.unsqueeze(1)
            if not self.on_table:
                return fixed, ~frame
            live, _ = self._live_on_table(goal, parts, frame)
            return torch.where(self.fixed_on.view(-1, 1, 1), fixed, live), ~frame
        if not self.on_table:
            r, cs, cc = rigid_fit(goal, parts, frame)
            return torch.einsum("nij,npj->npi", r, goal - cs.unsqueeze(1)) + cc.unsqueeze(1), ~frame
        return self._live_on_table(goal, parts, frame)

    def _live_on_table(self, goal, parts, frame):
        r, cs, cc = planar_fit(goal, parts, frame)
        z = cc[:, 2] if self.table_z is None else torch.where(torch.isnan(self.table_z), cc[:, 2], self.table_z)
        cc = torch.cat((cc[:, :2], z.unsqueeze(1)), dim=1)
        return torch.einsum("nij,npj->npi", r, goal - cs.unsqueeze(1)) + cc.unsqueeze(1), ~frame

    def set_table_z(self, env_ids: torch.Tensor, z: torch.Tensor, num_envs: int) -> None:
        """``env_ids``' goal height this episode, world [m] (their table top + half their slab)."""
        if self.table_z is None:
            self.table_z = torch.full((num_envs,), float("nan"), device=z.device, dtype=z.dtype)
        self.table_z[env_ids] = z

    # ------------------------------------------------------------------ partial folds (goal_random)

    def _crease_axes(self) -> None:
        """Each task's crease: ``ax_p`` ``(T, 3)`` a point on it, ``ax_u`` ``(T, 3)`` its direction, signed so that
        turning the moving piece by +angle about it lifts the piece off the table (nominal size, root plate frame).
        Every ov1 fold is one rigid 180 deg turn of the moving piece about the centre crease (the other hinges stay
        flat), so the midpoint of each moved particle's start and goal lies on the crease and ``(R + I) / 2 = u u^T``.
        ``ax_ok`` ``(T,)``: the task's fold is such a turn (start flat, error below 1 mm x size); a task that is not
        keeps its full goal whatever its fraction."""
        T = self.p_start.shape[0]
        dev = self.p_start.device
        self.ax_p = torch.zeros(T, 3, device=dev)
        self.ax_u = torch.zeros(T, 3, device=dev)
        self.ax_ok = torch.zeros(T, dtype=torch.bool, device=dev)
        worst = 0.0
        for i in range(T):
            m = self.moving[i]
            pa, pb = self.p_start[i, m], self.p_goal[i, m]
            if pa.shape[0] < 3:
                continue
            r = self.rot[i]
            if float(torch.trace(r)) > -0.9:        # not a half turn
                continue
            a = 0.5 * (pa + pb).mean(dim=0)
            b = r + torch.eye(3, device=dev)
            u = b[:, int(b.norm(dim=0).argmax())]
            u = u / u.norm().clamp(min=1e-12)
            up = _turn(pa - a, u, math.pi / 2) + a
            if float(up[:, 2].mean()) < float(a[2]):
                u = -u
            err = float((_turn(pa - a, u, math.pi) + a - pb).norm(dim=-1).max())
            span = float((self.p_start[i].amax(0) - self.p_start[i].amin(0))[:2].max())
            flat = float(self.p_start[i, :, 2].abs().max()) <= 1e-3 * span
            ok = flat and err <= 1e-2 * span
            self.ax_p[i], self.ax_u[i], self.ax_ok[i] = a, u, ok
            if ok:
                worst = max(worst, err / span)
        print(f"[goal_task] partial folds: {int(self.ax_ok.sum())}/{T} tasks are a half turn about one crease "
              f"(worst full-turn mismatch {100 * worst:.2f}% of the sheet)", flush=True)

    def goal_rest(self, task: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
        """``(N, P, 3)`` each env's goal grid at its size (root plate frame): the stored goal, or with ``frac`` < 1 the
        start sheet with its moving piece turned ``frac`` x 180 deg about the crease (physical size: scaled first)."""
        full = self.p_goal[task] * s3
        if self.frac is None or self.frac.shape[0] != task.shape[0]:
            return full
        f = self.frac
        partial = (f < 1.0) & self.ax_ok[task]
        sv = s3.reshape(-1, 3)                                   # s3 is (N, 1, 3)
        a = self.ax_p[task] * sv
        u = self.ax_u[task] * sv
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        ps = self.p_start[task] * s3
        turned = _turn(ps - a.unsqueeze(1), u, f * math.pi) + a.unsqueeze(1)
        part = torch.where(self.moving[task].unsqueeze(-1), turned, ps)
        return torch.where(partial.view(-1, 1, 1), part, full)

    def fold_rotation(self, task: torch.Tensor) -> torch.Tensor:
        """``(N, 3, 3)`` the moving piece's rotation start -> goal: the task's, or ``frac`` of it about the crease."""
        full = self.rot[task]
        if self.frac is None or self.frac.shape[0] != task.shape[0]:
            return full
        partial = (self.frac < 1.0) & self.ax_ok[task]
        return torch.where(partial.view(-1, 1, 1), _turn_matrix(self.ax_u[task], self.frac * math.pi), full)

    def frame(self, task: torch.Tensor, s3: torch.Tensor, parts: torch.Tensor):
        """``(R, centroid now)`` of the particles the designated fold leaves in place, measured from
        the task's START state."""
        r, _cs, cc = rigid_fit(self.p_start[task] * s3, parts, ~self.moving[task])
        return r, cc

    def error(self, task, s3, parts, member=None) -> torch.Tensor:
        goal, moved = self.goal_particles(task, s3, parts, member)
        d = (parts - goal).norm(dim=-1)
        return torch.where(moved, d, torch.zeros_like(d)).amax(dim=1)

    def nearest_alternative(self, task: torch.Tensor, q_abs: torch.Tensor):
        """``(member (N,), has (N,))``: the look-alike goal other than the task's own whose hinge
        state is nearest to the sheet's ``q_abs`` ``(N, J)`` (|angle|)."""
        d = (self.m_q[task] - q_abs.unsqueeze(1)).abs().sum(dim=-1)                 # (N, C)
        ok = self.m_ok[task].clone()
        ok[:, 0] = False
        d = torch.where(ok, d, torch.full_like(d, float("inf")))
        return d.argmin(dim=1), ok.any(dim=1)

    def sector_yaw(self, task: torch.Tensor, width_deg: float, centre_deg: float, margin_deg: float) -> torch.Tensor:
        """A yaw that puts the designated fold's travel direction in the sector."""
        half = max(0.5 * float(width_deg) - float(margin_deg), 0.0)
        u = (2.0 * torch.rand(task.shape[0], device=self.device) - 1.0) * math.radians(half)
        yaw = math.radians(float(centre_deg)) + u - self.direction[task]
        return torch.atan2(torch.sin(yaw), torch.cos(yaw))
