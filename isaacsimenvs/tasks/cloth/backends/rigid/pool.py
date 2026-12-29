"""The POOL of fold-shape articulations, as one sheet per env.

One policy trains on several shapes at once. Each shape is its own articulation; an env carries every
shape (one ACTIVE on the table, the others PARKED -- hovering metres away, where nothing can touch
them) or, with ``fold_pool.one_shape_per_env``, just one.

:class:`PlatePool` reads the ``resolution x resolution`` grid of the ACTIVE shape from its body poses
(``fold_shapes.grid_plate_map``) -- the points the task scores, the same layout for every shape --
and writes resets: the active shape placed, the rest parked. Given ``outline`` it also reads the
active shape's plate polygon vertices (:meth:`PlatePool.outline_positions`), the sheet's exact outline.

Isaac Lab 2.3 on PhysX: wxyz quaternions on reads and writes; ``write_joint_state_to_sim`` takes
``env_ids`` normally. The read layout is still MEASURED at startup (``detect_quat_layout``); the
default only matters before that. Pure torch, no Isaac imports -- testable on a CPU.
"""

from __future__ import annotations

import torch

__all__ = ["MergedView", "PlatePool", "to_torch"]


def to_torch(value):
    """Isaac Lab 3.0 hands back warp-backed ProxyArrays; the task code wants torch."""
    return value.torch if hasattr(value, "torch") else value


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate ``v`` by wxyz quaternion ``q``, both ``(..., 3)`` / ``(..., 4)``. Local, to stay kit-free."""
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)



def _sim_quat_to_wxyz(q: torch.Tensor, layout: str) -> torch.Tensor:
    """``(..., 4)`` quaternion as the articulation API reports it (``layout``), as wxyz.

    The resting value is ambiguous between the two layouts -- ``(0, 0, 0, 1)`` is the xyzw identity
    and also the wxyz half-turn about z -- and reading the wrong one mirrors every plate (a 100 mm
    sheet read as 47 mm). Hence the measurement in ``PlatePool.detect_quat_layout``.
    """
    if layout == "wxyz":
        return q
    if layout != "xyzw":
        raise ValueError(f"unknown quaternion layout {layout!r}; expected 'xyzw' or 'wxyz'")
    return torch.cat((q[..., 3:4], q[..., 0:3]), dim=-1)



class MergedView:
    """ONE PhysX articulation view over every pool articulation, one shape per env: row = env.

    PhysX's tensor API accepts a list of root prims of different articulations and pads links / dofs
    to the widest (``max_links`` / ``max_dofs``); entries past an articulation's own count are
    garbage on reads (masked here) and ignored on writes. It logs "Incorrect DofIdx ... Joint state
    data will be incorrect" per instance when the view is built; measured (2026-12-01, 12 shapes of
    2-8 plates, in motion) link transforms / velocities, dof positions / velocities and every write
    agree exactly with the per-shape views, and :meth:`PlatePool.enable_merged` proves it again at
    each startup.

    All tensors here are in ENV order; quaternions are PhysX's xyzw.
    """

    def __init__(self, arts, members, num_envs: int, device) -> None:
        import re

        sim_view = arts[0]._physics_sim_view
        paths = [p for a in arts for p in a.root_physx_view.prim_paths]
        view = sim_view.create_articulation_view(paths)
        if getattr(view, "_backend", None) is None or int(view.count) != int(num_envs):
            raise RuntimeError(f"[fold_pool] merged view: {len(paths)} root prims, expected one per env ({num_envs})")
        row_env = torch.tensor([int(re.search(r"/env_(\d+)/", p).group(1)) for p in view.prim_paths], device=device)
        if sorted(row_env.tolist()) != list(range(num_envs)):
            raise RuntimeError("[fold_pool] merged view: its rows are not one per env")
        self.view, self.sim_view, self.num_envs, self.device = view, sim_view, int(num_envs), device
        self.row_env = row_env                                   # (N,) env of each view row
        self.env_row = torch.empty_like(row_env)
        self.env_row[row_env] = torch.arange(num_envs, device=device)
        self.identity = bool((row_env == torch.arange(num_envs, device=device)).all())
        self.all_rows = torch.arange(num_envs, device=device, dtype=torch.int32)
        self.max_links, self.max_dofs = int(view.max_links), int(view.max_dofs)
        nj = torch.zeros(num_envs, device=device, dtype=torch.long)
        for a, m in zip(arts, members):
            nj[m] = int(a.num_joints)
        nb = torch.zeros(num_envs, device=device, dtype=torch.long)
        for a, m in zip(arts, members):
            nb[m] = len(a.body_names)
        #: (N, max_links) which links each env's shape has.
        self.link_mask = torch.arange(self.max_links, device=device).unsqueeze(0) < nb.unsqueeze(1)
        #: (N, max_dofs) which dofs each env's shape has.
        self.dof_mask = torch.arange(self.max_dofs, device=device).unsqueeze(0) < nj.unsqueeze(1)

    # rows <-> envs
    def _env(self, t: torch.Tensor) -> torch.Tensor:
        return t if self.identity else t[self.env_row]

    def _rows(self, t: torch.Tensor) -> torch.Tensor:
        return t if self.identity else t[self.row_env]

    def _indices(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return self.all_rows
        return (env_ids if self.identity else self.env_row[env_ids]).to(torch.int32)

    def _full(self, values: torch.Tensor, env_ids, width: int) -> torch.Tensor:
        """``values`` (one row per entry of ``env_ids``, or per env) as the view's full buffer."""
        if env_ids is None:
            return self._rows(values).contiguous()
        buf = torch.zeros((self.num_envs, width), device=self.device, dtype=torch.float32)
        buf[self._indices(env_ids).long()] = values.to(torch.float32)
        return buf

    # reads
    def link_transforms(self) -> torch.Tensor:
        """(N, max_links, 7) position + xyzw quaternion of every link's actor frame."""
        self.sim_view.update_articulations_kinematic()
        return self._env(self.view.get_link_transforms())

    def link_velocities(self) -> torch.Tensor:
        """(N, max_links, 6) linear + angular velocity of every link's centre of mass."""
        return self._env(self.view.get_link_velocities())

    def dof_positions(self) -> torch.Tensor:
        return torch.where(self.dof_mask, self._env(self.view.get_dof_positions()), 0.0)

    # writes (``env_ids`` None = every env; ``values`` one row per id)
    def set_dof_position_targets(self, values: torch.Tensor, env_ids=None) -> None:
        self.view.set_dof_position_targets(self._full(values, env_ids, self.max_dofs), self._indices(env_ids))

    def set_dof_state(self, position: torch.Tensor, env_ids) -> None:
        """Hinge angles ``position`` at rest (zero velocity)."""
        idx = self._indices(env_ids)
        self.view.set_dof_positions(self._full(position, env_ids, self.max_dofs), idx)
        self.view.set_dof_velocities(torch.zeros((self.num_envs, self.max_dofs), device=self.device), idx)

    def set_root_pose(self, pose_wxyz: torch.Tensor, env_ids) -> None:
        """Root pose (position + wxyz quaternion), at rest."""
        pose = torch.cat((pose_wxyz[:, :3], pose_wxyz[:, 4:7], pose_wxyz[:, 3:4]), dim=-1)
        idx = self._indices(env_ids)
        self.view.set_root_transforms(self._full(pose, env_ids, 7), idx)
        self.view.set_root_velocities(torch.zeros((self.num_envs, 6), device=self.device), idx)



def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    """``(n,)`` yaw angles to ``(n, 4)`` wxyz quaternions about ``+z``."""
    half = 0.5 * yaw
    out = torch.zeros((yaw.shape[0], 4), device=yaw.device, dtype=yaw.dtype)
    out[:, 0] = torch.cos(half)
    out[:, 3] = torch.sin(half)
    return out



class PlatePool:
    """Every pool shape's articulation in every env, presented as one sheet per env.

    ``mappings[s]`` is ``fold_shapes.grid_plate_map(shapes[s], resolution)`` -- the same ordering
    for every shape, so the grid has one layout whatever shape an env is running. ``outline[s]``
    (optional) lists shape ``s``'s plate polygon vertices the same way, ``[(plate, local xyz)]``,
    padded to one length across shapes. ``park_local`` is
    ``(S, 3)``: where each shape hovers when parked, relative to its env origin -- far from
    everything in the env and from each other (worlds never collide, so not from OTHER envs).
    """

    def __init__(
        self,
        articulations,
        *,
        mappings,
        body_prefix: str,
        num_envs: int,
        device,
        xy_scale: torch.Tensor | None = None,
        park_local: torch.Tensor,
        centre_offset: torch.Tensor | None = None,
        spawn_z: float,
        env_origins,
        carried: torch.Tensor | None = None,
        outline=None,
    ) -> None:
        if len(articulations) != len(mappings):
            raise ValueError("one grid mapping per articulation")
        sizes = {len(m) for m in mappings}
        if len(sizes) != 1:
            raise ValueError(f"every shape must map the same grid, got sizes {sorted(sizes)}")
        self._arts = list(articulations)
        self._mappings = mappings
        self._prefix = body_prefix
        self._num_envs = int(num_envs)
        self._device = device
        # (S, P, 3) local points, in each plate's body frame (= sheet frame at rest).
        self._local = torch.tensor(
            [[pt for _, pt in m] for m in mappings], device=device, dtype=torch.float32
        )
        self._num_particles = self._local.shape[1]
        self._outline = outline
        self._outline_local = None
        self._outline_idx: list[torch.Tensor] | None = None
        if outline is not None:
            if len(outline) != len(mappings) or len({len(o) for o in outline}) != 1:
                raise ValueError("outline: one vertex list per shape, all of one length")
            self._outline_local = torch.tensor(
                [[pt for _, pt in o] for o in outline], device=device, dtype=torch.float32
            )
        # Per-env in-plane size factor: each env's sheets were built at their own size, so the grid
        # point attached to a plate sits at the scaled position in that plate's frame. (N, 1, 3) so
        # it broadcasts over the grid.
        scale = (
            torch.ones(self._num_envs, device=device) if xy_scale is None else xy_scale.to(device)
        )
        self._scale3 = torch.stack((scale, scale, torch.ones_like(scale)), dim=-1).unsqueeze(1)
        self._body_idx: list[torch.Tensor] | None = None
        self._quat_layout = "wxyz"
        #: Which shape each env is running. Set by :meth:`select`.
        self.active = torch.zeros(self._num_envs, device=device, dtype=torch.long)
        #: Per shape, which envs carry it, as ``(S, N)`` bool. Every env carries every shape unless
        #: ``carried`` says otherwise (one shape per env). Resolved against the simulator's own
        #: instance order on first use (``_resolve_members``).
        self.carried = (
            torch.ones((len(self._arts), self._num_envs), device=device, dtype=torch.bool)
            if carried is None
            else carried.to(device, torch.bool)
        )
        self._members: list[torch.Tensor] | None = None
        self._local_of: torch.Tensor | None = None
        self._identity: list[bool] = []
        #: One shape per env (``carried`` one-hot over shapes): reads gather every articulation's
        #: bodies into per-env tensors once per call instead of building an ``(N, ...)`` tensor per
        #: shape (``_gather``); resets visit only the shapes their envs carry (``shapes_in``).
        self._one_hot = bool((self.carried.sum(dim=0) == 1).all()) and len(self._arts) > 1
        self._carried_shape = self.carried.to(torch.int8).argmax(dim=0).to(device, torch.long)
        self._fast: dict | None = None
        self._fast_checked: set[str] = set()
        #: The pool as one PhysX view (``fold_pool.merged_view``); set by :meth:`enable_merged`.
        self.mv: MergedView | None = None
        self._start_q_env: torch.Tensor | None = None

        self._spawn_z = float(spawn_z)
        #: ``env_origins`` may be a tensor or a zero-argument callable returning one -- the backend
        #: builds the pool inside the scene hook, before its origins exist.
        self._origins_src = env_origins
        self._park_local = park_local.to(self._device, torch.float32)
        #: (N, 3) world-frame shift of each env's reset centre -- e.g. toward the robot, so a large
        #: sheet's far edge stays within reach. Not rotated by the yaw draw: it moves the sheet, it
        #: is not part of it.
        self._centre_offset = (
            torch.zeros((self._num_envs, 3), device=self._device)
            if centre_offset is None
            else centre_offset.to(self._device, torch.float32)
        )
        # Every plate frame sits at the sheet origin, so the root pose IS the sheet pose and the
        # offset starts at zero. Kept, and calibrated at startup, because an analytically-zero
        # offset once turned out to be off by twice its own value.
        self._root_offset = torch.zeros((len(self._arts), 3), device=self._device)
        #: Per shape, ``(N, num_joints)`` hinge angles the active shape starts the episode at (see
        #: :meth:`set_start_joints`); zero = flat. Created on first use, when joint counts exist.
        self._start_q: dict[int, torch.Tensor] = {}
        self._parked: list[torch.Tensor] = []
        self._parked_local: list[torch.Tensor] | None = None
        self.select(torch.arange(self._num_envs, device=self._device), self.first_carried())

    def _resolve_members(self) -> list[torch.Tensor]:
        """Per shape, the global env id of each of its articulation's instances, in instance order.

        Read from the simulator (``root_physx_view.prim_paths``) where it can be, never assumed: an
        articulation spanning a subset of envs indexes them 0..n_s-1 in ITS order. Must agree with
        ``carried``; with every shape in every env it must be the identity, or every per-env read and
        write of the pool would have been landing in the wrong env all along.
        """
        if self._members is not None:
            return self._members
        import re

        members, local_of, ident = [], [], []
        for s, art in enumerate(self._arts):
            want = self.carried[s].nonzero(as_tuple=True)[0]
            paths = None
            view = getattr(art, "root_physx_view", None)
            if view is not None:
                paths = getattr(view, "prim_paths", None)
            if paths is not None:
                ids = []
                for path in paths:
                    m = re.search(r"/env_(\d+)/", path)
                    if m is None:
                        raise RuntimeError(f"pool articulation {s}: cannot read an env index from {path}")
                    ids.append(int(m.group(1)))
                got = torch.tensor(ids, device=self._device, dtype=torch.long)
                if sorted(ids) != want.tolist():
                    raise RuntimeError(
                        f"pool articulation {s} has instances in {len(ids)} envs, expected the "
                        f"{int(want.numel())} that carry it"
                    )
            else:
                if int(want.numel()) != self._num_envs:
                    raise RuntimeError("a subset pool needs the simulator's prim paths to map envs")
                got = want
            members.append(got)
            lo = torch.full((self._num_envs,), -1, device=self._device, dtype=torch.long)
            lo[got] = torch.arange(got.numel(), device=self._device)
            local_of.append(lo)
            ident.append(
                int(got.numel()) == self._num_envs
                and bool((got == torch.arange(self._num_envs, device=self._device)).all())
            )
            if bool(self.carried[s].all()) and not ident[-1]:
                raise RuntimeError(
                    f"pool articulation {s} spans every env but not in env order -- every per-env "
                    f"read and write would go to the wrong env"
                )
        self._members, self._local_of, self._identity = members, torch.stack(local_of), ident
        return members

    def members(self, s: int) -> torch.Tensor:
        """Global env ids of shape ``s``'s instances, in instance order."""
        return self._resolve_members()[s]

    def local_rows(self, s: int, env_ids: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """``(keep, local)``: which of ``env_ids`` carry shape ``s`` (``None`` = all of them) and
        their instance indices in shape ``s``'s articulation."""
        self._resolve_members()
        if self._identity[s]:
            return None, env_ids
        local = self._local_of[s][env_ids]
        keep = local >= 0
        return keep, local[keep]

    def count(self, s: int) -> int:
        return int(self._resolve_members()[s].numel())

    def shapes_in(self, env_ids) -> list[int]:
        """The pool shapes any of ``env_ids`` carries: every shape, unless one shape per env (then a
        reset of a few envs touches a few articulations, not all of them)."""
        if not self._one_hot:
            return list(range(len(self._arts)))
        ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return []
        return torch.unique(self._carried_shape[ids]).tolist()

    # ------------------------------------------------------------ one shape per env: gathered reads

    def _fast_tables(self) -> dict:
        """Per-env lookup tables for the gathered reads, built once the simulator exists: articulations
        grouped by body count, each group's instances in env order, and each env's point -> body
        index and local point (scaled to its size) for the grid and the outline."""
        if self._fast is not None:
            return self._fast
        members = self._resolve_members()
        bodies = self._resolve_bodies()
        nb = [len(art.body_names) for art in self._arts]
        bmax = max(nb)
        groups = {}
        for k, n in enumerate(nb):
            groups.setdefault(n, []).append(k)
        groups = [(n, ks, torch.cat([members[k] for k in ks])) for n, ks in sorted(groups.items())]
        N = self._num_envs
        shape = self._carried_shape

        def per_env(idx_list, local):
            idx = torch.zeros((N, idx_list[0].numel()), device=self._device, dtype=torch.long)
            for k, m in enumerate(members):
                idx[m] = idx_list[k].to(self._device).unsqueeze(0)
            return idx, local[shape] * self._scale3

        grid_idx, grid_local = per_env(bodies, self._local)
        tables = {"bmax": bmax, "groups": groups, "grid": (grid_idx, grid_local)}
        if self._outline_local is not None:
            if self._outline_idx is None:
                self._outline_idx = self._body_indices(self._outline)
            tables["outline"] = per_env(self._outline_idx, self._outline_local)
        self._fast = tables
        return tables

    def _gather(self, attr) -> torch.Tensor:
        """``(N, bmax, d)``: per-body ``attr(art)`` of every articulation, in env order (rows past an
        articulation's own body count are zero)."""
        t = self._fast_tables()
        out = None
        for n, ks, envs in t["groups"]:
            block = torch.cat([to_torch(attr(self._arts[k])) for k in ks], dim=0)
            if out is None:
                out = torch.zeros((self._num_envs, t["bmax"], block.shape[-1]), device=block.device, dtype=block.dtype)
            out[envs, :n] = block
        return out

    def enable_merged(self) -> None:
        """Switch the pool's reads and writes to ONE PhysX view (:class:`MergedView`), after proving on
        the live simulation that it reads and writes what the per-shape articulations do: plate
        poses and velocities (the first gathered reads, ``_checked``), hinge angles (random angles
        written per shape, read merged) and hinge targets (written merged, read per shape). The
        hinge angles and targets are put back as they were."""
        if not self._one_hot:
            raise ValueError("fold_pool.merged_view needs one_shape_per_env (one articulation per env)")
        members = self._resolve_members()
        mv = MergedView(self._arts, members, self._num_envs, self._device)
        views = [art.root_physx_view for art in self._arts]
        rows = [torch.arange(v.count, device=self._device, dtype=torch.int32) for v in views]
        q0 = [v.get_dof_positions().clone() for v in views]
        t0 = [v.get_dof_position_targets().clone() for v in views]
        target = torch.rand((self._num_envs, mv.max_dofs), device=self._device) - 0.5
        mv.set_dof_position_targets(target)
        for s, v in enumerate(views):
            v.set_dof_positions(torch.rand_like(q0[s]) - 0.5, rows[s])
        got_all = mv.dof_positions()
        err_q = err_t = 0.0
        for s, v in enumerate(views):
            j = q0[s].shape[1]
            got = got_all[members[s]]
            err_q = max(err_q, float((got[:, :j] - v.get_dof_positions()).abs().max()),
                        float(got[:, j:].abs().max()) if j < mv.max_dofs else 0.0)
            err_t = max(err_t, float((v.get_dof_position_targets() - target[members[s]][:, :j]).abs().max()))
            v.set_dof_positions(q0[s], rows[s])          # the state as it was
            v.set_dof_position_targets(t0[s], rows[s])
        if not (err_q <= 1e-6 and err_t <= 1e-6):
            raise RuntimeError(f"[fold_pool] merged view differs from the per-shape views: hinge angles {err_q:g}, targets {err_t:g}")
        self._start_q_env = torch.zeros((self._num_envs, mv.max_dofs), device=self._device)
        for s, q in self._start_q.items():
            self._start_q_env[:, : q.shape[1]] = torch.where(self.carried[s].unsqueeze(1), q, self._start_q_env[:, : q.shape[1]])
        self.mv = mv
        self._fast_checked.clear()  # the gathered reads prove themselves again, now through the view
        for art in self._arts:
            art._pool_merged = True
        print(f"[fold_pool] merged view: {self._num_envs} articulations of {len(self._arts)} shapes in one PhysX view "
              f"(max {mv.max_links} plates, {mv.max_dofs} hinges); hinge angles and targets match the per-shape views "
              f"(max diff {err_q:.1e} / {err_t:.1e})", flush=True)

    def hinge_angles(self) -> torch.Tensor:
        """``(N, max hinges)`` each env's hinge angles, zero past its shape's own (merged view only)."""
        return self.mv.dof_positions()

    def set_start_joints_env(self, env_ids: torch.Tensor, position: torch.Tensor) -> None:
        """:meth:`set_start_joints` for envs of any shapes at once (merged view): ``position`` (n, J'),
        each env's hinges first, zero past them."""
        w = min(position.shape[1], self._start_q_env.shape[1])
        self._start_q_env[env_ids] = 0.0
        self._start_q_env[env_ids, :w] = position[:, :w].to(self._device, torch.float32)

    def _gathered_points(self, which: str) -> torch.Tensor:
        idx, local = self._fast_tables()[which]
        if self.mv is not None:
            lt = self.mv.link_transforms()
            pos, quat = lt[..., 0:3], torch.cat((lt[..., 6:7], lt[..., 3:6]), dim=-1)
        else:
            pos = self._gather(lambda a: self._pose(a)[0])
            quat = self._gather(lambda a: self._pose(a)[1])
        take = lambda x: torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))  # noqa: E731
        return take(pos) + _quat_apply(take(quat), local)

    def _gathered_velocities(self) -> torch.Tensor:
        idx, local = self._fast_tables()["grid"]

        def lin(a):
            v = getattr(a.data, "body_lin_vel_w", None)
            return a.data.body_com_lin_vel_w if v is None else v

        def ang(a):
            v = getattr(a.data, "body_ang_vel_w", None)
            return a.data.body_com_ang_vel_w if v is None else v

        take = lambda x: torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))  # noqa: E731
        if self.mv is not None:
            lt, lv = self.mv.link_transforms(), self.mv.link_velocities()
            quat = take(torch.cat((lt[..., 6:7], lt[..., 3:6]), dim=-1))
            return take(lv[..., 0:3]) + torch.cross(take(lv[..., 3:6]), _quat_apply(quat, local), dim=-1)
        quat = take(self._gather(lambda a: self._pose(a)[1]))
        return take(self._gather(lin)) + torch.cross(take(self._gather(ang)), _quat_apply(quat, local), dim=-1)

    def _checked(self, name: str, fast: torch.Tensor, ref) -> torch.Tensor:
        """The first time: the gathered read must equal the per-shape one (startup proof)."""
        if name not in self._fast_checked:
            want = ref()
            err = float((fast - want).abs().max()) if want.numel() else 0.0
            if not err <= 1e-5:
                raise RuntimeError(f"[fold_pool] gathered {name} differs from the per-shape read by {err:g}")
            print(f"[fold_pool] gathered {name}: matches the per-shape read (max diff {err:.2e})", flush=True)
            self._fast_checked.add(name)
        return fast

    def _full(self, s: int, t: torch.Tensor) -> torch.Tensor:
        """An ``(n_s, ...)`` per-instance tensor of shape ``s`` as ``(N, ...)``, zero where absent."""
        self._resolve_members()
        if self._identity[s]:
            return t
        out = torch.zeros((self._num_envs, *t.shape[1:]), device=t.device, dtype=t.dtype)
        out[self._members[s]] = t
        return out

    @property
    def num_shapes(self) -> int:
        return len(self._arts)

    @property
    def quat_layout(self) -> str:
        return self._quat_layout

    def detect_quat_layout(self, rest_local) -> str:
        """Which layout the articulation API reports, MEASURED against the analytic flat grid on env
        0's active shape (the resting value is ambiguous; see ``_sim_quat_to_wxyz``)."""
        want = torch.as_tensor(rest_local, device=self._device, dtype=torch.float32)
        want = want - want.mean(dim=0, keepdim=True)
        scores = {}
        for layout in ("xyzw", "wxyz"):
            self._quat_layout = layout
            got = self.positions()[0]
            got = got - got.mean(dim=0, keepdim=True)
            scores[layout] = float((got[:, :2] - want[:, :2]).norm(dim=-1).max())
        best = min(scores, key=scores.get)
        self._quat_layout = best
        self._quat_layout_scores = scores
        return best

    def _body_indices(self, mappings) -> list[torch.Tensor]:
        """Per shape, point -> body index in THAT articulation, by plate name."""
        out = []
        for art, mapping in zip(self._arts, mappings):
            names = list(art.body_names)
            want = [self._prefix + plate for plate, _ in mapping]
            missing = sorted(set(want) - set(names))
            if missing:
                raise RuntimeError(f"articulation is missing plates {missing}; has {names}")
            out.append(torch.tensor([names.index(w) for w in want], device=self._device))
        return out

    def _resolve_bodies(self) -> list[torch.Tensor]:
        """Per shape, grid vertex -> body index in THAT articulation, by name, on first use.

        Deferred and by name: an articulation has no ``body_names`` until the scene is played, and
        the solver's body order need not be the file's.
        """
        if self._body_idx is None:
            self._body_idx = self._body_indices(self._mappings)
        return self._body_idx

    def _pose(self, art) -> tuple[torch.Tensor, torch.Tensor]:
        data = art.data
        pos = getattr(data, "body_pos_w", None)
        quat = getattr(data, "body_quat_w", None)
        if pos is None or quat is None:
            state = to_torch(data.body_state_w)
            pos, quat = state[..., 0:3], state[..., 3:7]
        else:
            pos, quat = to_torch(pos), to_torch(quat)
        return pos, _sim_quat_to_wxyz(quat, self._quat_layout)

    def _attached(self, s: int, idx: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """``(num_envs, K, 3)``: points ``local`` (K, 3, sheet frame at the nominal size) carried by
        bodies ``idx`` of shape ``s``, in every env, at each env's size (zero where not carried)."""
        pos, quat = self._pose(self._arts[s])
        local = local.unsqueeze(0) * self._scale3[self.members(s)]
        return self._full(s, pos[:, idx, :] + _quat_apply(quat[:, idx, :], local))

    def shape_positions(self, s: int) -> torch.Tensor:
        """``(num_envs, P, 3)`` grid of shape ``s`` in every env, active or not (zero where an env
        does not carry it)."""
        return self._attached(s, self._resolve_bodies()[s], self._local[s])

    def outline_positions(self) -> torch.Tensor:
        """``(num_envs, V, 3)``: the ACTIVE shape's plate polygon vertices (``outline``), world."""
        if self._outline_local is None:
            raise RuntimeError("PlatePool was built without an outline")
        if self._outline_idx is None:
            self._outline_idx = self._body_indices(self._outline)
        if self._one_hot:
            return self._checked("outline", self._gathered_points("outline"), self._outline_positions_ref)
        return self._outline_positions_ref()

    def _outline_positions_ref(self) -> torch.Tensor:
        out = None
        for s in range(self.num_shapes):
            p = self._attached(s, self._outline_idx[s], self._outline_local[s])
            sel = (self.active == s).view(-1, 1, 1)
            out = p if out is None else torch.where(sel, p, out)
        return out

    def positions(self) -> torch.Tensor:
        """``(num_envs, P, 3)``: each env's ACTIVE shape. Every shape is evaluated and selected --
        five gathers of 49 points beat a data-dependent branch inside a captured step."""
        if self._one_hot:
            return self._checked("positions", self._gathered_points("grid"), self._positions_ref)
        return self._positions_ref()

    def _positions_ref(self) -> torch.Tensor:
        out = None
        for s in range(self.num_shapes):
            p = self.shape_positions(s)
            sel = (self.active == s).view(-1, 1, 1)
            out = p if out is None else torch.where(sel, p, out)
        return out

    def velocities(self) -> torch.Tensor:
        """``(num_envs, P, 3)`` world velocities ``v + omega x r`` of the active shape."""
        if self._one_hot:
            return self._checked("velocities", self._gathered_velocities(), self._velocities_ref)
        return self._velocities_ref()

    def _velocities_ref(self) -> torch.Tensor:
        out = None
        for s, art in enumerate(self._arts):
            data = art.data
            lin = getattr(data, "body_lin_vel_w", None)
            if lin is None:
                lin = data.body_com_lin_vel_w
            ang = getattr(data, "body_ang_vel_w", None)
            if ang is None:
                ang = data.body_com_ang_vel_w
            idx = self._resolve_bodies()[s]
            lin = to_torch(lin)[:, idx, :]
            ang = to_torch(ang)[:, idx, :]
            quat = self._pose(art)[1][:, idx, :]
            local = self._local[s].unsqueeze(0) * self._scale3[self.members(s)]
            v = self._full(s, lin + torch.cross(ang, _quat_apply(quat, local), dim=-1))
            sel = (self.active == s).view(-1, 1, 1)
            out = v if out is None else torch.where(sel, v, out)
        return out

    # ------------------------------------------------------------ selection

    def select(self, env_ids: torch.Tensor, shape_ids: torch.Tensor) -> None:
        """Make ``shape_ids[i]`` the active shape of ``env_ids[i]``. Takes effect at the next write.

        Recomputes the per-shape parked env lists here, at reset time, so :meth:`park` -- which runs
        every step -- does no data-dependent indexing of its own. An env can only run a shape it
        carries (``carried``).
        """
        shape_ids = shape_ids.to(self.active.device, self.active.dtype)
        env_ids = torch.as_tensor(env_ids, device=self.active.device, dtype=torch.long)
        carried = self.carried
        if not bool(carried.all()) and not bool(carried[shape_ids, env_ids].all()):
            raise ValueError("select: an env was asked to run a pool shape it does not carry")
        self.active[env_ids] = shape_ids
        if self.mv is not None:
            return  # one shape per env: it is the env's own, nothing is ever parked
        parked = [
            ((self.active != s) & carried[s]).nonzero(as_tuple=True)[0]
            for s in range(self.num_shapes)
        ]
        self._parked = parked
        self._parked_counts = [int(p.numel()) for p in parked]
        self._parked_local = None  # instance indices: resolved lazily, once the simulator exists

    def first_carried(self) -> torch.Tensor:
        """``(N,)`` each env's lowest-index carried shape: 0 everywhere unless one shape per env."""
        return self.carried.to(torch.int8).argmax(dim=0).to(self.active.device, torch.long)

    @property
    def _origins(self) -> torch.Tensor:
        src = self._origins_src
        return src() if callable(src) else src

    # ------------------------------------------------------------ writes

    def place(self, env_ids: torch.Tensor, centre_xy: torch.Tensor, yaw: torch.Tensor) -> None:
        """Lay the active shape of ``env_ids`` at ``centre_xy`` (n, 2, world) and heading ``yaw``
        (n,), at the spawn height, at rest -- at its start angles (:meth:`set_start_joints`), else
        flat; park the rest of each env's shapes, flat and at rest."""
        env_ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        n = env_ids.shape[0]

        centre = torch.zeros((n, 3), device=self._device)
        centre[:, :2] = centre_xy
        centre = centre + self._centre_offset[env_ids]
        centre[:, 2] = self._spawn_z
        quat = _yaw_quat(yaw)  # wxyz
        if self.mv is not None:
            # One shape per env, one view: every env's own shape placed in one write each.
            placed = centre + _quat_apply(quat, self._root_offset[self._carried_shape[env_ids]])
            self.mv.set_root_pose(torch.cat((placed, quat), dim=-1), env_ids)
            self.mv.set_dof_state(self._start_q_env[env_ids], env_ids)
            self.mv.set_dof_position_targets(torch.zeros((n, self.mv.max_dofs), device=self._device), env_ids)
            return
        active = self.active[env_ids]
        park_q = torch.zeros((n, 4), device=self._device)
        park_q[:, 0] = 1.0
        for s in self.shapes_in(env_ids):
            art = self._arts[s]
            on = (active == s).unsqueeze(1)
            placed = centre + _quat_apply(quat, self._root_offset[s].expand(n, -1))
            parked = self._origins[env_ids] + self._park_local[s]
            pose = torch.cat((torch.where(on, placed, parked), torch.where(on, quat, park_q)), dim=-1)
            keep, local = self.local_rows(s, env_ids)
            if keep is not None:
                pose = pose[keep]
            if local.numel():
                art.write_root_pose_to_sim(pose, local)
            self._stop(s, env_ids)

    def restore(self, env_ids: torch.Tensor, root_w: torch.Tensor, hinge: torch.Tensor) -> None:
        """The active shape of ``env_ids`` at a stored state, at rest: its articulation root at ``root_w`` (n, 7: world
        position + xyzw quaternion) and its hinges at ``hinge`` (n, J). After :meth:`place` (a reset bank's state)."""
        env_ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        pose = torch.cat((root_w[:, :3], root_w[:, 6:7], root_w[:, 3:6]), dim=-1)  # wxyz
        if self.mv is not None:
            self.mv.set_root_pose(pose, env_ids)
            self.mv.set_dof_state(hinge, env_ids)
            return
        for s in self.shapes_in(env_ids):
            art = self._arts[s]
            on = self.active[env_ids] == s
            _, local = self.local_rows(s, env_ids[on])
            art.write_root_pose_to_sim(pose[on], local)
            art.write_root_velocity_to_sim(torch.zeros((local.numel(), 6), device=self._device), local)
            q = hinge[on][:, : art.num_joints]
            self._write_joints(art, q, torch.zeros_like(q), local)

    def park(self) -> None:
        """Re-place every parked shape at its hover pose, at rest. Called once per policy step.

        A parked shape falls freely between calls -- about 1.4 mm in one 60 Hz step -- and touches
        nothing; writing it back keeps it from drifting off over an episode. Its hinges need no write:
        in free fall nothing loads them, and the reset that parked it left them flat. With one shape
        per env nothing is ever parked and this writes nothing.
        """
        if self.mv is not None:
            return
        if self._parked_local is None:
            self._parked_local = [self.local_rows(s, p)[1] for s, p in enumerate(self._parked)]
        for s, art in enumerate(self._arts):
            if self._parked_counts[s] == 0:
                continue
            ids, local = self._parked[s], self._parked_local[s]
            pose = torch.zeros((ids.shape[0], 7), device=self._device)
            pose[:, :3] = self._origins[ids] + self._park_local[s]
            pose[:, 3] = 1.0  # identity, wxyz
            art.write_root_pose_to_sim(pose, local)
            art.write_root_velocity_to_sim(torch.zeros((ids.shape[0], 6), device=self._device), local)

    def _stop(self, s: int, env_ids: torch.Tensor) -> None:
        """Shape ``s`` at rest in ``env_ids``: flat, or -- where it is the active shape -- at its start
        angles."""
        art = self._arts[s]
        keep, local = self.local_rows(s, env_ids)
        if keep is not None:
            env_ids = env_ids[keep]
        if local.numel() == 0:
            return
        art.write_root_velocity_to_sim(torch.zeros((env_ids.shape[0], 6), device=self._device), local)
        zeros = torch.zeros((env_ids.shape[0], art.num_joints), device=self._device)
        q = zeros
        if s in self._start_q:
            on = (self.active[env_ids] == s).unsqueeze(1)
            q = torch.where(on, self._start_q[s][env_ids], zeros)
        self._write_joints(art, q, zeros, local)
        if hasattr(art, "set_joint_position_target"):
            art.set_joint_position_target(zeros, env_ids=local)

    def set_start_joints(self, shape: int, env_ids: torch.Tensor, position: torch.Tensor) -> None:
        """Hinge angles ``shape`` starts at in ``env_ids`` when it is their active shape; applied by
        the next root-pose or root-velocity write (the reset). Zeros = flat."""
        art = self._arts[shape]
        if shape not in self._start_q:
            self._start_q[shape] = torch.zeros((self._num_envs, art.num_joints), device=self._device)
        self._start_q[shape][env_ids] = position.to(self._device, torch.float32)
        if self._start_q_env is not None:
            self.set_start_joints_env(env_ids, position)

    def write_joint_positions(self, shape: int, position: torch.Tensor, env_ids=None) -> None:
        """Drive one shape's hinges, through the reset's own write path (the startup check uses it).
        ``position`` has one row per entry of ``env_ids``; envs not carrying the shape are skipped."""
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        env_ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        keep, local = self.local_rows(shape, env_ids)
        if keep is not None:
            position = position[keep]
        self._write_joints(self._arts[shape], position, torch.zeros_like(position), local)

    def calibrate_root_offset(self, shape: int, delta_xy: torch.Tensor) -> None:
        """Shift one shape's root offset by a MEASURED placement error."""
        self._root_offset[shape, 0] += float(delta_xy[0])
        self._root_offset[shape, 1] += float(delta_xy[1])

    @property
    def root_offset(self) -> torch.Tensor:
        return self._root_offset

    @property
    def centre_offset(self) -> torch.Tensor:
        return self._centre_offset

    # PhysX: wxyz in, ``env_ids`` as given.

    def _write_joints(self, art, position, velocity, env_ids: torch.Tensor) -> None:
        """``env_ids`` are the articulation's own instance indices (see ``local_rows``)."""
        art.write_joint_state_to_sim(position, velocity, env_ids=env_ids)
