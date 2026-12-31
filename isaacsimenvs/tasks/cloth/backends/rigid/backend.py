"""``RigidBackend``: the fold task's sheet as the fold-shape pool of hinged plates, on PhysX.

Isaac Sim 5.1 / Isaac Lab 2.3 (``.venv_isaacsim``). The backend owns the pool and its physics:

    scene.py           the pool's articulations, per-env sizes, shape draws, folded starts
    contacts.py        friction materials and contact offsets (PhysX USD, see physx.py)
    randomization.py   per-env physics DR at every reset
    checks.py          startup proofs
    pool.py            PlatePool: the active shape's grid points, placing and parking the shapes

Every env carries every pool shape (one active, the rest parked far away) unless
``fold_pool.one_shape_per_env``, where each env carries one. Each env's sheets are built at its own
size (``env_size``); the task scales its rest geometry by ``xy_scale``.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from isaaclab.utils.math import quat_from_matrix

from isaacsimenvs.tasks.cloth.backends.base import ClothBackend, reset_yaw
from isaacsimenvs.tasks.cloth.backends.scene import table_half_xy
from isaacsimenvs.tasks.cloth.backends.rigid import checks, contacts
from isaacsimenvs.tasks.cloth.backends.rigid import scene as pool_scene
from isaacsimenvs.tasks.cloth.backends.rigid.physx import DEFAULT_MU, size_gpu_buffers
from isaacsimenvs.tasks.cloth.backends.rigid.penetration import FingerPenetration, author_contact_report, finger_link_names
from isaacsimenvs.tasks.cloth.backends.rigid.plasticity import HingePlasticity
from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
from isaacsimenvs.tasks.cloth.backends.rigid.randomization import PlateRandomization
from isaacsimenvs.tasks.cloth.config.schema.rigid_cloth import CLOTH_FOLD_LIFT, RigidClothEnvCfg
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
from isaacsimenvs.tasks.cloth.mdp.geometry import table_fit
from isaacsimenvs.tasks.cloth.mdp.state import SheetLayout

__all__ = ["RigidBackend"]


def allocate_envs(weights, num_envs: int, seed: int) -> np.ndarray:
    """``(num_envs,)`` shape index per env for ``one_shape_per_env`` with ``weights``: every shape gets at
    least one env (a shape with none has no articulation and the scene fails to build), the rest
    follow the weights by largest remainder, and the envs are shuffled (seeded) so every SAPG block
    sees the mix."""
    w = np.asarray(weights, dtype=float)
    S = len(w)
    if num_envs < S:
        raise ValueError(f"one_shape_per_env: {num_envs} envs cannot carry {S} pool shapes (one env each at least)")
    share = w / w.sum() * num_envs
    cnt = np.maximum(1, np.floor(share)).astype(int)
    while cnt.sum() > num_envs:  # the minimum of one pushed it over: take from the largest
        cnt[np.argmax(cnt)] -= 1
    order = np.argsort(-(share - np.floor(share)), kind="stable")
    for i in range(num_envs - int(cnt.sum())):
        cnt[order[i % S]] += 1
    env_shape = np.repeat(np.arange(S), cnt)
    return np.random.default_rng(seed).permutation(env_shape)


def _reduce_pieces(hinge_angles: torch.Tensor, on_crease: torch.Tensor, pieces: str) -> torch.Tensor:
    """``(N,)`` from ``hinge_angles`` (N, H) >= 0, over the hinges ``on_crease`` (N, H) bool: the smallest
    (``lagging``), the largest (``leading``) or the ``mean``."""
    if pieces == "lagging":
        return hinge_angles.masked_fill(~on_crease, float("inf")).amin(dim=1)
    if pieces == "leading":
        return hinge_angles.masked_fill(~on_crease, 0.0).amax(dim=1)
    if pieces == "mean":
        return (hinge_angles * on_crease).sum(dim=1) / on_crease.sum(dim=1).clamp(min=1)
    raise ValueError(f"crease_angle: pieces must be lagging, leading or mean, got {pieces!r}")


class RigidBackend(ClothBackend):
    """The fold-shape pool as the manipuland, on PhysX."""

    cfg: RigidClothEnvCfg

    def __init__(self, cfg: RigidClothEnvCfg, robot_spec) -> None:
        super().__init__(cfg, robot_spec)
        # --- the pool, before the scene is built.
        p = cfg.fold_pool
        n = int(cfg.scene.num_envs)
        #: ``fold_pool.families``: every env's family, (design, geometry) pair, shape and side; else ``None``.
        self.family_assignment = None
        if p.families:
            fw = [1.0] * len(p.families) if p.family_weights is None else [float(x) for x in p.family_weights]
            self.family_assignment = fold_families.assign(
                dict(zip(p.families, fw)), n, int(p.size_seed) + 1, designs=p.family_designs, aspects=p.family_aspects
            )
            p.shapes = list(self.family_assignment.shape_names)
            print(
                f"[fold_pool] families: {len(p.shapes)} shapes in use; envs "
                + ", ".join(f"{f.folder} {int((self.family_assignment.env_family == i).sum())}"
                            for i, f in enumerate(self.family_assignment.families)),
                flush=True,
            )
        self.shapes = [fs.shape(n_) for n_ in p.shapes]
        w = [1.0] * len(self.shapes) if p.weights is None else [float(x) for x in p.weights]
        self.shape_weights = torch.tensor(w, dtype=torch.float32)
        thickness = {sh.thickness for sh in self.shapes}
        if len(thickness) != 1:
            raise ValueError(f"pool shapes disagree on thickness {sorted(thickness)}")
        # Per-env size and slab thickness, drawn ONCE (see FoldPoolCfg.size_range): each env's USD is
        # built at its size, so it cannot change afterwards. With families the side is the env's geometry row's.
        self.env_size_np, self.env_slab_np = pool_scene.draw_env_sizes(cfg, n)
        if self.family_assignment is not None:
            q = float(cfg.physx_chain.size_quantum)
            self.env_size_np = np.round(self.family_assignment.env_size / q) * q
        #: Each env's one shape (``one_shape_per_env``), or ``None``: every env carries every shape.
        self.env_shape_np = None
        if self.family_assignment is not None:
            self.env_shape_np = self.family_assignment.env_shape.copy()
        elif p.one_shape_per_env:
            S = len(self.shapes)
            if p.weights is None:
                self.env_shape_np = np.arange(n) % S
            else:
                self.env_shape_np = allocate_envs([float(x) for x in p.weights], n, int(p.size_seed) + 1)

        # --- PhysX contact setup that must be in the cfg before the scene is built.
        a = cfg.assets
        # Contacts are authored in USD (contacts.py): a tensor-API material write would reset the
        # combine modes (see physx.py). Robot links and the table keep PhysX's default material.
        model = str(cfg.physx_chain.friction_model)
        if model not in ("priority", "cloth_min"):
            raise ValueError(f"physx_chain.friction_model must be priority or cloth_min, got {model!r}")
        for name in ("robot_friction", "table_friction") if model == "priority" else ():
            if abs(float(getattr(a, name)) - DEFAULT_MU) > 1e-9:
                raise ValueError(
                    f"assets.{name}={getattr(a, name)}: the PhysX fold tasks leave robot links and the "
                    f"table on PhysX's default material ({DEFAULT_MU}); a different value needs a "
                    f"USD material, not the tensor write"
                )
        # A PhysX numerical requirement, not a task parameter: see PhysxChainCfg.hinge_armature. Written
        # into the task block so the actuator (and the logs) carry the value the hinges really get.
        if float(cfg.physx_chain.hinge_armature) > 0.0:
            cfg.rigid_cloth.joint_armature = float(cfg.physx_chain.hinge_armature)
        print(f"[physx] hinge armature {cfg.rigid_cloth.joint_armature:g} kg m^2", flush=True)
        size_gpu_buffers(cfg)
        rd = cfg.domain_randomization.cloth
        if model == "priority" and (
            tuple(rd.slat_friction_scale) != (1.0, 1.0) or tuple(rd.robot_friction_scale) != (1.0, 1.0)
            or tuple(rd.table_friction_scale) != (1.0, 1.0)
        ):
            raise NotImplementedError(
                "friction DR on PhysX: a tensor-API material write resets the combine modes that "
                "match the cloth's friction, so it would silently average instead. Set "
                "domain_randomization.cloth.{slat,robot,table}_friction_scale to [1.0, 1.0], or use "
                "physx_chain.friction_model: cloth_min."
            )
        #: One-fold goal tasks (``fold_pool.goal_task``): built with the sheet layout, drawn from start.
        self.goal_tasks = None
        #: Set by :meth:`start`: until then resets keep the shape the startup proofs left in place.
        self.started = False
        self.physics_dr: PlateRandomization | None = None
        self.plasticity: HingePlasticity | None = None
        self.penetration: FingerPenetration | None = None
        #: (N, max hinges) each env's half-fold hinges in the pool's merged view (:meth:`crease_angle`).
        self._crease_mask: torch.Tensor | None = None
        self._finger_link_names: list[str] | None = None
        #: The table top's half extents (x, y) [m], centred on the env origin.
        self.table_half = table_half_xy(cfg.assets.table_urdf)
        if cfg.reset.init_sheet_on_table:
            self._check_sheet_fits_table()

    # ------------------------------------------------------------------ construction

    def build_scene(self, scene, sim) -> None:
        super().build_scene(scene, sim)  # ends with install_sheet
        contacts.bind_contact_materials(self)
        if float(self.cfg.termination.max_finger_penetration) > 0.0:
            self._finger_link_names = finger_link_names(self)
            author_contact_report(self, self._finger_link_names)

    def install_sheet(self) -> None:
        pool_scene.install_pool(self)

    def start(self, reset_table) -> None:
        """Startup proofs, the physics DR's first draw, the folded-start tables. Draws per episode
        start at the trainer's first reset; until then every env holds the shape the proofs left on
        the table -- placed, so the cloud and the scene agree."""
        contacts.check_contacts(self)
        # RC_SKIP_VERIFY=1 is for DIAGNOSING a failed verification only. Never for training or eval.
        if os.environ.get("RC_SKIP_VERIFY", "0") != "1":
            checks.verify_placement(self, reset_table)
        else:
            print("[rigid_cloth] WARNING placement verification SKIPPED (RC_SKIP_VERIFY=1)", flush=True)
        self.physics_dr = PlateRandomization(self)
        if self.cfg.fold_pool.merged_view:
            self.pool.enable_merged()
        self.plasticity = HingePlasticity(self)
        if self._finger_link_names is not None:
            self.penetration = FingerPenetration(
                self, self._finger_link_names, self.cfg.termination.max_finger_penetration,
                measure_force=self.cfg.multi_finger.on or float(self.cfg.reward.pinch_rew) > 0.0
                or len(self.cfg.reward.pinch_hold_weights) > 0,
            )
        self.shape_weights = self.shape_weights.to(self.device)
        pool_scene.init_start_folds(self)
        if self.goal_tasks is not None:
            pool_scene.start_goal_tasks(self)
        self.started = True

    # ------------------------------------------------------------------ the sheet, for the task

    def sheet_layout(self) -> SheetLayout:
        """The pool's grid; each env's at its own size. The fold lift is the pool's ply gap -- 0 mm
        for mid-plane hinges."""
        c = self.cfg.cloth
        lift = CLOTH_FOLD_LIFT
        if self.cfg.fold_pool.fold_lift_from_ply_gap:
            gaps = {sh.ply_gap for sh in self.shapes}
            if len(gaps) != 1:
                raise ValueError(
                    f"pool shapes disagree on ply gap {sorted(gaps)}; the fold target is built once "
                    f"for every env, so a mixed pool needs a per-env lift"
                )
            gap = gaps.pop()
            print(
                f"[fold_pool] fold target lift {lift * 1e3:.2f} -> {gap * 1e3:.2f} mm (the pool's ply gap)",
                flush=True,
            )
            lift = gap
        if self.goal_tasks is None:
            self.goal_tasks = pool_scene.build_goal_tasks(self)
        return SheetLayout(
            rest_local=self.rest_local,
            keypoint_idx=list(self.keypoint_idx),
            resolution=int(c.resolution),
            fold_axis=c.fold_axis,
            size=float(c.size),
            fold_lift=lift,
            object_scale=self.object_scale,
            xy_scale=self.xy_scale,
            env_size=self.env_size,
            goal_tasks=self.goal_tasks,
            y_aspect=self.y_aspect if self.shape_aspect is not None else None,
        )

    def read_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.positions(), self.pool.velocities()

    places_sheet_on_table = True

    def write_sheet(self, env_ids: torch.Tensor, pose_w: torch.Tensor) -> None:
        yaw = pool_scene.start_heading(self, env_ids, reset_yaw(pose_w[:, 3:7]))
        xy_w = pose_w[:, :2]
        if self.cfg.reset.init_sheet_on_table:
            xy_w, yaw = self._fit_on_table(env_ids, xy_w, yaw)
        self.pool.place(env_ids, xy_w, yaw)

    def restore_sheet(self, env_ids: torch.Tensor, root_w: torch.Tensor, hinge: torch.Tensor) -> None:
        """A reset bank's state (``reset.bank``): see :meth:`PlatePool.restore`."""
        self.pool.restore(env_ids, root_w, hinge)

    def envs_of_shape(self, name: str) -> torch.Tensor:
        """(N,) bool: the envs that carry pool shape ``name`` and no other."""
        carried = self.pool.carried                               # (shapes, N)
        names = [s.name for s in self.shapes]
        if name not in names:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return (carried[names.index(name)] & (carried.sum(dim=0) == 1)).to(self.device)

    def _fit_on_table(self, env_ids: torch.Tensor, xy_w: torch.Tensor, yaw: torch.Tensor):
        """``reset.init_sheet_on_table``: the drawn start moved so the whole sheet lies on the table
        (``table_fit.fit_start``). ``xy_w`` is world xy before the pool's reach shift, in and out."""
        r = self.cfg.reset
        n = env_ids.numel()
        origin = self.scene.env_origins[env_ids, :2]
        reach_shift = self.pool.centre_offset[env_ids, :2]
        # The window the task drew the centre in (env frame): its noise box, or the pinned point.
        if r.fixed_start_pose is not None:
            lo = hi = torch.tensor(r.fixed_start_pose[:2], device=self.device).expand(n, 2)
        else:
            noise = torch.tensor([r.reset_position_noise_x, r.reset_position_noise_y], device=self.device)
            lo, hi = -noise.expand(n, 2), noise.expand(n, 2)
        centre, yaw = table_fit.fit_start(
            xy_w - origin + reach_shift, lo + reach_shift, hi + reach_shift, yaw, self.env_size[env_ids],
            half_x=self.table_half[0], half_y=self.table_half[1], margin=float(r.sheet_table_margin),
            u=torch.rand(n, device=self.device),
        )
        return centre - reach_shift + origin, yaw

    def _check_sheet_fits_table(self) -> None:
        """Startup: every env's sheet fits on the table at some heading, and nothing else picks the
        heading in a way the fit would undo."""
        half_x, half_y = self.table_half
        margin = float(self.cfg.reset.sheet_table_margin)
        biggest = float(self.env_size_np.max())
        if biggest > table_fit.max_fit_size(half_x, half_y, margin) + 1e-9:
            raise ValueError(
                f"reset.init_sheet_on_table: a {biggest * 100:.1f} cm sheet does not fit on the "
                f"{2 * half_x * 100:.1f} x {2 * half_y * 100:.1f} cm table {margin * 1e3:.0f} mm inside its "
                f"edges; lower fold_pool.size_range or the margin"
            )
        # Beyond this size some headings do not fit and are redrawn (table_fit._fit_yaw).
        any_heading = 2.0 * (min(half_x, half_y) - margin) / 2.0 ** 0.5
        sector = float(self.cfg.fold_pool.goal_task.sector_deg)
        if biggest > any_heading and sector < 360.0:
            raise NotImplementedError(
                f"reset.init_sheet_on_table with fold_pool.goal_task.sector_deg {sector:g}: sheets above "
                f"{any_heading * 100:.1f} cm get their heading redrawn, which would leave the sector"
            )
        if float(self.cfg.fold_pool.init_fold_prob) > 0.0:
            print(
                "[rigid_cloth] WARNING reset.init_sheet_on_table fits the FLAT sheet; a partly folded start "
                "with a flap longer than what it folds over can still reach past the table",
                flush=True,
            )
        print(
            f"[rigid_cloth] sheet starts on the {2 * half_x * 100:.1f} x {2 * half_y * 100:.1f} cm table, "
            f"{margin * 1e3:.0f} mm inside; headings redrawn above {any_heading * 100:.1f} cm",
            flush=True,
        )

    def observed_goal_quat(self, rot: torch.Tensor) -> torch.Tensor:
        # Isaac Lab 2.3's helper is wxyz; hand the task the (x, y, z, w) relabelling Newton does.
        return quat_from_matrix(rot)[..., [1, 2, 3, 0]]

    def y_aspect(self) -> torch.Tensor:
        """``(N,)``: each env's sheet height / width, from the shape its episode runs."""
        if self.shape_aspect is None:
            return torch.ones_like(self.xy_scale)
        return self.shape_aspect[self.pool.active]

    def scale3(self) -> torch.Tensor:
        """``(N, 1, 3)``: each env's factor from the nominal square grid (``rest_local``) to its sheet
        now: size on x, size x aspect on y, 1 on z."""
        s = self.xy_scale
        return torch.stack((s, s * self.y_aspect(), torch.ones_like(s)), dim=-1).unsqueeze(1)

    # ------------------------------------------------------------------ per reset / per step

    def begin_reset(self, env_ids: torch.Tensor) -> None:
        if self.started:
            self.draw_episode(env_ids)

    def draw_episode(self, env_ids: torch.Tensor) -> None:
        """The episode's shape and folded start for ``env_ids`` (a viewer may override it)."""
        pool_scene.draw_episode(self, env_ids)

    def draw_start_folds(self, env_ids: torch.Tensor, shapes: torch.Tensor) -> None:
        """The folded start of ``env_ids``, running ``shapes``."""
        pool_scene.draw_start_folds(self, env_ids, shapes)

    def finger_contact_force(self) -> torch.Tensor | None:
        if self.penetration is None or not self.penetration.measure_force:
            return None
        return self.penetration.finger_force

    def finger_contact_force_vector(self) -> torch.Tensor | None:
        if self.penetration is None or not self.penetration.measure_force:
            return None
        return self.penetration.finger_force_vector

    def closable_fold_angle(self, env_ids: torch.Tensor) -> torch.Tensor | None:
        """The two plates' contact shells (``contact_margin`` each, the rest offset this episode drew)
        keep the folded far edges ``2 x margin`` apart, half a side from the crease: the fold stops
        ``asin(2 margin / half side)`` short of 180 deg. None without that DR draw, and None with
        ``rigid_cloth.contact_margin`` > 0: plate-plate contact is then off (``scene._spawn_shape``), so no
        shell stops the fold. Measured 2026-12-21 (experiments/dec21_angle_progress/closure_probe.py, split
        d0 / d1, shells 0 - 10 mm): the sheet rests at 180.0 deg at every shell, where this formula's goal
        (157 - 180 deg) put the closed sheet out of tolerance in 60 % of the episodes."""
        if self.physics_dr is None or "contact_margin" not in self.physics_dr.sample:
            return None
        if float(self.cfg.rigid_cloth.contact_margin) > 0.0:
            return None
        half_side = 0.5 * torch.as_tensor(self.env_size_np, device=self.device, dtype=torch.float32)[env_ids]
        margin = self.physics_dr.sample["contact_margin"][env_ids]
        return math.pi - torch.asin((2.0 * margin / half_side).clamp(0.0, 1.0))

    def crease_angle(self, pieces: str = "lagging") -> torch.Tensor | None:
        """Read from the half-fold hinges (``fold_shapes.HALF_FOLD``'s, the pieces of the centre crease) of
        each env's active shape, as magnitudes: the simulator's joint frame decides the sign
        (``checks.calibrate_start_signs``), and the table stops a fold the other way."""
        if self.physics_dr is None:
            return None
        crease_hinges = self.physics_dr.centre                # per shape: which of its hinges are on the crease
        if self.pool.mv is not None:
            if self._crease_mask is None:
                self._crease_mask = torch.zeros((self.num_envs, self.pool.mv.max_dofs), dtype=torch.bool, device=self.device)
                for shape, on_crease in enumerate(crease_hinges):
                    self._crease_mask[self.pool.members(shape), : on_crease.numel()] = on_crease
            return _reduce_pieces(self.pool.hinge_angles().abs(), self._crease_mask, pieces)
        angle = torch.zeros(self.num_envs, device=self.device)
        for shape, (art, on_crease) in enumerate(zip(self.arts, crease_hinges)):
            members = self.pool.members(shape)
            active = self.pool.active[members] == shape
            hinge_angles = to_torch(art.data.joint_pos).abs()
            angle[members[active]] = _reduce_pieces(hinge_angles, on_crease.expand_as(hinge_angles), pieces)[active]
        return angle

    def end_reset(self, env_ids: torch.Tensor) -> None:
        if self.physics_dr is not None:
            self.physics_dr.draw(env_ids)
        if self.plasticity is not None:
            self.plasticity.reset(env_ids)
        if self.penetration is not None:
            self.penetration.reset(env_ids)

    def pre_physics_step(self) -> None:
        self.pool.park()
        if self.plasticity is not None:
            self.plasticity.step()

    measures_finger_penetration = True

    def finger_penetration_steps(self) -> torch.Tensor:
        self.penetration.read()
        return self.penetration.deep_steps

    measures_off_table = True

    def sheet_off_table(self, overhang: float = 0.0) -> torch.Tensor:
        xy = self.pool.outline_positions()[..., :2] - self.scene.env_origins[:, None, :2]
        return table_fit.off_table(xy, half_x=self.table_half[0] + overhang, half_y=self.table_half[1] + overhang)

    # ------------------------------------------------------------------ the pool's articulations

    def pool_envs(self, s: int) -> list[int]:
        """The envs pool shape ``s`` exists in (before the simulator starts)."""
        if self.env_shape_np is None:
            return list(range(self.num_envs))
        return np.nonzero(self.env_shape_np == s)[0].tolist()

    def pool_rows(self, s: int, ids: torch.Tensor):
        """``(keep, local)``: which of env ``ids`` carry shape ``s`` (``None`` = all) and their
        instance indices in its articulation."""
        return self.pool.local_rows(s, ids)

    # ------------------------------------------------------------------ logging

    #: Columns of :attr:`shape_counts`.
    SHAPE_COUNT_COLUMNS = ("episodes", "fold", "off_table", "fall", "timeout", "penetration_5mm")

    def count_shape_outcomes(self, reasons: dict[str, torch.Tensor]) -> None:
        """Add this step's finished episodes to :attr:`shape_counts`, ``(S, 6)`` per pool shape
        (:attr:`SHAPE_COUNT_COLUMNS`): episodes, folds, off-table / fall (incl. hand far, non-finite)
        / timeout ends, and episodes whose deepest finger penetration passed 5 mm. Cumulative since
        startup, on the device, no host sync; read by ``ShapeStatsObserver``."""
        z = torch.zeros_like(reasons["fold"])
        fold = reasons["fold"]
        off = reasons.get("off_table", z)
        fall = reasons["fall"] | reasons["hand_far"] | reasons["nonfinite"]
        failed = fall | off | reasons.get("finger_penetration", z)
        done = failed | fold | reasons["timeout"]
        timeout = reasons["timeout"] & ~failed & ~fold
        pen = z if self.penetration is None else self.penetration.episode_max > 0.005
        vals = torch.stack((done, fold & done, off & done, fall & done, timeout, pen & done), dim=-1).float()
        if getattr(self, "shape_counts", None) is None:
            self.shape_counts = torch.zeros((len(self.shapes), vals.shape[1]), device=vals.device)
        self.shape_counts.index_add_(0, self.pool.active.to(vals.device), vals * done.unsqueeze(-1).float())

    def add_termination_reasons(self, reasons: dict[str, torch.Tensor]) -> None:
        self.count_shape_outcomes(reasons)
        entered = reasons["fold"]
        active = self.pool.active
        for s, sh in enumerate(self.shapes if self.cfg.fold_pool.per_shape_reasons else ()):
            on = active == s
            # Averaged over finished episodes by the logger: `shape_<n>` is the share of episodes on
            # that shape, `fold_<n>` the share that were that shape AND folded. Their ratio is the
            # per-shape fold rate.
            reasons[f"shape_{sh.name}"] = on
            reasons[f"fold_{sh.name}"] = entered & on
        if self.start_tables is not None:
            # As above: `start_folded` is the share of episodes that started partly folded,
            # `fold_start_folded` the share that did AND folded.
            reasons["start_folded"] = self.start_folded
            reasons["fold_start_folded"] = entered & self.start_folded

    def add_episode_final(self, final: dict, reasons: dict, episode_length_buf: torch.Tensor) -> None:
        # How many steps a fold takes. The logger averages `episode_final` over finished episodes,
        # so `fold_steps` (the episode length if it folded, else 0) divided by `done_fold` is the
        # mean length of a folded episode; `fold_steps_flat_start` / `fold_flat_start` the same for
        # episodes that started flat. Not `done_*`: the evaluation reads those as booleans.
        # `episode_length_buf` already counts this step (DirectRLEnv.step increments it before
        # `_get_dones`), so it equals the evaluation's episode length for an episode ending here.
        entered = reasons["fold"].bool()
        flat_fold = entered & ~self.start_folded
        length = episode_length_buf.float()
        final["fold_steps"] = entered.float() * length
        final["fold_flat_start"] = flat_fold.float()
        final["fold_steps_flat_start"] = flat_fold.float() * length
        if self.penetration is not None:
            # A copy: the reset that follows zeroes the running maximum before the extras are read.
            final["finger_penetration_max_mm"] = 1e3 * self.penetration.episode_max.clone()
