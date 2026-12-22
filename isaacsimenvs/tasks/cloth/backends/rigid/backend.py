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

import os

import numpy as np
import torch
from isaaclab.utils.math import quat_from_matrix  # noqa: F401  (the reference of _observed_goal_quat)

from isaacsimenvs.tasks.cloth.compiled import compiled

from isaacsimenvs.tasks.cloth.backends.base import ClothBackend, reset_yaw
from isaacsimenvs.tasks.cloth.backends.rigid import checks, contacts
from isaacsimenvs.tasks.cloth.backends.rigid import scene as pool_scene
from isaacsimenvs.tasks.cloth.backends.rigid.physx import DEFAULT_MU, size_gpu_buffers
from isaacsimenvs.tasks.cloth.backends.rigid.penetration import FingerPenetration, author_contact_report, finger_link_names
from isaacsimenvs.tasks.cloth.backends.rigid.plasticity import HingePlasticity
from isaacsimenvs.tasks.cloth.backends.rigid.randomization import PlateRandomization
from isaacsimenvs.tasks.cloth.config.schema.rigid_cloth import CLOTH_FOLD_LIFT, RigidClothEnvCfg
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
from isaacsimenvs.tasks.cloth.mdp.state import SheetLayout

__all__ = ["RigidBackend"]


@compiled("rigid.observed_goal_quat")
def _observed_goal_quat(rot: torch.Tensor) -> torch.Tensor:
    """``isaaclab.utils.math.quat_from_matrix(rot)[..., [1, 2, 3, 0]]`` without its boolean-mask selects (each a
    GPU -> CPU sync): the same candidates and the same argmax pick, as a gather."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(rot.reshape(rot.shape[:-2] + (9,)), dim=-1)
    x = torch.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1)
    q_abs = torch.where(x > 0, torch.sqrt(x.clamp(min=0.0)), torch.zeros_like(x))
    quat_by_rijk = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ], dim=-2)
    cand = quat_by_rijk / (2.0 * q_abs[..., None].clamp(min=0.1))
    best = q_abs.argmax(dim=-1)
    q = torch.gather(cand, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    return q[..., [1, 2, 3, 0]]


class RigidBackend(ClothBackend):
    """The fold-shape pool as the manipuland, on PhysX."""

    cfg: RigidClothEnvCfg

    def __init__(self, cfg: RigidClothEnvCfg, robot_spec) -> None:
        super().__init__(cfg, robot_spec)
        # --- the pool, before the scene is built.
        p = cfg.fold_pool
        groups = [str(g) for g in (getattr(p, "variant_groups", None) or [])]
        if groups:
            # Design variants: one pool shape (articulation) per group, every geometry its own design of it.
            by_dir: dict[str, list[str]] = {}
            for name, path in fs.design_paths().items():
                by_dir.setdefault(path.parent.name, []).append(name)
            self.variant_names = []
            for g in groups:
                names = sorted(by_dir.get(g, []))
                if not names:
                    raise ValueError(f"fold_pool.variant_groups: no designs in config/designs/{g}")
                self.variant_names.append(names)
            self.shapes = [fs.shape(v[0]) for v in self.variant_names]
            self.designs = [fs.shape(n) for v in self.variant_names for n in v]
            self.design_shape = np.asarray([k for k, v in enumerate(self.variant_names) for _ in v])
            print(f"[fold_pool] variant groups: " + ", ".join(f"{g} ({len(v)} designs)" for g, v in
                                                            zip(groups, self.variant_names)), flush=True)
        else:
            self.variant_names = None
            self.shapes = [fs.shape(n) for n in p.shapes]
            self.designs = self.shapes
            self.design_shape = np.arange(len(self.shapes))
        w = [1.0] * len(self.shapes) if p.weights is None else [float(x) for x in p.weights]
        self.shape_weights = torch.tensor(w, dtype=torch.float32)
        thickness = {sh.thickness for sh in self.shapes}
        if len(thickness) != 1:
            raise ValueError(f"pool shapes disagree on thickness {sorted(thickness)}")
        # Per-env size and slab thickness, drawn ONCE (see FoldPoolCfg.length_range): each env's USD is
        # built at its size, so it cannot change afterwards.
        n = int(cfg.scene.num_envs)
        self.env_size_np, self.env_width_np, self.env_slab_np = pool_scene.draw_env_sizes(cfg, n)
        #: Each env's one shape (``one_shape_per_env``), or ``None``: every env carries every shape.
        self.env_shape_np = None
        if p.one_shape_per_env:
            S = len(self.shapes)
            if p.weights is None:
                self.env_shape_np = np.arange(n) % S
            else:
                w = np.asarray([float(x) for x in p.weights])
                self.env_shape_np = np.random.default_rng(int(p.size_seed) + 1).choice(S, n, p=w / w.sum())
            if int(getattr(p, "num_geometries", 0)) > 0:
                # A fixed set of continuous geometries, each env one of them (fold_pool.num_geometries).
                self.env_shape_np, self.env_size_np, self.env_width_np, self.env_slab_np, self.env_design_np = \
                    pool_scene.draw_geometries(cfg, n, S, variants=self.variant_names)
                #: Each env's geometry index (0 .. num_geometries - 1): what the design curriculum's statistics key on.
                self.env_geometry_np = pool_scene.LAST_ENV_GEOMETRY
            elif self.variant_names is not None:
                raise ValueError("fold_pool.variant_groups needs num_geometries")
        elif int(getattr(p, "num_geometries", 0)) > 0 or self.variant_names is not None:
            raise ValueError("fold_pool.num_geometries / variant_groups need one_shape_per_env")
        #: Each env's design: an index into ``designs`` (= its shape without variant groups); None if envs carry
        #: every shape.
        if getattr(self, "env_design_np", None) is None:
            self.env_design_np = self.env_shape_np
        self.env_design_t = (torch.as_tensor(self.env_design_np, dtype=torch.long) if self.env_design_np is not None
                             else None)
        self.design_shape_t = torch.as_tensor(self.design_shape, dtype=torch.long)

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
        self._finger_link_names: list[str] | None = None

    # ------------------------------------------------------------------ construction

    def build_scene(self, scene, sim) -> None:
        from isaacsimenvs.tasks.cloth.startup_timing import phase

        with phase("build_scene: robot, table, sheet pool (+ bindings, contact reports)"):
            super().build_scene(scene, sim)  # ends with install_sheet, whose layer gets author_into_pool_layer

    def author_into_pool_layer(self, layer) -> None:
        """Called inside the pool's (uninserted) layer: the plates' material bindings and the fingers'
        contact reports go into it, so the scene recomposes once."""
        contacts.bind_contact_materials(self, layer=layer)
        if float(self.cfg.termination.max_finger_penetration) > 0.0:
            self._finger_link_names = finger_link_names(self)
            author_contact_report(self, self._finger_link_names, layer=layer)

    def install_sheet(self) -> None:
        pool_scene.install_pool(self)

    def start(self, reset_table) -> None:
        """Startup proofs, the physics DR's first draw, the folded-start tables. Draws per episode
        start at the trainer's first reset; until then every env holds the shape the proofs left on
        the table -- placed, so the cloud and the scene agree."""
        from isaacsimenvs.tasks.cloth.startup_timing import phase

        with phase("check contacts (read-back)"):
            contacts.check_contacts(self)
        # RC_SKIP_VERIFY=1 is for DIAGNOSING a failed verification only. Never for training or eval.
        if os.environ.get("RC_SKIP_VERIFY", "0") != "1":
            with phase("verify placement"):
                checks.verify_placement(self, reset_table)
        else:
            print("[rigid_cloth] WARNING placement verification SKIPPED (RC_SKIP_VERIFY=1)", flush=True)
        with phase("plate randomization + plasticity setup"):
            self.physics_dr = PlateRandomization(self)
            self.plasticity = HingePlasticity(self)
        if self._finger_link_names is not None:
            with phase("finger penetration views"):
                self.penetration = FingerPenetration(self, self._finger_link_names)
        self.shape_weights = self.shape_weights.to(self.device)
        with phase("start folds"):
            pool_scene.init_start_folds(self)
        if self.goal_tasks is not None:
            with phase("goal tasks"):
                pool_scene.start_goal_tasks(self)
        self._init_design_emulation()
        from isaacsimenvs.tasks.cloth.backends import lazy_writes

        if lazy_writes.enabled():  # joint commands to PhysX only when they change (backends/lazy_writes.py)
            done = [name for name, art in [("robot", self.robot)] + [(f"pool {s}", a) for s, a in enumerate(self.arts)]
                    if lazy_writes.install(art)]
            for obj in (self.table, self.goal_viz):
                lazy_writes.install_rigid(obj)
            print(f"[rigid_cloth] lazy joint-command writes: {', '.join(done) or 'none'}", flush=True)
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
            z_scale=self._z_scale(),
        )

    def _z_scale(self) -> torch.Tensor | None:
        """``(N,)`` each env's slab / the shapes' nominal thickness, for surface hinges (their folded heights are
        that multiple of the goal tables', built at the nominal); ``None`` for mid-plane hinges (heights 0)."""
        if all(sh.hinge == "mid" for sh in self.shapes) or getattr(self, "env_slab_np", None) is None:
            return None
        nominal = float(self.shapes[0].thickness)
        return torch.as_tensor(self.env_slab_np, dtype=torch.float32, device=self.device) / nominal

    def _init_design_emulation(self) -> None:
        """Designs emulated by locking hinges (``fold_pool.emulate_design``: one, fixed; ``goal_task.design_buckets``:
        chosen per env per episode by goal_random). Each pool shape (articulation) emulates a design by locking (joint
        limits [0, 0]) its hinges that are NOT on one of the design's crease lines -- matched by the whole line, both
        ends, in the sheet frame at the nominal size -- and scaling the free ones' stiffness to the design's own crease
        factor x correction. The design name ``own`` is the shape itself (nothing locked, scale 1). strips8 emulating
        box2 / strips4 and a 2flaps_any shape emulating box2 (its two flap creases locked) are both this. Sets
        ``self.emu``; a fixed design is written now, after the startup proofs (they move every hinge)."""
        from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
        from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs

        self.emu = None
        fp = self.cfg.fold_pool
        gt = getattr(fp, "goal_task", None)
        per_reset = list(getattr(gt, "design_buckets", None) or []) if getattr(gt, "placement", "") == "random" else []
        fixed = getattr(fp, "emulate_design", None)
        if per_reset and fixed:
            raise ValueError("fold_pool.emulate_design and goal_task.design_buckets are exclusive")
        designs = per_reset or ([fixed] if fixed else [])
        if not designs:
            return
        corr = fs.bending_corrections(self.cfg.domain_randomization.cloth.design_bending_correction)

        def on_centre(h) -> bool:
            return abs(float(h.a[0])) < 1e-9 and abs(float(h.b[0])) < 1e-9

        box2 = fs.shape("box2-top-both")
        F_box2 = box2.hinge_material_factor(box2.hinges[0].child) * corr.get(box2.name, 1.0)

        def simple_row(shape_, hs, corr_name):
            """``simple``: emulate the simple hinge FROM the design itself -- every hinge off the centre line locked,
            the centre hinge(s) scaled so their TOTAL stiffness is box2's centre crease (a crease split into several
            hinges, or shortened by a cut, still bends like the one box2 crease)."""
            centre = [on_centre(h) for h in hs]
            if not any(centre):
                raise ValueError(f"design simple on {shape_.name}: no hinge on the centre line")
            tot = sum(shape_.hinge_material_factor(h.child) for h, c in zip(hs, centre) if c) * corr.get(corr_name, 1.0)
            return [not c for c in centre], [F_box2 / tot if c else 1.0 for c in centre]

        def same_line(h, g) -> bool:
            ends = lambda x: (np.asarray(x.a, float)[:2], np.asarray(x.b, float)[:2])  # noqa: E731
            (a1, b1), (a2, b2) = ends(h), ends(g)
            return bool((np.allclose(a1, a2, atol=1e-6) and np.allclose(b1, b2, atol=1e-6))
                        or (np.allclose(a1, b2, atol=1e-6) and np.allclose(b1, a2, atol=1e-6)))

        per_art = []
        for a, (sh, art) in enumerate(zip(self.shapes, self.arts)):
            base = fs.shape(sh.name)
            hinges = [base.hinge_of(n[len(fsa.JOINT_PREFIX):]) for n in art.joint_names]
            locks, scales = [], []
            for d in designs:
                if str(d) == "own":
                    locks.append([False] * len(hinges))
                    scales.append([1.0] * len(hinges))
                    continue
                if str(d) == "partial":   # candidates: every hinge off the centre line; each locked at random per reset
                    lk, _sc = simple_row(base, hinges, base.name)
                    locks.append(lk); scales.append([1.0] * len(hinges))
                    continue
                if str(d) == "simple":
                    lk, sc = simple_row(base, hinges, base.name)
                    locks.append(lk); scales.append(sc)
                    if a < 4:
                        print(f"[fold_pool] design simple on {sh.name}: locked "
                              f"{[n for n, l_ in zip(art.joint_names, lk) if l_]}, centre hinges at x "
                              f"{[round(x, 3) for x, l_ in zip(sc, lk) if not l_]} the shape's stiffness", flush=True)
                    continue
                emu = fs.shape(str(d))
                if abs(float(base.size) - float(emu.size)) > 1e-9:
                    raise ValueError(f"design {d} on {sh.name}: the nominal sizes differ")
                match = [next((g for g in emu.hinges if same_line(h, g)), None) for h in hinges]
                if sum(m is not None for m in match) != len(emu.hinges):
                    raise ValueError(f"design {d}: {len(emu.hinges)} creases, {sum(m is not None for m in match)} of "
                                     f"{sh.name}'s hinges on their lines")
                locks.append([m is None for m in match])
                scales.append([(emu.hinge_material_factor(m.child) * corr.get(emu.name, 1.0))
                               / (base.hinge_material_factor(h.child) * corr.get(base.name, 1.0)) if m is not None else 1.0
                               for h, m in zip(hinges, match)])
                if a < 4:
                    print(f"[fold_pool] design {d} on {sh.name}: locked "
                          f"{[n for n, m in zip(art.joint_names, match) if m is None]}, free hinges at x "
                          f"{[round(x, 3) for x, m in zip(scales[-1], match) if m is not None]} the shape's stiffness",
                          flush=True)
            rows = self.pool.members(a).to(self.device)            # instance row -> env
            row_of_env = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
            row_of_env[rows] = torch.arange(rows.numel(), device=self.device)
            entry = {"lock": torch.tensor(locks, dtype=torch.bool, device=self.device),        # (D, J)
                     "scale": torch.tensor(scales, dtype=torch.float32, device=self.device),   # (D, J)
                     "row_of_env": row_of_env, "rows": rows,
                     "lim_free": to_torch(art.data.joint_pos_limits)[0].clone()}               # (J, 2)
            if self.variant_names is not None:
                # Design variants: each env's free hinges scale from ITS design's crease factor (the hinge DR
                # already carries the design's factor over the template's, randomization.hinge_ratio).
                scale_env = torch.ones(self.num_envs, len(designs), len(hinges), device=self.device)
                for dd in [d for d in range(len(self.designs)) if int(self.design_shape[d]) == a]:
                    var = self.designs[dd]
                    vh = [var.hinge_of(n[len(fsa.JOINT_PREFIX):]) for n in art.joint_names]
                    row = []
                    for d in designs:
                        if str(d) == "own":
                            row.append([1.0] * len(vh))
                            continue
                        if str(d) == "simple":
                            row.append(simple_row(var, vh, sh.name)[1])
                            continue
                        if str(d) == "partial":
                            row.append([1.0] * len(vh))
                            continue
                        emu = fs.shape(str(d))
                        match = [next((g for g in emu.hinges if same_line(h, g)), None) for h in vh]
                        row.append([(emu.hinge_material_factor(m.child) * corr.get(emu.name, 1.0))
                                    / (var.hinge_material_factor(h.child) * corr.get(sh.name, 1.0))
                                    if m is not None else 1.0 for h, m in zip(vh, match)])
                    on = self.env_design_t.to(self.device) == dd
                    scale_env[on] = torch.tensor(row, dtype=torch.float32, device=self.device)
                entry["scale_env"] = scale_env                                                   # (N, D, J)
            per_art.append(entry)
        if len(self.shapes) > 4:
            print(f"[fold_pool] designs {designs} emulated on {len(self.shapes)} shapes", flush=True)
        self.emu = {"names": [str(d) for d in designs], "per_art": per_art,
                    "design": torch.zeros(self.num_envs, dtype=torch.long, device=self.device),
                    "max_excursion": torch.zeros((), device=self.device)}
        if len(per_art) == 1:   # the single-articulation names older callers read
            self.emu.update(lock=per_art[0]["lock"], scale=per_art[0]["scale"], row_of_env=per_art[0]["row_of_env"],
                            lim_free=per_art[0]["lim_free"])
        self.set_design(torch.arange(self.num_envs, device=self.device), torch.zeros(self.num_envs, dtype=torch.long,
                                                                                         device=self.device))

    def set_design(self, env_ids: torch.Tensor, design: torch.Tensor) -> None:
        """Emulated design ``design`` (index into ``emu['names']``) for ``env_ids``: their locked hinges' joint limits
        [0, 0], the others the design range; the physics DR scales the free hinges' stiffness at this reset."""
        emu = self.emu
        if emu is None:
            return
        env_ids = env_ids.to(self.device).long()
        design = design.to(self.device).long()
        emu["design"][env_ids] = design
        for a, pa in enumerate(emu["per_art"]):
            row = pa["row_of_env"][env_ids]
            on = row >= 0
            if not bool(on.any()):
                continue
            lock = pa["lock"][design[on]].clone()                        # (n, J)
            if "partial" in emu["names"]:
                # partial: each candidate (off-centre) hinge locked with goal_task.partial_lock_prob, drawn per reset --
                # the sheet becomes random coarse rigid pieces (flaps, strips, chunks); own = all free, simple = all locked
                pm = design[on] == emu["names"].index("partial")
                if bool(pm.any()):
                    pl = float(getattr(self.cfg.fold_pool.goal_task, "partial_lock_prob", 0.5))
                    lock[pm] &= torch.rand(lock[pm].shape, device=lock.device) < pl
            if "lock_rows" not in pa:
                pa["lock_rows"] = torch.zeros(pa["lim_free"].shape[0] * 0 + int(pa["rows"].numel()), lock.shape[1],
                                              dtype=torch.bool, device=lock.device)
            pa["lock_rows"][row[on]] = lock
            lim = pa["lim_free"].unsqueeze(0).expand(int(on.sum()), -1, -1).clone()
            lim[lock] = 0.0
            self.arts[a].write_joint_position_limit_to_sim(lim, env_ids=row[on])

    def read_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        emu = getattr(self, "emu", None)
        if emu is not None:   # the locked hinges' worst excursion so far (rigidity check), no sync
            from isaacsimenvs.tasks.cloth.backends.rigid.pool import to_torch

            for a, pa in enumerate(emu["per_art"]):
                if not pa["rows"].numel():
                    continue
                lock = pa["lock_rows"] if "lock_rows" in pa else pa["lock"][emu["design"][pa["rows"]]]   # (rows, J)
                q = (to_torch(self.arts[a].data.joint_pos).abs() * lock).max()
                emu["max_excursion"] = torch.maximum(emu["max_excursion"], q)
        return self.pool.points()  # one read of the body states, one compiled grid pass

    def write_sheet(self, env_ids: torch.Tensor, pose_w: torch.Tensor, table_top_w: torch.Tensor | None = None,
                    yaw: torch.Tensor | None = None) -> None:
        """``table_top_w`` ``(n,)``: the world height of each env's table top; with ``fold_pool.spawn_on_table`` the
        sheet's root plate spawns half its slab + ``spawn_clearance`` above it."""
        keep_yaw = yaw is not None  # goal_random: the bucket's heading; only the centre is fitted
        if yaw is None:
            yaw = pool_scene.goal_task_yaw(self, env_ids, reset_yaw(pose_w[:, 3:7]))
        centre = pose_w[:, :2]
        if bool(getattr(self.cfg.fold_pool, "fit_on_table", False)):
            centre, yaw = self._fit_on_table(env_ids, centre, yaw, keep_yaw=keep_yaw)
        z = None
        p = self.cfg.fold_pool
        if table_top_w is not None and bool(getattr(p, "spawn_on_table", False)):
            if not hasattr(self, "_slab_t"):
                self._slab_t = torch.as_tensor(self.env_slab_np, dtype=torch.float32, device=self.device)
            z = table_top_w.to(self.device) + 0.5 * self._slab_t[env_ids.to(self.device)] + float(p.spawn_clearance)
            # a padded slab rests its contact shell above the table (the shell is drawn after this: use its largest)
            z = z + max(0.0, float(self.cfg.rigid_cloth.contact_radius)
                        + float(self.cfg.domain_randomization.cloth.contact_radius_offset[1])
                        if float(self.cfg.rigid_cloth.contact_radius) > 0.0 else 0.0)
        self.pool.place(env_ids, centre, yaw, z=z)

    def _fit_on_table(self, env_ids: torch.Tensor, centre_w: torch.Tensor, yaw: torch.Tensor, keep_yaw: bool = False):
        """``fold_pool.fit_on_table``: a start centre (world xy) and yaw at which this env's sheet -- its length x
        width rectangle at that yaw -- lies wholly on the table, within ``fit_margin`` of its edge, and its far
        edge within ``reach_far`` of the table centre."""
        import math

        p, tc, rs = self.cfg.fold_pool, self.cfg.termination, self.cfg.reset
        dev = yaw.device
        ids = env_ids.to(dev)
        hx, hy = (float(v) for v in tc.table_half_extents)
        m = float(p.fit_margin)
        half_l = 0.5 * self.env_size.to(dev)[ids]
        half_w = 0.5 * self.env_width.to(dev)[ids]
        yaw = yaw.clone()

        def extents(y):
            c, s = y.cos().abs(), y.sin().abs()
            return half_l * c + half_w * s, half_l * s + half_w * c

        r = torch.tensor([float(v) for v in p.reach_shift], device=dev)
        r = r / r.norm().clamp(min=1e-9)
        reach_lo = lambda ex, ey: r[0].abs() * ex + r[1].abs() * ey - float(p.reach_far)  # noqa: E731

        def fits(y):
            ex, ey = extents(y)
            ok = (ex <= hx - m) & (ey <= hy - m)
            # the far edge within reach: some centre along r satisfies both the table and the reach
            span = r[0].abs() * (hx - m - ex) + r[1].abs() * (hy - m - ey)
            return ok & (reach_lo(ex, ey) <= span)

        for _ in range(0 if keep_yaw else 16):  # keep_yaw: a sheet up to 25 cm fits the table at any heading
            bad = ~fits(yaw)
            if not bool(bad.any()):
                break
            yaw[bad] = torch.empty(int(bad.sum()), device=dev).uniform_(-math.pi, math.pi)
        bad = ~fits(yaw)
        if bool(bad.any()) and not keep_yaw:
            yaw[bad] = torch.round(yaw[bad] / (0.5 * math.pi)) * (0.5 * math.pi)
        ex, ey = extents(yaw)
        bx, by = (hx - m - ex).clamp(min=0.0), (hy - m - ey).clamp(min=0.0)
        origin = self.scene.env_origins[ids, :2].to(dev)
        noise = float(rs.reset_position_noise_x) + float(rs.reset_position_noise_y)
        if noise > 0.0 and getattr(rs, "fixed_start_pose", None) is None:
            su = getattr(self, "start_u", None)   # goal_random start_xy_bins: the bucket's cell, in [-1, 1]^2
            u = su[ids].to(dev) if su is not None else torch.rand(ids.numel(), 2, device=dev) * 2.0 - 1.0
            c = torch.stack((u[:, 0] * bx, u[:, 1] * by), dim=-1)
        else:  # a pinned start: the given centre, moved onto the table if it must
            c = centre_w.to(dev) - origin
        # the far edge within reach: c . r >= the reach bound
        lo = reach_lo(ex, ey)
        along = c @ r
        c = c + ((lo - along).clamp(min=0.0)).unsqueeze(1) * r.unsqueeze(0)
        c = torch.stack((c[:, 0].clamp(-bx, bx), c[:, 1].clamp(-by, by)), dim=-1)
        return origin + c, yaw

    def observed_goal_quat(self, rot: torch.Tensor) -> torch.Tensor:
        # Isaac Lab 2.3's helper is wxyz; hand the task the (x, y, z, w) relabelling Newton does.
        return _observed_goal_quat(rot)

    def scale3(self) -> torch.Tensor:
        """``(N, 1, 3)``: each env's in-plane size factor on x and y, 1 on z."""
        s = self.xy_scale
        sx, sy = (s, s) if s.dim() == 1 else (s[:, 0], s[:, 1])
        return torch.stack((sx, sy, torch.ones_like(sx)), dim=-1).unsqueeze(1)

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

    def physics_substep(self) -> None:
        """Every physics substep (``ClothEnv._apply_action``): the plates' air drag, when on."""
        if float(getattr(self.cfg.rigid_cloth, "air_drag_cd", 0.0) or 0.0) > 0.0:
            self._apply_air_drag()

    def _init_air_drag(self) -> None:
        """Per pool articulation: its plate bodies (by name) and each instance's plate areas [m^2] (its env's design
        at its size / width / slab), once the simulator runs."""
        from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs

        def poly_area(pts) -> float:
            p = np.asarray(pts, dtype=float)[:, :2]
            return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))

        cache, self._drag = {}, []
        for a, (sh, art) in enumerate(zip(self.shapes, self.arts)):
            names = list(art.body_names)
            idx = [i for i, n in enumerate(names) if n.startswith(fsa.BODY_PREFIX) and not n.startswith(fsa.SELF_BODY_PREFIX)]
            plates = [names[i][len(fsa.BODY_PREFIX):] for i in idx]
            rows = self.pool.members(a).cpu().numpy()
            area = np.zeros((len(rows), len(idx)))
            for r, e in enumerate(rows):
                dn = self.designs[int(self.env_design_np[e])].name if self.variant_names is not None else sh.name
                key = (dn, round(float(self.env_size_np[e]), 6), round(float(self.env_width_np[e]), 6),
                       round(float(self.env_slab_np[e]), 7))
                if key not in cache:
                    sz = fs.sized(dn, key[1], key[3], width=key[2])
                    cache[key] = {pl.name: poly_area(pl.polygon) for pl in sz.plates}
                area[r] = [cache[key].get(pl, 0.0) for pl in plates]
            self._drag.append({"idx": torch.tensor(idx, device=self.device, dtype=torch.long),
                               "area": torch.as_tensor(area, device=self.device, dtype=torch.float32)})
        tot = sum(float(d["area"].sum()) for d in self._drag)
        print(f"[air_drag] Cd {float(self.cfg.rigid_cloth.air_drag_cd):g}, rho {float(self.cfg.rigid_cloth.air_density):g} "
              f"kg/m^3: {sum(int(d['idx'].numel()) for d in self._drag)} plate bodies over {len(self._drag)} "
              f"articulations, {tot:.3f} m^2 of plate in all", flush=True)

    def _apply_air_drag(self) -> None:
        """Quadratic air drag on every plate, along its normal: F = -1/2 rho Cd A (v.n)|v.n| n at its centre of mass
        (a flat plate moving edge-on feels ~none), and a flapping torque -1/2 rho Cd (A^2.5 / 32) |w_t| w_t from its
        spin about its in-plane axes (a square plate turning about a centre line: integral of the local pressure)."""
        from isaacsimenvs.tasks.cloth.backends.rigid.pool import _sim_quat_to_wxyz, to_torch

        if not hasattr(self, "_drag"):
            self._init_air_drag()
        rc = self.cfg.rigid_cloth
        k = 0.5 * float(rc.air_density) * float(rc.air_drag_cd)
        layout = getattr(self.pool, "_quat_layout", "wxyz")
        for art, d in zip(self.arts, self._drag):
            i = d["idx"]
            # the LINK frame: the sheet frame, z = the plate normal (the COM frame is the inertia's principal axes)
            q = _sim_quat_to_wxyz(to_torch(art.data.body_link_quat_w)[:, i], layout)           # (R, B, 4) wxyz
            w, x, y, z = q.unbind(-1)
            n = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)   # R ez
            v = to_torch(art.data.body_com_lin_vel_w)[:, i]
            om = to_torch(art.data.body_com_ang_vel_w)[:, i]
            vn = (v * n).sum(-1, keepdim=True)
            A = d["area"].unsqueeze(-1)
            force = -k * A * vn * vn.abs() * n
            om_t = om - (om * n).sum(-1, keepdim=True) * n                                  # spin about in-plane axes
            torque = -k * A.pow(2.5) / 32.0 * om_t.norm(dim=-1, keepdim=True) * om_t
            force, torque = torch.nan_to_num(force), torch.nan_to_num(torque)
            # the per-step composer (cleared after every write, so its link poses are this substep's); at each COM
            art.instantaneous_wrench_composer.add_forces_and_torques(
                forces=force.float().contiguous(), torques=torque.float().contiguous(),
                positions=to_torch(art.data.body_com_pos_w)[:, i].float().contiguous(), body_ids=i, is_global=True)

    measures_finger_penetration = True
    #: Robot, table and goal marker as per-env USD references in one layer, not Isaac Lab's spawner (setup_scene).
    fast_spawn = True

    def finger_penetration(self) -> torch.Tensor:
        return self.penetration.read()

    def fingertip_pad_distance(self) -> torch.Tensor:
        """``(N, 5)`` distance [m] from each fingertip's pad to the sheet (``pad_contact.PadContact``)."""
        if getattr(self, "pad_contact", None) is None:
            from isaacsimenvs.tasks.cloth.backends.rigid.pad_contact import PadContact

            self.pad_contact = PadContact(self)
        return self.pad_contact.distance()

    def fingertip_touch(self) -> torch.Tensor:
        """``(N, 5)`` bool: each fingertip's pad is within ``reward.fingertip_pad_contact_dist`` of the sheet."""
        return self.fingertip_pad_distance() <= float(self.cfg.reward.fingertip_pad_contact_dist)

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

    def add_termination_reasons(self, reasons: dict[str, torch.Tensor]) -> None:
        entered = reasons["fold"]
        active = self.pool.active
        for s, sh in enumerate(self.shapes):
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
