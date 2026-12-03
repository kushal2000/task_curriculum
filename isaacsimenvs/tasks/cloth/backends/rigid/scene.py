"""Building the pool: every fold shape as a PhysX articulation (one USD per shape and per-env sheet
size, referenced from each env that carries the shape) gathered in the backend's ``pool``
(``pool.PlatePool``), the per-episode shape draw, and the folded-start tables. Functions of the
``RigidBackend`` (``b``). With ``fold_pool.goal_task`` also each env's one-fold task (``mdp/goal_tasks.py``):
its draw, its start hinge angles, the sheet yaw that puts its fold's travel direction in a sector."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
from isaacsimenvs.tasks.cloth.backends.rigid import checks
from isaacsimenvs.tasks.cloth.backends.rigid import contacts
from isaacsimenvs.tasks.cloth.backends.rigid.physx import author_articulation_props, prepare_collider_asset
from isaacsimenvs.tasks.cloth.backends.rigid.pool import PlatePool, to_torch
from isaacsimenvs.tasks.cloth.backends.rigid.usd import bulk_edit_layer
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
from isaacsimenvs.tasks.cloth.mdp.geometry.grid import corner_indices, grid_mesh
from isaacsimenvs.tasks.cloth.mdp.goal_tasks import GoalTasks

__all__ = [
    "build_goal_tasks", "draw_env_sizes", "draw_episode", "goal_task_yaw", "init_start_folds", "install_pool",
    "start_goal_tasks",
]


# ---------------------------------------------------------------------------- sizes


def draw_env_sizes_raw(cfg, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The unquantised per-env sheet size and slab thickness draw (``fold_pool.size_seed``)."""
    p = cfg.fold_pool
    rng = np.random.default_rng(int(p.size_seed))
    size = rng.uniform(float(p.length_range[0]), float(p.length_range[1]), n)
    slab = rng.uniform(float(p.thickness_range[0]), float(p.thickness_range[1]), n)
    return size, slab


def draw_env_sizes(cfg, n: int):
    """Per-env sheet length (x), width (y) and slab thickness [m], drawn once: every env references the USD
    of its own (shape, length, width, slab). Quantised per env, or (``fold_pool.num_geometries``) drawn as a
    fixed set of continuous geometries -- then also each env's shape (``draw_geometries``)."""
    size, slab = draw_env_sizes_raw(cfg, n)
    q = float(cfg.physx_chain.size_quantum)
    size = np.round(size / q) * q
    # Never the range top itself: a 0.200 m box2-mid half-plate (200 x 100 x 2 mm) fails PhysX's
    # GPU convex cooking ("failed to cook GPU-compatible mesh"; 0.199 m and 0.150 m cook) and
    # falls back to CPU collision inside the GPU pipeline. Rounding put ~1/200 of envs there.
    top = float(cfg.fold_pool.length_range[1])
    size = np.minimum(size, np.round((top - q) / q) * q) if top - q >= float(cfg.fold_pool.length_range[0]) else size
    wr = getattr(cfg.fold_pool, "width_range", None)
    if wr is None:
        width = size.copy()
    else:
        rng = np.random.default_rng(int(cfg.fold_pool.size_seed) + 7)
        width = np.round(rng.uniform(float(wr[0]), float(wr[1]), n) / q) * q
    return size, width, np.round(slab / 1.0e-4) * 1.0e-4


def draw_geometries(cfg, n: int, num_shapes: int, variants=None):
    """``fold_pool.num_geometries`` K > 0: K geometries -- shape ``g % num_shapes``, continuous length, width
    and slab -- and each env's geometry (round-robin over a seeded shuffle, so every geometry gets n / K envs).
    Returns per env ``(shape, length, width, slab)``."""
    p = cfg.fold_pool
    k = int(p.num_geometries)
    rng = np.random.default_rng(int(p.size_seed))
    explicit = getattr(p, "geometry_list", None)
    n_var = max(len(v) for v in variants) if variants else 1
    if explicit:   # every shape x every listed sheet (variant groups: x every design of the group)
        sheets = np.asarray([[float(v) for v in row] for row in explicit], dtype=np.float64).reshape(-1, 3)
        k_list = num_shapes * len(sheets) * n_var
        if variants and k != k_list:
            raise ValueError(f"fold_pool.geometry_list with variant_groups: num_geometries must be groups x sheets x "
                             f"designs per group = {num_shapes} x {len(sheets)} x {n_var} = {k_list}, got {k}")
        k = k_list
    g_shape = np.arange(k) % num_shapes
    # With variant groups the groups SHARE the sheets: K / groups sheets are drawn (the same draws as one group
    # with that K), and geometry g is sheet g // groups -- so design i of every group sits on sheet i, the locked
    # files' "file i = sheet i" (2026-11-30: 2strips + 4strips on the same 1000 sheets, num_geometries 2000).
    share = num_shapes if (variants and num_shapes > 1) else 1
    if k % share:
        raise ValueError(f"fold_pool.num_geometries {k} must be a multiple of the {share} variant groups")
    ks = k // share
    g_len = rng.uniform(float(p.length_range[0]), float(p.length_range[1]), ks)
    wr = p.width_range if getattr(p, "width_range", None) is not None else None
    g_wid = rng.uniform(float(wr[0]), float(wr[1]), ks) if wr is not None else g_len.copy()
    g_slab = rng.uniform(float(p.thickness_range[0]), float(p.thickness_range[1]), ks)
    sheet = np.arange(k) // share
    g_len, g_wid, g_slab = g_len[sheet], g_wid[sheet], g_slab[sheet]
    if explicit:
        # Slot j = g // shapes of a shape: sheet j // n_var with design j % (its group's designs) -- so every sheet
        # carries every design of every group (a group with fewer designs repeats them).
        g_len, g_wid, g_slab = (sheets[(np.arange(k) // num_shapes) // n_var, c] for c in range(3))
    # Each geometry's design: its shape's own (no variant groups), or design (g // groups) % V of its group.
    if variants:
        offs = np.cumsum([0] + [len(v) for v in variants])
        g_design = np.asarray([offs[int(g_shape[g])] + (g // num_shapes) % len(variants[int(g_shape[g])])
                               for g in range(k)])
        all_names = [nm for v in variants for nm in v]
        g_name = [all_names[int(d)] for d in g_design]
    else:
        g_design = g_shape.copy()
        g_name = [list(p.shapes)[int(s)] for s in g_shape]
    usable = _holdable_geometries(cfg, g_shape, g_len, g_wid, g_slab, g_name)   # same draws: the set does not change
    global LAST_ENV_GEOMETRY
    weights_path = getattr(p, "geometry_weights", None)
    if weights_path:
        # fold_pool.geometry_weights (the design curriculum, experiments/dec02_overnight_families): each env's geometry
        # is DRAWN with these probabilities (one weight per geometry index, 0 for one that may not be drawn), a
        # different draw on every rank. Unusable geometries (no holdable fold) keep weight 0.
        import os as _os
        w_all = np.load(weights_path if _os.path.isabs(str(weights_path)) else _os.path.join(_REPO_ROOT, str(weights_path)))
        if w_all.shape != (k,):
            raise ValueError(f"fold_pool.geometry_weights {weights_path}: {w_all.shape} weights for {k} geometries")
        w = np.zeros(k)
        w[usable] = np.clip(w_all[usable], 0.0, None)
        if w.sum() <= 0.0:
            raise ValueError(f"fold_pool.geometry_weights {weights_path}: no usable geometry has a positive weight")
        rank = int(_os.environ.get("RANK", "0"))
        env_g = np.random.default_rng(int(p.size_seed) + 7919 * (rank + 1)).choice(k, size=n, p=w / w.sum())
        share = np.bincount(g_shape[env_g], minlength=num_shapes) / n
        print(f"[fold_pool] rank {rank}: geometries drawn by weight ({weights_path}): {len(np.unique(env_g))} distinct in "
              f"{n} envs; share per shape {np.round(share, 3).tolist()}", flush=True)
        LAST_ENV_GEOMETRY = env_g
        return (g_shape[env_g], np.round(g_len[env_g], 6), np.round(g_wid[env_g], 6), np.round(g_slab[env_g], 7),
                g_design[env_g])
    if n >= len(usable):
        env_g = usable[rng.permutation(np.arange(n) % len(usable))]
    else:   # fewer envs than geometries (a viewer, a check): design by design, so every design is in the scene
        by_d = [usable[g_shape[usable] == d] for d in range(num_shapes)]
        # fold_pool.geometry_rank_offset (multi-GPU training with more geometries than one rank's envs): rank r takes
        # the NEXT stretch of each shape's geometries, so the ranks together cover them all instead of all holding
        # the same first n.
        import os as _os
        shift = int(_os.environ.get("RANK", "0")) * (-(-n // num_shapes)) if bool(getattr(p, "geometry_rank_offset", False)) else 0
        if bool(getattr(p, "geometry_rank_offset", False)):
            # ... of a SHUFFLED list (the same shuffle on every rank): each rank holds a random sample of every shape's
            # (design, sheet) pairs -- every design and sheets of every size on every GPU -- not a block of sheets.
            by_d = [d[np.random.default_rng(int(p.size_seed) + 17 + s).permutation(len(d))] for s, d in enumerate(by_d)]
            print(f"[fold_pool] rank {_os.environ.get('RANK', '0')}: geometries shuffled, offset {shift} per shape", flush=True)
        env_g = np.asarray([by_d[i % num_shapes][((i // num_shapes) + shift) % len(by_d[i % num_shapes])] for i in range(n)])
    LAST_ENV_GEOMETRY = env_g
    return (g_shape[env_g], np.round(g_len[env_g], 6), np.round(g_wid[env_g], 6), np.round(g_slab[env_g], 7),
            g_design[env_g])


#: The geometry index of every env of the last ``draw_geometries`` call (the backend keeps it as ``env_geometry_np``).
LAST_ENV_GEOMETRY = None
_REPO_ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))))


def _holdable_geometries(cfg, g_shape, g_len, g_wid, g_slab, g_name=None) -> np.ndarray:
    """Indices of the geometries envs may get: all of them, unless goal_random's ``hold_limit_table`` is set -- then
    only those that hold their fold at some tested bending length (c_max > 0). A sheet whose fold springs open even
    at the softest material has no reachable goal (2026-11-28: 11 of 1000, narrow strips8 mostly)."""
    import csv
    import os

    gt = getattr(cfg.fold_pool, "goal_task", None)
    path = getattr(gt, "hold_limit_table", None) if gt is not None and getattr(gt, "placement", "") == "random" else None
    k = len(g_shape)
    if not path:
        return np.arange(k)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 5))   # rigid/backends/cloth/tasks/isaacsimenvs
    full = path if os.path.isabs(path) else os.path.join(root, path)
    tab = {}
    for r in csv.DictReader(open(full)):
        tab.setdefault(r["design"], []).append((float(r["length"]), float(r["width"]), float(r["slab"]), float(r["c_max"])))
    tabs = {d: np.asarray(v) for d, v in tab.items()}
    names = list(cfg.fold_pool.shapes)
    # Emulated designs (design_buckets / emulate_design): the table is keyed by them; a sheet goes only if it holds
    # nothing in ANY of them.
    emulated = list(getattr(gt, "design_buckets", None) or []) or (
        [cfg.fold_pool.emulate_design] if getattr(cfg.fold_pool, "emulate_design", None) else [])
    c_floor = float(list(getattr(gt, "fold_c_edges", [0.0]))[0])
    keep = []
    for g in range(k):
        holds_any, measured = False, False
        own = g_name[g] if g_name is not None else names[int(g_shape[g])]
        for nm in [own if e == "own" else e for e in (emulated or [own])]:
            t = tabs.get(nm)
            if t is None:
                continue
            dist = (np.abs(t[:, 0] - round(float(g_len[g]), 6)) + np.abs(t[:, 1] - round(float(g_wid[g]), 6))
                    + np.abs(t[:, 2] - round(float(g_slab[g]), 7)))
            j = int(dist.argmin())
            if dist[j] > 1e-5:
                continue
            measured = True
            # holds at or above the softest bending-length bin goal_random draws (fold_c_edges[0]); below it the
            # curriculum bars every bucket, so a sheet holding only softer than that in every design has NO bucket
            # (2026-11-30: 4strips sheet 664, own c_max 8-11 mm, simple 0 -> empty multinomial row at reset).
            holds_any |= bool(t[j, 3] >= c_floor - 1e-9 and t[j, 3] > 0.0)
        if holds_any or not measured:   # not measured: goal_random raises on it at startup
            keep.append(g)
    dropped = k - len(keep)
    if dropped:
        print(f"[fold_pool] {dropped} of {k} geometries hold no fold at any tested bending length ({path}): "
              f"no env gets them", flush=True)
    return np.asarray(keep, dtype=np.int64)


# ---------------------------------------------------------------------------- the articulations


def _articulation_cls(b):
    from isaaclab.assets import Articulation

    if b.env_shape_np is None:
        return Articulation

    class _SubsetArticulation(Articulation):
        """A pool shape's articulation when only some envs carry it.

        The scene resets assets with GLOBAL env ids, which do not index this articulation's
        instances. Its per-instance reset state is the actuators' (implicit, stateless) and the
        external wrench buffers (never used on the pool), so resetting every instance is exact.
        """

        def reset(self, env_ids=None):
            super().reset(None)

    return _SubsetArticulation


def _spawn_shape(b, s: int, shape, usd_dir: Path, park_local, layer):
    """Write one USD per distinct (size, slab) of shape ``s`` and point each env's prim at its own,
    in ``layer`` (``usd.bulk_edit_layer``; the prims are on the stage when that closes).

    Exact physics at every size: ``fold_shapes.sized(name, size, thickness)`` is the shape itself at
    that size, so mass, inertia, hinge and seam anchors all come out of the same construction as
    the nominal sheet. Returns ``None``: the prims exist, nothing is left for a spawner to do.
    """
    from pxr import Gf, Sdf

    r, pc = b.cfg.rigid_cloth, b.cfg.physx_chain
    m = contacts.contact_radius(b)
    envs = b.pool_envs(s)
    # Each env's design: the shape itself, or (variant groups) the env's own design of this shape's group.
    dname = lambda i: b.designs[int(b.env_design_np[i])].name if b.variant_names is not None else shape.name  # noqa: E731
    env_key = lambda i: (dname(i), round(float(b.env_size_np[i]), 6), round(float(b.env_width_np[i]), 6),  # noqa: E731
                         round(float(b.env_slab_np[i]), 7))
    keys = sorted({env_key(i) for i in envs})
    usd_of = {}
    for design, size, width, slab in keys:
        sized = fs.sized(design, float(size), float(slab), width=float(width))
        path = usd_dir / f"{design}_{size * 1e3:.2f}x{width * 1e3:.2f}mm_{slab * 1e3:.3f}mm.usda"
        self_on = bool(getattr(r, "self_collision", False))
        fsa.write_shape_usd(sized, path, density=r.density,
                            self_inset=float(r.self_collision_inset) if self_on else None,
                            hinge_edge_inset=m if self_on else float(getattr(r, "hinge_collider_gap", 0.0)),
                            # contact radius 0: plates collide; hinged neighbours do not unless filter_hinged is off
                            filter_joined=m <= 0.0 and bool(getattr(r, "filter_hinged", True)),
                            hinged_collide=m <= 0.0 and not bool(getattr(r, "filter_hinged", True)),
                            self_adjacent=self_on and bool(getattr(r, "self_collision_adjacent", False)),
                            backward_limit=(math.radians(float(r.hinge_backward_limit_deg))
                                            if getattr(r, "hinge_backward_limit_deg", None) is not None else None),
                            self_hinge_buffer=(float(getattr(r, "self_collision_hinge_buffer", 0.0))
                                               + float(getattr(r, "self_collision_hinge_buffer_slabs", 0.0)) * float(slab))
                            if self_on else 0.0,
                            cut_seams=bool(getattr(r, "cut_seams", False)) or bool(getattr(sized, "seams_are_cuts", False)),
                            soft_seams=((float(r.soft_seam_stiffness), float(r.soft_seam_damping))
                                        if float(getattr(r, "soft_seam_stiffness", 0.0) or 0.0) > 0.0 else None))
        prepare_collider_asset(
            str(path), rest_offset=m, contact_offset=contacts.contact_offset(b),
            max_depenetration_velocity=pc.slat_max_depenetration_velocity,
            linear_damping=getattr(r, "plate_linear_damping", None), angular_damping=getattr(r, "plate_angular_damping", None),
        )
        if self_on:  # the thin plate-plate colliders keep their own (small) offsets
            from isaacsimenvs.tasks.cloth.backends.rigid.physx import set_collider_offsets

            ro = float(r.self_collision_rest_offset)
            set_collider_offsets(str(path), fsa.SELF_COLLIDER, rest_offset=ro,
                                 contact_offset=ro + float(pc.contact_offset_margin))
        # What a spawner's `articulation_props` would set; no spawner runs here.
        if author_articulation_props(
            str(path),
            self_collisions=m <= 0.0 or self_on,
            position_iterations=pc.solver_position_iterations,
            velocity_iterations=pc.solver_velocity_iterations,
        ) != 1:
            raise RuntimeError(f"[fold_pool] {path} does not have exactly one articulation root")
        usd_of[(design, size, width, slab)] = str(path)
    if keys:
        b.pool_usd[s] = usd_of[keys[0]]  # one of this shape's assets: all share its collider layout

    pos = Gf.Vec3d(*[float(v) for v in park_local])
    for i in envs:
        key = env_key(i)
        spec = Sdf.CreatePrimInLayer(layer, f"/World/envs/env_{i}/FoldPool{s}")
        spec.specifier = Sdf.SpecifierDef
        spec.typeName = "Xform"
        spec.referenceList.Prepend(Sdf.Reference(usd_of[key]))
        t = Sdf.AttributeSpec(spec, "xformOp:translate", Sdf.ValueTypeNames.Double3)
        t.default = pos
        o = Sdf.AttributeSpec(spec, "xformOpOrder", Sdf.ValueTypeNames.TokenArray)
        o.default = ["xformOp:translate"]
    print(f"[fold_pool] {shape.name}: in {len(envs)} envs, {len(keys)} sheet sizes, one USD each", flush=True)
    return None


def install_pool(b) -> None:
    """Spawn every pool shape as its own articulation, all parked, and the pool. Sets ``arts``,
    ``pool``, ``rest_local``, ``keypoint_idx``, ``xy_scale``, ``env_size``."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    c, r, p = b.cfg.cloth, b.cfg.rigid_cloth, b.cfg.fold_pool
    if c.fold_axis != "x":
        raise ValueError(
            f"the pool's half fold carries +x over onto -x; cloth.fold_axis must be 'x', got {c.fold_axis!r}"
        )
    for sh in b.shapes:
        if abs(sh.size - c.size) > 1e-9:
            raise ValueError(f"{sh.name} is {sh.size} m square, the task's sheet is {c.size} m")

    verts, _indices = grid_mesh(c.size, c.resolution)
    b.rest_local = verts
    b.keypoint_idx = corner_indices(c.resolution, c.fold_axis)

    # The hinge actuator is always present -- it is the only place damping and armature can be
    # set -- and built with a negligible stiffness when DR will draw one, so the position gain
    # exists to be written.
    stiffness = float(r.joint_stiffness)
    if float(b.cfg.domain_randomization.cloth.hinge_stiffness[1]) > 0.0 and stiffness == 0.0:
        stiffness = 1.0e-9

    park = torch.tensor(
        [[0.0, p.park_distance + s * p.park_spacing, p.park_height] for s in range(len(b.shapes))],
        dtype=torch.float32,
    )
    usd_dir = Path(tempfile.mkdtemp(prefix="fold_pool_"))
    # Every shape's prims in ONE layer: each layer inserted into the stage recomposes all of it (7
    # layers, one per shape, took ~100 s at 7680 envs).
    from isaaclab.sim.utils import get_current_stage

    from isaacsimenvs.tasks.cloth.startup_timing import phase

    with phase("pool: write plate USDs + per-env prims (bulk layer, incl. its recomposition)"):
        b.pool_usd = {}
        with bulk_edit_layer(get_current_stage(), "pool") as layer:
            for s, sh in enumerate(b.shapes):
                with phase(f"pool: {sh.name}"):
                    _spawn_shape(b, s, sh, usd_dir, park[s], layer)
            # Into the same layer, so the stage recomposes ONCE for all of it (each layer of its own cost
            # ~150 s at 24576 envs): the plates' material bindings and the fingers' contact reports.
            hook = getattr(b, "author_into_pool_layer", None)
            if hook is not None:
                with phase("pool layer: material bindings + contact reports"):
                    hook(layer)
    arts = []
    for s, sh in enumerate(b.shapes):
        cfg = ArticulationCfg(
            prim_path=f"/World/envs/env_.*/FoldPool{s}",
            spawn=None,                 # the prims exist (_spawn_shape)
            # Every shape starts parked; the first reset puts the drawn one on the table.
            init_state=ArticulationCfg.InitialStateCfg(pos=tuple(float(v) for v in park[s])),
            actuators={
                "hinges": ImplicitActuatorCfg(
                    joint_names_expr=[f"{fsa.JOINT_PREFIX}.*"],
                    stiffness=stiffness,
                    damping=r.joint_damping,
                    armature=r.joint_armature,
                    effort_limit_sim=None,
                )
            },
        )
        art = _articulation_cls(b)(cfg)
        b.scene.articulations[f"fold_pool_{s}"] = art
        arts.append(art)
    b.arts = arts

    # Per-env geometry, as tensors: in-plane factor, size [m], and the reset-centre shift that
    # keeps a large sheet's far side within the arm's reach.
    # (N, 2): x (length) and y (width) factors -- a rectangular sheet scales its rest geometry per axis.
    b.xy_scale = torch.tensor(np.stack((b.env_size_np, b.env_width_np), -1) / float(c.size), device=b.device,
                              dtype=torch.float32)
    b.env_size = torch.tensor(b.env_size_np, device=b.device, dtype=torch.float32)
    b.env_width = torch.tensor(b.env_width_np, device=b.device, dtype=torch.float32)
    reach = torch.tensor([*p.reach_shift, 0.0], device=b.device, dtype=torch.float32)
    # The far corner's growth over a nominal square's: half the diagonal.
    growth = (0.5 * torch.sqrt(b.env_size**2 + b.env_width**2) - float(c.size) * (0.5 * math.sqrt(2.0))).clamp(min=0.0)
    centre_offset = growth.unsqueeze(1) * reach.unsqueeze(0)
    if bool(getattr(p, "fit_on_table", False)):
        centre_offset = torch.zeros_like(centre_offset)  # the placement itself keeps the sheet on the table

    carried = None
    if b.env_shape_np is not None:
        shape_of = torch.as_tensor(b.env_shape_np, device=b.device)
        carried = shape_of.unsqueeze(0) == torch.arange(len(b.shapes), device=b.device).unsqueeze(1)
    pool = PlatePool(
        arts,
        mappings=[fs.grid_plate_map(sh, c.resolution) for sh in b.shapes],
        body_prefix=fsa.BODY_PREFIX,
        num_envs=b.num_envs,
        device=b.device,
        xy_scale=b.xy_scale,
        park_local=park,
        centre_offset=centre_offset,
        spawn_z=float(b.cfg.reset.table_reset_z) + c.start_height,
        env_origins=lambda: b.scene.env_origins,
        carried=carried,
        design_mappings=([fs.grid_plate_map(d, c.resolution) for d in b.designs] if b.variant_names is not None
                         else None),
        env_design=(b.env_design_t if b.variant_names is not None else None),
    )
    b.pool = pool
    _write_object_scale(b)
    print(
        "[fold_pool] pool: "
        + "; ".join(f"{sh.name} ({sh.describe()})" for sh in b.shapes)
        + f"\n[fold_pool] draw weights {b.shape_weights.tolist()}, parked at +y "
        f"{p.park_distance} m, z {p.park_height} m; USDs in {usd_dir}"
        + (
            "\n[fold_pool] ONE shape per env, fixed: "
            + ", ".join(f"{sh.name} {int((b.env_shape_np == k).sum())}" for k, sh in enumerate(b.shapes))
            + " envs"
            if b.env_shape_np is not None
            else "\n[fold_pool] every env carries every shape; one drawn per episode"
        )
        + f"\n[fold_pool] per-env sheet size {b.env_size_np.min() * 100:.1f}-"
        f"{b.env_size_np.max() * 100:.1f} cm, slab {b.env_slab_np.min() * 1e3:.2f}-"
        f"{b.env_slab_np.max() * 1e3:.2f} mm, max reach shift {float(growth.max()) * 100:.1f} cm",
        flush=True,
    )


def _write_object_scale(b) -> None:
    """``object_scales`` per env: this env's sheet, not the nominal one."""
    c = b.cfg.cloth
    base = float(b.cfg.reward.object_base_size)
    size = torch.tensor(b.env_size_np, device=b.device, dtype=torch.float32)
    # The thickness the hand meets is slab + 2 x contact radius -- by construction the cloth's
    # `thickness` at the nominal slab -- so a thicker slab ADDS its difference to it.
    slab = torch.tensor(b.env_slab_np, device=b.device, dtype=torch.float32)
    felt = float(c.thickness) + slab - float(b.shapes[0].thickness)
    width = torch.tensor(b.env_width_np, device=b.device, dtype=torch.float32)
    b.object_scale[:] = torch.stack((size, width, felt), dim=-1) / base


# ---------------------------------------------------------------------------- per episode


def draw_episode(b, env_ids: torch.Tensor) -> None:
    """The episode's shape (drawn by ``fold_pool.weights``, or the env's own) and folded start."""
    if b.env_shape_np is not None:
        # One shape per env: the env's own, every episode.
        draw = b.pool.first_carried()[env_ids.to(b.pool.active.device)]
    else:
        draw = torch.multinomial(b.shape_weights, int(env_ids.numel()), replacement=True)
    b.pool.select(env_ids, draw.to(b.pool.active.device))
    if b.start_tables is not None:
        b.draw_start_folds(env_ids, draw.to(b.device))
    if b.goal_tasks is not None:
        draw_goal_tasks(b, env_ids, draw.to(b.device))


def init_start_folds(b) -> None:
    """Per shape, its start folds as ``(F, num_joints)`` hinge directions plus ``(F, num_joints)``
    part indices (which of the start's independently drawn angles each hinge takes), and the
    startup proof. ``init_fold_starts: single`` has one part per start; ``other`` uses
    ``FoldShape.start_poses`` and may leave a shape with no start (``F = 0``: always flat).

    Off (``start_tables = None``) unless ``fold_pool.init_fold_prob > 0``.
    """
    p = b.cfg.fold_pool
    b.start_folded = torch.zeros(b.num_envs, device=b.device, dtype=torch.bool)
    b.start_tables = None
    if float(p.init_fold_prob) <= 0.0:
        return
    prefix = fsa.JOINT_PREFIX
    tables, parts, names = [], [], []
    for s, sh in enumerate(b.shapes):
        joints = list(b.arts[s].joint_names)
        if p.init_fold_starts == "other":
            poses = sh.start_poses()
        else:
            poses = {n: (tuple(d),) for n, d in sh.start_folds().items()}
            if not poses:
                raise ValueError(f"[fold_pool] {sh.name} has no single-stage fold to start from")
        t = torch.zeros((len(poses), len(joints)), device=b.device)
        c = torch.zeros((len(poses), len(joints)), device=b.device, dtype=torch.long)
        for k, pose in enumerate(poses.values()):
            for i, part in enumerate(pose):
                for child in part:
                    t[k, joints.index(f"{prefix}{child}")] = 1.0
                    c[k, joints.index(f"{prefix}{child}")] = i
        tables.append(t)
        parts.append(c)
        names.append(list(poses))
    b.start_tables = tables
    b.start_parts = parts
    b.start_names = names
    b.start_num_parts = max([int(c.max()) + 1 for c, t in zip(parts, tables) if t.numel()] or [1])
    lo, hi = (float(v) for v in p.init_fold_deg)
    print(
        f"[fold_pool] partly folded starts: p={float(p.init_fold_prob):g}, {lo:g}-{hi:g} deg, "
        + "; ".join(f"{sh.name}: {n}" for sh, n in zip(b.shapes, names)),
        flush=True,
    )
    checks.calibrate_start_signs(b)
    checks.verify_start_folds(b, math.radians(hi))


def draw_start_folds(b, env_ids: torch.Tensor, draw: torch.Tensor) -> None:
    """Which of ``env_ids`` start partly folded, in which fold, at which angles (for shapes ``draw``)."""
    p = b.cfg.fold_pool
    n = int(env_ids.numel())
    folded = torch.rand(n, device=b.device) < float(p.init_fold_prob)
    lo, hi = (math.radians(float(v)) for v in p.init_fold_deg)
    ang = torch.empty((n, b.start_num_parts), device=b.device).uniform_(lo, hi)
    ang *= folded.unsqueeze(1)
    for s, (table, part) in enumerate(zip(b.start_tables, b.start_parts)):
        on = draw == s
        ids = env_ids[on]
        if ids.numel() == 0:
            continue
        if table.shape[0] == 0:  # no start but the target's: flat
            folded &= ~on
            b.pool.set_start_joints(s, ids, torch.zeros((ids.numel(), table.shape[1]), device=b.device))
            continue
        k = torch.randint(table.shape[0], (ids.numel(),), device=b.device)
        b.pool.set_start_joints(s, ids, table[k] * torch.gather(ang[on], 1, part[k]))
    b.start_folded[env_ids] = folded


# ---------------------------------------------------------------------------- goal tasks


def build_goal_tasks(b) -> GoalTasks | None:
    """The one-fold goal tables of the pool (``fold_pool.goal_task``), or ``None`` when off. No
    draws: each env's task is drawn at :func:`start_goal_tasks`."""
    g = b.cfg.fold_pool.goal_task
    if g.mode == "off":
        return None
    # one table entry per DESIGN (= per shape without variant groups), each with its articulation's joint order
    joints = [list(b.arts[int(b.design_shape[d])].joint_names) for d in range(len(b.designs))]
    return GoalTasks(
        b.designs, int(b.cfg.cloth.resolution), g.mode, joints, fsa.JOINT_PREFIX, b.device,
        accept_lookalike=bool(g.accept_lookalike), read_hinge_abs=lambda: hinge_abs(b),
        on_table=bool(getattr(g, "on_table", False)),
    )


def start_goal_tasks(b) -> None:
    """Each env's first task, on the shape the startup proofs left active."""
    g = b.cfg.fold_pool.goal_task
    all_ids = torch.arange(b.num_envs, device=b.device)
    draw_goal_tasks(b, all_ids, b.pool.active.to(b.device))
    print(
        f"[goal_task] accept_lookalike {b.goal_tasks.accept_lookalike}, travel sector {float(g.sector_deg):g} deg "
        f"about {float(g.sector_centre_deg):g} deg (margin {float(g.sector_margin_deg):g})",
        flush=True,
    )


def draw_goal_tasks(b, env_ids: torch.Tensor, draw: torch.Tensor) -> None:
    """The task of ``env_ids``, running shapes ``draw``; with ``any_fold`` also its start hinge
    angles (and whether it starts folded, for the logs)."""
    gt = b.goal_tasks
    if b.variant_names is not None:   # the tables are per design: each env draws from its own design's tasks
        draw = b.env_design_t.to(env_ids.device)[env_ids]
    gt.draw_envs(env_ids, draw)
    if not gt.any_fold:
        return
    task = gt.task[env_ids]
    shape = b.design_shape_t.to(task.device)[gt.task_shape[task]]
    for s, art in enumerate(b.arts):
        on = shape == s
        if bool(on.any()):
            b.pool.set_start_joints(s, env_ids[on], gt.q_start[task[on], : art.num_joints])
    b.start_folded[env_ids] = gt.q_start[task].abs().amax(dim=1) > 1e-6


def goal_task_yaw(b, env_ids: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """The reset yaw of ``env_ids``: the sheet's own, or (``goal_task.sector_deg`` < 360) one that
    puts the designated fold's travel direction in the sector."""
    gt, g = b.goal_tasks, b.cfg.fold_pool.goal_task
    if gt is None or gt.task is None or float(g.sector_deg) >= 360.0:
        return yaw
    return gt.sector_yaw(gt.task[env_ids], g.sector_deg, g.sector_centre_deg, g.sector_margin_deg).to(yaw.dtype)


def hinge_abs(b) -> torch.Tensor:
    """``(N, J)`` |hinge angle| of each env's active shape, zero-padded to the widest shape."""
    gt = b.goal_tasks
    q = torch.zeros((b.num_envs, gt.m_q.shape[-1]), device=b.device)
    active = b.pool.active.to(b.device)
    for s, art in enumerate(b.arts):
        ids = b.pool.members(s)
        jp = to_torch(art.data.joint_pos)
        sel = active[ids] == s
        q[ids[sel], : jp.shape[1]] = jp[sel].abs().to(q.dtype)
    return q
