"""Scene construction, asset conversion, and runtime material setup."""

from __future__ import annotations

import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, UsdFileCfg, spawn_ground_plane
from isaaclab.sim.spawners.wrappers import MultiUsdFileCfg
from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage

from ..robots import ROBOT_ROOT_POS, RobotSpec
from .generate_objects import generate_handle_head_urdfs
from .goal_table_clearance import collision_corners
from .table_geometry import urdf_table_top_offset


_CONTACT_OFFSET = 0.002
_REST_OFFSET = 0.0

# group: "rb" (RigidBodyAPI) or "art" (ArticulationRootAPI).
# attr_name: USD attribute path. vtype_str: matched against pxr.Sdf.ValueTypeNames.
_PHYSICS_SPECS: dict[str, tuple[str, str, str]] = {
    "kinematic_enabled": ("rb", "physics:kinematicEnabled", "Bool"),
    "disable_gravity": ("rb", "physxRigidBody:disableGravity", "Bool"),
    "max_depenetration_velocity": ("rb", "physxRigidBody:maxDepenetrationVelocity", "Float"),
    "rb_solver_position_iterations": ("rb", "physxRigidBody:solverPositionIterationCount", "Int"),
    "rb_solver_velocity_iterations": ("rb", "physxRigidBody:solverVelocityIterationCount", "Int"),
    "articulation_enabled": ("art", "physics:articulationEnabled", "Bool"),
    "enabled_self_collisions": ("art", "physxArticulation:enabledSelfCollisions", "Bool"),
    "solver_position_iterations": ("art", "physxArticulation:solverPositionIterationCount", "Int"),
    "solver_velocity_iterations": ("art", "physxArticulation:solverVelocityIterationCount", "Int"),
}


def build_robot_articulation_usd_cfg(
    usd_path: str, spec: RobotSpec
) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=UsdFileCfg(usd_path=usd_path),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_ROOT_POS,
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                **spec.arm_default_joint_pos,
                **{name: 0.0 for name in spec.hand_joint_names},
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(spec.arm_joint_names),
                stiffness=spec.arm_stiffness,
                damping=spec.arm_damping,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=list(spec.hand_joint_names),
                stiffness=spec.hand_stiffness,  # PD only: the passive spring is PlayEnv._apply_action's
                damping=spec.hand_damping,
                armature=spec.hand_armature,
                effort_limit_sim=spec.hand_effort_limit,
                velocity_limit_sim=spec.hand_velocity_limit,
                friction=spec.hand_friction,
                dynamic_friction=spec.hand_friction,
                viscous_friction=spec.hand_viscous_friction,
            ),
        },
    )


def build_rigid_object_cfg(prim_path: str, usd_paths: list[str]) -> RigidObjectCfg:
    """Spawn a RigidObject from one or more pre-baked USDs (round-robin)."""
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=MultiUsdFileCfg(usd_path=list(usd_paths), random_choice=False),
    )


def _log_scene_step(start_time: float, message: str) -> None:
    print(f"[scene_utils][+{time.perf_counter() - start_time:.2f}s] {message}", flush=True)


def _set_usd_attr(prim, name: str, value, value_type) -> None:
    # The URDF converter occasionally emits attributes with malformed type
    # names; in that case remove and recreate so the typed Set lands.
    attr = prim.GetAttribute(name)
    if attr and (not attr.GetTypeName() or not str(attr.GetTypeName())):
        prim.RemoveProperty(name)
        attr = None
    (attr or prim.CreateAttribute(name, value_type, False)).Set(value)


@dataclass(frozen=True)
class _UrdfSdfCollisionMarker:
    mesh_stem: str
    mesh_filename: str
    resolution: int | None = None
    margin: float | None = None
    narrow_band_thickness: float | None = None
    subgrid_resolution: int | None = None


def _usd_safe_identifier(name: str) -> str:
    """Mirror the conservative subset of USD identifier rules we need here."""
    safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    if not safe or not (safe[0].isalpha() or safe[0] == "_"):
        safe = f"mesh_{safe}"
    return safe


def _resolve_urdf_mesh_path(urdf_path: Path, mesh_filename: str) -> Path:
    mesh_path = Path(mesh_filename)
    if mesh_path.is_absolute():
        return mesh_path
    return (urdf_path.parent / mesh_path).resolve()


def _prepare_urdf_for_isaacsim(asset_path: str, usd_work_dir: Path) -> str:
    """Return a URDF path whose mesh stems are valid USD prim identifiers.

    Isaac's URDF importer names USD prims from mesh stems.  Meshes such as
    ``6_hole_patch.obj`` therefore fail conversion because USD identifiers
    cannot start with a digit.  When needed, write a temporary URDF with safe
    mesh aliases while leaving the source asset untouched.
    """
    urdf_path = Path(asset_path)
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    changed = False
    alias_dir = usd_work_dir / "_mesh_aliases" / urdf_path.stem
    alias_by_source: dict[Path, Path] = {}
    used_alias_names: set[str] = set()

    for mesh_tag in root.findall(".//mesh"):
        filename = mesh_tag.get("filename")
        if not filename:
            continue
        source_mesh = _resolve_urdf_mesh_path(urdf_path, filename)
        original_stem = source_mesh.stem
        safe_stem = _usd_safe_identifier(original_stem)
        if safe_stem == original_stem:
            continue

        changed = True
        alias = alias_by_source.get(source_mesh)
        if alias is None:
            alias_dir.mkdir(parents=True, exist_ok=True)
            alias_name = f"{safe_stem}{source_mesh.suffix}"
            if alias_name in used_alias_names:
                index = 1
                while f"{safe_stem}_{index}{source_mesh.suffix}" in used_alias_names:
                    index += 1
                alias_name = f"{safe_stem}_{index}{source_mesh.suffix}"
            used_alias_names.add(alias_name)
            alias = alias_dir / alias_name
            shutil.copy2(source_mesh, alias)
            alias_by_source[source_mesh] = alias

        mesh_tag.set("filename", str(alias))

    if not changed:
        return asset_path

    # The copied URDF lives in the converter work dir, so make every remaining
    # mesh path absolute to preserve source-relative references.
    for mesh_tag in root.findall(".//mesh"):
        filename = mesh_tag.get("filename")
        if filename:
            mesh_tag.set("filename", str(_resolve_urdf_mesh_path(urdf_path, filename)))

    out_dir = usd_work_dir / "_urdf_preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / urdf_path.name
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return str(out_path)


def _parse_optional_int(value: str | None) -> int | None:
    return None if value is None else int(value)


def _parse_optional_float(value: str | None) -> float | None:
    return None if value is None else float(value)


def _parse_urdf_sdf_collision_markers(asset_path: str) -> list[_UrdfSdfCollisionMarker]:
    urdf_path = Path(asset_path)
    root = ET.parse(urdf_path).getroot()
    markers: list[_UrdfSdfCollisionMarker] = []
    for collision in root.findall(".//collision"):
        sdf_tag = collision.find("sdf")
        if sdf_tag is None:
            continue
        mesh_tag = collision.find("geometry/mesh")
        if mesh_tag is None or not mesh_tag.get("filename"):
            continue
        mesh_filename = str(mesh_tag.get("filename"))
        mesh_path = _resolve_urdf_mesh_path(urdf_path, mesh_filename)
        markers.append(
            _UrdfSdfCollisionMarker(
                mesh_stem=_usd_safe_identifier(mesh_path.stem),
                mesh_filename=mesh_filename,
                resolution=_parse_optional_int(sdf_tag.get("resolution")),
                margin=_parse_optional_float(sdf_tag.get("margin")),
                narrow_band_thickness=_parse_optional_float(
                    sdf_tag.get("narrow_band_thickness")
                    or sdf_tag.get("narrowBandThickness")
                ),
                subgrid_resolution=_parse_optional_int(
                    sdf_tag.get("subgrid_resolution")
                    or sdf_tag.get("subgridResolution")
                ),
            )
        )
    return markers


def _apply_urdf_sdf_collision_markers(
    usd_path: str,
    source_asset_path: str,
    markers: list[_UrdfSdfCollisionMarker],
) -> None:
    if not markers:
        return

    from pxr import Usd, UsdPhysics

    from isaaclab.sim.schemas import SDFMeshPropertiesCfg, define_mesh_collision_properties

    raw_usd_path = Path(usd_path)
    physics_usd_path = raw_usd_path.parent / "configuration" / f"{raw_usd_path.stem}_physics.usd"
    edit_usd_path = physics_usd_path if physics_usd_path.exists() else raw_usd_path

    stage = Usd.Stage.Open(str(edit_usd_path), Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Failed to open USD while applying URDF SDF markers: {edit_usd_path}")
    stage.Load()

    marker_by_stem = {marker.mesh_stem: marker for marker in markers}
    matched: dict[str, int] = {marker.mesh_stem: 0 for marker in markers}

    fallback_matches = []
    collider_matches = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            continue
        path = prim.GetPath().pathString
        path_parts = [part for part in path.split("/") if part]
        marker = next((marker_by_stem[part] for part in path_parts if part in marker_by_stem), None)
        if marker is None:
            continue
        if path.startswith("/colliders/"):
            collider_matches.append((prim, marker))
        else:
            fallback_matches.append((prim, marker))

    for prim, marker in collider_matches or fallback_matches:
        define_mesh_collision_properties(
            str(prim.GetPath()),
            SDFMeshPropertiesCfg(
                sdf_margin=marker.margin,
                sdf_narrow_band_thickness=marker.narrow_band_thickness,
                sdf_resolution=marker.resolution,
                sdf_subgrid_resolution=marker.subgrid_resolution,
            ),
            stage=stage,
        )
        matched[marker.mesh_stem] += 1

    stage.GetRootLayer().Save()

    matched_count = sum(matched.values())
    missing = [stem for stem, count in matched.items() if count == 0]
    if missing:
        print(
            f"[scene_utils] warning: URDF SDF markers in {source_asset_path!r} did not match "
            f"USD collision prims for mesh stems {missing}",
            flush=True,
        )
    if matched_count:
        details = ", ".join(f"{stem}:{count}" for stem, count in matched.items() if count)
        print(
            f"[scene_utils] applied URDF SDF collision markers to {matched_count} prims "
            f"in {edit_usd_path.name} ({details})",
            flush=True,
        )


def _generate_scaled_table_urdfs(
    base_urdf_path: str,
    num_variants: int,
    scale_range_x: tuple[float, float],
    scale_range_y: tuple[float, float],
    out_dir: Path,
    seed: int = 0,
) -> tuple[list[str], list[tuple[float, float]]]:
    """Write `num_variants` scaled copies of a single-box table URDF.

    Each variant samples (sx, sy) independently from the configured ranges
    (Z scale held at 1.0 so the table surface height matches what the policy
    was trained on). The base URDF must have a single `<box size="X Y Z"/>`
    in both the `<visual>` and `<collision>` blocks (matches the bundled
    `assets/urdf/table_real_flexiv_foam.urdf`).

    Returns the list of written URDF paths, in deterministic order.
    """
    import re
    import numpy as np

    base_text = Path(base_urdf_path).read_text()
    match = re.search(r'<box\s+size="([\d.\-+eE\s]+)"\s*/>', base_text)
    if match is None:
        raise ValueError(
            f"table URDF {base_urdf_path!r} has no <box size=\"...\"/> element; "
            "scaling helper only supports the simple single-box table."
        )
    base_dims = tuple(float(v) for v in match.group(1).split())
    if len(base_dims) != 3:
        raise ValueError(
            f"expected 3-element <box size>, got {base_dims!r} from {base_urdf_path}"
        )

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    scales: list[tuple[float, float]] = []
    for i in range(int(num_variants)):
        sx = float(rng.uniform(*scale_range_x))
        sy = float(rng.uniform(*scale_range_y))
        new_size = f"{base_dims[0] * sx:.6f} {base_dims[1] * sy:.6f} {base_dims[2]:.6f}"
        new_text = re.sub(
            r'<box\s+size="[\d.\-+eE\s]+"\s*/>',
            f'<box size="{new_size}"/>',
            base_text,
        )
        path = out_dir / f"table_variant_{i:03d}.urdf"
        path.write_text(new_text)
        paths.append(str(path))
        scales.append((sx, sy))
    return paths, scales


def _convert_urdf_to_usd(
    asset_path: str,
    usd_work_dir: Path,
    *,
    fix_base: bool,
    self_collision: bool | None = None,
    replace_cylinders_with_capsules: bool = False,
    joint_drive=None,
) -> str:
    converter_asset_path = _prepare_urdf_for_isaacsim(asset_path, usd_work_dir)
    cfg_kwargs = dict(
        asset_path=converter_asset_path,
        usd_dir=str(usd_work_dir / Path(asset_path).stem),
        force_usd_conversion=True,
        fix_base=fix_base,
        merge_fixed_joints=True,
        make_instanceable=False,
        replace_cylinders_with_capsules=replace_cylinders_with_capsules,
        joint_drive=joint_drive,
    )
    if self_collision is not None:
        cfg_kwargs["self_collision"] = self_collision
    usd_path = UrdfConverter(UrdfConverterCfg(**cfg_kwargs)).usd_path
    _apply_urdf_sdf_collision_markers(
        usd_path,
        converter_asset_path,
        _parse_urdf_sdf_collision_markers(converter_asset_path),
    )
    return usd_path



def _apply_self_collision_filters(usd_path: str, pairs: dict[str, tuple[str, ...]]) -> int:
    """Author ``FilteredPairsAPI`` on the robot's bodies so ``pairs`` (``RobotSpec.
    self_collision_filter``) do not collide with each other; returns how many were authored.

    With the articulation's self-collisions on, this is Isaac Gym's behaviour in SimToolReal:
    everything collides except the listed pairs. Ported from simtoolreal 84058661, with one
    change: every name must be a body of the imported robot. Upstream skipped unknown names,
    which is how a filter list for the wrong robot (or pre-merge_fixed_joints names) would leave
    self-collision on with nothing filtered, and the hand exploding at reset.
    """
    from pxr import Usd, UsdPhysics

    raw_usd_path = Path(usd_path)
    physics_usd_path = raw_usd_path.parent / "configuration" / f"{raw_usd_path.stem}_physics.usd"
    edit_usd_path = physics_usd_path if physics_usd_path.exists() else raw_usd_path
    stage = Usd.Stage.Open(str(edit_usd_path), Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError(f"Failed to open USD while applying self-collision filters: {edit_usd_path}")

    body_by_name = {
        prim.GetName(): prim
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    unknown = sorted({n for a, bs in pairs.items() for n in (a, *bs)} - set(body_by_name))
    if unknown:
        raise RuntimeError(
            f"self-collision filter names {unknown} are not bodies of {edit_usd_path.name} "
            f"(bodies: {sorted(body_by_name)}); names must be post-merge_fixed_joints"
        )

    authored = 0
    for link, partners in pairs.items():
        rel = UsdPhysics.FilteredPairsAPI.Apply(body_by_name[link]).CreateFilteredPairsRel()
        existing = set(rel.GetTargets())
        for partner in partners:
            path = body_by_name[partner].GetPath()
            if path not in existing:
                rel.AddTarget(path)
                existing.add(path)
                authored += 1
    stage.GetRootLayer().Save()
    print(
        f"[scene_utils] self-collision: filtered {authored} link pairs "
        f"across {len(body_by_name)} robot bodies in {edit_usd_path.name}",
        flush=True,
    )
    return authored


def _robot_joint_drive_cfg():
    # DriveAPI prims must exist for ImplicitActuator runtime gains to land.
    return UrdfConverterCfg.JointDriveCfg(
        drive_type="force", target_type="position",
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
    )


def _bake_usd(
    raw_usd_path: str,
    bake_root: Path,
    baked_subdir: str,
    *,
    props: dict | None = None,
    apply_physx_articulation: bool = False,
    collision_enabled: bool | None = None,
) -> str:
    """Copy raw USD into bake_root/baked_subdir and pre-author physics props.

    ``props`` keys come from ``_PHYSICS_SPECS``; ``None`` values are skipped,
    and keys whose group doesn't match a prim's APIs are skipped per-prim.
    """
    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

    vtypes = {
        "Bool": Sdf.ValueTypeNames.Bool,
        "Float": Sdf.ValueTypeNames.Float,
        "Int": Sdf.ValueTypeNames.Int,
    }
    props = props or {}

    raw = Path(raw_usd_path)
    baked_usd_path = bake_root / baked_subdir / raw.parent.name / raw.name
    baked_usd_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw, baked_usd_path)
    for child in raw.parent.iterdir():
        if child.name.startswith(".") or child.name in (raw.name, "config.yaml"):
            continue
        dst = baked_usd_path.parent / child.name
        if child.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(child, dst)
        elif child.is_file():
            shutil.copy2(child, dst)

    stage = Usd.Stage.Open(str(baked_usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open baked USD: {baked_usd_path}")
    root = stage.GetDefaultPrim()
    if not (root and root.IsValid()):
        root = next((p for p in stage.GetPseudoRoot().GetChildren() if p.IsValid()), None)
    if root is None:
        raise RuntimeError(f"No root prim in USD: {baked_usd_path}")

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            prim.SetInstanceable(False)

    for prim in Usd.PrimRange(root):
        is_rb = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        is_art = prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        if is_rb:
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        if is_art and apply_physx_articulation:
            PhysxSchema.PhysxArticulationAPI.Apply(prim)
        for key, val in props.items():
            if val is None:
                continue
            group, attr_name, vtype_str = _PHYSICS_SPECS[key]
            if group == "rb" and not is_rb:
                continue
            if group == "art" and not is_art:
                continue
            _set_usd_attr(prim, attr_name, val, vtypes[vtype_str])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            px = PhysxSchema.PhysxCollisionAPI(prim) or PhysxSchema.PhysxCollisionAPI.Apply(prim)
            px.CreateContactOffsetAttr().Set(_CONTACT_OFFSET)
            px.CreateRestOffsetAttr().Set(_REST_OFFSET)
            if collision_enabled is not None:
                ce = UsdPhysics.CollisionAPI(prim)
                (ce.GetCollisionEnabledAttr() or ce.CreateCollisionEnabledAttr()).Set(
                    collision_enabled
                )

    stage.GetRootLayer().Save()
    return str(baked_usd_path)


# ----------------------------------------------------------------------------
# Runtime material setup (post-launch, via PhysX views)
# ----------------------------------------------------------------------------

def apply_physx_material_properties(env) -> None:
    """Set contact materials through PhysX tensor views.

    Follows Isaac Lab's large-scale randomization path: avoid post-spawn USD
    relationship authoring and per-clone material prims. Must run after
    ``DirectRLEnv`` starts the simulator and ``root_physx_view`` exists.
    """
    assets_cfg = env.cfg.assets
    if not assets_cfg.modify_asset_frictions:
        return

    t0 = time.perf_counter()
    default = torch.tensor(
        [float(assets_cfg.robot_friction), float(assets_cfg.robot_friction), 0.0],
        dtype=torch.float32, device="cpu",
    )
    fingertip = torch.tensor(
        [float(assets_cfg.finger_tip_friction), float(assets_cfg.finger_tip_friction), 0.0],
        dtype=torch.float32, device="cpu",
    )
    env_ids = torch.arange(env.num_envs, dtype=torch.int64, device="cpu")

    dr = env.cfg.domain_randomization
    n_buckets = int(dr.friction_n_buckets)
    ft_lo, ft_hi = float(dr.fingertip_friction_scale_range[0]), float(dr.fingertip_friction_scale_range[1])
    obj_lo, obj_hi = float(dr.object_friction_scale_range[0]), float(dr.object_friction_scale_range[1])
    ft_active = (ft_lo, ft_hi) != (1.0, 1.0)
    obj_active = (obj_lo, obj_hi) != (1.0, 1.0)

    robot_view = env.robot.root_physx_view
    robot_materials = robot_view.get_material_properties()
    robot_materials[:] = default

    fingertip_mask = torch.zeros(robot_view.max_shapes, dtype=torch.bool, device="cpu")
    shape_start = 0
    for link_name, link_path in zip(robot_view.shared_metatype.link_names, robot_view.link_paths[0]):
        link_view = env.robot._physics_sim_view.create_rigid_body_view(link_path)
        shape_end = shape_start + link_view.max_shapes
        if link_name in env.robot_spec.fingertip_offsets:
            robot_materials[:, shape_start:shape_end] = fingertip
            fingertip_mask[shape_start:shape_end] = True
        shape_start = shape_end
    if shape_start != robot_view.max_shapes:
        raise RuntimeError(
            f"Robot shape count mismatch while assigning materials: "
            f"computed {shape_start}, view reports {robot_view.max_shapes}."
        )

    # Per-env bucketed fingertip friction (init-only). Quantizing to
    # `n_buckets` distinct values caps the PhysX material count regardless
    # of n_envs.
    if ft_active:
        ft_base = float(assets_cfg.finger_tip_friction)
        bucket_vals = torch.linspace(ft_lo, ft_hi, n_buckets) * ft_base  # (B,)
        bucket_idx = torch.randint(0, n_buckets, (env.num_envs,))
        per_env_ft = bucket_vals[bucket_idx]  # (N_envs,)
        ft_indices = fingertip_mask.nonzero(as_tuple=True)[0]
        if ft_indices.numel() > 0:
            robot_materials[:, ft_indices, 0] = per_env_ft.unsqueeze(-1)
            robot_materials[:, ft_indices, 1] = per_env_ft.unsqueeze(-1)

    robot_view.set_material_properties(robot_materials, env_ids)

    for name in ("table", "object", "goal_viz", "hole"):
        if not hasattr(env, name):
            continue
        view = getattr(env, name).root_physx_view
        materials = view.get_material_properties()
        materials[:] = default
        if name == "object" and obj_active:
            # Was `robot_friction`. Dormant on both counts today -- the branch needs
            # `object_friction_scale_range != (1.0, 1.0)` to run at all, and the two frictions
            # are both 0.5 -- so it changes no current result. It would have scaled object
            # friction off the robot's base the moment either of those stopped being true.
            obj_base = float(assets_cfg.object_friction)
            bucket_vals = torch.linspace(obj_lo, obj_hi, n_buckets) * obj_base
            bucket_idx = torch.randint(0, n_buckets, (env.num_envs,))
            per_env_obj = bucket_vals[bucket_idx]  # (N_envs,)
            materials[:, :, 0] = per_env_obj.unsqueeze(-1)
            materials[:, :, 1] = per_env_obj.unsqueeze(-1)
        view.set_material_properties(materials, env_ids)

    _log_scene_step(t0, "applied PhysX material properties")


# ----------------------------------------------------------------------------
# Scene assembly
# ----------------------------------------------------------------------------

def _materialize_env_prims(env) -> None:
    stage = get_current_stage()
    for env_path in env.scene.env_prim_paths:
        if not stage.GetPrimAtPath(env_path).IsValid():
            stage.DefinePrim(env_path, "Xform")


def _build_object_scale_tensor(env, object_scales_normalized, num_object_usds: int) -> None:
    num_envs = env.num_envs
    object_prim_paths = find_matching_prim_paths("/World/envs/env_.*/Object")
    if len(object_prim_paths) != num_envs:
        raise RuntimeError(
            f"Expected {num_envs} Object prims after MultiUsdFileCfg spawn, "
            f"got {len(object_prim_paths)}. Cloner-drop bug may have returned."
        )

    env._object_scale_per_env = torch.zeros(num_envs, 3, device=env.device, dtype=torch.float32)
    env._object_asset_index_per_env = torch.zeros(num_envs, device=env.device, dtype=torch.long)
    for source_idx, obj_path in enumerate(object_prim_paths):
        env_id = int(obj_path.rsplit("/", 2)[-2].removeprefix("env_"))
        asset_index = source_idx % num_object_usds
        env._object_scale_per_env[env_id] = torch.tensor(
            object_scales_normalized[asset_index], device=env.device, dtype=torch.float32,
        )
        env._object_asset_index_per_env[env_id] = asset_index


def setup_scene(env) -> None:
    """Build and register robot, table, object, goal, ground, and light."""
    assets_cfg = env.cfg.assets
    setup_t0 = time.perf_counter()
    _log_scene_step(
        setup_t0,
        f"setup start num_envs={env.num_envs} "
        f"num_assets_per_type={assets_cfg.num_assets_per_type}",
    )

    # 1. Generate procedural URDFs in a per-launch temp dir.
    env._tmp_asset_dir = tempfile.mkdtemp(prefix="play_assets_")
    if assets_cfg.object_urdf:
        # One named URDF for every env (DexToolBench eval), as upstream SimToolReal does.
        if assets_cfg.object_scale is None:
            raise ValueError(
                "cfg.assets.object_scale must be set when object_urdf is given "
                "(policy-normalized grasp-bbox scale, NAME_TO_OBJECT convention)."
            )
        urdf_paths = [Path(assets_cfg.object_urdf)]
        if not urdf_paths[0].exists():
            raise FileNotFoundError(f"object_urdf not found: {urdf_paths[0]}")
        object_scales_normalized = [tuple(assets_cfg.object_scale)]
    else:
        urdf_paths, object_scales_normalized = generate_handle_head_urdfs(
            handle_head_types=tuple(assets_cfg.handle_head_types),
            num_per_type=assets_cfg.num_assets_per_type,
            out_dir=env._tmp_asset_dir,
            shuffle=assets_cfg.shuffle_assets,
        )
    if not urdf_paths:
        raise ValueError(
            "No procedural object URDFs were generated. "
            "Check cfg.assets.handle_head_types and num_assets_per_type."
        )
    env._object_urdf_paths = [str(path) for path in urdf_paths]
    _log_scene_step(setup_t0, f"generated {len(urdf_paths)} object URDFs")

    # 2. Convert URDFs -> raw USDs -> role-specific baked USDs.
    usd_work_dir = Path(env._tmp_asset_dir) / "usd"
    bake_root = Path(env._tmp_asset_dir) / "baked_usd"
    usd_work_dir.mkdir(parents=True, exist_ok=True)

    object_raw_usds = [
        _convert_urdf_to_usd(
            str(urdf), usd_work_dir, fix_base=False, replace_cylinders_with_capsules=True,
        )
        for urdf in urdf_paths
    ]
    object_usd_paths = [
        _bake_usd(usd, bake_root, "object", props=dict(
            kinematic_enabled=False, disable_gravity=False,
            max_depenetration_velocity=1000.0, articulation_enabled=False,
        ))
        for usd in object_raw_usds
    ]
    goalviz_usd_paths = [
        _bake_usd(usd, bake_root, "goalviz", props=dict(
            kinematic_enabled=True, disable_gravity=True, articulation_enabled=False,
        ), collision_enabled=False)
        for usd in object_raw_usds
    ]

    # Self-collision is per registered task (cfg.robot_self_collision): on, it is SimToolReal's
    # Isaac Gym setup -- everything collides except the spec's filtered pairs.
    self_collision = bool(getattr(env.cfg, "robot_self_collision", False))
    robot_converted_usd = _convert_urdf_to_usd(
        env.robot_spec.urdf, usd_work_dir,
        fix_base=True, self_collision=self_collision,
        joint_drive=_robot_joint_drive_cfg(),
    )
    if self_collision:
        _apply_self_collision_filters(robot_converted_usd, env.robot_spec.self_collision_filter)
    robot_usd_path = _bake_usd(
        robot_converted_usd,
        bake_root, "robot",
        props=dict(
            disable_gravity=True, max_depenetration_velocity=1000.0,
            enabled_self_collisions=self_collision,
            solver_position_iterations=8, solver_velocity_iterations=0,
        ),
        apply_physx_articulation=True,
    )
    # Table USD(s). When table_scale_range_x/y are non-trivial and
    # table_scale_num_variants > 1, pre-bake N scaled URDF variants and pass
    # them as a list to RigidObject — Isaac Lab's MultiUsdFileCfg cycles
    # through the list, giving each env one of the variants. Z scale is held
    # at 1.0 so the table surface height matches the policy's expectation.
    scale_range_x = tuple(float(v) for v in getattr(assets_cfg, "table_scale_range_x", (1.0, 1.0)))
    scale_range_y = tuple(float(v) for v in getattr(assets_cfg, "table_scale_range_y", (1.0, 1.0)))
    n_table_variants = int(getattr(assets_cfg, "table_scale_num_variants", 1))
    table_scale_is_trivial = (
        scale_range_x == (1.0, 1.0) and scale_range_y == (1.0, 1.0)
    ) or n_table_variants <= 1
    if table_scale_is_trivial:
        table_usd_paths = [_bake_usd(
            _convert_urdf_to_usd(assets_cfg.table_urdf, usd_work_dir, fix_base=False),
            bake_root, "table",
            props=dict(
                kinematic_enabled=True, disable_gravity=True, articulation_enabled=False,
            ),
        )]
        # Single (sx, sy) = (1.0, 1.0) for downstream consumers (eval viz).
        env._table_variant_scales = [(1.0, 1.0)]
    else:
        variant_urdf_dir = Path(env._tmp_asset_dir) / "table_variants"
        variant_urdf_paths, variant_scales = _generate_scaled_table_urdfs(
            base_urdf_path=assets_cfg.table_urdf,
            num_variants=n_table_variants,
            scale_range_x=scale_range_x,
            scale_range_y=scale_range_y,
            out_dir=variant_urdf_dir,
            # Deterministic across runs so the on-disk variants are stable.
            # The env-level seed governs which variant lands in which env via
            # Isaac Lab's round-robin spawn ordering.
            seed=0,
        )
        env._table_variant_scales = list(variant_scales)
        table_usd_paths = [
            _bake_usd(
                _convert_urdf_to_usd(p, usd_work_dir, fix_base=False),
                bake_root, f"table_variant_{idx:03d}",
                props=dict(
                    kinematic_enabled=True, disable_gravity=True, articulation_enabled=False,
                ),
            )
            for idx, p in enumerate(variant_urdf_paths)
        ]
        # variant_scales already stashed above for downstream consumers.
        _log_scene_step(
            setup_t0,
            f"baked {len(table_usd_paths)} scaled table USD variants "
            f"x_range={scale_range_x} y_range={scale_range_y}",
        )
    _log_scene_step(setup_t0, "resolved baked USDs")

    # 3. Pre-create env roots so regex spawns resolve to every env.
    _materialize_env_prims(env)

    # 4. Spawn assets.
    env.robot = Articulation(build_robot_articulation_usd_cfg(robot_usd_path, spec=env.robot_spec))
    env.table = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/Table", table_usd_paths))
    env.object = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/Object", object_usd_paths))
    env.goal_viz = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/GoalViz", goalviz_usd_paths))
    _log_scene_step(setup_t0, "spawned robot/table/object/goalviz")

    # 5. Ground plane + dome light (global, outside env_*).
    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    # 6. Per-env scale tensor for spawned Objects.
    _build_object_scale_tensor(env, object_scales_normalized, len(object_usd_paths))
    # ... and each env's object collision-box corners and the height of the table's top surface
    # above its link frame (the foam pad's, on the real Flexiv table), which keep goals clear of
    # the table (reset.goal_table_clearance_m).
    pool_corners = torch.stack([
        torch.as_tensor(collision_corners(p), device=env.device) for p in env._object_urdf_paths
    ])
    env._object_collision_corners = pool_corners[env._object_asset_index_per_env]
    env._table_top_offset = urdf_table_top_offset(assets_cfg.table_urdf)

    # 7. Register with scene so DirectRLEnv refreshes their tensors each step.
    env.scene.articulations["robot"] = env.robot
    env.scene.rigid_objects["table"] = env.table
    env.scene.rigid_objects["object"] = env.object
    env.scene.rigid_objects["goal_viz"] = env.goal_viz
    _log_scene_step(setup_t0, "registered assets with scene")
