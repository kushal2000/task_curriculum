"""Contact physics of the plates: friction materials (bound before the simulator starts), and the
read-back that refuses to run on a mismatch. See ``physx.py`` for why friction is USD-authored.
Functions of the ``RigidBackend`` (``b``)."""

from __future__ import annotations

import torch

from isaacsimenvs.tasks.cloth.backends.rigid.physx import (
    DEFAULT_MU,
    bind_materials,
    collider_paths,
    collider_paths_in_asset,
    define_scene_material,
)


def _pool_shape_targets(b):
    """Per pool shape ``(asset prim name, its envs, collider paths under the asset)`` -- from the plate USD
    file, so it works before the pool's layer is on the stage."""
    out = []
    for k in range(len(b.shapes)):
        envs = b.pool_envs(k)
        if not len(envs):
            continue
        rels = collider_paths_in_asset(b.pool_usd[k])
        if not rels:
            raise RuntimeError(f"[physx] no collider in {b.pool_usd[k]}")
        out.append((f"FoldPool{k}", envs, rels))
    return out

__all__ = ["bind_contact_materials", "bind_self_collision_groups", "check_contacts", "contact_radius",
           "contact_offset", "self_collider_mask"]


def contact_radius(b) -> float:
    """The plates' PhysX rest offset [m] (``rigid_cloth.contact_radius``, resolved by the backend)."""
    return float(b.cfg.rigid_cloth.contact_radius)


def contact_offset(b) -> float:
    """The plates' PhysX contact offset: above the LARGEST rest offset margin DR can draw.

    Fixed for the run. PhysX refuses a rest offset at or above the contact offset, so a contact
    offset that tracked each draw would have to be rewritten before or after the rest offset
    depending on the direction of the change. It only sets how early a contact is generated,
    not where the surface rests.

    With ``physx_chain.contact_offset_follows_rest`` this is only the value the USD is built with:
    ``rigid_cloth.contact_radius`` + the margin, and ``PlateRandomization`` rewrites each env's
    contact offset with its rest offset.
    """
    pc = b.cfg.physx_chain
    if pc.contact_offset_follows_rest:
        return contact_radius(b) + float(pc.contact_offset_margin)
    top = float(b.cfg.domain_randomization.cloth.contact_radius_offset[1])
    return contact_radius(b) + max(top, 0.0) + float(pc.contact_offset_margin)


# ---------------------------------------------------------------------------- binding (before the simulator)


def bind_self_collision_groups(b) -> None:
    """``rigid_cloth.self_collision``: two scene collision groups. ``plate_contact`` (every plate's margin-
    inflated ``collision`` shape) is filtered against itself and ``plate_self``, so plates meet each other
    only through their thin ``self_collision`` shapes (group ``plate_self``, which collides with itself);
    the robot and the table are in neither group and meet both. Membership is explicit per prim, in one
    bulk layer (``physx.bind_materials``' reasons)."""
    from isaaclab.sim.utils import get_current_stage
    from pxr import Sdf, UsdPhysics

    from isaacsimenvs.tasks.cloth.backends.rigid.assets import SELF_COLLIDER
    from isaacsimenvs.tasks.cloth.backends.rigid.usd import bulk_edit_layer

    stage = get_current_stage()
    contact_g, self_g = "/World/collisionGroups/plate_contact", "/World/collisionGroups/plate_self"
    members = {contact_g: [], self_g: []}
    for k, art in enumerate(b.arts):
        asset = art.cfg.prim_path.rsplit("/", 1)[-1]
        envs = b.pool_envs(k)
        rels = collider_paths(stage, f"/World/envs/env_{envs[0]}/{asset}")
        for rel in rels:
            g = self_g if rel.rsplit("/", 1)[-1] == SELF_COLLIDER else contact_g
            members[g].extend(f"/World/envs/env_{int(i)}/{asset}/{rel}" for i in envs)
    if not members[self_g]:
        raise RuntimeError("[rigid_cloth] self_collision: no self_collision colliders were written")
    with bulk_edit_layer(stage, "self_collision_groups") as layer:
        for g, paths in members.items():
            spec = Sdf.CreatePrimInLayer(layer, g)
            spec.specifier = Sdf.SpecifierDef
            spec.typeName = "PhysicsCollisionGroup"
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["CollectionAPI:colliders"]))
            inc = Sdf.RelationshipSpec(spec, "collection:colliders:includes", custom=False)
            inc.targetPathList.explicitItems = [Sdf.Path(p_) for p_ in paths]
            rule = Sdf.AttributeSpec(spec, "collection:colliders:expansionRule", Sdf.ValueTypeNames.Token)
            rule.default = "explicitOnly"
        filt = Sdf.RelationshipSpec(layer.GetPrimAtPath(contact_g), "physics:filteredGroups", custom=False)
        filt.targetPathList.explicitItems = [Sdf.Path(contact_g), Sdf.Path(self_g)]
    print(f"[rigid_cloth] self collision: {len(members[self_g])} plate-plate colliders (rest offset "
          f"{b.cfg.rigid_cloth.self_collision_rest_offset * 1e3:.1f} mm, inset "
          f"{b.cfg.rigid_cloth.self_collision_inset * 1e3:.1f} mm); {len(members[contact_g])} margin colliders "
          "filtered from every plate", flush=True)


def self_collider_mask(b, view, rest) -> "torch.Tensor":
    """Per shape of an articulation view: True for the thin ``self_collision`` colliders, told apart by their
    rest offset (they are authored at ``self_collision_rest_offset``, the others at the contact radius)."""
    r = b.cfg.rigid_cloth
    if not getattr(r, "self_collision", False):
        return torch.zeros(rest.shape[1], dtype=torch.bool)
    return ((rest[0] - float(r.self_collision_rest_offset)).abs() < 1e-7).cpu()


def bind_contact_materials(b, layer=None) -> None:
    """Two scene-level materials -- slat and fingertip -- bound to those colliders in every env.

    ONE material each, not one per env: PhysX caps a scene at 64K materials, and a material
    authored inside the asset becomes a separate material in every env that references it. At
    12288 envs the pool's five shapes plus the fingertips crossed the cap and the slats silently
    kept the default friction (caught by :func:`check_contacts`'s read-back).
    """
    from isaaclab.sim.utils import get_current_stage

    r, pc = b.cfg.rigid_cloth, b.cfg.physx_chain
    stage = get_current_stage()
    if pc.friction_model == "cloth_min":
        _bind_cloth_min_materials(b, stage, layer)
        return
    slat = "/World/PhysicsMaterials/slat"
    tip = "/World/PhysicsMaterials/fingertip"
    define_scene_material(
        stage, slat, mu=r.slat_friction, combine=pc.slat_friction_combine,
        compliant_stiffness=pc.slat_compliant_stiffness, compliant_damping=pc.slat_compliant_damping,
        compliant_acceleration=pc.slat_compliant_acceleration,
    )
    define_scene_material(stage, tip, mu=r.fingertip_slat_friction, combine=pc.fingertip_friction_combine)
    n = b.num_envs
    # Every shape's slats and the fingertips in ONE layer (bind_materials: a layer per call recomposes
    # the stage; 8 calls took ~110 s at 7680 envs).
    bindings = []
    for asset, envs, rels in _pool_shape_targets(b):
        bindings.extend((f"/World/envs/env_{int(i)}/{asset}/{rel}", slat) for i in envs for rel in rels)
    slats = len(bindings)
    tips = tuple(b.robot_spec.fingertip_link_names)
    robot = b.robot.cfg.prim_path.rsplit("/", 1)[-1]
    rels = collider_paths(
        stage, f"/World/envs/env_0/{robot}",
        select=lambda prim: any(f"/{t}/" in str(prim.GetPath()) + "/" for t in tips),
    )
    if not rels:
        raise RuntimeError(f"[physx] no fingertip collider ({tips}) under env_0/{robot}")
    bindings.extend((f"/World/envs/env_{i}/{robot}/{rel}", tip) for i in range(n) for rel in rels)
    bind_materials(stage, bindings, tag="bind_contacts", layer=layer)
    b.fingertip_colliders = len(rels)
    print(
        f"[physx] bound {slats} slat colliders to {slat} and {n * len(rels)} fingertip colliders "
        f"to {tip} ({len(rels)} per env); slat contacts "
        + (
            f"COMPLIANT, stiffness {pc.slat_compliant_stiffness:g} damping {pc.slat_compliant_damping:g} "
            f"({'per unit mass' if pc.slat_compliant_acceleration else 'force'})"
            if pc.slat_compliant_stiffness > 0.0 else "rigid"
        ),
        flush=True,
    )


def _draw_friction_buckets(b, scale, gen) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bucket multipliers (B,), env -> bucket (N,))`` for one friction, cloth_min model."""
    n = b.num_envs
    lo, hi = float(scale[0]), float(scale[1])
    if lo == hi:
        return torch.tensor([lo]), torch.zeros(n, dtype=torch.long)
    nb = max(1, int(b.cfg.physx_chain.friction_buckets))
    return torch.linspace(lo, hi, nb), torch.randint(0, nb, (n,), generator=gen)


def _bind_cloth_min_materials(b, stage, layer=None) -> None:
    """``physx_chain.friction_model: cloth_min``: one ``min`` slat material per friction bucket,
    bound to the slats of the envs drawn into it. The robot's and the table's (average-mode)
    frictions are tensor-written once the simulator runs (:func:`check_contacts`)."""
    r, pc, a = b.cfg.rigid_cloth, b.cfg.physx_chain, b.cfg.assets
    rd = b.cfg.domain_randomization.cloth
    gen = torch.Generator().manual_seed(int(pc.friction_seed))
    s_mult, s_idx = _draw_friction_buckets(b, rd.slat_friction_scale, gen)
    f_mult, f_idx = _draw_friction_buckets(b, rd.robot_friction_scale, gen)
    t_mult, t_idx = _draw_friction_buckets(b, rd.table_friction_scale, gen)
    #: (N,) cpu: each env's friction of the slats, the robot and the table.
    b.friction_slat = float(r.slat_friction) * s_mult[s_idx]
    b.friction_robot = float(a.finger_tip_friction) * f_mult[f_idx]
    b.friction_table = float(a.table_friction) * t_mult[t_idx]
    paths = []
    for k, m in enumerate(s_mult.tolist()):
        path = f"/World/PhysicsMaterials/slat_{k}"
        define_scene_material(
            stage, path, mu=float(r.slat_friction) * m, combine=pc.slat_friction_combine,
            compliant_stiffness=pc.slat_compliant_stiffness, compliant_damping=pc.slat_compliant_damping,
            compliant_acceleration=pc.slat_compliant_acceleration,
        )
        paths.append(path)
    # Every env's slats to its bucket's material, all pool shapes, in ONE layer (bind_materials).
    s_idx_list = s_idx.tolist()
    bindings = []
    for asset, envs, rels in _pool_shape_targets(b):
        bindings.extend(
            (f"/World/envs/env_{int(i)}/{asset}/{rel}", paths[s_idx_list[int(i)]]) for i in envs for rel in rels
        )
    slats = bind_materials(stage, bindings, tag="bind_slats_cloth_min", layer=layer)
    b.fingertip_colliders = 0
    print(
        f"[physx] friction model cloth_min: bound {slats} slat colliders to {len(paths)} "
        f"'{pc.slat_friction_combine}' material(s); robot and table average-mode, written at start",
        flush=True,
    )


# ---------------------------------------------------------------------------- read-back (simulator running)


def _write_cloth_min_frictions(b) -> None:
    """Every robot shape at its env's robot friction, every table shape at its table friction."""
    ids = torch.arange(b.num_envs, dtype=torch.int64, device="cpu")
    for asset, mu in ((b.robot, b.friction_robot), (b.table, b.friction_table)):
        view = asset.root_physx_view
        mats = view.get_material_properties()
        mats[:, :, 0] = mu.unsqueeze(1)
        mats[:, :, 1] = mu.unsqueeze(1)
        mats[:, :, 2] = 0.0
        view.set_material_properties(mats, ids)


def _check_cloth_min_frictions(b) -> None:
    """Read every friction back; log the pair distribution."""
    pc = b.cfg.physx_chain
    ids = torch.arange(b.num_envs, device=b.device)
    worst = 0.0
    for k, art in enumerate(b.arts):
        keep, local = b.pool_rows(k, ids)
        if local.numel() == 0:
            continue
        env_ids = ids if keep is None else ids[keep.to(ids.device)]
        mats = art.root_physx_view.get_material_properties()[local.cpu().long()]
        want = b.friction_slat[env_ids.cpu()].unsqueeze(1)
        worst = max(worst, float((mats[..., 0] - want).abs().max()))
    for asset, mu in ((b.robot, b.friction_robot), (b.table, b.friction_table)):
        mats = asset.root_physx_view.get_material_properties()
        worst = max(worst, float((mats[..., 0] - mu.unsqueeze(1)).abs().max()))
    if worst > 1e-4:
        raise RuntimeError(f"[physx] cloth_min frictions off by {worst:.4f} from what was written")
    s, f, t = b.friction_slat, b.friction_robot, b.friction_table
    pairs = {
        "cloth-table": torch.minimum(s, t), "cloth-robot": torch.minimum(s, f),
        "robot-table": 0.5 * (f + t),
    }
    capped = float(((s > t) | (s > f)).float().mean())
    txt = ", ".join(
        f"{k} {float(v.mean()):.3f} [{float(v.min()):.3f}, {float(v.max()):.3f}]" for k, v in pairs.items()
    )
    print(
        f"[rigid_cloth] friction (cloth_min): slat {float(s.mean()):.3f} ({pc.slat_friction_combine}), "
        f"robot {float(f.mean()):.3f}, table {float(t.mean()):.3f} (average) -> {txt}; "
        f"slat above robot or table in {capped:.1%} of envs (that pair takes the lower)",
        flush=True,
    )


def check_contacts(b) -> None:
    """Contacts are already authored; read them back and refuse to run on a mismatch. Under
    ``cloth_min`` the robot's and the table's frictions are written here first."""
    r, pc = b.cfg.rigid_cloth, b.cfg.physx_chain
    m = contact_radius(b)
    cloth_min = pc.friction_model == "cloth_min"
    if cloth_min:
        _write_cloth_min_frictions(b)
        _check_cloth_min_frictions(b)
    for art in b.arts:
        view = art.root_physx_view
        mats = view.get_material_properties()
        rest = view.get_rest_offsets()
        bad_mu = 0.0 if cloth_min else float((mats[..., 0] - r.slat_friction).abs().max())
        selfm = self_collider_mask(b, view, rest)
        if getattr(r, "self_collision", False) and int(selfm.sum()) * 2 != rest.shape[1]:
            raise RuntimeError(f"[physx] {art.cfg.prim_path}: {int(selfm.sum())} self_collision shapes of "
                               f"{rest.shape[1]} (expected one per plate)")
        bad_rest = float((rest[:, ~selfm] - m).abs().max())
        if bad_mu > 1e-4 or bad_rest > 1e-6:
            raise RuntimeError(
                f"[physx] {art.cfg.prim_path}: slat friction off by {bad_mu:.4f} or rest offset off "
                f"by {bad_rest * 1e3:.3f} mm from what was authored"
            )
    if cloth_min:
        print(
            f"[rigid_cloth] contact radius {m * 1e3:.2f} mm as PhysX rest offset on every slat "
            f"(contact offset {contact_offset(b) * 1e3:.1f} mm)",
            flush=True,
        )
        return
    tips = b.robot.root_physx_view.get_material_properties()[0, :, 0]
    n_tip = int(((tips - r.fingertip_slat_friction).abs() < 1e-4).sum())
    n_def = int(((tips - DEFAULT_MU).abs() < 1e-4).sum())
    if n_tip < b.fingertip_colliders or n_tip + n_def != tips.numel():
        raise RuntimeError(
            f"[physx] robot frictions: {n_tip} shapes at {r.fingertip_slat_friction} (bound "
            f"{b.fingertip_colliders} fingertip colliders), {n_def} at {DEFAULT_MU}, of "
            f"{tips.numel()}: {sorted(set(round(float(v), 3) for v in tips))}"
        )
    print(
        f"[rigid_cloth] friction: slat {r.slat_friction:.3f} ({pc.slat_friction_combine}), fingertip "
        f"{r.fingertip_slat_friction:.3f} ({pc.fingertip_friction_combine}, {n_tip} colliders), robot "
        f"links and table {DEFAULT_MU} (average) -> slat-table/link {min(r.slat_friction, DEFAULT_MU):.3f}, "
        f"slat-fingertip {r.fingertip_slat_friction:.3f}, fingertip-table "
        f"{max(r.fingertip_slat_friction, DEFAULT_MU):.3f}\n"
        f"[rigid_cloth] contact radius {m * 1e3:.2f} mm as PhysX rest offset on every slat "
        f"(contact offset {contact_offset(b) * 1e3:.1f} mm); slat-slat contact "
        f"{'on (thin self_collision shapes)' if getattr(r, 'self_collision', False) else 'off (articulation self-collision disabled)' if m > 0.0 else 'on'}",
        flush=True,
    )
