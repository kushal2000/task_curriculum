"""Write a ``fold_shapes.FoldShape`` as a USD articulation, directly -- no URDF, no Kit, no bake.

The stage-1 chains go URDF -> Isaac Sim's converter -> a content-addressed USD cache, because their
URDF importer is Kit's. The pool cannot take that road: URDF has no way to say "this joint closes a
loop", and three of the five shapes need exactly that (``box2x8``, ``cross4``, ``corners8``). USD
does -- ``physics:excludeFromArticulation`` on a joint -- and Newton's USD importer turns such a
revolute joint into a loop joint that ``SolverMuJoCo`` simulates as two ``CONNECT`` equality rows.
So the pool authors USD itself, with plain ``pxr`` (``usd-core``), which the kit-less Isaac Lab 3
venv already has. The file is a pure function of the shape, so it is written fresh per run.

Layout mirrors what the URDF converter produces for the stage-1 chains, so Isaac Lab and the env's
indexing see a familiar articulation::

    /<root>                          Xform (default prim)
        slat_<plate>                 RigidBodyAPI + MassAPI (+ ArticulationRootAPI on the root plate)
            collision                Mesh, CollisionAPI, MeshCollisionAPI approximation=convexHull
        joints/slat_joint_<child>    RevoluteJoint, axis X, DriveAPI:angular (gains set by Isaac Lab)
        joints/seam_<k>              RevoluteJoint, excludeFromArticulation = true, no drive

Every plate's body frame sits at the SHEET origin (identity), and its mesh is the plate's polygon in
sheet coordinates -- the convention ``fold_shapes`` uses throughout -- so the articulation's root pose
IS the sheet's pose and no root offset has to be carried. Joints are named for their child plate;
the ``slat_`` prefixes are the stage-1 ones, so the rigid backend's prefix-based model indexing picks
the pool's bodies and hinges up unchanged, and the ``seam_`` prefix keeps loop joints out of it.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

__all__ = ["BODY_PREFIX", "JOINT_PREFIX", "SELF_BODY_PREFIX", "SELF_COLLIDER", "SEAM_PREFIX", "inset_polygon", "root_prim_name",
           "write_shape_usd"]

BODY_PREFIX = "slat_"
JOINT_PREFIX = "slat_joint_"
SEAM_PREFIX = "seam_"
#: Name of a plate's thin plate-plate collider (``rigid_cloth.self_collision``); its margin-inflated
#: robot / table collider is ``collision``.
SELF_COLLIDER = "self_collision"
#: Prefix of the bodies that carry the SELF_COLLIDER shapes: one per plate, fixed to it. Separate bodies
#: because PhysX filters contact per BODY pair (a shape-level FilteredPairs switches the bodies off).
SELF_BODY_PREFIX = "selfc_"
#: Share of each plate's mass and inertia its SELF_BODY carries (the pair together is the plate).
SELF_MASS_SHARE = 0.01


def inset_polygon(polygon, d):
    """A convex CCW polygon with edge k moved ``d[k]`` inward (``d`` a number: every edge), the intersection of
    the shifted edge lines."""
    P = np.asarray(polygon, float)
    n = len(P)
    ds = [float(d)] * n if np.isscalar(d) else [float(x) for x in d]
    lines = []
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]])  # inward for a CCW polygon
        lines.append((a + ds[k] * nrm, t))
    out = []
    for k in range(n):
        (p0, t0), (p1, t1) = lines[k - 1], lines[k]
        A = np.array([t0, -t1]).T
        s_ = np.linalg.solve(A, p1 - p0)
        out.append(tuple(p0 + s_[0] * t0))
    return out


def root_prim_name(shape) -> str:
    return "fold_" + shape.name.replace("-", "_")


def _quat_z(angle: float):
    """Gf.Quatf rotating +x onto the in-plane direction at ``angle`` about +z."""
    from pxr import Gf

    return Gf.Quatf(math.cos(0.5 * angle), Gf.Vec3f(0.0, 0.0, math.sin(0.5 * angle)))


def _principal(inertia: np.ndarray):
    """``(diagonal, Gf.Quatf)`` -- USD stores inertia as principal moments plus their frame."""
    from pxr import Gf

    w, v = np.linalg.eigh(inertia)
    if np.linalg.det(v) < 0.0:
        v[:, 0] = -v[:, 0]
    # Rotation matrix -> quaternion (columns of v are the principal axes in the body frame).
    r = v
    tr = np.trace(r)
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2.0
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    return Gf.Vec3f(*[float(x) for x in w]), Gf.Quatf(
        float(q[0]), Gf.Vec3f(*[float(x) for x in q[1:]])
    )


def _is_rectangle(polygon) -> bool:
    """An axis-aligned rectangle: four corners on two x and two y values."""
    return len(polygon) == 4 and len({round(p[0], 9) for p in polygon}) == 2 and len({round(p[1], 9) for p in polygon}) == 2


#: PhysX GPU convex cooking rejects a slab whose longest side / thickness reaches 100 (measured
#: 2026-11-24: 99.5 cooks, 100 fails; rest / contact offsets and minThickness do not change it). The
#: CPU fallback ("failed to cook GPU-compatible mesh") then collides with NOTHING in the GPU pipeline.
GPU_HULL_MAX_RATIO = 99.0
_warned_too_oblong: set[tuple[float, float]] = set()


def _prism(stage, path: str, polygon, thickness: float, color):
    """A closed slab: the polygon at +-thickness/2, outward-facing. A convex-hull mesh, or a box
    primitive (no cooking) for a rectangle too oblong for the GPU hull (``GPU_HULL_MAX_RATIO``) or
    when ``RC_PLATE_BOX=1``.

    Any other plate too oblong for the GPU hull (a triangle, a pentagon: 2flaps+hinge) is cooked
    THICKER -- at ``longest side / (GPU_HULL_MAX_RATIO / 2)`` -- and scaled back to ``thickness`` in z
    by the mesh's own scale op, which PhysX applies to the cooked hull at run time (``PxMeshScale``).
    ``RC_PLATE_HULL_SCALE=0`` turns that off (the plate then collides with nothing, as before)."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    n = len(polygon)
    h = 0.5 * thickness
    longest_side = max(max(p[axis] for p in polygon) - min(p[axis] for p in polygon) for axis in (0, 1))
    too_oblong = longest_side / thickness >= GPU_HULL_MAX_RATIO
    is_rectangle = _is_rectangle(polygon)
    hull_scaled = too_oblong and not is_rectangle and os.environ.get("RC_PLATE_HULL_SCALE", "1") == "1"
    if hull_scaled:
        h = 0.5 * longest_side / (0.5 * GPU_HULL_MAX_RATIO)   # cooked at ratio 49.5, scaled to the slab below
    elif too_oblong and not is_rectangle and (round(longest_side, 6), thickness) not in _warned_too_oblong:
        _warned_too_oblong.add((round(longest_side, 6), thickness))
        print(f"[rigid_cloth] WARNING {path}: plate {longest_side * 1e3:.1f} mm across at {thickness * 1e3:g} mm "
              f"thick (ratio {longest_side / thickness:.0f} >= {GPU_HULL_MAX_RATIO:g}) will not cook for the GPU "
              "and will collide with nothing", flush=True)
    if is_rectangle and (too_oblong or os.environ.get("RC_PLATE_BOX", "0") == "1"):
        # A box primitive: no cooking, so no aspect-ratio limit (RC_PLATE_BOX=1 forces it on every rectangle).
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.0))
        cube.AddScaleOp().Set(Gf.Vec3f(max(xs) - min(xs), max(ys) - min(ys), thickness))
        cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube
    pts = [Gf.Vec3f(x, y, -h) for x, y in polygon] + [Gf.Vec3f(x, y, h) for x, y in polygon]
    counts = [n, n] + [4] * n
    idx = list(reversed(range(n))) + [n + k for k in range(n)]  # bottom faces -z, top faces +z
    for k in range(n):
        j = (k + 1) % n
        idx += [k, j, n + j, n + k]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
        UsdPhysics.Tokens.convexHull
    )
    if hull_scaled:
        mesh.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, float(thickness / (2.0 * h))))
    return mesh


def _revolute(stage, path: str, body0: str, body1: str, a, b, z: float, limits=None):
    """Revolute joint about the sheet line ``a -> b`` at height ``z``, joint axis = joint-frame X.

    Both bodies' frames coincide with the sheet frame at rest, so ``localPos0 == localPos1`` is the
    hinge point in sheet coordinates and both local rotations turn joint-X onto the hinge line.
    """
    from pxr import Gf, UsdPhysics

    j = UsdPhysics.RevoluteJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    j.CreateAxisAttr(UsdPhysics.Tokens.x)
    rot = _quat_z(math.atan2(b[1] - a[1], b[0] - a[0]))
    pos = Gf.Vec3f(float(a[0]), float(a[1]), float(z))
    j.CreateLocalPos0Attr(pos)
    j.CreateLocalPos1Attr(pos)
    j.CreateLocalRot0Attr(rot)
    j.CreateLocalRot1Attr(rot)
    if limits is not None:
        j.CreateLowerLimitAttr(float(math.degrees(limits[0])))
        j.CreateUpperLimitAttr(float(math.degrees(limits[1])))
    return j


def _soft_point_joint(stage, path: str, body0: str, body1: str, p, z: float, k: float, d: float):
    """A SOFT point connection: a free (6-DOF) joint at sheet point ``p`` whose three translations are pulled back to
    coincidence by acceleration springs (``k`` [1/s^2], ``d`` [1/s]); every rotation is free. Two of these at the ends
    of a crease make a soft seam: it bends freely about the crease line, and the plates may part / slide a little
    (in-plane give) instead of locking the loop rigidly."""
    from pxr import Gf, UsdPhysics

    j = UsdPhysics.Joint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    pos = Gf.Vec3f(float(p[0]), float(p[1]), float(z))
    j.CreateLocalPos0Attr(pos)
    j.CreateLocalPos1Attr(pos)
    j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    for ax in ("transX", "transY", "transZ"):
        dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), ax)
        dr.CreateTypeAttr("acceleration")
        dr.CreateTargetPositionAttr(0.0)
        dr.CreateStiffnessAttr(float(k))
        dr.CreateDampingAttr(float(d))
    return j


def _ccw(poly):
    area2 = sum(poly[k][0] * poly[(k + 1) % len(poly)][1] - poly[(k + 1) % len(poly)][0] * poly[k][1]
                for k in range(len(poly)))
    return list(poly) if area2 > 0 else list(reversed(poly))


def _hinge_edge_insets(shape, plate, d: float) -> list[float]:
    """Per edge of ``plate`` (CCW order): ``d`` where the edge lies on one of its hinge or seam lines, else 0."""
    lines = [(h.a, h.b) for h in shape.hinges if plate.name in (h.parent, h.child)]
    lines += [(sm.a, sm.b) for sm in shape.seams if plate.name in (sm.plate1, sm.plate2)]
    P = _ccw(plate.polygon)
    out = []
    for k in range(len(P)):
        a, b = np.asarray(P[k], float), np.asarray(P[(k + 1) % len(P)], float)
        on = False
        for la, lb in lines:
            la, lb = np.asarray(la, float), np.asarray(lb, float)
            u = (lb - la) / np.linalg.norm(lb - la)
            off = lambda q: abs(float(np.cross(u, q - la)))
            if off(a) < 1e-6 and off(b) < 1e-6:
                on = True
        out.append(d if on else 0.0)
    return out


def write_shape_usd(shape, out_path: str | Path, *, density: float = 2.0, self_inset: float | None = None,
                    hinge_edge_inset: float = 0.0, filter_joined: bool = False, hinged_collide: bool = False,
                    self_adjacent: bool = False, self_hinge_buffer: float = 0.0,
                    backward_limit: float | None = None, cut_seams: bool = False,
                    soft_seams: tuple[float, float] | None = None) -> Path:
    """Write ``shape`` as a floating-base USD articulation at ``out_path``.

    ``soft_seams`` (k [1/s^2], d [1/s]): each seam is two soft point joints at its ends (``_soft_point_joint``)
    instead of a rigid revolute loop -- free bending about the crease, a little in-plane give.

    ``cut_seams``: the design's seams (loop-closing creases) get NO joint -- the plates on either side are free to
    part and slide past each other (still filtered from each other's contact): a sheet that is cut along them.

    ``density`` is per AREA [kg/m^2], as ``VbdClothCfg.density`` -- every pool sheet weighs 20 g.
    ``self_inset`` (``rigid_cloth.self_collision``): also give every plate a ``SELF_COLLIDER`` -- its slab
    inset by this much [m] -- for plate-plate contact. ``hinge_edge_inset``: move each plate's padded collider
    this far [m] in from its hinge and seam lines. ``filter_joined``: no contact between plates joined by a
    hinge or seam (PhysX collides jointed links otherwise), for plate self-collision with one collider per plate (its padding then does not reach across a fold line).
    ``self_adjacent`` (with ``self_inset``): the self colliders of hinged / seamed plates collide too -- every plate pair
    is in contact; the inset leaves a collider-free band of 2 x ``self_inset`` along each crease, so a hinge bends
    back freely until the corners meet, then contact stops it (PhysX never collides a link with its parent, hence
    the separate self-collider links). ``self_hinge_buffer``: pull each self collider back a further this much [m]
    from its plate's hinge and seam lines only (a collider-free band of 2 x (inset + buffer) at every crease, the
    outer edges inset by ``self_inset`` alone).

    Hinge axes are written as the sheet line FROM ``Hinge.a`` TO ``Hinge.b``, which is not
    necessarily the fold_shapes axis (oriented so +angle folds UP). Where the two disagree the line is
    reversed here, so a positive joint angle in the simulator means the same as in ``fold_shapes``.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root = f"/{root_prim_name(shape)}"
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    palette = [(0.29, 0.56, 0.76), (0.31, 0.67, 0.51), (0.95, 0.68, 0.22), (0.59, 0.43, 0.78)]
    for i, plate in enumerate(shape.plates):
        path = f"{root}/{BODY_PREFIX}{plate.name}"
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        m, com, inertia = _mass(shape, plate, density)
        share = 1.0 - SELF_MASS_SHARE if self_inset is not None else 1.0
        m, inertia = m * share, np.asarray(inertia) * share
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(m))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*[float(x) for x in com]))
        diag, axes = _principal(inertia)
        mass.CreateDiagonalInertiaAttr(diag)
        mass.CreatePrincipalAxesAttr(axes)
        if plate.name == shape.root:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        color = (0.85, 0.35, 0.55) if plate.name == shape.root else palette[(i - 1) % len(palette)]
        if hinge_edge_inset > 0.0:
            _prism(stage, f"{path}/collision",
                   inset_polygon(_ccw(plate.polygon), _hinge_edge_insets(shape, plate, hinge_edge_inset)),
                   shape.thickness, color)
        else:
            _prism(stage, f"{path}/collision", plate.polygon, shape.thickness, color)
        if self_inset is not None:
            # The plate's thin plate-plate collider, on its own body fixed to the plate.
            poly = plate.polygon
            area2 = sum(poly[k][0] * poly[(k + 1) % len(poly)][1] - poly[(k + 1) % len(poly)][0] * poly[k][1]
                        for k in range(len(poly)))
            ccw = list(poly) if area2 > 0 else list(reversed(poly))
            spath = f"{root}/{SELF_BODY_PREFIX}{plate.name}"
            sprim = UsdGeom.Xform.Define(stage, spath).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(sprim)
            m_all, _c, i_all = _mass(shape, plate, density)
            smass = UsdPhysics.MassAPI.Apply(sprim)
            smass.CreateMassAttr(float(m_all * SELF_MASS_SHARE))
            smass.CreateCenterOfMassAttr(Gf.Vec3f(*[float(x) for x in com]))
            sdiag, saxes = _principal(np.asarray(i_all) * SELF_MASS_SHARE)
            smass.CreateDiagonalInertiaAttr(sdiag)
            smass.CreatePrincipalAxesAttr(saxes)
            d_edge = [float(self_inset) + x for x in _hinge_edge_insets(shape, plate, float(self_hinge_buffer))]
            _prism(stage, f"{spath}/{SELF_COLLIDER}", inset_polygon(_ccw(plate.polygon), d_edge), shape.thickness, color)
            fj = UsdPhysics.FixedJoint.Define(stage, f"{root}/joints/selfc_fix_{plate.name}")
            fj.CreateBody0Rel().SetTargets([path])
            fj.CreateBody1Rel().SetTargets([spath])

    UsdGeom.Scope.Define(stage, f"{root}/joints")
    lo, hi = shape.joint_range()
    if backward_limit is not None:   # rigid_cloth.hinge_backward_limit_deg: no hinge bends back further than this
        lo = max(lo, -float(backward_limit))
    for h in shape.hinges:
        _p, u = shape.axis(h.child)
        # Line direction a->b vs the fold-up axis u: reverse the line where they disagree.
        d = np.array([h.b[0] - h.a[0], h.b[1] - h.a[1]])
        a, b = (h.a, h.b) if float(d @ u[:2]) > 0.0 else (h.b, h.a)
        j = _revolute(
            stage,
            f"{root}/joints/{JOINT_PREFIX}{h.child}",
            f"{root}/{BODY_PREFIX}{h.parent}",
            f"{root}/{BODY_PREFIX}{h.child}",
            a,
            b,
            shape.hinge_z,
            limits=(lo, hi),
        )
        if hinged_collide:  # USD joints default to collisionEnabled = false: PhysX then skips this body pair
            j.CreateCollisionEnabledAttr(True)
        # Gains are Isaac Lab's (ImplicitActuatorCfg); the drive only has to EXIST so Newton builds an
        # actuator for the joint. Zero here, overwritten at spawn.
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
    if self_inset is not None:
        # Contact is filtered per BODY pair (PhysX also collides links joined by an articulation joint, and a
        # shape-level filter switches the whole body pair off). Plates (margin colliders) never meet any other
        # plate or any self body; self bodies meet each other except where their plates are hinged or seamed
        # together, so a hinge folds freely and only layers that are not joined stack.
        names = [pl.name for pl in shape.plates]
        joined = {frozenset((h.parent, h.child)) for h in shape.hinges} | {frozenset((sm.plate1, sm.plate2)) for sm in shape.seams}
        mode = os.environ.get("RC_SELF_FILTER_MODE", "all")  # debug: all | plates_only | none
        for a_ in names:
            if mode == "none":
                break
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{BODY_PREFIX}{a_}")).CreateFilteredPairsRel()
            for b_ in names:
                if b_ != a_:
                    rel.AddTarget(f"{root}/{BODY_PREFIX}{b_}")
                if mode == "all" or (mode == "joined" and (b_ == a_ or frozenset((a_, b_)) in joined)):
                    rel.AddTarget(f"{root}/{SELF_BODY_PREFIX}{b_}")
            if mode == "none":
                continue
            srel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{SELF_BODY_PREFIX}{a_}")).CreateFilteredPairsRel()
            for b_ in names:
                if b_ != a_ and frozenset((a_, b_)) in joined and not self_adjacent:
                    srel.AddTarget(f"{root}/{SELF_BODY_PREFIX}{b_}")
    if filter_joined and self_inset is None:
        for h in shape.hinges:
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{BODY_PREFIX}{h.parent}")).CreateFilteredPairsRel()
            rel.AddTarget(f"{root}/{BODY_PREFIX}{h.child}")
        for sm in shape.seams:
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{BODY_PREFIX}{sm.plate1}")).CreateFilteredPairsRel()
            rel.AddTarget(f"{root}/{BODY_PREFIX}{sm.plate2}")
    if cut_seams and self_inset is None and not filter_joined:
        # CUTS: the two plates of a cut share an edge but no joint, so PhysX would collide them (it only skips
        # parent-child links) -- flush along the cut, inside each other's contact shell, they push apart at rest
        # (2026-12-01: curated cut strips, 10 sheets 1-4 deg apart at reset). Filtered like hinged neighbours.
        for sm in shape.seams:
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{BODY_PREFIX}{sm.plate1}")).CreateFilteredPairsRel()
            rel.AddTarget(f"{root}/{BODY_PREFIX}{sm.plate2}")
    if shape.seams:
        # Loop-closed designs (n-mesh): plates that touch only at a corner and share no hinge or seam would overlap
        # there by the slab and push apart from the first step -- filter those pairs (designs without seams unchanged).
        joined_ = {frozenset((h.parent, h.child)) for h in shape.hinges} | {frozenset((sm.plate1, sm.plate2)) for sm in shape.seams}
        vkey = lambda v: (round(float(v[0]), 7), round(float(v[1]), 7))  # noqa: E731
        verts = {pl.name: {vkey(v) for v in pl.polygon} for pl in shape.plates}
        names_ = [pl.name for pl in shape.plates]
        for i_, a_ in enumerate(names_):
            touch = [b_ for b_ in names_[i_ + 1:] if frozenset((a_, b_)) not in joined_ and verts[a_] & verts[b_]]
            if touch:
                rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{BODY_PREFIX}{a_}")).CreateFilteredPairsRel()
                for b_ in touch:
                    rel.AddTarget(f"{root}/{BODY_PREFIX}{b_}")
    if soft_seams is not None and not cut_seams:
        ks, ds = soft_seams
        for k, sm in enumerate(shape.seams):
            for e, pt in enumerate((sm.a, sm.b)):
                jj = _soft_point_joint(stage, f"{root}/joints/{SEAM_PREFIX}{k}_{e}", f"{root}/{BODY_PREFIX}{sm.plate1}",
                                       f"{root}/{BODY_PREFIX}{sm.plate2}", pt, shape.hinge_z, ks, ds)
                jj.CreateExcludeFromArticulationAttr(True)
    for k, s in enumerate([] if (cut_seams or soft_seams is not None) else shape.seams):
        j = _revolute(
            stage,
            f"{root}/joints/{SEAM_PREFIX}{k}",
            f"{root}/{BODY_PREFIX}{s.plate1}",
            f"{root}/{BODY_PREFIX}{s.plate2}",
            s.a,
            s.b,
            shape.hinge_z,
        )
        j.CreateExcludeFromArticulationAttr(True)
    stage.GetRootLayer().Save()
    return out_path


def _mass(shape, plate, density):
    """``fold_shapes.plate_mass_properties`` from whichever module defined ``shape``.

    Looked up rather than imported: the env imports ``fold_shapes`` as a package member and the
    tests load it by path (so the package ``__init__`` and its Kit imports never run), and the two
    are different module objects. Either way it is the module the shape came from.
    """
    import sys

    return sys.modules[type(shape).__module__].plate_mass_properties(
        plate, shape.thickness, density
    )


def scale_builder_world(
    builder, body_ids, joint_ids, shape_ids, s_xy: float, s_z: float = 1.0
) -> None:
    """Resize one world's copy of a pool shape IN A NEWTON BUILDER: ``s_xy`` in-plane, ``s_z`` in
    thickness, about the sheet origin. Called from a per-world replication hook, before finalize.

    Why here and not at reset, like the rest of the physics DR: Newton does not re-read a convex
    mesh's ``shape_scale`` after finalize (measured: a 3x thicker plate rested at exactly the same
    height), and even at build time ``shape_scale`` alone leaves mass, inertia and hinge positions at
    the 10 cm values -- a 2x plate then rested in a 2 deg V with corners 2 mm through the table. So
    every quantity that carries a length is rewritten together:

      * collision/visual meshes -- replaced by meshes with scaled VERTICES (scale stays 1), so
        nothing downstream has to honour a scale field;
      * mass ``x s_xy^2`` (density is per AREA), centre of mass, inertia ``x s_xy^4`` in-plane
        (the slab's own ``m t^2 / 12`` term is negligible at these thicknesses);
      * every joint's parent/child anchor -- hinges AND seam loop joints -- so the axes stay on
        the plate edges they belong to.

    Plate frames all sit at the sheet origin (see the module docstring), so scaling about each
    body's own origin IS scaling about the sheet's.
    """
    import newton
    import warp as wp

    S = np.array([s_xy, s_xy, s_z], dtype=float)
    for i in shape_ids:
        src = builder.shape_source[i]
        if src is None or not hasattr(src, "vertices"):
            continue
        builder.shape_source[i] = newton.Mesh(
            np.asarray(src.vertices) * S,
            np.asarray(src.indices),
            compute_inertia=False,
            is_solid=True,
        )
        builder.shape_scale[i] = (1.0, 1.0, 1.0)
    m2 = s_xy * s_xy
    for b in body_ids:
        mass = float(builder.body_mass[b]) * m2
        builder.body_mass[b] = mass
        builder.body_inv_mass[b] = 1.0 / mass if mass > 0.0 else 0.0
        builder.body_com[b] = wp.vec3(*(np.array(builder.body_com[b], dtype=float) * S))
        inertia = np.array(builder.body_inertia[b], dtype=float).reshape(3, 3) * (m2 * s_xy * s_xy)
        builder.body_inertia[b] = wp.mat33(*inertia.ravel())
        builder.body_inv_inertia[b] = wp.mat33(*np.linalg.inv(inertia).ravel())
    for j in joint_ids:
        for attr in ("joint_X_p", "joint_X_c"):
            x = getattr(builder, attr)[j]
            p = np.array(x[:3], dtype=float) * S
            getattr(builder, attr)[j] = wp.transform(
                wp.vec3(*p), wp.quat(*np.array(x[3:7], dtype=float))
            )
