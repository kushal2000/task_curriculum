"""Configuration of the rigid backend: the fold-shape pool of hinged plates, on PhysX.

Isaac Sim 5.1 / Isaac Lab 2.3 (``.venv_isaacsim``). ``RigidClothEnvCfg`` is the task's
``ClothEnvCfg`` (whose ``cloth`` block is the sheet the plates stand in for) plus three blocks:
``rigid_cloth`` (plate physics; its DR is ``domain_randomization.cloth``), ``fold_pool`` (which
shapes, how big, folded starts) and ``physx_chain`` (how contacts are expressed in PhysX). Values:
``config/task.yaml`` (``common`` + ``rigid``).
"""

from __future__ import annotations

import math
from dataclasses import MISSING

from isaaclab.utils import configclass

from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs

from .env import ClothEnvCfg

__all__ = [
    "CLOTH_FOLD_LIFT", "FoldPoolCfg", "GoalTaskCfg", "PhysxChainCfg", "RigidClothCfg", "RigidClothEnvCfg",
]

#: The VBD cloth's fold-target lift [m]: its self-contact radius (``VbdClothCfg.self_contact_radius``).
CLOTH_FOLD_LIFT = 0.002


@configclass
class PhysxChainCfg:
    """How the plates' contacts are expressed in PhysX terms."""

    slat_friction_combine: str = MISSING
    """Friction combine mode on every slat (plate) collider.

    Newton reproduces the cloth's per-pair friction with MJWarp geom priority (slat 1, fingertip 2).
    PhysX has no priority; it has combine modes, and when two differ the higher one wins
    (average < min < multiply < max). Slats at ``min`` with ``rigid_cloth.slat_friction`` (0.354) feel
    min(0.354, 0.5) = 0.354 against the table and the robot links; fingertips at ``max`` with
    ``rigid_cloth.fingertip_slat_friction`` (0.612) win against the slats (0.612) and against the table
    (max(0.612, 0.5) = 0.612) -- the same four pairs Newton's priority rule produces."""

    fingertip_friction_combine: str = MISSING
    """Friction combine mode on the fingertip colliders; see ``slat_friction_combine``."""

    friction_model: str = MISSING
    """How contact friction is set up.

    ``"priority"``: the cloth-matched model above -- slats ``min`` at ``rigid_cloth.slat_friction``,
    fingertips ``max`` at ``rigid_cloth.fingertip_slat_friction``, everything else PhysX's default
    0.5; fixed, friction DR refused.

    ``"cloth_min"``: slats ``min`` at ``rigid_cloth.slat_friction``; the WHOLE robot at
    ``assets.finger_tip_friction`` and the table at ``assets.table_friction``, both average-mode
    (tensor-API written). Pairs: cloth-table = min(slat, table), cloth-robot = min(slat, robot),
    robot-table = (robot + table) / 2. Each of the three can be drawn per env ONCE at startup
    (``domain_randomization.cloth.{slat,robot,table}_friction_scale``), quantised to
    ``friction_buckets`` values: PhysX caps a scene at 64K materials and the slats need one USD
    material (with its combine mode) per bucket."""

    friction_buckets: int = MISSING
    """Distinct values per randomised friction under ``friction_model: cloth_min``."""

    friction_seed: int = MISSING
    """Seed of the per-env friction draw under ``friction_model: cloth_min``."""

    contact_offset_margin: float = MISSING
    """A slat's PhysX contact offset is its rest offset (the 7 mm ``rigid_cloth.contact_radius``) plus
    this [m]. PhysX starts generating contacts at the contact offset and holds them at the rest
    offset, so this is how early a contact is seen, not where the surface is."""
    robot_contact_offset: float | None = None
    """[m] The robot colliders' PhysX contact offset; ``None``: the converter default (2 mm). The press
    evaluation (2026-11-28) found smaller offsets both cheaper and better against fingers passing through
    the 1-5 mm plates (fewer speculative contacts)."""

    contact_offset_follows_rest: bool = MISSING
    """With the rest offset drawn per episode (``domain_randomization.cloth.contact_radius_offset``):
    true writes each env's contact offset as ITS rest offset + ``contact_offset_margin``; false keeps
    one contact offset for the run, above the largest rest offset DR can draw
    (``contacts.contact_offset``)."""

    solver_position_iterations: int = MISSING
    """Each plate articulation's TGS position iterations. 8, as the robot's."""

    solver_velocity_iterations: int = MISSING
    """Each plate articulation's TGS velocity iterations. 0, as the robot's."""

    hinge_armature: float = MISSING
    """Hinge armature on PhysX [kg m^2], replacing ``rigid_cloth.joint_armature`` (1e-5); 0 keeps that.

    At 1e-5 -- about the plate's own inertia about its hinge -- PhysX's reduced-coordinate solve
    leaks a fingertip's squeeze into the hinge: pressing one plate flat on the table makes the OTHER
    plate jump 5-6 cm (Newton: no jump; the cloth: no lift). Policies trained from scratch on PhysX
    learned to fold with that jump and folded the cloth 3-6% of the time. At 1e-3 the untouched plate
    stays within 3 mm, passive physics (rest height, friction, hinge release, half fold) is
    unchanged, and stage 1 trained here folds the cloth as often as Newton-trained stage 1 (55% / 45%
    vs 52% / 43%). 3e-4 still leaks enough to halve that (24% pinned). See docs/reports/4_physx/physx_port.md."""

    slat_compliant_stiffness: float = MISSING
    """PhysX compliant-contact spring on every slat contact (table, robot, fingertips); 0 = rigid.

    Per unit mass when ``slat_compliant_acceleration`` [1/s^2], else [N/m]. MJWarp's contacts are
    soft constraints (solref/solimp) while PhysX's are rigid; this is the PhysX knob that softens a
    slat's contacts the same way, for calibrating how a fingertip pressing a plate behaves."""

    slat_compliant_damping: float = MISSING
    """Damping of the compliant contact above [1/s per unit mass, or N s/m]."""

    slat_compliant_acceleration: bool = MISSING
    """Read ``slat_compliant_stiffness`` / ``_damping`` per unit mass (MuJoCo's solref is too)."""

    slat_max_depenetration_velocity: float = MISSING
    """Cap on how fast PhysX pushes a slat out of a penetration [m/s]; 0 = leave the converter's.

    A fingertip driven down onto a plate lying on the table squeezes it, and an uncapped
    depenetration shoots the plate out of the sandwich -- the "flick" a PhysX-trained policy learns
    to fold with, which neither a cloth nor the Newton chain allows."""

    gpu_patches_per_env: int = 48
    """PhysX GPU contact-patch buffer per env (``sim.physx.gpu_max_rigid_patch_count`` is raised to at
    least this times ``num_envs``). The pool needed ~16/env at 12288 envs before the hand touched
    anything; the default buffer (163840) overflowed there."""

    gpu_contacts_per_env: int = 256
    """Likewise for ``gpu_max_rigid_contact_count``."""

    gpu_pairs_per_env: int = 128
    """Likewise for ``gpu_found_lost_pairs_capacity`` and ``gpu_total_aggregate_pairs_capacity``."""

    size_quantum: float = MISSING
    """Per-env sheet sizes are quantised to this [m], and one USD per distinct size and shape is
    written. PhysX parses every env on its own (``replicate_physics: false``), so envs can
    simply reference differently sized sheets -- no per-world builder hook as on Newton."""


@configclass
class RigidClothCfg:
    """The plates' physical parameters (every pool shape shares them)."""

    density: float = MISSING
    """Surface density [kg/m^2], PER AREA -- the same number and the same units as
    ``VbdClothCfg.density``, so the two manipulands have the same total mass (20 g for a 100 mm sheet).
    Split across a shape's plates in proportion to their areas (``assets.write_shape_usd``)."""

    joint_armature: float = MISSING
    """Rotational inertia added to each hinge DOF [kg m^2]. **Load-bearing for stability.**

    A slat is 2-6 mm thick, so its inertia about a hinge axis is of order ``1e-8 kg m^2``. At the
    env's ``sim.dt = 1/120`` that mass matrix is too ill-conditioned to integrate: measured from a
    dead stop in FREE FALL (no contact possible), joint velocity reached 1.3e3-4.9e3 rad/s on the
    FIRST step and the hinges flew past their +-90 deg limits to 1648 deg. Every variant diverged
    within 2-7 steps and took the robot with it.

    Armature adds a diagonal term to the mass matrix, which is the standard MuJoCo remedy for
    exactly this, and the sweep in ``docs/reports/2_rigid_chain/rigid_cloth_approximation.md`` picks the smallest
    value that is stable -- smallest because armature is *fictitious* inertia: it makes the chain
    bend more sluggishly than its geometry says, and a cloth's bending inertia really is negligible.
    So this is the model's largest deliberate departure from the thing it approximates, alongside the
    fingertip friction.

    On PhysX ``physx_chain.hinge_armature`` replaces it."""

    joint_damping: float = MISSING
    """Hinge viscous damping [N m s / rad], applied as an Isaac Lab **actuator** gain.

    Not the URDF's ``<dynamics damping>``: that value does not survive URDF -> USD -> Newton (the
    model reports ``joint_damping = 0.0`` for every slat hinge however the URDF is written), so
    setting it there looks applied and is not. ``URDF_DEFAULTS["joint_damping"]`` is pinned at 0.0
    to keep the two from appearing to disagree, and this field is what actually damps.

    **Not calibrated against the cloth.** The sheet's bending damping is ``edge_kd = 1.0e-3`` per
    mesh edge and the map from that to a per-hinge value depends on how many edges a hinge stands
    in for. Chosen with ``joint_armature`` in the stability sweep instead."""

    joint_stiffness: float = MISSING
    """Hinge spring stiffness [N m / rad], applied as an Isaac Lab actuator gain against a zero
    target. Zero means a limp chain: it holds no shape of its own and drapes under gravity alone.

    A cloth is not limp -- it has bending rigidity ``D = E h^3 / (12 (1 - nu^2))`` -- and
    :func:`rigid_cloth.plate_joint_stiffness` converts a plate rigidity into the equivalent
    per-hinge spring. Left at zero because the cloth's own bending is itself nearly zero
    (``edge_ke = 8.0e-4``, and measurements said the response saturates by 0.05), so a limp chain is
    the closer match until someone runs the cantilever test on both."""

    joint_yield_deg: float = MISSING
    """Hinge yield angle [deg]; 0 = elastic. A hinge bent further than this from its rest angle
    drags the rest angle along, so the spring (``joint_stiffness``) returns at most
    ``stiffness x yield`` and a fold let go rests at ``180 - yield`` deg or closer
    (``backends/rigid/plasticity.py``; the VBD sheet's ``plastic_yield_curvature`` on one hinge).
    Needs a hinge spring to mean anything."""

    slat_friction: float = MISSING
    """Friction a plate feels against the table and the robot links. task.yaml's 0.354 is the VBD
    cloth's effective value against the table, ``sqrt(0.25 * 0.5)`` -- Newton's VBD mixes a
    particle's ``soft_contact_mu`` with a shape's by geometric mean."""

    fingertip_slat_friction: float = MISSING
    """Friction a plate feels against a fingertip (``physx_chain.friction_model: priority`` only).
    task.yaml's 0.612 is the cloth's value against the 1.5 fingertip, ``sqrt(0.25 * 1.5)``."""

    contact_radius: float = MISSING
    """Outward collision offset [m] on every plate (PhysX rest offset). task.yaml's 7 mm matches the
    cloth: ``cloth.thickness / 2 - plate thickness / 2`` = 8 - 1 mm.

    The VBD sheet collides through particles of radius ``cloth.thickness / 2`` = 8 mm, so it rests
    with its mid-plane 8 mm above the table and a fingertip meets it 8 mm above that. A 2 mm plate
    with a 7 mm margin puts both where the cloth's are. Plate-plate contact would sum two margins,
    so those pairs are off whenever this is nonzero (articulation self-collision disabled)."""

    self_collision: bool = False
    """Plate-plate contact without the margin restricting the hinges. Each plate gets a second collider,
    ``self_collision``: the plate's own slab (no margin), inset by ``self_collision_inset`` from its edges,
    PhysX rest offset ``self_collision_rest_offset``. Plates touch each other only through these thin
    shapes (two layers rest ``2 x self_collision_rest_offset`` + a plate thickness apart); the margin-inflated
    ``collision`` shapes keep meeting the robot and the table exactly as before and are filtered from every
    other plate's colliders (shape-level FilteredPairsAPI in the asset). Articulation self-collision is on;
    hinged and seamed neighbours are filtered pairs (PhysX does collide jointed links otherwise), so a hinge
    folds freely through its neighbour -- the inset keeps plates that only share a corner apart at rest. Hinge limits are unchanged (+-180 deg). PhysX backend only."""

    self_collision_adjacent: bool = False
    """With ``self_collision``: hinged (and seamed) plates collide too, through their self colliders -- every plate
    pair; ``self_collision_inset`` is then the half-width of the collider-free band along each crease."""
    self_collision_hinge_buffer: float = 0.0
    """[m] With ``self_collision``: each self collider is pulled back this much further from its hinge and seam
    lines only, so every crease has a collider-free band of 2 x (``self_collision_inset`` + this) and a fold can
    turn (back bends included) before the neighbouring plates meet."""
    self_collision_hinge_buffer_slabs: float = 0.0
    """Added to ``self_collision_hinge_buffer``: this many of the geometry's own slab thicknesses. A crease band of
    g = 2 x (inset + buffer) lets a top-face hinge bend back to 2 atan(g / 2t) below 90 deg and, once g >= 2t, to
    180 - atan(2t / g): 1.0 (g ~ 2t) reaches ~135 deg on every slab."""
    self_collision_rest_offset: float = 0.001
    hinge_backward_limit_deg: float | None = None
    """[deg] Every hinge's lower limit: no hinge bends back past -this (None: the design's own range). Hinged plates
    never collide (PhysX does not collide a link with its parent), so this is what stops a strip swinging back
    through its neighbour."""
    hinge_centre_stiffness_scale: float = 1.0
    """Multiplies the material stiffness of the centre crease (a hinge on the sheet's x = 0 line)."""
    hinge_flap_stiffness_scale: float = 1.0
    """Multiplies the material stiffness of every other crease (flaps, strips)."""
    hinge_centre_damping_scale: float = 1.0
    """Multiplies the material damping of the centre crease."""
    hinge_flap_damping_scale: float = 1.0
    """Multiplies the material damping of every other crease."""
    hinge_flap_scale_per_joint: bool = False
    """With the flap ``*_scale_range``s: every flap crease draws its own scale (differential flaps), not one per env."""
    hinge_centre_stiffness_scale_range: list | None = None
    """[lo, hi] per env per reset, log-uniform, on top of ``hinge_centre_stiffness_scale``; None: off."""
    hinge_flap_stiffness_scale_range: list | None = None
    """[lo, hi] per env per reset, log-uniform, on top of ``hinge_flap_stiffness_scale``; None: off."""
    hinge_centre_damping_scale_range: list | None = None
    """[lo, hi] per env per reset, log-uniform, on top of ``hinge_centre_damping_scale``; None: off."""
    hinge_flap_damping_scale_range: list | None = None
    """[lo, hi] per env per reset, log-uniform, on top of ``hinge_flap_damping_scale``; None: off."""
    hinge_stiffness_profile: list | None = None
    """Per-hinge stiffness factors ACROSS the sheet (2026-12-01, the v18 red-team): a list read from the sheet's -x
    edge to its +x edge, e.g. [1, 0.7, 0.5, 0.3, 0.5, 0.7, 1] -- soft in the middle. A shape's hinges, ordered by
    where their lines cross the fold direction (x of the line's midpoint), take the list's values at evenly spaced
    positions (linear interpolation: 7 values on strips8's 7 hinges are used as they are, on 15 hinges they are
    interpolated). On top of the centre / flap scales. None: off."""
    hinge_damping_profile: list | None = None
    """As ``hinge_stiffness_profile``, for the hinges' damping."""
    air_drag_cd: float = 0.0
    """Air drag on every plate, every physics substep (PhysX has no air): F = -1/2 rho Cd A (v.n)|v.n| n along the
    plate normal at its centre of mass, and the matching flapping torque. 1.2: a flat plate face-on (a 10 g 23 x 23 cm
    sheet then falls flat at ~1.6 m/s, as denim does). 0: off."""
    air_density: float = 1.2
    """[kg/m^3] Air density for ``air_drag_cd``."""
    plate_linear_damping: float | None = None
    """[1/s] Every plate's PhysX linear damping (velocity decay), a crude air drag (PhysX has none): a plate falling
    under gravity alone reaches g / this (6: 1.6 m/s, a 10 g 23 x 23 cm denim sheet falling flat). Isotropic and
    linear in speed, unlike real drag on a sheet. None: PhysX's default (0)."""
    plate_angular_damping: float | None = None
    """[1/s] Every plate's PhysX angular damping. None: PhysX's default (0.05)."""
    cut_seams: bool = False
    soft_seam_stiffness: float = 0.0
    """[1/s^2] > 0: every seam (loop-closing crease) is two SOFT point joints at its ends -- acceleration springs on the
    three translations, every rotation free -- instead of a rigid revolute loop: the crease bends freely and the plates
    may part / slide a little (in-plane give: bunching), which a rigid loop forbids (and fights: the 16-triangle mesh
    locked at crossings and popped). 0: rigid seams (or cuts)."""
    soft_seam_damping: float = 0.0
    """[1/s] Damping of the soft seam springs."""
    """Seamed designs (n-mesh, cross4, ...): no joint at the seams -- the sheet is CUT there, its plates free to part
    and slide over each other (no in-plane stiffness across a seam). For evals of cloth bunching under a palm."""
    filter_hinged: bool = True
    """With contact radius 0 (plates collide with each other): switch contact off between plates joined by a hinge
    or seam. False: hinged plates collide too (``hinge_collider_gap`` then decides how far a hinge can turn)."""
    hinge_collider_gap: float = 0.0
    """[m] Without ``self_collision``: no collider within this distance of a plate's hinge and seam lines (the
    plate's collider is inset there), so hinged plates can turn past each other near the crease."""
    """[m] PhysX rest offset of the ``self_collision`` shapes: two stacked layers rest 2 x this + the plate
    thickness apart (VBD's cloth-cloth contact: 2 x ``self_contact_radius`` = 4 mm)."""

    self_collision_inset: float = 0.002
    """[m] How far each ``self_collision`` shape is pulled in from its plate's edges, so plates that share
    only a corner (cross4, corners8) are not in contact at rest. Must exceed ``self_collision_rest_offset``."""

    def check(self) -> None:
        if self.self_collision and self.self_collision_inset <= self.self_collision_rest_offset:
            raise ValueError("self_collision_inset must exceed self_collision_rest_offset (corner neighbours touch at rest)")
        if self.density <= 0.0:
            raise ValueError(f"density must be positive, got {self.density}")
        if self.joint_damping < 0.0:
            raise ValueError(f"joint_damping must be >= 0, got {self.joint_damping}")
        if self.joint_armature < 0.0:
            raise ValueError(f"joint_armature must be >= 0, got {self.joint_armature}")
        if self.joint_stiffness < 0.0:
            raise ValueError(f"joint_stiffness must be >= 0, got {self.joint_stiffness}")
        for name in ("joint_yield_deg", "slat_friction", "fingertip_slat_friction", "contact_radius"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"rigid_cloth.{name} must be >= 0, got {getattr(self, name)}")


@configclass
class GoalTaskCfg:
    """One-fold goal tasks on the pool (``mdp/goal_tasks.py``): each env is given a start state and
    the state one fold further on as its goal, so a goal can be shown to a point-cloud student as a
    cloud of the folded sheet."""

    mode: str = MISSING
    """``off``: the stage-1 task as it always was, no goal tables. ``half_fold``: the same task (flat
    start, the half fold; observations unchanged) with the goal tables built, so the goal cloud,
    ``accept_lookalike`` and the travel sector are available. ``any_fold``: every episode starts
    from a random reachable folded state (each hinge flat or fully folded, flat included,
    ``mdp/geometry/fold_states.py``) and the goal is that state plus ONE more fold; the keypoints
    the policy observes are on the piece that fold moves."""

    accept_lookalike: bool = MISSING
    """Success and the dense fold reward accept every folded state that looks like the goal from
    above (any position, any direction, any equivalent crease), not only the designated fold."""

    sector_deg: float = MISSING
    """Width of the sector the designated fold's travel direction (env frame, the way the moving
    piece goes) is drawn in at reset; 360 = the sheet's own uniform yaw."""

    sector_centre_deg: float = MISSING
    """Centre of that sector. 180 = -x, the travel direction of the half fold at yaw 0."""

    sector_margin_deg: float = MISSING
    """Left free at each end of the sector."""

    placement: str = "live"
    """``live``: the goal rides on the part the fold leaves in place, every step (with ``on_table``: its planar
    pose only). ``random`` (goal_random, ``mdp/goal_random.py``): every geometry gets fixed configurations at
    startup -- a start pose, a material and, for a move, an offset -- each a complete problem: fold the flat sheet
    in place, or move the folded sheet by the offset. Each episode runs one, picked by Success Guided Sampling
    (``mdp/goal_curriculum.py``). Needs ``on_table`` and ``fold_pool.spawn_on_table``."""
    fold_c_edges: list = [0.008, 0.014, 0.024, 0.04]
    """[m] goal_random fold buckets: bending-length bins (log-uniform inside a bin)."""
    fold_w_edges: list = [0.06, 0.17, 0.5]
    """[kg/m^2] goal_random fold buckets: areal-density bins (uniform inside; mass scale = w / rigid_cloth.density)."""
    fold_tau_edges: list = [0.1, 0.25, 0.6]
    """[s] goal_random fold buckets: bending-time bins (log-uniform inside)."""
    fold_frac_edges: list | None = None
    """goal_random partial folds (2026-12-02): fold-fraction bins, e.g. [0.25, 0.5, 0.75, 1.0] -- a fold-in-place goal
    is the moving piece turned ``f`` x its fold about the crease (the passive hinges flat), ``f`` uniform inside a
    bin, plus one more bin, ``f = 1`` exactly (the stored full fold). A bin is drawn per episode by its own Success
    Guided Sampler (per geometry group, independent of the material bucket). None: full folds only. Ignored with
    ``random_fold_only`` (evaluation: full folds)."""
    fold_yaw_edges_deg: list = [-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0]
    """[deg] goal_random fold buckets: start-heading bins (uniform inside). Buckets are the Cartesian product of the
    four; the move case is one more bucket (any material that holds the fold, any heading, any offset)."""
    random_max_dist: float = 0.15
    """[m] A move configuration's offset distance is uniform in [0, this], any direction; its turn uniform in
    -180..180 deg (about the in-place part's centroid)."""
    sgs_history: int = 100
    """Success Guided Sampling (arXiv 2610.12465): a configuration's success estimate is the mean of its last
    this-many outcomes: the most recent ones across all envs of all GPUs (pooled every 16 steps)."""
    sgs_target: float = 0.5
    """SGS: the success rate sampling favours (the Beta kernel's mode)."""
    sgs_kappa: float = 1.0
    """SGS: the kernel's sharpness."""
    sgs_eps: float = 1.0e-4
    """SGS: floor that keeps every configuration's probability nonzero."""
    sgs_temperature: float = 2.0
    """SGS: softmax temperature over the log weights."""
    partial_lock_prob: float = 0.5
    """design_buckets name ``partial``: every hinge off the centre line is locked (welded) with this probability,
    drawn per env per reset -- the sheet becomes random coarse rigid pieces (``own``: all free; ``simple``: all
    welded). For the expressive sheet (usheet), 2026-12-01."""
    sgs_min_fold_share: float = 0.0
    """SGS: the least share of draws that go to fold-in-place buckets (0: none, SGS alone sets the fold / move mix).
    When SGS gives folds less, the fold buckets are scaled up together (and the moves down) to this share, each
    keeping its SGS weight within its case. For runs whose fold-in-place stays at 0% while moves succeed: SGS
    starves the 0% folds (v19 2+4 runs, 2026-11-30: fold share 15-18% for 8 h, vs 55% once simple's folds rose).
"""
    hold_limit_table: str | None = None
    """goal_random: a CSV (design, length, width, slab, c_max) of MEASURED fold-hold limits per geometry
    (tests/fold_hold_check.py, experiments/nov28_fold_hold/build_hold_table.py), relative to the repo root. Set: it
    replaces the analytic limit and bars / clips the FOLD buckets as well as the moves (a fold that springs open on
    release is not a reachable goal). Every env's geometry must be in it."""
    design_buckets: list | None = None
    """goal_random: the designs a bucket chooses from at every reset, each emulated on the env's own pool shape by
    locking the hinges not on the design's crease lines (``fold_pool.emulate_design``'s mechanism, per env per
    episode): e.g. [box2-top-both, strips4-top-both, strips8-top-both] on ``shapes: [strips8-top-both]``, or
    [box2-top-both, own] on the 2flaps_any shapes (``own``: the shape itself, nothing locked). Every shape must hold
    every named design's creases. None: the env's design, fixed (no design dim)."""
    start_xy_bins: int = 1
    """goal_random: the fold start centre's position as a bucket dimension, this many bins per table axis (3: a 3 x 3
    grid) over the sheet's own feasible placement range at its heading (near / mid / far thirds); 1: uniform."""
    move_xy_buckets: bool = False
    """With ``start_xy_bins`` > 1: the move buckets get the start-position bins too (as many move as fold buckets)."""
    sgs_group_by_geometry: bool = True
    """SGS success estimates per geometry bin (each env draws from its own bin's buckets); False: ONE set of buckets
    shared by every geometry (the estimates average over sheets; each fills ~G x faster)."""
    geometry_length_bins: int = 3
    """SGS geometry bins along the sheet's length (with ``sgs_group_by_geometry``)."""
    geometry_slab_bins: int = 3
    """SGS geometry bins along the slab thickness."""
    geometry_width_bins: int = 3
    """goal_random: the SGS geometry bins are design x length x WIDTH x slab, 3 bins each (equal-width over the
    configured ranges); 1: width not binned (design x length x slab, as before 2026-11-28)."""
    move_yaw_buckets: bool = False
    """goal_random: give the move buckets the fold buckets' start-heading bins too (material x heading), so there
    are as many move as fold buckets and uniform sampling starts at 50/50 fold / move. Off: one move bucket per
    material, its heading uniform over the full circle."""
    random_move_only: bool = False
    """goal_random, debugging: draw only move buckets (a sheet that cannot hold any move material folds)."""
    random_fold_only: bool = False
    """Evaluation: draw fold buckets only (flat start, fold in place); moves only where no fold holds."""
    random_min_move: float = 0.012
    """[m] A move configuration's goal is at least this far (farthest particle) from its folded start: never already
    solved."""
    random_hold_margin: float = 0.5
    """A move configuration's material holds the fold shut under its own weight with this margin
    (``goal_curriculum.fold_holds``); a stiffer draw is redrawn."""
    random_start_deg: float = 179.9
    """[deg] Fold angle of a folded start (just short of the joint limit)."""

    on_table: bool = False
    """Place the goal on the table: only the planar pose (x, y, yaw) of the part the fold leaves in place
    carries it, at that part's height at the episode's start (flat on the table). False: its full 6-DoF
    pose, so a sheet lifted off the table carries its goal with it -- a fold in the air scores."""

    def check(self, init_fold_prob: float) -> None:
        if self.mode not in ("off", "half_fold", "any_fold"):
            raise ValueError(f"fold_pool.goal_task.mode must be off, half_fold or any_fold, got {self.mode!r}")
        if not 0.0 < float(self.sector_deg) <= 360.0:
            raise ValueError(f"fold_pool.goal_task.sector_deg must be in (0, 360], got {self.sector_deg}")
        if self.mode == "any_fold" and float(init_fold_prob) > 0.0:
            raise ValueError("fold_pool.goal_task.mode=any_fold draws its own folded starts; set init_fold_prob to 0")
        if self.mode == "off" and (self.accept_lookalike or float(self.sector_deg) < 360.0):
            raise ValueError("fold_pool.goal_task.accept_lookalike / sector_deg need mode half_fold or any_fold")


@configclass
class FoldPoolCfg:
    shapes: list[str] = MISSING
    """Pool members, by ``fold_shapes.POOL`` name. Each env carries ALL of them every episode and
    uses one; the rest are parked. Order is the order of the per-shape logs."""

    weights: list[float] | None = MISSING
    """Relative draw probabilities, one per shape. ``None`` is uniform."""

    fold_lift_from_ply_gap: bool = MISSING
    """Lift the fold target by the pool's ply gap (0 mm for mid-plane hinges) instead of the VBD
    cloth's (``CLOTH_FOLD_LIFT``, its self-contact radius, 2 mm). The gap must agree across the pool: the target is built once for
    every env."""

    park_distance: float = 3.0
    """How far (+y, from the env origin) the parked shapes hover [m]. Only has to clear this env's
    own robot and table: worlds never collide, so another env's shapes are never in the way."""

    park_spacing: float = 0.3
    """Gap between consecutive parked shapes along +y [m]; a 100 mm sheet needs more than 0.1."""

    park_height: float = 2.0
    """Height of the parked shapes above the env origin [m]."""

    length_range: list[float] = MISSING
    """Sheet side length [m], drawn ONCE PER ENV at startup and fixed for the whole run. Up to 20 cm:
    the arm cannot reach the far side of a 30 cm sheet.

    Not per episode: each env references a USD of its own size (``physx_chain.size_quantum``), built
    before the simulator starts. Every shape in an env shares its size. The task -- fold targets,
    keypoints, footprint, ``object_scales`` -- follows each env's size."""

    thickness_range: list[float] = MISSING
    """Plate (slab) thickness [m], drawn once per env like ``length_range``. NOT the thickness the
    hand feels: that is slab + 2 x ``rigid_cloth.contact_radius`` (2 + 2 x 7 = 16 mm by default),
    and the margin is already randomised PER EPISODE (``domain_randomization.cloth.contact_radius_offset``)."""

    width_range: list[float] | None = None
    """Sheet width [m] along y (the hinge lines), drawn independently of ``length_range`` (the length along x,
    the fold direction): rectangular sheets. ``None``: square (width = size)."""

    geometry_list: list | None = None
    """Explicit sheets instead of drawn ones: [[length, width, slab], ...] in metres. Every pool shape gets every
    sheet (``num_geometries`` is then shapes x sheets, whatever it is set to); the ranges above are only the SGS
    geometry bins' ranges. With ``variant_groups``: every sheet x EVERY design of every group, so ``num_geometries``
    must be groups x sheets x (designs of the largest group) (2026-12-02)."""
    geometry_weights: str | None = None
    """A .npy of one weight per geometry index: each env's geometry is drawn with these probabilities at startup (a
    different draw per rank) instead of the even assignment. The design curriculum writes it between the stages of a
    run from the previous stage's per-geometry success (experiments/dec02_overnight_families/make_weights.py)."""
    geometry_rank_offset: bool = False
    """Multi-GPU training with more geometries than one rank's envs: rank r (env ``RANK``) takes the r-th stretch of
    each shape's geometries, so the ranks together cover the whole set. False: every rank holds the same geometries."""

    fit_on_table: bool = False
    """Place every start so the sheet lies wholly on the table and within reach, from ITS geometry and yaw: the
    rotated rectangle's half-extents set where its centre may go (``termination.table_half_extents`` less
    ``fit_margin``; its far edge, away from ``reach_shift``, at most ``reach_far`` past the table centre). The
    centre is drawn uniformly in that region (with no reset position noise: the given centre, moved in); a yaw at
    which the sheet cannot fit is redrawn (up to 16 times, then the nearest multiple of 90 deg). Replaces the
    ``reach_shift`` growth offset."""

    spawn_on_table: bool = False
    """Spawn each sheet just above ITS OWN table top (top + half its slab + ``spawn_clearance``) instead of at the
    one fixed spawn height (~15 cm above the nominal table). The drop from there lands at ~1.7 m/s, about a
    centimetre per physics step -- more than a 1-5 mm slab, so stacked plates (a folded start, a strip design's
    free outer strip) tunnel through each other on impact."""
    spawn_clearance: float = 0.0005
    """[m] Gap under the sheet's bottom face at spawn (``spawn_on_table``)."""
    fit_margin: float = 0.01
    """[m] Gap kept between the sheet and the table edge (``fit_on_table``)."""

    reach_far: float = 0.18
    """[m] How far past the table centre, away from the robot, the arm reaches (``fit_on_table``)."""

    variant_groups: list = []
    """Design folders (under ``config/designs``) whose designs all share one topology (the same plate and hinge
    names), e.g. ``[2flaps_any_1000]``. Non-empty: each group is ONE pool shape (one articulation, its first
    design the template) and every geometry (``num_geometries``) gets its OWN design from the group, geometry
    ``g`` -> design ``(g // groups) % designs``. Plates, hinge lines, folds, grid mapping, crease stiffness and hold
    limits are per env; ``shapes`` is ignored. Needs ``one_shape_per_env`` and ``num_geometries``."""
    num_geometries: int = 0
    """> 0: draw this many sheet geometries once -- each a design (the pool's shapes in turn), a length, a
    width and a slab thickness, continuous -- and give every env one of them (round-robin over a seeded
    shuffle). Exactly this many plate assets are built. 0: every env draws its own size, quantised
    (``physx_chain.size_quantum``)."""

    size_seed: int = MISSING
    """Seed for the per-env size / thickness draws, so a run's sizes are reproducible."""

    reach_shift: list[float] = MISSING
    """Unit direction (env-frame x, y) toward the robot base. A sheet larger than ``cloth.size``
    has its reset centre moved this way by the growth of its half-diagonal, so its farthest point
    (at any yaw) stays where a ``cloth.size`` sheet's would be: the arm reaches only ~18 cm past the
    table centre on the far side. ``[0, 0]`` disables the shift."""

    emulate_design: str | None = None
    """With ``shapes: [strips8-top-both]`` only: make every sheet behave as this design (``box2-top-both``,
    ``strips4-top-both``): the strips8 hinges the design does not have are locked by joint limits [0, 0], the others
    get the design's own bending stiffness / damping (crease factor x design correction). One articulation for every
    design: the step towards drawing the design per episode."""
    one_shape_per_env: bool = MISSING
    """Each env carries ONE pool shape, fixed for the run, instead of all of them.

    Assigned round-robin (env ``i`` -> shape ``i % S``; ``weights`` -> a seeded draw), so every SAPG
    block sees every shape. The shape distribution is then per env rather than per episode, which
    with thousands of envs is the same distribution. 1.6-1.8x faster end to end at 24576 envs: the
    four parked articulations per env are gone (PhysX steps every articulation, parked or not; a
    single-shape pool runs 107-117k env-steps/s against 62-66k for all five)."""

    init_fold_prob: float = MISSING
    """Share of episodes that start partly folded instead of flat; 0 = always flat.

    A folded start picks one of the active shape's SINGLE-STAGE named folds uniformly (the half fold
    included; ``box2-mid`` has only that one) and turns its hinges up by an angle drawn uniformly from
    ``init_fold_deg``. A single-stage fold is a rigid rotation about one crease line, so a shape with
    seams stays closed at any angle (checked at startup). Multi-stage folds are excluded: their first
    stage is a full 180 deg fold."""

    init_fold_deg: list[float] = MISSING
    """Range of the folded start's angle [deg], drawn uniformly per episode (per PART with
    ``init_fold_starts: other``). Positive = the moving plates lift off the table, so no start can
    press a plate into it. Up to 180 (fully folded) with ``other``; below 180 with ``single``,
    whose starts include the target fold itself."""

    init_fold_starts: str = MISSING
    """Which folded starts.

    * ``single``: every single-stage named fold, the target half fold included, all its hinges at
      one angle (the 2026-10-06 runs).
    * ``other``: ``FoldShape.start_poses`` -- every legal combination of the NON-target single-stage
      folds (corners, strips, diagonals, bottom-up), each part at its own angle. A shape whose only
      fold is the target (``box2``) starts flat."""

    goal_task: GoalTaskCfg = GoalTaskCfg()
    """One-fold goal tasks, the look-alike criterion and the travel sector (``GoalTaskCfg``)."""

    def check(self) -> None:
        if not 0.0 <= float(self.init_fold_prob) <= 1.0:
            raise ValueError(f"fold_pool.init_fold_prob must be in [0, 1], got {self.init_fold_prob}")
        if self.init_fold_starts not in ("single", "other"):
            raise ValueError(f"fold_pool.init_fold_starts must be single or other, got {self.init_fold_starts!r}")
        lo, hi = (float(v) for v in self.init_fold_deg)
        top = 180.0 if self.init_fold_starts == "other" else 180.0 - 1e-6
        if not 0.0 <= lo <= hi <= top:
            raise ValueError(
                f"fold_pool.init_fold_deg must be 0 <= lo <= hi {'<=' if top == 180.0 else '<'} 180 "
                f"with init_fold_starts={self.init_fold_starts}, got {[lo, hi]}"
            )
        unknown = [n for n in self.shapes if n not in fs.POOL]
        if unknown:
            raise ValueError(f"unknown fold_pool.shapes {unknown}; known: {sorted(fs.POOL)}")
        if not self.shapes:
            raise ValueError("fold_pool.shapes is empty")
        if self.weights is not None:
            if len(self.weights) != len(self.shapes):
                raise ValueError(
                    f"fold_pool.weights has {len(self.weights)} entries for {len(self.shapes)} shapes"
                )
            if any(w < 0.0 for w in self.weights) or sum(self.weights) <= 0.0:
                raise ValueError("fold_pool.weights must be non-negative with a positive sum")
        for name in ("length_range", "thickness_range"):
            lo, hi = (float(v) for v in getattr(self, name))
            if not 0.0 < lo <= hi:
                raise ValueError(f"fold_pool.{name} must be 0 < lo <= hi, got {[lo, hi]}")
        # Two square sheets whose centres are further apart than the diagonal never overlap, at any yaw.
        w_max = float(self.length_range[1]) if self.width_range is None else float(self.width_range[1])
        diag = math.hypot(float(self.length_range[1]), w_max)  # the largest sheet's diagonal
        if self.park_spacing <= diag:
            raise ValueError(
                f"park_spacing {self.park_spacing} m would let parked sheets of up to "
                f"{self.length_range[1]} x {w_max} m (diagonal {diag:.3f} m) overlap"
            )
        self.goal_task.check(self.init_fold_prob)


@configclass
class RigidClothEnvCfg(ClothEnvCfg):
    """The fold task on the fold-shape pool, on PhysX."""

    rigid_cloth: RigidClothCfg = RigidClothCfg()
    physx_chain: PhysxChainCfg = PhysxChainCfg()
    fold_pool: FoldPoolCfg = FoldPoolCfg()

    def check(self) -> None:
        super().check()
        self.rigid_cloth.check()
        self.fold_pool.check()
        term = self.termination
        if term.success == "surface" and term.surface.layered and self.fold_pool.goal_task.mode == "any_fold":
            raise ValueError("termination.surface.layered scores half folds only; any_fold goal tasks need layered: false")
