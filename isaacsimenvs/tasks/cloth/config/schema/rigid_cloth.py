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
    """A slat's PhysX contact offset is its rest offset (the 7 mm ``rigid_cloth.contact_margin``) plus
    this [m]. PhysX starts generating contacts at the contact offset and holds them at the rest
    offset, so this is how early a contact is seen, not where the surface is."""

    contact_offset_follows_rest: bool = MISSING
    """With the rest offset drawn per episode (``domain_randomization.cloth.contact_margin_offset``):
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

    contact_margin: float = MISSING
    """Outward collision offset [m] on every plate (PhysX rest offset). task.yaml's 7 mm matches the
    cloth: ``cloth.thickness / 2 - plate thickness / 2`` = 8 - 1 mm.

    The VBD sheet collides through particles of radius ``cloth.thickness / 2`` = 8 mm, so it rests
    with its mid-plane 8 mm above the table and a fingertip meets it 8 mm above that. A 2 mm plate
    with a 7 mm margin puts both where the cloth's are. Plate-plate contact would sum two margins,
    so those pairs are off whenever this is nonzero (articulation self-collision disabled)."""

    def check(self) -> None:
        if self.density <= 0.0:
            raise ValueError(f"density must be positive, got {self.density}")
        if self.joint_damping < 0.0:
            raise ValueError(f"joint_damping must be >= 0, got {self.joint_damping}")
        if self.joint_armature < 0.0:
            raise ValueError(f"joint_armature must be >= 0, got {self.joint_armature}")
        if self.joint_stiffness < 0.0:
            raise ValueError(f"joint_stiffness must be >= 0, got {self.joint_stiffness}")
        for name in ("joint_yield_deg", "slat_friction", "fingertip_slat_friction", "contact_margin"):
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

    families: list[str] | None = None
    """Fold-shape families instead of ``shapes`` + ``size_range`` draws: family folders under ``designs/`` (e.g.
    ``six_families/strips``). Each env gets one (design, geometry) pair of its family: the geometry row sets its
    sheet side and aspect, the pool shape follows (``mdp/geometry/fold_families.py``). Needs ``one_shape_per_env``,
    ``shapes: []`` and ``weights: null``; the backend fills ``shapes`` with the shapes in use. Every family
    geometry must lie in ``size_range``."""

    family_weights: list[float] | None = None
    """Share of the envs per family, one per ``families`` entry (largest remainder, at least one env each).
    ``None`` is equal shares."""

    merged_view: bool = False
    """One PhysX articulation view over the whole pool (needs ``one_shape_per_env``): the per-step reads
    (plate poses, velocities, hinge angles) and writes (hinge targets, resets) are one call instead of one
    per shape, and each pool articulation's root prim is named instead of searched for at startup. With
    hundreds of shapes the per-shape calls are most of a step. Proven against the per-shape path at every
    startup (``PlatePool.enable_merged``). Off: hinge plasticity keeps ``rest`` / ``joint_yield`` per shape
    (the physics-test viewer writes them)."""

    per_shape_reasons: bool = True
    """Log ``shape_<name>`` / ``fold_<name>`` per pool shape as termination reasons (2 per shape, averaged
    by the logger and read by the evaluation's per-env results). Off for big pools in training: the
    logger walks every reason for every finished episode on the CPU. The per-shape outcome counts
    (``RigidBackend.shape_counts``) are kept either way."""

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

    size_range: list[float] = MISSING
    """Sheet side length [m], drawn ONCE PER ENV at startup and fixed for the whole run. Up to 20 cm:
    the arm cannot reach the far side of a 30 cm sheet.

    Not per episode: each env references a USD of its own size (``physx_chain.size_quantum``), built
    before the simulator starts. Every shape in an env shares its size. The task -- fold targets,
    keypoints, footprint, ``object_scales`` -- follows each env's size."""

    thickness_range: list[float] = MISSING
    """Plate (slab) thickness [m], drawn once per env like ``size_range``. NOT the thickness the
    hand feels: that is slab + 2 x ``rigid_cloth.contact_margin`` (2 + 2 x 7 = 16 mm by default),
    and the margin is already randomised PER EPISODE (``domain_randomization.cloth.contact_margin_offset``)."""

    size_seed: int = MISSING
    """Seed for the per-env size / thickness draws, so a run's sizes are reproducible."""

    reach_shift: list[float] = MISSING
    """Unit direction (env-frame x, y) toward the robot base. A sheet larger than ``cloth.size``
    has its reset centre moved this way by the growth of its half-diagonal, so its farthest point
    (at any yaw) stays where a ``cloth.size`` sheet's would be: the arm reaches only ~18 cm past the
    table centre on the far side. ``[0, 0]`` disables the shift."""

    one_shape_per_env: bool = MISSING
    """Each env carries ONE pool shape, fixed for the run, instead of all of them.

    Assigned round-robin (env ``i`` -> shape ``i % S``; ``weights`` -> shares by largest remainder, at least one
    env per shape, shuffled with a seed: ``backend.allocate_envs``), so every SAPG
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

    grasp_start_prob: float = 0.0
    """Share of episodes that start with the sheet already pinched in the hand: the moving plate
    lifted, the thumb on its inner face and the four fingers on its outer one, taken from
    ``grasp_start_bank`` (``backends/rigid/grasp_start.py``). 0 = never."""

    grasp_start_bank: str | None = None
    """The bank of pinched start states (``.npz``, made by ``experiments/dec15_plate2_hold/tools/make_bank.py``),
    relative to the repository root. Needed with ``grasp_start_prob`` > 0."""

    grasp_start_ramp_steps: int = 0
    """A pinched start's hand targets go from the stored squeezing ones to the policy's over this many
    policy steps (linearly), instead of being the policy's from step 1: the hand action is an absolute
    position, and an action that knows nothing of the grasp opens it within two steps. 0: off."""

    grasp_start_residual: float = 0.0
    """> 0: in an episode that starts pinched the hand action is an offset from the stored squeezing
    targets for the whole episode -- this x half the joint range at |a| = 1 -- instead of an absolute
    position (``JointController.start_residual``). 0: absolute, as everywhere else."""

    grasp_start_min_goal_deg: float = 0.0
    """With ``cloth.goal_angle_deg``: a pinched start's goal angle is redrawn (a few times) while it is
    within this many degrees of the angle the sheet starts at, so holding still is not a fold."""

    goal_task: GoalTaskCfg = GoalTaskCfg()
    """One-fold goal tasks, the look-alike criterion and the travel sector (``GoalTaskCfg``)."""

    def check(self) -> None:
        if not 0.0 <= float(self.init_fold_prob) <= 1.0:
            raise ValueError(f"fold_pool.init_fold_prob must be in [0, 1], got {self.init_fold_prob}")
        if not 0.0 <= float(self.grasp_start_prob) <= 1.0:
            raise ValueError(f"fold_pool.grasp_start_prob must be in [0, 1], got {self.grasp_start_prob}")
        if float(self.grasp_start_prob) > 0.0:
            if not self.grasp_start_bank:
                raise ValueError("fold_pool.grasp_start_prob > 0 needs fold_pool.grasp_start_bank")
            if float(self.init_fold_prob) > 0.0 or self.merged_view or not self.one_shape_per_env:
                raise ValueError("fold_pool.grasp_start_prob needs one_shape_per_env, init_fold_prob 0 and no merged_view")
        if self.init_fold_starts not in ("single", "other"):
            raise ValueError(f"fold_pool.init_fold_starts must be single or other, got {self.init_fold_starts!r}")
        lo, hi = (float(v) for v in self.init_fold_deg)
        top = 180.0 if self.init_fold_starts == "other" else 180.0 - 1e-6
        if not 0.0 <= lo <= hi <= top:
            raise ValueError(
                f"fold_pool.init_fold_deg must be 0 <= lo <= hi {'<=' if top == 180.0 else '<'} 180 "
                f"with init_fold_starts={self.init_fold_starts}, got {[lo, hi]}"
            )
        if self.families:
            self._check_families()
        unknown = [n for n in self.shapes if n not in fs.POOL]
        if unknown:
            raise ValueError(f"unknown fold_pool.shapes {unknown}; known: {sorted(fs.POOL)}")
        if not self.shapes and not self.families:
            raise ValueError("fold_pool.shapes is empty")
        if self.weights is not None:
            if len(self.weights) != len(self.shapes):
                raise ValueError(
                    f"fold_pool.weights has {len(self.weights)} entries for {len(self.shapes)} shapes"
                )
            if any(w < 0.0 for w in self.weights) or sum(self.weights) <= 0.0:
                raise ValueError("fold_pool.weights must be non-negative with a positive sum")
        for name in ("size_range", "thickness_range"):
            lo, hi = (float(v) for v in getattr(self, name))
            if not 0.0 < lo <= hi:
                raise ValueError(f"fold_pool.{name} must be 0 < lo <= hi, got {[lo, hi]}")
        # Two square sheets whose centres are further apart than the diagonal never overlap, at any yaw.
        if self.park_spacing <= math.sqrt(2.0) * float(self.size_range[1]):
            raise ValueError(
                f"park_spacing {self.park_spacing} m would let parked sheets of up to "
                f"{self.size_range[1]} m overlap"
            )
        self.goal_task.check(self.init_fold_prob)

    def _check_families(self) -> None:
        from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families

        if not self.one_shape_per_env:
            raise ValueError("fold_pool.families needs one_shape_per_env: true")
        if self.weights is not None:
            raise ValueError("fold_pool.families sets the shares (family_weights); weights must be null")
        if self.family_weights is not None and len(self.family_weights) != len(self.families):
            raise ValueError(
                f"fold_pool.family_weights has {len(self.family_weights)} entries for {len(self.families)} families"
            )
        lo, hi = (float(v) for v in self.size_range)
        for folder in self.families:
            fam = fold_families.load_family(folder)
            sides = [s for s, _ in fam.geometries]
            if min(sides) < lo - 1e-9 or max(sides) >= hi - 1e-9:
                raise ValueError(
                    f"fold_pool.families {folder}: sheet sides {min(sides)}-{max(sides)} m leave size_range {[lo, hi]}"
                )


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
