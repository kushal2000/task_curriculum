"""``ClothEnvCfg``: the fold task's configuration, shared by both backends.

The fields, what they mean and their checks; the values are ``config/task.yaml`` (a field with no
default here is MISSING until that file sets it). A backend's config adds its own blocks
(``rigid_cloth.py``, ``vbd.py``). The robot is the real setup's: ``robots.FLEXIV_WUJI_RIGHT`` (the
identified hand with ``hand_sysid``) with the real robot's joint limits (``assets.robot_urdf``), its
base where the real table puts it (``robot_root_pos``).
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from .cloth import ClothCfg

__all__ = [
    "ActionCfg",
    "ActionDRCfg",
    "AssetsCfg",
    "ClothDRCfg",
    "ClothEnvCfg",
    "DomainRandomizationCfg",
    "GateCurriculumCfg",
    "KeypointsDRCfg",
    "ObsCfg",
    "PointCloudDRCfg",
    "PointCloudObsCfg",
    "ProprioDRCfg",
    "ResetCfg",
    "RobotDRCfg",
    "MultiFingerCfg",
    "RewardCfg",
    "SurfaceSuccessCfg",
    "TerminationCfg",
]


@configclass
class AssetsCfg:
    """The robot and table URDFs, and their contact frictions.

    The three frictions are per-SHAPE coefficients (``shape_mu``), not the friction of a contact.
    A contact mixes the two sides' coefficients, by a rule that depends on who solves it:

    * VBD (cloth-rigid): ``sqrt(cloth.soft_contact_mu * shape_mu)`` (geometric mean), unless
      ``cloth.cloth_*_friction`` (cloth, table, fingertip, robot) set that contact directly.
    * MJWarp (rigid-rigid, e.g. hand-table): ``max(shape_mu_1, shape_mu_2)`` (MuJoCo, equal priority).
    * PhysX (the rigid sheet): ``physx_chain.friction_model`` decides which of the three are used
      and with which combine mode (``schema/rigid_cloth.py``).
    """

    robot_urdf: str = MISSING
    table_urdf: str = MISSING
    robot_friction: float = MISSING
    """Every robot link that is not a fingertip (arm, palm, proximal / middle phalanges). VBD: the
    cloth feels the palm and phalanges through it (``cloth.proxy_links``)."""
    finger_tip_friction: float = MISSING
    """The five distal links (``RobotSpec.fingertip_link_names``). VBD: cloth-fingertip friction
    ``sqrt(0.25 x 1.5)`` = 0.61 at the task values."""
    table_friction: float = MISSING
    """The table's shapes. VBD: cloth-table ``sqrt(0.25 x 0.5)`` = 0.35 at the task values, unless
    ``cloth.cloth_table_friction`` sets it directly; the hand against the table (MJWarp) always uses it."""


@configclass
class PointCloudObsCfg:
    """The point cloud the policy reads with ``obs.object: pointcloud``: everything the two depth cameras
    see in a box over the table (cloth, hand, arm) as bare xyz; ``perception/pointcloud.py``."""

    n_points: int = MISSING
    """Live points per step (the fixed size; unused slots are masked)."""
    goal: str = MISSING
    """An extra group of points that says what to do: ``none``; ``label`` (the cloth at ``ref_step``
    with moving / stationary labels); ``goal_fixed`` (the folded goal sheet where it belongs) or
    ``goal_any`` (its shape only, at any yaw) -- these two need ``fold_pool.goal_task``."""
    ref_step: int = MISSING
    """The episode step the ``label`` / ``goal_fixed`` group is taken at (the sheet spawns ~4 cm up
    and lands by step ~12)."""
    fk_points: int = MISSING
    """Points on the forearm and hand from forward kinematics of the (delayed) joint state (0: none)."""
    chunk: int = 1024
    """Envs per batch when the cloud is built (memory, not the result)."""
    cameras: str = "ab"
    """The cameras the cloud comes from: ``ab`` (both), ``a`` (left_camera_nov7) or ``b``. With one
    camera the ``goal_fixed`` group carries that camera's calibration error."""
    manipuland_only: bool = MISSING
    """The live cloud keeps only the cloth's points, as after segmenting the cloth out; the robot
    still hides the cloth behind it, but its own points are dropped. False: cloth, hand and arm."""
    n_cloth_cand: int = MISSING
    """Cloth candidates per step, before the camera model. With ``manipuland_only`` the visible ones
    are all the live cloud can hold, so keep it well above ``n_points``."""
    use_warp: bool = False
    """The cameras' visibility test as Warp kernels (CUDA): speed only, the same cloud up to depth
    ties; not checked against a student's recipe."""
    n_ref: int = MISSING
    """Points of the ``goal`` group (``label`` / ``goal_fixed`` / ``goal_any``)."""
    labels: bool = MISSING
    """One-hot group labels on the points when there is more than one group. False: bare xyz."""
    split_goal: bool = MISSING
    """The actor reads the live and the goal groups as two clouds, one PointNet each (pc_rl, as the
    point-cloud Play student); needs ``goal`` goal_fixed / goal_any and no fk points."""
    pointnet_widths: tuple[int, ...] = (64, 128, 256)
    """The per-point MLP's widths (pc_rl's PointNet; one per cloud with ``split_goal``)."""
    compile_pointnet: bool = False
    """torch.compile the PointNets' per-point MLP + pool (speed only)."""
    critic_grid_side: int = MISSING
    """0: the critic reads ``state_list`` only. ``G``: it also reads three clean ``G x G`` sample grids
    of the sheet surface, in the cloud's frame, in a fixed order (point ``i`` is the same spot of the
    sheet in all three): the sheet now, the designated goal sheet carried on its stationary half
    (the fold progress reward's goal) and the frozen goal sheet (``termination.surface.ref_step``).
    Needs ``fold_pool.goal_task``."""


@configclass
class ObsCfg:
    """The policy (``obs_list``) and critic (``state_list``) fields; see ``mdp/observations.py``."""

    state_list: tuple[str, ...] = MISSING
    obs_list: tuple[str, ...] = MISSING
    clamp_abs_observations: float = MISSING
    object: str = MISSING
    """How the policy sees the sheet. ``keypoints``: the ``obs_list`` fields as listed. ``pointcloud``:
    the ``obs_list`` fields that are not the sheet's (``perception/keypoints.OBJECT_FIELDS``), then the cloud
    (``pointcloud``); the keypoint vector stays available as the clean ``teacher`` group."""
    pointcloud: PointCloudObsCfg = PointCloudObsCfg()


@configclass
class ActionCfg:
    """Joint targets from the policy action; see ``mdp/actions.JointController``."""

    arm_moving_average: float = MISSING
    hand_moving_average: float = MISSING
    dof_speed_scale: float = MISSING


@configclass
class RewardCfg:
    """See ``mdp/task.py`` (``ClothTask.compute_reward``)."""

    keypoint_rew_scale: float = MISSING
    """Fold progress: paid per metre of new best fold error."""
    reach_goal_bonus: float = MISSING
    """Paid once, on the step the fold criterion is met."""
    distance_delta_rew_scale: float = MISSING
    """Fingertip approach: paid per metre of new best fingertip-to-sheet distance, until lifted."""
    fingertip_distance_from_pad: bool = MISSING
    """Measure that distance from the pad point the policy observes (``RobotSpec.fingertip_offset``),
    not from the fingertip body's origin."""
    lifting_bonus_threshold: float = MISSING
    """The lift latch (the critic's ``lifted_object``): set once the sheet's centre has risen this
    far, minus 5 cm, above its start."""
    kuka_actions_penalty_scale: float = MISSING
    """L1 arm joint speed penalty."""
    hand_actions_penalty_scale: float = MISSING
    """L1 hand joint speed penalty."""
    object_base_size: float = MISSING
    """``object_scales`` is the sheet's bounding box divided by this."""
    slide_penalty_scale: float = MISSING
    """Paid per metre the stationary half's points travel in xy (their mean), once the sheet has
    landed (``termination.drift_settle_steps``); 0 turns it off. Compare ``keypoint_rew_scale``."""
    slide_deadband: float = MISSING
    """Travel slower than this [m/s] is not penalised (contact jitter)."""
    slide_step_cap: float = MISSING
    """At most this travel [m] is paid per policy step: a sheet thrown off the table would otherwise
    cost more than a fold pays."""
    hold_rew: float = 0.0
    """Paid on every step that makes the unbroken hold of the fold criterion longer than any before
    it this episode, so leaving the goal and coming back pays nothing; 0: off."""
    fold_progress: str = "keypoint_error"
    """What the fold progress reward ratchets on. ``keypoint_error``: the fold error [m]
    (``keypoint_rew_scale`` per metre); a keypoint at radius r from the crease is ``2 r sin((G - angle) /
    2)`` from its target at goal angle G, so a degree pays ``sin(angle / 2)`` of the last one at G = 180:
    nothing at the start. ``angle``: the half-fold hinges' angle, read from the simulator
    (``ClothBackend.crease_angle``, rigid backend): every degree pays the same, ``angle_rew`` in all from
    flat to 180 deg, at every sheet size."""
    angle_rew: float = 250.0
    """``fold_progress: angle``: paid in all for turning the moving half from flat to 180 deg (the
    keypoint error pays 1500 x the sheet side: 150 - 375 for 10 - 25 cm)."""
    angle_pieces: str = "lagging"
    """The crease angle of a sheet whose crease is several hinges (split): ``lagging``, the smallest, so a
    fold of some of the pieces earns nothing; ``mean``, so every piece pays its share."""
    progress_max_tilt_deg: float = 0.0
    """With ``fold_progress: angle``: fold progress is paid only while the stationary half's plane is within
    this angle of its flat start (progress made past it is not counted, nor lost), and only for a fold upwards:
    a moving half that droops over the table's edge opens the same hinge. 0: off."""
    approach_target: str = "moving_centre"
    """Where the fingertip approach reward leads the fingertips. ``moving_centre``: all five to the
    centre of the moving half's four corners. ``far_edge``: the four fingers to the middle of the moving
    half's far edge (where it is lifted from); the thumb gets no approach reward. ``pinch_start``: where
    a pinch of the flat sheet starts. The four fingers to a point ``pinch_start_dist`` outside the middle of the
    far edge, at the flat sheet's height, so that they can get under it; the thumb to the middle of the far edge."""
    pinch_start_dist: float = 0.02
    """``approach_target: pinch_start``: how far [m] outside the far edge the four fingers are led."""
    pinch_rew: float = 0.0
    """Paid once per episode, the first time the moving half is pinched (``ClothTask`` module doc); 0: off.
    Not paid in an episode that starts from a lifted state of the reset bank. Rigid backend, needs
    ``termination.max_finger_penetration`` > 0 (the contact readout)."""
    pinch_force: float = 0.1
    """[N] the thumb and each counted finger press on the moving half with at least this."""
    pinch_fingers: int = 2
    """How many of the four fingers must press against the thumb."""
    pinch_steps: int = 5
    """Policy steps in a row the pinch must last before it is paid."""
    pinch_hold_weights: list[float] = []
    """The pinchHold reward: entry ``k`` multiplies a step's fold progress reward while the thumb and ``k``
    other fingers pinch the moving half (the last entry for more fingers), e.g. ``[1, 1.5, 2, 2.5]``. Empty: off."""
    pinch_hold_max_deg: float = 120.0
    """``pinch_hold_weights`` apply while the crease angle is below this; past it the progress is paid as usual."""

    def check(self) -> None:
        if self.fold_progress not in ("keypoint_error", "angle"):
            raise ValueError(f"reward.fold_progress must be keypoint_error or angle, got {self.fold_progress!r}")
        if self.approach_target not in ("moving_centre", "far_edge", "pinch_start"):
            raise ValueError(f"reward.approach_target must be moving_centre, far_edge or pinch_start, got {self.approach_target!r}")
        if float(self.pinch_rew) < 0.0 or int(self.pinch_steps) < 1 or not 1 <= int(self.pinch_fingers) <= 4:
            raise ValueError(f"reward.pinch_rew must be >= 0, pinch_steps >= 1 and pinch_fingers in 1..4, got "
                             f"{self.pinch_rew}, {self.pinch_steps}, {self.pinch_fingers}")
        if any(float(w) < 0.0 for w in self.pinch_hold_weights):
            raise ValueError(f"reward.pinch_hold_weights must be >= 0, got {list(self.pinch_hold_weights)}")
        if self.angle_pieces not in ("lagging", "mean"):
            raise ValueError(f"reward.angle_pieces must be lagging or mean, got {self.angle_pieces!r}")
        if not 0.0 <= float(self.progress_max_tilt_deg) <= 180.0:
            raise ValueError(f"reward.progress_max_tilt_deg must be in [0, 180], got {self.progress_max_tilt_deg}")
        if float(self.progress_max_tilt_deg) > 0.0 and self.fold_progress != "angle":
            raise ValueError("reward.progress_max_tilt_deg needs reward.fold_progress: angle")
        if float(self.angle_rew) < 0.0:
            raise ValueError(f"reward.angle_rew must be >= 0, got {self.angle_rew}")


@configclass
class ResetBankCfg:
    """Episodes that start from stored states (``mdp/reset_bank.py``): the hand at a sheet edge or holding the moving
    part lifted. ``path`` None: off. Rigid backend, one shape per env; envs of other shapes start as usual."""

    path: str | None = None
    """The merged bank (experiments/dec22_reset_bank/merge_bank.py)."""
    group_weights: dict = {"pinch": 0.5, "lift": 0.5}
    """Share of the resets per group of families; within a group its families and the usual start from home are drawn
    by their fold rates (equal shares at first). A group without a family in the bank is not drawn."""
    home_share: float | None = None
    """Share of the resets that start from home as usual, fixed; None: home is one more family, drawn by its fold rate."""
    flat_share: float | None = None
    """Share of the resets that start from the bank's flat states (the hand at the edge of the sheet lying flat), fixed
    and split among those families by their fold rates; None: they are drawn like every other family."""
    curricula_from_home_only: bool = False
    """The gate and off-table curricula count only the episodes that started from home: the lifted
    starts fold long before the start from home does, and would tighten the task for it."""
    size_tolerance: float = 0.005
    """[m] a state fits an env whose sheet side is within this of the state's."""
    sgs_window: float = 2000.0
    """Episodes of the running fold rate per family."""
    sgs_history: int = 100
    """Outcomes kept per stored state (the paper's H): its fold rate is their mean."""
    sgs_target: float = 0.5
    sgs_concentration: float = 1.0
    sgs_eps: float = 1.0e-4
    sgs_temperature: float = 2.0
    """Success-guided sampling (arXiv 2610.12465, its manipulation values): weight (p + eps)^(k t) (1 - p + eps)^(k (1 - t))
    of a fold rate p, drawn in proportion to weight^(1 / T). For the families and for the states within one."""


@configclass
class ResetCfg:
    """The episode's start; see ``ClothTask.sample_table`` / ``sample_sheet`` and ``JointController.sample_reset``."""

    reset_position_noise_x: float = MISSING
    reset_position_noise_y: float = MISSING
    reset_position_noise_z: float = MISSING
    fixed_start_pose: tuple[float, float, float, float, float, float, float] | None = MISSING
    """``(x, y, z, qw, qx, qy, qz)`` in the env frame: pins the sheet's start (by its yaw)."""

    reset_dof_pos_random_interval_arm: float = MISSING
    reset_dof_pos_random_interval_fingers: float = MISSING
    reset_dof_vel_random_interval: float = MISSING

    table_reset_z: float = MISSING
    table_reset_z_range: float = MISSING
    table_object_z_offset: float = MISSING

    init_sheet_on_table: bool = MISSING
    """Start the whole sheet on the table top, ``sheet_table_margin`` inside its edges
    (``mdp/geometry/table_fit.py``): a heading at which the sheet cannot fit is redrawn among those at
    which it can, and the centre is drawn in the part of its noise window (reach shift included)
    where it fits. Without it a 30 cm sheet starts with about a third of its area off the 40 cm
    table. Rigid backend only."""
    sheet_table_margin: float = MISSING
    """[m] how far inside the table's edges the sheet starts (``init_sheet_on_table``): room for the
    landing, so ``termination.sheet_off_table`` does not end the episode before the robot acts."""

    bank: ResetBankCfg = ResetBankCfg()

    def check(self) -> None:
        if float(self.sheet_table_margin) < 0.0:
            raise ValueError(f"reset.sheet_table_margin must be >= 0, got {self.sheet_table_margin}")


@configclass
class SurfaceSuccessCfg:
    """The surface fold criterion (``termination.success: surface``; ``mdp/surface_match.py``)."""

    ref_step: int = MISSING
    """The goal sheet is frozen where it is at this episode step (the sheet spawns above the table
    and lands by step ~12): the same step as the policy's ``goal_fixed`` cloud."""
    tolerance_frac: float = MISSING
    """Folded when the aligned two-sided max distance is below this fraction of the sheet's side
    (unless ``tolerance_m`` is set)."""
    tolerance_m: float = MISSING
    """> 0: folded when that distance is below this many metres at every sheet size, in place of
    ``tolerance_frac``; 0: ``tolerance_frac`` x the side."""
    fine_side: int = MISSING
    """The distance is measured on the particle grid interpolated to ``fine_side x fine_side`` points."""
    uniform_start_yaws: int = MISSING
    """Evenly spaced start yaws of the alignment, besides the two major-axis ones."""
    icp_iters: int = MISSING
    """ICP rounds from each start yaw."""
    layered: bool = MISSING
    """Compare each ply only with the goal's same ply (``mdp/surface_layered.py``): the sheet's half on
    top with the goal's top ply, the half underneath with its bottom ply, after the same placement.
    Without it a top ply misaligned inside the bottom ply's outline still passes (its uncovered goal
    points match the bottom ply a ply gap below). Needs a half-fold goal (the stage-1 fold or
    ``fold_pool.goal_task.mode: half_fold``) and an odd ``cloth.resolution``."""
    skip_far: bool = MISSING
    """Skip the alignment of a sheet that no placement in the table plane can bring within the
    tolerance (``surface_match.distance_lower_bound``: its diameter or its heights differ too much from
    the goal's). The folds counted are the same; the aligned / layered distance reported for a skipped
    sheet is that lower bound, not the distance (the evaluation and the viewer switch this off)."""


@configclass
class GateCurriculumCfg:
    """The in-place gate tightened by stages (``ClothTask`` module doc). Entry ``k`` of each list is
    stage ``k``; empty lists: off (the fixed ``termination.max_in_place_dist`` and
    ``reward.slide_penalty_scale`` apply)."""

    max_in_place_dist: list[float] = MISSING
    """Per stage, as ``termination.max_in_place_dist`` [m]."""
    slide_penalty_scale: list[float] = MISSING
    """Per stage, as ``reward.slide_penalty_scale`` [per m]."""
    advance_rate: float = MISSING
    """Next stage once this share of a window's finished episodes ended on a (gated) fold."""
    window_episodes: int = MISSING
    """Finished episodes per window (over all envs)."""
    start_stage: int = MISSING
    """Stage at startup: a resumed run passes the stage it reached (logged as ``gate_stage``)."""


@configclass
class OffTableCurriculumCfg:
    """``termination.sheet_off_table`` relaxed by stages (``ClothTask`` module doc): at stage ``k`` the
    episode ends only once the sheet reaches more than ``overhang[k]`` past the table's edges. Empty
    list: off (the sheet may not reach past them at all)."""

    overhang: list[float] = MISSING
    """Per stage [m], non-increasing; ``.inf``: no ``off_table`` end at that stage."""
    advance_rate: float = MISSING
    """Next stage once this share of a window's finished episodes ended on a fold."""
    window_episodes: int = MISSING
    """Finished episodes per window (over all envs)."""
    start_stage: int = MISSING
    """Stage at startup: a resumed run passes the stage it reached (logged as ``off_table_stage``)."""


@configclass
class TerminationCfg:
    """See ``ClothTask.compute_dones``. The episode length is ``episode_length_s``."""

    success_steps: int = MISSING
    """Steps the fold criterion must hold before the episode ends on it and the bonus pays."""
    success: str = MISSING
    """The fold criterion. ``fold_error``: the moved particles within ``cloth.keypoint_tolerance`` of
    the designated goal and the footprint halved (look-alikes with ``accept_lookalike``).
    ``surface``: the sheet's surface within ``surface.tolerance_frac`` of its side of the goal sheet's
    surface, both ways, after the best in-plane placement -- any fold that looks like the goal
    (needs ``fold_pool.goal_task``). ``surface_ordered``: as ``surface``, but each particle against
    its own place in the goal sheet -- only the designated fold (left over right is not right over
    left); ``surface.layered`` / ``skip_far`` / ``fine_side`` and the alignment settings are not used."""
    surface: SurfaceSuccessCfg = SurfaceSuccessCfg()
    max_in_place_dist: float = MISSING
    """The in-place gate [m]; ``.inf``: off. With ``success: surface`` a fold also needs the two-sided
    max distance to the frozen goal, NOT aligned, below this (``surface_ordered``: the per-particle one); with ``cloth.goal_angle_deg`` it needs
    the stationary half's drift below it. Neither: not allowed."""
    drift_settle_steps: int = MISSING
    """Policy steps into the episode at which the stationary half's anchor is latched; its drift and
    yaw (logged) and the slide penalty start there. An episode from the reset bank: at its first step."""
    gate_curriculum: GateCurriculumCfg = GateCurriculumCfg()
    max_finger_penetration: float = MISSING
    """End the episode as a failure once a finger link has been deeper than this inside a plate [m]
    for ``finger_penetration_steps`` policy steps in a row (reason ``finger_penetration``; a fold
    entered on that step does not count); 0 = off. Measured past the plate's contact shell, into the
    slab itself (``backends/rigid/penetration.py``). Rigid backend only."""
    finger_penetration_steps: int = MISSING
    """Policy steps in a row deeper than ``max_finger_penetration`` that end the episode (>= 1)."""
    sheet_airborne_height: float = 0.0
    """> 0: end the episode as a failure once the sheet's lowest point is more than this [m] above
    where it lay when it landed (``drift_settle_steps``): the whole sheet picked up off the table
    (reason ``airborne``; a fold entered on that step does not count). 0: off."""
    sheet_off_table: bool = MISSING
    """End the episode as a failure once any point of the sheet is outside the table top in xy, at
    any height (reason ``off_table``; a fold entered on that step does not count). Tested on every
    plate's polygon vertices, the sheet's exact outline at its mid-plane. Rigid backend only."""
    off_table_curriculum: OffTableCurriculumCfg = OffTableCurriculumCfg()

    def check(self) -> None:
        if float(self.max_finger_penetration) < 0.0:
            raise ValueError(f"termination.max_finger_penetration must be >= 0, got {self.max_finger_penetration}")
        if int(self.finger_penetration_steps) < 1:
            raise ValueError(f"termination.finger_penetration_steps must be >= 1, got {self.finger_penetration_steps}")
        if self.success not in ("fold_error", "surface", "surface_ordered"):
            raise ValueError(f"termination.success must be fold_error, surface or surface_ordered, got {self.success!r}")
        if float(self.surface.tolerance_m) < 0.0:
            raise ValueError(f"termination.surface.tolerance_m must be >= 0, got {self.surface.tolerance_m}")
        gc = self.gate_curriculum
        if len(gc.max_in_place_dist) != len(gc.slide_penalty_scale):
            raise ValueError("termination.gate_curriculum: max_in_place_dist and slide_penalty_scale need one length")
        overhang = [float(v) for v in self.off_table_curriculum.overhang]
        if overhang and not self.sheet_off_table:
            raise ValueError("termination.off_table_curriculum needs sheet_off_table: true")
        if any(v < 0.0 for v in overhang) or any(b > a for a, b in zip(overhang, overhang[1:])):
            raise ValueError(f"termination.off_table_curriculum.overhang must be >= 0 and non-increasing, got {overhang}")


@configclass
class MultiFingerCfg:
    """The fold done with several fingers (``mdp/multi_finger.py``). One count per step: the fingers pressing
    on the moving half, plus the thumb when it presses on the stationary half. Rigid backend only; the
    contact forces come with the finger penetration readout, so it needs
    ``termination.max_finger_penetration`` > 0."""

    progress_weights: list[float] = []
    """Entry ``n``: the share of a step's fold progress reward paid with ``n`` fingers counted (the
    last entry for more fingers than entries), e.g. ``[0, 0.05, 0.3, 1]``. Empty: always paid in full."""
    hold_fingers: int = 0
    """> 0: a step counts towards the fold (``termination.success_steps``) only with at least this
    many fingers counted. 0: off."""
    contact_force: float = 0.1
    """A finger presses on a half when its contact force on it [N] (its links summed, the half's
    plates summed) is at least this."""

    @property
    def on(self) -> bool:
        return len(self.progress_weights) > 0 or int(self.hold_fingers) > 0

    def check(self) -> None:
        if any(float(w) < 0.0 for w in self.progress_weights):
            raise ValueError(f"multi_finger.progress_weights must be >= 0, got {list(self.progress_weights)}")
        if int(self.hold_fingers) < 0:
            raise ValueError(f"multi_finger.hold_fingers must be >= 0, got {self.hold_fingers}")


@configclass
class ProprioDRCfg:
    """The robot's own state as the policy reads it (every field but the sheet's), whichever way the
    policy sees the sheet; ``mdp/observations.py``. The critic reads the clean values."""

    delay_max: int = 0
    """Lag in policy steps (1/60 s), one per env and episode, uniform in ``0 .. delay_max``. The
    sheet's own observation has its own lag (``keypoints`` / ``pointcloud``), independent of this one."""
    joint_pos_noise_std: float = 0.0
    """Gaussian noise on the joint positions [rad], every step (carried through the [-1, 1] normalisation)."""
    joint_vel_noise_std: float = 0.0
    """Gaussian noise on the joint velocities [rad/s], every step."""


@configclass
class KeypointsDRCfg:
    """The sheet as the keypoint policy reads it (``obs.object: keypoints``): its pose, from which the
    keypoints and its rotation are built."""

    delay_max: int = 0
    """Lag of the observed pose in policy steps, one per env and episode, uniform in ``0 .. delay_max``."""
    pos_noise_std: float = 0.0
    """Gaussian noise on the observed position [m], every step."""
    rot_noise_deg: float = 0.0
    """The observed orientation turned about a random axis by up to this angle, every step."""
    pos_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Per-episode offset of the observed position, uniform in +- this per axis [m] (a calibration
    error: it does not average out)."""
    rot_bias_deg: float = 0.0
    """Per-episode turn of the observed orientation, about a random axis, up to this angle."""


@configclass
class PointCloudDRCfg:
    """The sheet as the point-cloud policy sees it (``obs.object: pointcloud``): the two depth cameras'
    errors; ``perception/pointcloud.py``. Per-episode draws unless marked."""

    # Any depth camera (DR block ``pointcloud``).
    delay_max: int = 0
    """Lag of the whole cloud in policy steps, uniform in ``0 .. delay_max``."""
    depth_noise_std_range: tuple[float, float] = (0.0, 0.0)
    """The std of the per-point noise along the camera ray [m], drawn in this range; the noise every step."""
    drop_prob_range: tuple[float, float] = (0.0, 0.0)
    """The share of visible points dropped (holes, segmentation misses), drawn in this range; the drops every step."""

    # Extrinsic errors: in no DR block (the cameras are calibrated; the 11-16 students' version C had them).
    cam_pos_noise: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Each camera's position, uniform in +- this per axis [m] (what it can see from where)."""
    calib_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Rigid offset of each camera's cloud, uniform in +- this per axis [m]: the two clouds do not coincide."""
    calib_rot_deg: float = 0.0
    """Rigid turn of each camera's cloud about the box centre, per axis up to this angle."""

    # What the real perception pipeline does to the cloud (DR block ``pointcloud_real``).
    near_table_drop_episode_prob: float = 0.0
    """The share of episodes that lose robot points close over the table (real: the black hand and arm
    go with the black table). The cloth's points stay."""
    near_table_drop_height_range: tuple[float, float] = (0.0, 0.0)
    """In such an episode: the height [m] over the table top below which robot points are lost, drawn in this range."""
    near_table_drop_prob_range: tuple[float, float] = (0.0, 0.0)
    """In such an episode: the probability that a robot point below that height is lost, drawn in this range; the losses every step."""
    outlier_frac_range: tuple[float, float] = (0.0, 0.0)
    """Floating points: this share of the live cloud, drawn in the range, is robot points moved along
    their camera's ray; the points every step."""
    outlier_shift_range: tuple[float, float] = (0.02, 0.05)
    """How far a floating point moves [m], per point; towards or away from the camera, 50/50."""
    cloth_weight_range: tuple[float, float] = (1.0, 1.0)
    """Factor on the cloth's sampling weight (its share of the cloud against the robot's), drawn in this range."""


@configclass
class ActionDRCfg:
    """The action that is executed; ``mdp/actions.py``."""

    delay_max: int = 0
    """Lag in policy steps, one per env and episode, uniform in ``0 .. delay_max``."""
    noise_std: float = 0.0
    """Gaussian noise on every action every step (normalised units, clamped to [-1, 1])."""


@configclass
class RobotDRCfg:
    """The robot's dynamics, one draw per env and episode; ``mdp/randomization.py``."""

    stiffness_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on the PD stiffness, drawn for the arm and the hand separately."""
    damping_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on the PD damping, drawn for the arm and the hand separately."""
    hand_friction_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on the hand's joint friction, per joint (PhysX only). Needs ``hand_sysid``: the
    HAND2_DRIVE hand has no joint friction to scale."""
    hand_effort_limit_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on the hand's torque limit, one per env (PhysX only)."""


@configclass
class ClothDRCfg:
    """The sheet's physics: the rigid fold pool's plates (PhysX); ``backends/rigid/randomization.py``.
    The VBD sheet has none of these and refuses a range that is not neutral.

    Factors and offsets on the configured values (``rigid_cloth``, ``assets``), so the centre of each
    range is the configuration. Uniform draws unless marked log-uniform; the plates' terms are redrawn
    at every reset, the frictions once per env at startup."""

    slat_friction_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on ``rigid_cloth.slat_friction``. Friction DR needs ``physx_chain.friction_model: cloth_min``."""
    robot_friction_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on ``assets.finger_tip_friction``, the whole robot's friction under ``cloth_min``."""
    table_friction_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on ``assets.table_friction`` under ``cloth_min``."""
    hinge_damping_scale: tuple[float, float] = (1.0, 1.0)
    """Log-uniform factor on ``rigid_cloth.joint_damping``. Keep the floor at 0.5 or above: the hinge
    is only stable at ``dt = 1/120`` because of this damping, and at a 0.3 floor one env in 32 went
    non-finite in a forced 180 deg fold of a two-plate chain (none at 0.5 or above)."""
    hinge_stiffness: tuple[float, float] = (0.0, 0.0)
    """Hinge spring [N m / rad]; ``(0, 0)`` keeps the hinge actuator velocity-only. For scale: a 10 g
    plate's weight at 25 mm is 2.5e-3 N m, and 5e-4 N m/rad returns 0.8e-3 N m at a 90 deg bend --
    a third of that, so still a limp sheet."""
    hinge_stiffness_log: bool = False
    """Draw ``hinge_stiffness`` log-uniform instead of uniform (both ends must then be > 0)."""
    hinge_from_material: bool = False
    """Draw the sheet's MATERIAL, not the hinge: ``hinge_stiffness`` is then the bending rigidity
    [N m] and ``rigid_cloth.joint_damping`` x ``hinge_damping_scale`` the bending viscosity [N m s],
    one draw per env, and each hinge gets them x its own ``FoldShape.hinge_material_factor``
    (crease length / centroid distance across the crease: box2 2, four equal strips 4). Every
    crease of every shape is then the same cloth, unless a design sets ``hinge_stiffness_factor`` (its
    own stiffness factor per hinge; damping keeps the geometric one). Off: every hinge gets the drawn
    values as they are."""
    hinge_from_geometry: bool = False
    """Set every hinge from the weight it carries (``FoldShape.hinge_loads``), per env at every reset:

    * stiffness = ``hinge_stiffness_ratio`` x lift-off stiffness. The lift-off stiffness is the
      spring that just lifts the hinge's plates off a full fold:
      density x g x first moment / pi.
    * armature = the carried plates' inertia about the hinge: density x second moment.
    * damping = ``hinge_damping_ratio`` x critical damping, 2 sqrt(stiffness x (inertia + armature)).

    The two ratios are drawn uniformly, once per env. The density is ``rigid_cloth.density`` x the
    env's ``mass_scale`` draw and the sheet side is the env's own, so one ratio means the same on
    every sheet and every hinge. Replaces ``hinge_stiffness``, ``hinge_damping_scale``,
    ``hinge_from_material`` and the centre / other scales, which must stay at their defaults.
    Measured in ``experiments/dec23_hinge_bounce`` (there: S and zeta)."""
    hinge_stiffness_ratio: tuple[float, float] = (0.5, 1.5)
    """``hinge_from_geometry``: stiffness / lift-off stiffness (S). Below 1 a folded sheet stays
    folded, above 1.1 it springs open."""
    hinge_damping_ratio: tuple[float, float] = (1.5, 3.0)
    """``hinge_from_geometry``: damping / critical damping (zeta). No swing from 1.5; at 5 a sheet
    takes 3-5 s to open."""
    centre_hinge_stiffness_scale: tuple[float, float] = (1.0, 1.0)
    """Log-uniform factor per episode on the STIFFNESS of the half-fold hinge(s) (the shape's
    ``half: ...`` fold), on top of what the draw above gives them (material x factor with
    ``hinge_from_material``). Every other hinge keeps 1."""
    centre_hinge_damping_scale: tuple[float, float] = (1.0, 1.0)
    """Log-uniform factor per episode on the DAMPING of the half-fold hinge(s), likewise."""
    other_hinge_stiffness_scale: tuple[float, float] = (1.0, 1.0)
    """Log-uniform factor per episode on the STIFFNESS of every hinge NOT in the half fold, likewise."""
    other_hinge_damping_scale: tuple[float, float] = (1.0, 1.0)
    """Log-uniform factor per episode on the DAMPING of every hinge NOT in the half fold, likewise.
    Low values (e.g. 1e-3) make the extra creases fold as easily as the sheet's weight lets them;
    the ``hinge_damping_scale`` stability note was measured on a two-plate chain, not on these."""
    other_hinge_relative_to_centre: bool = False
    """The ``other_hinge_*_scale`` draws multiply the episode's ``centre_hinge_*_scale`` draw (stiffness by the
    centre's stiffness draw, damping by its damping draw): the other hinges set RELATIVE to the centre's. Off: the
    two are independent (the other hinges never get the centre's factor)."""
    hinge_yield_deg: tuple[float, float] = (0.0, 0.0)
    """Hinge yield angle [deg], uniform per episode; ``(0, 0)`` keeps ``rigid_cloth.joint_yield_deg``."""
    mass_scale: tuple[float, float] = (1.0, 1.0)
    """Factor on every plate's mass and inertia together (the mass distribution keeps its shape)."""
    contact_margin_offset: tuple[float, float] = (0.0, 0.0)
    """Added to ``rigid_cloth.contact_margin`` [m]: where the surface a fingertip meets sits. The
    rigid task's is +-3 mm (``config/task.yaml``)."""


@configclass
class DomainRandomizationCfg:
    """Domain randomization, by what it acts on. Every range defaults to neutral (off); the DR blocks
    (``tasks/cloth/config/dr/``) turn a group on (task.yaml sets the rigid task's contact shell). ``keypoints`` and ``pointcloud`` are the two ways the
    policy can see the sheet (``obs.object``); only the one in use may be set. Centre values (the hand model, frictions, contact
    shell) are configuration, not DR: ``hand_sysid``, ``assets``, ``rigid_cloth``."""

    proprio: ProprioDRCfg = ProprioDRCfg()
    keypoints: KeypointsDRCfg = KeypointsDRCfg()
    pointcloud: PointCloudDRCfg = PointCloudDRCfg()
    action: ActionDRCfg = ActionDRCfg()
    robot: RobotDRCfg = RobotDRCfg()
    cloth: ClothDRCfg = ClothDRCfg()


@configclass
class ClothEnvCfg(DirectRLEnvCfg):
    """The fold task on the Flexiv + right Wuji, as the real robot is set up."""

    hand_sysid: bool = MISSING
    """The real hand's identified joint dynamics (``robots.with_sysid``: armature, friction, passive
    spring, torque limit 1.0 A x Kt) instead of HAND2_DRIVE's. Configuration, not DR: the robot DR
    (``domain_randomization.robot``) scales around it."""
    robot_self_collision: bool = MISSING
    """Robot self-collision, minus ``RobotSpec.self_collision_filter``."""
    robot_self_collision_scope: str = MISSING
    """With self-collision on: "all", "hand" (palm and fingers only) or "tips" (fingertips of
    different fingers, thumb against palm); ``robots.usd.self_collision_keep``."""
    robot_root_pos: tuple[float, float, float] = MISSING
    """Robot base in the env frame. The real table's top is 0.33 m above the robot frame (with the foam
    board on it) and its near side 0.31 m in front. The task's table is 0.4 m deep, centred on the env
    origin, its top at 0.53 m, so the base moves instead: y = 0.2 + 0.31, z = 0.53 - 0.33.
    ``palm_pos`` is observed as if it stood at the Play task's (0, 0.8, 0)
    (``observations.PLAY_ROBOT_ROOT_POS``), where the Play priors and the deploy code have it."""

    decimation: int = MISSING
    episode_length_s: float = MISSING
    # Set from the robot and the field lists in ClothEnv.__init__; placeholders until then.
    action_space: int = 29
    observation_space: int = 140
    state_space: int = 140

    # Isaac Lab's defaults; task.yaml sets the time step and (rigid) the PhysX solver.
    sim: SimulationCfg = SimulationCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(0.5, -1.5, 1.2), lookat=(0.0, 0.4, 0.5), resolution=(640, 480))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=768, env_spacing=1.2, replicate_physics=False, clone_in_fabric=False
    )

    assets: AssetsCfg = AssetsCfg()
    obs: ObsCfg = ObsCfg()
    action: ActionCfg = ActionCfg()
    reward: RewardCfg = RewardCfg()
    reset: ResetCfg = ResetCfg()
    termination: TerminationCfg = TerminationCfg()
    multi_finger: MultiFingerCfg = MultiFingerCfg()
    domain_randomization: DomainRandomizationCfg = DomainRandomizationCfg()
    cloth: ClothCfg = ClothCfg()

    def check(self) -> None:
        """The config as a whole, after every override (a configclass's ``__post_init__`` runs on the
        defaults, before task.yaml, recipes or the command line). ``ClothEnv`` calls it."""
        self.cloth.check()
        self.reset.check()
        self.reward.check()
        self.termination.check()
        term, goal_angle = self.termination, self.cloth.goal_angle_deg is not None
        if goal_angle and term.success != "fold_error":
            raise ValueError("cloth.goal_angle_deg needs termination.success: fold_error (the keypoint criterion)")
        in_place_gate = len(term.gate_curriculum.max_in_place_dist) or float(term.max_in_place_dist) < float("inf")
        if in_place_gate and term.success == "fold_error" and not goal_angle:
            raise ValueError("termination.max_in_place_dist / gate_curriculum need success: surface / surface_ordered or cloth.goal_angle_deg")
        self.multi_finger.check()
        if self.multi_finger.on and float(term.max_finger_penetration) <= 0.0:
            raise ValueError("multi_finger needs termination.max_finger_penetration > 0 (the contact readout)")
        if self.termination.success == "surface" and self.termination.surface.layered and self.cloth.resolution % 2 != 1:
            raise ValueError(f"termination.surface.layered needs an odd cloth.resolution (a crease row), got {self.cloth.resolution}")
