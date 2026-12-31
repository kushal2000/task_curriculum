"""``ClothTask``: the fold task -- where an episode starts, when it ends, what it pays -- on top of
the fold geometry (``fold.py``). Simulator-free: it reads ``SimState`` / ``FoldView`` and hands
back tensors; the backend writes what it draws.

Reward::

    reward = fingertip_approach + fold_progress + fold_bonus + hold + pinch - arm_joint_speed - hand_joint_speed - slide

* ``fingertip_approach``: pay for every fingertip getting closer to its target than it has been
  this episode (``distance_delta_rew_scale``), until the sheet is lifted. The target
  (``approach_target``): the moving half's centre for all five, or with ``far_edge`` the middle of the
  moving half's far edge for the four fingers, the thumb unpaid, or with ``pinch_start`` a point
  ``pinch_start_dist`` beyond that edge at the flat sheet's height for the four fingers and the middle
  of the edge for the thumb;
* ``fold_progress``: pay for every new best fold error this episode (``keypoint_rew_scale``), times
  the finger count's share (below). With ``reward.fold_progress: angle`` it pays for every
  new best angle of the crease hinges instead (``ClothBackend.crease_angle``, up to the goal angle):
  ``angle_rew`` in all from flat to 180 deg, the same for every degree. The fold error's first 10 deg
  are 0.4 % of it, the angle's 5.6 %. ``progress_max_tilt_deg`` leaves the angle unpaid while the
  stationary half is tilted (a fold made from the wrong side) or the moving half droops over the edge;
* ``fold_bonus``: ``reach_goal_bonus`` on the step the fold criterion is met;
* ``hold``: ``hold_rew`` on every step that makes the unbroken hold of the fold criterion longer
  than any before it this episode (0 by default);
* ``pinch``: ``pinch_rew`` once per episode, the first time the moving half is pinched (below; 0 by default);
* the joint-speed penalties: L1 joint velocity, arm and hand (``*_actions_penalty_scale``);
* ``slide``: the stationary half's in-plane travel this step, past a deadband and capped per step
  (``slide_penalty_scale`` per metre, ``slide_deadband`` m/s, ``slide_step_cap`` m; 0 by default).

**The fold criterion** (``termination.success``). ``fold_error``: the moved particles within
``cloth.keypoint_tolerance`` of the designated goal and the footprint halved (look-alikes with
``accept_lookalike``). ``surface``: the goal sheet is frozen where it is at ``surface.ref_step``;
the sheet is folded when its surface is within ``surface.tolerance_m`` (if > 0, else
``surface.tolerance_frac`` x its side) of the frozen goal's,
both ways, after the best placement in the table plane (``mdp/surface_match.py``): any fold that
looks like the goal counts, wherever it was made. With ``surface.layered`` (the default) each ply is
compared only with the goal's same ply under that placement (``mdp/surface_layered.py``), so a top ply
misaligned over the bottom one fails. ``termination.max_in_place_dist`` (``.inf`` by default)
also requires the two-sided max distance to the frozen goal WITHOUT alignment below it: the in-place
gate. ``surface_ordered``: as ``surface`` (frozen goal, tolerance, placement, gate), but every
particle against its OWN place in the goal sheet (``surface_match.ordered_distance``): only the
designated fold counts, left over right is not right over left. With either the old criterion is still
reported (``fold_designated``), not acted on; the fold progress reward stays the designated fold error.

**A goal angle** (``cloth.goal_angle_deg: [lo, hi]``, rigid pool). The goal is the moving half turned
about the crease by an angle drawn per episode, instead of the full fold (``FoldGeometry.
enable_goal_angle``): the keypoint targets, the goal pose and the goal sheet all follow it. The
criterion is then every grid point of the moving half within :meth:`ClothTask.goal_angle_tolerance` of its
place in the goal, and with the in-place gate the stationary half's ``drift`` under ``max_in_place_dist``.
Its four corners are not enough: on a split sheet with three moving pieces all four are on the outer two, and
the middle one could stay flat. Every piece reaches the far edge, so with ``cloth.keypoint_tolerance_deg: 5``
this asks each piece of the crease for 175 deg. The crease hinges' angle itself is not used: where the
halves bend (strips, diagonal creases) a good fold is round at the crease and that hinge stops well short.

**The finger count** (``multi_finger``, rigid pool; ``mdp/multi_finger.py``). The fold done with several
fingers: ``hold_fingers`` asks for that many on the sheet for a step to count towards the fold, and
``progress_weights`` scales the fold progress by how many there are.

**The pinch** (``reward.pinch_rew`` > 0, rigid pool). The moving half is pinched when the thumb and at least
``pinch_fingers`` of the other fingers each press on it with ``pinch_force`` or more, from opposite faces: the
half's force on such a finger points within 60 deg of opposite to its force on the thumb (fingers that push an
edge sideways while the thumb presses on top are at 90 deg, and do not count). Which of them is underneath is
not prescribed. It pays once the pinch has lasted ``pinch_steps`` policy steps in a row, once per episode, and not
in an episode that starts from a lifted state of the reset bank, where the sheet is pinched already.

**pinchHold** (``reward.pinch_hold_weights``, rigid pool). Folding while pinched pays more: a step's fold progress
is multiplied by entry ``k`` of the weights, ``k`` the fingers that press against the thumb in the same test (0
without the thumb), while the crease angle is below ``pinch_hold_max_deg``. Every start can earn it.

**Airborne** (``termination.sheet_airborne_height`` > 0). The sheet's lowest point is latched once it
has landed (``drift_settle_steps``); the episode ends as a failure (``airborne``) when the lowest point
is more than that height above the latch: the whole sheet picked up off the table.

**Drift** (logged). Once the sheet has landed (``termination.drift_settle_steps`` into the episode)
the stationary half's grid points are latched as its anchor; an episode from the reset bank starts with
the sheet on the table already and latches on its first step. ``drift`` is their mean in-plane (xy)
distance from it, ``yaw`` their in-plane rotation about their centroid (least-squares 2-D fit,
|rad|), both 0 before the latch. ``slide`` pays the same points' per-step travel, which the policy
can sense, not the accumulated drift, which it cannot.

**Gate curriculum.** ``termination.gate_curriculum.max_in_place_dist`` (a list; empty = off) replaces
``max_in_place_dist`` and ``slide_penalty_scale`` by stages, stage ``k`` using entry ``k`` of each list.
The stage advances when the gated fold rate over a window of ``window_episodes`` finished episodes
reaches ``advance_rate``; ``start_stage`` restarts a resumed run where it stood (``mdp/curriculum.py``).
``termination.off_table_curriculum.overhang`` steps the ``off_table`` end the same way, on its own
stages: stage ``k`` lets the sheet reach ``overhang[k]`` past the table's edges (``.inf``: no end).
With ``reset.bank.curricula_from_home_only`` both count only the episodes that started from home (``start_kind``).

A non-finite or implausibly large reward (a diverging env) is zeroed and the env flagged for reset.

Terminated on ``fold`` (the criterion held ``termination.success_steps`` steps; the step the bonus
pays on), ``fall`` (the sheet's centre below 0.1 m), ``hand_far`` (a fingertip more than 1.5 m from
the sheet), ``nonfinite`` (the env diverged this step), and the backend's own checks when switched on
(``finger_penetration``, ``off_table``); truncated on ``timeout``. ``fold_held``
(the criterion held ``HELD_FOLD_STEPS``) is reported, not acted on.

The goal is a pose -- the fold targets' centre and the folded half's orientation -- kept as STATE:
refreshed at reset and with every observation, and read one step old by the critic's goal
distance (``closest_keypoint_max_dist``), as the Play prior's critic learnt it.
"""

from __future__ import annotations

import math

import torch

from . import surface_layered, surface_match
from .curriculum import StagedCurriculum
from .fold import FoldGeometry
from .geometry import quat
from .multi_finger import FingerCount
from .reset_bank import START_HOME, START_LIFTED
from .robot import NUM_FINGERTIPS, RobotLayout
from .state import FoldView, SheetLayout, SimState

#: Two fingers press on opposite faces of a plate when the cosine between its forces on them is at most this
#: (their directions at least 120 deg apart). A finger that pushes the plate's edge sideways is at about 90 deg.
OPPOSITE_FACES_MAX_COS = -0.5

__all__ = ["HELD_FOLD_STEPS", "REWARD_SANITY_LIMIT", "ClothTask", "apply_local_offset", "keypoints_world"]

#: Any |reward| above this is a diverging env, not a task outcome: the most the task can pay in one
#: step is ``reach_goal_bonus`` (1000) plus shaping of order 100.
REWARD_SANITY_LIMIT = 1.0e4

#: Steps the fold criterion must hold to count as a held fold. Independent of
#: ``termination.success_steps``, which a finetune recipe may set to 1 so the bonus pays on first entry.
HELD_FOLD_STEPS = 10
#: ``surface.skip_far``: a sheet is skipped only when its distance lower bound exceeds the tolerance by
#: this much [m] (float rounding is ~1e-6 m; the margin costs nothing).
SKIP_FAR_MARGIN = 1.0e-3

#: The angle progress with a tilt limit: a moving half this far [m] below the stationary half's plane droops
#: (over the table's edge) and is not paid; 1.4 - 3.4 deg at the far edge of a 25 - 10 cm sheet.
DROOP_DEPTH = 3.0e-3


def apply_local_offset(pos_w, rot_wxyz, offset, batch_shape: tuple[int, ...]) -> torch.Tensor:
    """Shift batched world positions by one offset given in each pose's own frame."""
    offset_t = torch.as_tensor(offset, device=pos_w.device, dtype=pos_w.dtype).expand(*batch_shape, 3)
    shifted = quat.quat_apply(rot_wxyz.reshape(-1, 4), offset_t.reshape(-1, 3)).reshape(*batch_shape, 3)
    return pos_w + shifted


def keypoints_world(center_pos: torch.Tensor, center_rot: torch.Tensor, kp_offsets: torch.Tensor) -> torch.Tensor:
    """``centre + R * offsets``: (N, 3), (N, 4) wxyz, (N, K, 3) -> (N, K, 3)."""
    n, k, _ = kp_offsets.shape
    rot = center_rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    return center_pos.unsqueeze(1) + quat.quat_apply(rot, kp_offsets.reshape(-1, 3)).reshape(n, k, 3)


def ratchet_unset(best: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """``best`` with every not-yet-observed entry (``< 0``) set to ``current``."""
    return torch.where(best < 0.0, current, best)


class ClothTask:
    def __init__(
        self, cfg, layout: SheetLayout, robot: RobotLayout, *, num_envs: int, device, env_origins, extras: dict,
        observed_goal_quat,
    ) -> None:
        self.cfg, self.robot = cfg, robot
        self.num_envs, self.device = num_envs, device
        self.env_origins = env_origins
        self.extras = extras
        self.geometry = FoldGeometry(layout, num_envs=num_envs, device=device, observed_goal_quat=observed_goal_quat)
        self.object_scale = layout.object_scale
        #: ``cloth.goal_angle_deg`` [rad]: the range each episode's goal angle is drawn from; None: the full fold.
        self.goal_angle_range = None
        if cfg.cloth.goal_angle_deg is not None:
            self.goal_angle_range = tuple(math.radians(float(deg)) for deg in cfg.cloth.goal_angle_deg)
            self.geometry.enable_goal_angle()
        fingertip_names = getattr(getattr(robot, "spec", None), "fingertip_link_names", ())
        self.thumb = next((i for i, name in enumerate(fingertip_names) if "thumb" in name), NUM_FINGERTIPS - 1)
        self.finger_count = FingerCount(cfg.multi_finger, thumb=self.thumb, num_envs=num_envs, device=device)
        #: ``reward.fold_progress: angle``: the fold progress reward ratchets on the crease hinges' angle.
        self.angle_progress = cfg.reward.fold_progress == "angle"
        self.approach_far_edge = cfg.reward.approach_target == "far_edge"
        self.approach_pinch_start = cfg.reward.approach_target == "pinch_start"
        self._allocate()

    def _allocate(self) -> None:
        n, dev = self.num_envs, self.device
        reset_cfg = self.cfg.reset
        # Folds this episode, and in the finished one (the logger's `successes`).
        self.successes = torch.zeros(n, dtype=torch.long, device=dev)
        self.prev_episode_successes = torch.zeros(n, dtype=torch.long, device=dev)
        # The fold: steps the criterion has held, the bonus mask, best fold error (-1 = unset).
        self.fold_hold = torch.zeros(n, dtype=torch.long, device=dev)
        self.longest_fold_hold = torch.zeros(n, dtype=torch.long, device=dev)   # this episode (``hold_rew``)
        self.fold_bonus_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        self.closest_fold_err = torch.full((n,), -1.0, device=dev)
        # The fold criterion this step, before the finger count is asked.
        self.fold_in_tolerance = torch.zeros(n, dtype=torch.bool, device=dev)
        # The crease hinges' angle this step [rad] (``ClothBackend.crease_angle``; None: not read) and
        # the episode's best (-1 = unset).
        self.crease_angle: torch.Tensor | None = None
        self.best_crease_angle = torch.full((n,), -1.0, device=dev)
        # The hand and goal measurements, with their best-so-far values (-1 = unset).
        self.curr_fingertip_distances = torch.zeros(n, NUM_FINGERTIPS, device=dev)
        self.closest_fingertip_dist = torch.full((n, NUM_FINGERTIPS), -1.0, device=dev)
        self.keypoints_max_dist = torch.zeros(n, device=dev)
        self.closest_keypoint_max_dist = torch.full((n,), -1.0, device=dev)
        self.lifted_object = torch.zeros(n, dtype=torch.bool, device=dev)
        self.object_init_z = torch.full((n,), reset_cfg.table_reset_z + reset_cfg.table_object_z_offset, device=dev)
        self.table_z = torch.full((n,), float(reset_cfg.table_reset_z), device=dev)
        # Divergence guards: envs flagged this step (consumed by the dones), and running counts.
        self.nonfinite_envs = torch.zeros(n, dtype=torch.bool, device=dev)
        self.nonfinite_count = 0
        self.insane_count = 0
        # The goal pose (see the module doc) and the per-step outputs.
        self.goal_pos_w = torch.zeros(n, 3, device=dev)
        self.goal_quat = torch.zeros(n, 4, device=dev)
        self.reward_terms: dict[str, torch.Tensor] = {}
        self.termination_reasons: dict[str, torch.Tensor] = {}
        #: Fold error of a flat sheet: what a non-finite one counts as (set by the env at startup).
        self.flat_fold_err = 0.0
        # Drift (module doc): the stationary half's latched xy anchor, its previous xy (the per-step
        # travel), the latch, this step's travel, and the drift and yaw with their episode maxima.
        n_stationary = int(self.geometry.stationary_idx.numel())
        self.drift_anchor_xy = torch.zeros(n, n_stationary, 2, device=dev)
        self.drift_prev_xy = torch.zeros(n, n_stationary, 2, device=dev)
        self.drift_anchored = torch.zeros(n, dtype=torch.bool, device=dev)
        self.slide_step = torch.zeros(n, device=dev)
        self.drift = torch.zeros(n, device=dev)
        self.drift_max = torch.zeros(n, device=dev)
        # Airborne (module doc): the sheet's lowest point when it landed.
        self.landed_z = torch.zeros(n, device=dev)
        self.yaw = torch.zeros(n, device=dev)
        self.yaw_max = torch.zeros(n, device=dev)
        # The surface criterion (module doc): the frozen goal sheet (world frame, particle grid) and
        # this step's distances to it [m] -- after the best in-plane placement (the unlabelled one and,
        # with ``surface.layered``, the layered one), and as it is.
        self.surface_ordered = self.cfg.termination.success == "surface_ordered"
        self.surface = self.surface_ordered or self.cfg.termination.success == "surface"
        self.surface_layered = self.cfg.termination.success == "surface" and bool(self.cfg.termination.surface.layered)
        n_particles = int(self.geometry.layout.resolution) ** 2
        self.frozen_goal_w = torch.zeros(n, n_particles, 3, device=dev)
        self.goal_is_frozen = torch.zeros(n, dtype=torch.bool, device=dev)
        #: ``surface_match.cloud_extent`` of the frozen goal (``surface.skip_far``).
        self.frozen_goal_extent = torch.zeros(n, 3, device=dev)
        self.aligned_dist = torch.full((n,), float("inf"), device=dev)
        self.layered_dist = torch.full((n,), float("inf"), device=dev)
        self.in_place_dist = torch.full((n,), float("inf"), device=dev)
        self.aligned_yaw = torch.zeros(n, device=dev)
        #: The old criterion (``fold_error``), reported for comparison when ``surface`` decides.
        self.designated_folded = torch.zeros(n, dtype=torch.bool, device=dev)
        # Where each env's episode started (``reset_bank.START_*``; the env sets it after the bank's draw).
        self.start_kind = torch.full((n,), START_HOME, dtype=torch.long, device=dev)
        # The pinch (module doc).
        #: (N, 5, 3) [N] the moving half's force on each finger this step.
        self.finger_force_vector: torch.Tensor | None = None
        #: (N,) how many steps in a row the moving half has been pinched.
        self.steps_pinched = torch.zeros(n, dtype=torch.long, device=dev)
        #: (N,) whether this episode can still earn the pinch reward.
        self.can_earn_pinch = torch.ones(n, dtype=torch.bool, device=dev)
        # The two curricula (module doc), each stepped by the fold rate.
        gate = self.cfg.termination.gate_curriculum
        self.gate_curriculum = StagedCurriculum(
            len(gate.max_in_place_dist), gate.start_stage, gate.advance_rate, gate.window_episodes
        )
        table = self.cfg.termination.off_table_curriculum
        self.off_table_curriculum = StagedCurriculum(
            len(table.overhang), table.start_stage, table.advance_rate, table.window_episodes
        )

    # ------------------------------------------------------------------ the curricula

    def gate(self) -> tuple[float, float]:
        """``(max_in_place_dist m, slide_penalty_scale)`` in force now."""
        if self.gate_curriculum.on:
            curriculum, stage = self.cfg.termination.gate_curriculum, self.gate_curriculum.stage
            return float(curriculum.max_in_place_dist[stage]), float(curriculum.slide_penalty_scale[stage])
        return float(self.cfg.termination.max_in_place_dist), float(self.cfg.reward.slide_penalty_scale)

    def off_table_overhang(self) -> float:
        """How far [m] the sheet may reach past the table's edges now before ``off_table`` ends the
        episode (``.inf``: not at all)."""
        if self.off_table_curriculum.on:
            return float(self.cfg.termination.off_table_curriculum.overhang[self.off_table_curriculum.stage])
        return 0.0

    def _advance_curricula(self, done: torch.Tensor, fold: torch.Tensor) -> None:
        """Count this step's finished episodes in both curricula; log the values in force."""
        if self.cfg.reset.bank.curricula_from_home_only:
            done = done & (self.start_kind == START_HOME)
        if self.gate_curriculum.count(done, fold):
            max_in_place, slide_scale = self.gate()
            print(f"[cloth] gate curriculum -> stage {self.gate_curriculum.stage}: fold rate "
                  f"{self.gate_curriculum.last_rate:.3f}; in place < {max_in_place * 100:.1f} cm, "
                  f"slide {slide_scale:.0f}/m", flush=True)
        if self.gate_curriculum.on:
            max_in_place, slide_scale = self.gate()
            self.extras["gate_stage"] = float(self.gate_curriculum.stage)
            self.extras["gate_max_in_place_dist"] = max_in_place
            self.extras["gate_slide_penalty"] = slide_scale
            self.extras["gate_window_rate"] = self.gate_curriculum.last_rate

        if self.off_table_curriculum.count(done, fold):
            print(f"[cloth] off_table curriculum -> stage {self.off_table_curriculum.stage}: fold rate "
                  f"{self.off_table_curriculum.last_rate:.3f}; overhang <= {self.off_table_overhang() * 100:.1f} cm",
                  flush=True)
        if self.off_table_curriculum.on:
            self.extras["off_table_stage"] = float(self.off_table_curriculum.stage)
            self.extras["off_table_overhang"] = min(self.off_table_overhang(), 1.0)  # .inf logged as 1 m
            self.extras["off_table_window_rate"] = self.off_table_curriculum.last_rate

    # ------------------------------------------------------------------ geometry queries

    def derive(self, state: SimState) -> FoldView:
        return self.geometry.derive(state.points_w, state.points_vel_w)

    def sheet_size(self) -> torch.Tensor:
        """``(N,)`` each env's sheet side [m]."""
        layout = self.geometry.layout
        if layout.env_size is not None:
            return layout.env_size.to(self.device).float()
        return torch.full((self.num_envs,), float(layout.size), device=self.device)

    @property
    def surface_dist(self) -> torch.Tensor:
        """``(N,)`` the distance the surface criterion holds below its tolerance: the layered one with
        ``surface.layered``, else the aligned one (unlabelled; per particle with ``surface_ordered``)."""
        return self.layered_dist if self.surface_layered else self.aligned_dist

    def surface_tolerance(self) -> torch.Tensor:
        """``(N,)`` the surface criterion's tolerance [m]: ``surface.tolerance_m`` at every size when
        it is > 0, else ``surface.tolerance_frac`` x each sheet's side."""
        surface = self.cfg.termination.surface
        if float(surface.tolerance_m) > 0.0:
            return torch.full((self.num_envs,), float(surface.tolerance_m), device=self.device)
        return float(surface.tolerance_frac) * self.sheet_size()

    def is_folded(self, view: FoldView) -> torch.Tensor:
        """The fold criterion (``termination.success``, module doc); the surface one reads the
        distances ``_update_surface`` measured this step."""
        if self.surface:
            folded = self.goal_is_frozen & (self.surface_dist < self.surface_tolerance())
            max_in_place, _ = self.gate()
            if max_in_place < float("inf"):
                folded = folded & (self.in_place_dist < max_in_place)
            return folded
        if self.geometry.goal_angle is not None:
            folded = self.geometry.moving_half_error(view) < self.goal_angle_tolerance()
            max_in_place, _ = self.gate()
            if max_in_place < float("inf"):
                folded = folded & (self.drift < max_in_place)
            return folded
        return self.is_folded_designated(view)

    def is_folded_designated(self, view: FoldView) -> torch.Tensor:
        """Both conditions: keypoints on target AND the footprint halved.

        With goal tasks (``fold_pool.goal_task``): ``any_fold`` needs only the fold error (the
        smaller of the designated and the look-alike one) within tolerance; ``half_fold`` keeps
        both conditions for the designated fold, and a look-alike within tolerance also counts."""
        c = self.cfg.cloth
        tol = c.keypoint_tolerance
        if view.designated_error is None:
            return (view.fold_error < tol) & (view.footprint < c.max_folded_footprint)
        if self.geometry.goal_tasks.any_fold:
            return view.fold_error < tol
        return ((view.designated_error < tol) & (view.footprint < c.max_folded_footprint)) | (view.lookalike_error < tol)

    def goal_angle_tolerance(self) -> torch.Tensor:
        """``(N,)`` the moving half's tolerance [m] with a goal angle: ``cloth.keypoint_tolerance``, or where
        larger the chord a far corner of the moving half (half a side from the crease) travels in
        ``cloth.keypoint_tolerance_deg``. The footprint is not asked: it is halved only at 180 deg."""
        tolerance = torch.full((self.num_envs,), float(self.cfg.cloth.keypoint_tolerance), device=self.device)
        angle = math.radians(float(self.cfg.cloth.keypoint_tolerance_deg))
        if angle > 0.0:
            chord = 2.0 * (0.5 * self.sheet_size()) * math.sin(0.5 * angle)
            tolerance = torch.maximum(tolerance, chord)
        return tolerance

    @property
    def keypoint_offsets(self) -> torch.Tensor:
        return self.geometry.keypoint_offsets

    def update_goal(self, view: FoldView) -> torch.Tensor:
        """Refresh the goal pose from ``view``; returns the goal marker's true pose (N, 7)."""
        self.goal_pos_w, self.goal_quat, marker = self.geometry.goal_pose(view)
        return marker

    # ------------------------------------------------------------------ the episode's start

    def sample_table(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Draw the table pose of ``env_ids``, (n, 7) env frame, wxyz: at the env origin, its height
        jittered by ``table_reset_z_range``. Drawn before the sheet, whose height it sets."""
        cfg = self.cfg.reset
        dev = self.device
        n = env_ids.numel()
        dz = torch.empty(n, device=dev).uniform_(-cfg.table_reset_z_range, cfg.table_reset_z_range)
        table_z = cfg.table_reset_z + dz
        self.table_z[env_ids] = table_z

        pos = torch.zeros(n, 3, device=dev)
        pos[:, 2] = table_z
        rot = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).unsqueeze(0).expand(n, -1)
        return torch.cat([pos, rot], dim=-1)

    def sample_sheet(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Draw the sheet's start pose of ``env_ids``, (n, 7) env frame, wxyz: at
        ``reset_position_noise_{x,y,z}`` around the env centre, at a uniformly random orientation of
        which the sheet keeps only the yaw (a uniform SO(3) draw has a uniform yaw).
        ``fixed_start_pose`` pins it (the evaluation protocol does). Its height is the lift latch's
        reference."""
        cfg = self.cfg.reset
        dev = self.device
        n = env_ids.numel()
        if cfg.fixed_start_pose is not None:
            fixed = torch.as_tensor(cfg.fixed_start_pose, device=dev, dtype=torch.float32)
            pos = fixed[:3].unsqueeze(0).expand(n, -1)
            rot = fixed[3:].unsqueeze(0).expand(n, -1)
        else:
            noise = torch.empty(n, 3, device=dev).uniform_(-1.0, 1.0)
            pos = torch.stack(
                (
                    noise[:, 0] * cfg.reset_position_noise_x,
                    noise[:, 1] * cfg.reset_position_noise_y,
                    self.table_z[env_ids] + cfg.table_object_z_offset + noise[:, 2] * cfg.reset_position_noise_z,
                ),
                dim=-1,
            )
            rot = quat.random_orientation(n, device=dev)
        self.object_init_z[env_ids] = pos[:, 2]
        return torch.cat([pos, rot], dim=-1)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Per-episode state back to its start: successes (kept as the finished episode's count),
        the best-so-far trackers (-1 = not observed yet), the lift latch and the fold counters."""
        self.prev_episode_successes[env_ids] = self.successes[env_ids]
        self.successes[env_ids] = 0
        self.closest_keypoint_max_dist[env_ids] = -1.0
        self.closest_fingertip_dist[env_ids] = -1.0
        self.lifted_object[env_ids] = False
        self.fold_hold[env_ids] = 0
        self.longest_fold_hold[env_ids] = 0
        self.closest_fold_err[env_ids] = -1.0
        self.best_crease_angle[env_ids] = -1.0
        self.fold_bonus_mask[env_ids] = False
        self.start_kind[env_ids] = START_HOME
        self.steps_pinched[env_ids] = 0
        self.can_earn_pinch[env_ids] = True
        self.drift_anchored[env_ids] = False
        self.slide_step[env_ids] = 0.0
        self.drift[env_ids] = 0.0
        self.drift_max[env_ids] = 0.0
        self.yaw[env_ids] = 0.0
        self.yaw_max[env_ids] = 0.0
        self.goal_is_frozen[env_ids] = False
        self.aligned_dist[env_ids] = float("inf")
        self.in_place_dist[env_ids] = float("inf")

    def set_start_kind(self, env_ids: torch.Tensor, kind: torch.Tensor) -> None:
        """Where the episodes of ``env_ids`` start (``reset_bank.START_*``), after :meth:`reset`. An episode
        that starts with the sheet lifted cannot earn the pinch reward."""
        self.start_kind[env_ids] = kind
        self.can_earn_pinch[env_ids] = kind != START_LIFTED

    def draw_goal_angle(self, env_ids: torch.Tensor, closable_angle: torch.Tensor | None) -> None:
        """This episode's goal angle for ``env_ids``: uniform in ``cloth.goal_angle_deg``, but not past
        ``closable_angle`` (n,) [rad], the angle the sheet can close to (None: no such limit). A sheet
        that cannot reach ``lo`` gets the angle it closes to, so ``[180, 180]`` is the full fold: closed
        until the plates' contact shells meet."""
        lo, hi = self.goal_angle_range
        n = env_ids.numel()
        top = torch.full((n,), hi, device=self.device)
        if closable_angle is not None:
            top = torch.minimum(top, closable_angle)
        low = top.clamp(max=lo)
        self.geometry.goal_angle[env_ids] = low + (top - low) * torch.rand(n, device=self.device)

    # ------------------------------------------------------------------ fold progress

    def _stationary_level(self, view: FoldView) -> torch.Tensor:
        """``(N,)`` bool: the stationary half's plane is within ``reward.progress_max_tilt_deg`` of flat."""
        return view.frame_r[:, 2, 2] >= math.cos(math.radians(float(self.cfg.reward.progress_max_tilt_deg)))

    def _moving_half_droops(self, view: FoldView) -> torch.Tensor:
        """``(N,)`` bool: part of the moving half, still on its own side of the crease, is more than
        ``DROOP_DEPTH`` below the stationary half's plane (it hangs over the table's edge)."""
        g = self.geometry
        local = torch.einsum("nji,npj->npi", view.frame_r, view.points_w[:, g.moving_idx] - view.frame_c.unsqueeze(1))
        beyond_crease = local[..., g.axis] + g.st_rest_centroid[..., g.axis].reshape(-1, 1) > -DROOP_DEPTH   # 90 deg down included
        return (beyond_crease & (local[..., 2] < -DROOP_DEPTH)).any(dim=1)

    def episode_start(self, episode_length_buf: torch.Tensor) -> torch.Tensor:
        """``(N,)`` bool: the episode's first step (delay lines flush on it)."""
        return (episode_length_buf == 0) & (self.successes == 0)

    # ------------------------------------------------------------------ dones

    def fingertip_pads_w(self, state: SimState) -> torch.Tensor:
        """``(N, 5, 3)`` fingertip positions, at the pad point the policy observes when
        ``reward.fingertip_distance_from_pad`` (``RobotSpec.fingertip_offset``)."""
        fingertips = state.body_state_w[:, self.robot.fingertip_body_ids, :]
        pos = fingertips[:, :, 0:3]
        if self.cfg.reward.fingertip_distance_from_pad:
            pos = apply_local_offset(pos, fingertips[:, :, 3:7], self.robot.spec.fingertip_offset, (self.num_envs, NUM_FINGERTIPS))
        return pos

    def approach_targets(self, view: FoldView) -> torch.Tensor:
        """``(N, 1 or 5, 3)`` env frame: where the fingertip approach reward leads the fingertips
        (``reward.approach_target``, module doc). The keypoints are the moving half's corners, crease-near
        then crease-far (``grid.corner_indices``)."""
        far_edge = view.keypoints_w[:, 2:4].mean(dim=1) - self.env_origins
        if self.approach_pinch_start:
            return self._pinch_start_targets(view, far_edge)
        if self.approach_far_edge:
            return far_edge.unsqueeze(1)
        return (view.object_pos_w - self.env_origins).unsqueeze(1)

    def _pinch_start_targets(self, view: FoldView, far_edge: torch.Tensor) -> torch.Tensor:
        """``(N, 5, 3)`` env frame, ``approach_target: pinch_start``: the thumb to the middle of the far edge
        (``far_edge``), the four fingers ``pinch_start_dist`` outside it, low enough to get under the sheet."""
        crease = view.keypoints_w[:, 0:2].mean(dim=1) - self.env_origins
        outward = far_edge - crease
        outward[:, 2] = 0.0
        outward = outward / outward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        finger_target = far_edge + float(self.cfg.reward.pinch_start_dist) * outward
        finger_target[:, 2] = crease[:, 2]           # the crease stays on the table while the moving half is lifted
        targets = finger_target.unsqueeze(1).repeat(1, NUM_FINGERTIPS, 1)
        targets[:, self.thumb] = far_edge
        return targets

    def _update_hand_and_goal_metrics(self, state: SimState, view: FoldView) -> None:
        """Fingertip-to-sheet distances and the goal keypoint distance, with their best-so-far values."""
        origins = self.env_origins
        sheet_pos = view.object_pos_w - origins
        sheet_rot = view.object_quat_w
        goal_pos = self.goal_pos_w - origins
        fingertip_pos = self.fingertip_pads_w(state) - origins.unsqueeze(1)
        self.curr_fingertip_distances = torch.norm(fingertip_pos - self.approach_targets(view), dim=-1)

        sheet_kp = keypoints_world(sheet_pos, sheet_rot, self.keypoint_offsets)
        goal_kp = keypoints_world(goal_pos, self.goal_quat, self.keypoint_offsets)
        self.keypoints_max_dist = torch.norm(sheet_kp - goal_kp, dim=-1).max(dim=-1).values
        self.closest_keypoint_max_dist = ratchet_unset(self.closest_keypoint_max_dist, self.keypoints_max_dist)
        self.closest_fingertip_dist = ratchet_unset(self.closest_fingertip_dist, self.curr_fingertip_distances)

    def _update_drift(self, view: FoldView, episode_length_buf: torch.Tensor) -> None:
        """Latch the anchor once landed; this step's travel, the drift, the yaw and their maxima (module doc)."""
        stationary_xy = view.points_w[:, self.geometry.stationary_idx, :2]
        settled = episode_length_buf >= int(self.cfg.termination.drift_settle_steps)
        starts_on_table = self.start_kind != START_HOME                  # from the reset bank: nothing to wait for
        latch = ~self.drift_anchored & (settled | starts_on_table)
        self.drift_anchor_xy = torch.where(latch.view(-1, 1, 1), stationary_xy, self.drift_anchor_xy)
        self.drift_prev_xy = torch.where(latch.view(-1, 1, 1), stationary_xy, self.drift_prev_xy)
        self.landed_z = torch.where(latch, view.points_w[:, :, 2].amin(dim=1), self.landed_z)
        self.drift_anchored |= latch
        anchored = self.drift_anchored.float()
        travel = (stationary_xy - self.drift_prev_xy).norm(dim=-1).mean(dim=-1) * anchored
        drift = (stationary_xy - self.drift_anchor_xy).norm(dim=-1).mean(dim=-1) * anchored
        # In-plane rotation: the angle that best maps the centred anchor onto the centred points.
        anchor_c = self.drift_anchor_xy - self.drift_anchor_xy.mean(dim=1, keepdim=True)
        now_c = stationary_xy - stationary_xy.mean(dim=1, keepdim=True)
        cross = (anchor_c[..., 0] * now_c[..., 1] - anchor_c[..., 1] * now_c[..., 0]).sum(dim=-1)
        dot = (anchor_c * now_c).sum(dim=(-1, -2))
        yaw = torch.atan2(cross, dot).abs() * anchored
        # A diverged sheet (reset this step anyway) neither pays nor poisons the maximum.
        self.slide_step = torch.nan_to_num(travel, nan=0.0, posinf=0.0, neginf=0.0)
        self.drift = torch.nan_to_num(drift, nan=0.0, posinf=0.0, neginf=0.0)
        self.drift_max = torch.maximum(self.drift_max, self.drift)
        self.yaw = torch.nan_to_num(yaw, nan=0.0, posinf=0.0, neginf=0.0)
        self.yaw_max = torch.maximum(self.yaw_max, self.yaw)
        self.drift_prev_xy = stationary_xy.clone()

    def goal_now_w(self, view: FoldView) -> torch.Tensor:
        """``(N, P, 3)`` world: the designated goal sheet carried on the stationary half's live pose
        (what the fold progress reward measures against)."""
        goal_now, _goal_rest = self.geometry.goal_sheet(view.points_w)
        return goal_now

    def goal_reference_w(self, view: FoldView) -> torch.Tensor:
        """``(N, P, 3)`` world: the frozen goal sheet (``surface.ref_step``), or before it is frozen
        the live one."""
        return torch.where(self.goal_is_frozen.view(-1, 1, 1), self.frozen_goal_w, self.goal_now_w(view))

    def _update_surface(self, view: FoldView, episode_length_buf: torch.Tensor) -> None:
        """Freeze the goal sheet at ``surface.ref_step``; this step's aligned (and layered) and in-place
        distances."""
        surface_cfg = self.cfg.termination.surface
        freeze_now = ~self.goal_is_frozen & (episode_length_buf >= int(surface_cfg.ref_step))
        self.frozen_goal_w = torch.where(freeze_now.view(-1, 1, 1), self.goal_now_w(view), self.frozen_goal_w)
        self.goal_is_frozen |= freeze_now
        rows = freeze_now.nonzero(as_tuple=False).squeeze(1)
        if rows.numel() > 0:                                       # the frozen goal's extent, once an episode
            self.frozen_goal_extent[rows] = surface_match.cloud_extent(self.frozen_goal_w[rows])

        resolution = int(self.geometry.layout.resolution)
        sheet = torch.nan_to_num(view.points_w, nan=0.0, posinf=0.0, neginf=0.0)
        match_args = dict(
            fine_side=int(surface_cfg.fine_side), n_uniform_starts=int(surface_cfg.uniform_start_yaws),
            icp_iters=int(surface_cfg.icp_iters),
        )
        # No distance before the goal is frozen, nor for a diverged sheet (reset this step anyway).
        no_distance = ~torch.isfinite(view.points_w).all(dim=-1).all(dim=-1) | ~self.goal_is_frozen
        inf = torch.full((self.num_envs,), float("inf"), device=self.device, dtype=sheet.dtype)
        if self.surface_ordered:
            ordered = surface_match.ordered_distance(sheet, self.frozen_goal_w)
            self.aligned_dist = torch.where(no_distance, inf, ordered["max"])
            self.in_place_dist = torch.where(no_distance, inf, ordered["in_place"])
            self.aligned_yaw = ordered["yaw"]
            return

        # ``surface.skip_far``: the alignment (most of this function's time) only where the sheet can
        # be within the tolerance. ``far``: no placement brings it there (``distance_lower_bound`` above
        # the tolerance + SKIP_FAR_MARGIN), so it is not folded whatever the alignment would find; its
        # logged distances are that lower bound.
        skip = bool(surface_cfg.skip_far) and surface_match.samples_nest(resolution, int(surface_cfg.fine_side))
        if skip:
            bound = surface_match.distance_lower_bound(surface_match.cloud_extent(sheet), self.frozen_goal_extent)
            far = bound > self.surface_tolerance() + SKIP_FAR_MARGIN
            rows = (~no_distance & ~far).nonzero(as_tuple=False).squeeze(1)
            aligned_max = torch.where(no_distance, inf, bound)
            layered_max = aligned_max.clone()
            aligned_yaw = torch.zeros_like(inf)
            sheet_rows, goal_rows = sheet[rows], self.frozen_goal_w[rows]
        else:
            rows = None
            sheet_rows, goal_rows = sheet, self.frozen_goal_w

        if rows is None or rows.numel() > 0:
            if self.surface_layered:
                # The goal's top ply is the half the stage-1 / half_fold goal folds over, the sheet's
                # moving half (``FoldGeometry.goal_sheet``): the rows above the middle one for
                # ``fold_axis`` x (row i is x_i), the columns right of it for y.
                goal_top = ("row" if self.geometry.layout.fold_axis == "x" else "col", "upper")
                layered = surface_layered.layered_aligned_distance(
                    sheet_rows, goal_rows, resolution, goal_top=goal_top, **match_args,
                )
                aligned = {"max": layered["aligned_max"], "yaw": layered["yaw"]}
            else:
                aligned = surface_match.aligned_distance(sheet_rows, goal_rows, resolution, **match_args)
            if rows is None:
                aligned_max = torch.where(no_distance, inf, aligned["max"])
                layered_max = torch.where(no_distance, inf, layered["max"]) if self.surface_layered else aligned_max
                aligned_yaw = aligned["yaw"]
            else:
                aligned_max[rows] = aligned["max"]
                layered_max[rows] = layered["max"] if self.surface_layered else aligned["max"]
                aligned_yaw[rows] = aligned["yaw"]

        in_place = surface_match.in_place_distance(sheet, self.frozen_goal_w, resolution, fine_side=int(surface_cfg.fine_side))
        self.aligned_dist = aligned_max
        if self.surface_layered:
            self.layered_dist = layered_max
        self.in_place_dist = torch.where(no_distance, inf, in_place)
        self.aligned_yaw = aligned_yaw

    def compute_dones(
        self, state: SimState, view: FoldView, episode_length_buf, max_episode_length,
        failures: dict[str, torch.Tensor] | None = None, finger_force: torch.Tensor | None = None,
        crease_angle: torch.Tensor | None = None, finger_force_vector: torch.Tensor | None = None,
    ):
        """``(terminated, truncated)``; sets ``termination_reasons``, ``fold_bonus_mask`` and ``successes``.
        ``failures``: the backend's own failure checks this step, reason -> (N,) bool
        (``finger_penetration``, ``off_table``). A flagged env ends this step as a failure, and no
        fold counts for it, even one entered on this step. ``finger_force``: ``ClothBackend.finger_contact_force``;
        ``finger_force_vector``: ``ClothBackend.finger_contact_force_vector`` (the pinch reward)."""
        failures = failures or {}
        self.finger_force_vector = finger_force_vector
        if self.angle_progress and crease_angle is None:
            raise RuntimeError("reward.fold_progress: angle -- the backend reads no crease angle (rigid backend only)")
        self.crease_angle = crease_angle
        self._update_hand_and_goal_metrics(state, view)
        self._update_drift(view, episode_length_buf)
        if self.surface:
            self._update_surface(view, episode_length_buf)

        sheet_z = view.object_pos_w[:, 2] - self.env_origins[:, 2]
        fall = sheet_z < 0.1
        hand_far = self.curr_fingertip_distances.max(dim=-1).values > 1.5
        airborne_height = float(self.cfg.termination.sheet_airborne_height)
        if airborne_height > 0.0:
            lowest_z = view.points_w[:, :, 2].amin(dim=1)
            failures = {**failures, "airborne": self.drift_anchored & (lowest_z - self.landed_z > airborne_height)}
        flagged = torch.zeros_like(fall)
        for hit in failures.values():
            flagged = flagged | hit

        self.finger_count.update(finger_force)
        self.fold_in_tolerance = self.is_folded(view)
        folded = self.fold_in_tolerance & self.finger_count.enough_to_hold()
        self.fold_hold = torch.where(folded, self.fold_hold + 1, torch.zeros_like(self.fold_hold))
        fold = self.fold_hold >= int(self.cfg.termination.success_steps)
        fold_held = self.fold_hold >= HELD_FOLD_STEPS
        fold = fold & ~flagged
        fold_held = fold_held & ~flagged
        self.fold_bonus_mask.copy_(fold)
        self.successes += fold.long()

        # Consumed here: the reset restores a valid state.
        nonfinite = self.nonfinite_envs.clone()
        self.nonfinite_envs.zero_()

        truncated = episode_length_buf >= max_episode_length
        failed = fall | hand_far | nonfinite | flagged
        self._advance_curricula(failed | fold | truncated, fold)
        self.termination_reasons = {
            "fall": fall,
            "hand_far": hand_far,
            "timeout": truncated,
            "fold": fold,
            "fold_held": fold_held,
            "nonfinite": nonfinite,
            **failures,
        }
        if self.surface:
            # The old criterion, reported for comparison (not acted on).
            self.designated_folded = self.is_folded_designated(view)
            self.termination_reasons["fold_designated"] = self.designated_folded
        return failed | fold, truncated

    # ------------------------------------------------------------------ reward

    def compute_reward(self, state: SimState, view: FoldView) -> torch.Tensor:
        """This step's reward (N,); its terms go to ``reward_terms``."""
        reward_cfg = self.cfg.reward

        # The lift latch (Play's): set once the sheet's centre rises past `lifting_bonus_threshold`. It
        # gates the fingertip approach term and is observed by the critic (`lifted_object`).
        sheet_z = (view.object_pos_w - self.env_origins)[:, 2]
        lift = 0.05 + sheet_z - self.object_init_z
        self.lifted_object = (lift > reward_cfg.lifting_bonus_threshold) | self.lifted_object
        not_lifted = (~self.lifted_object).float()

        approach = torch.clamp(self.closest_fingertip_dist - self.curr_fingertip_distances, 0.0, 10.0)
        if self.approach_far_edge:
            # The thumb is not led to the far edge: on a sheet over ~17 cm the hand cannot span from there
            # to the stationary half, where the thumb holds the sheet (2026-12-21, FK over the joint limits).
            approach[:, self.thumb] = 0.0
        fingertip_approach = approach.sum(dim=-1) * not_lifted * reward_cfg.distance_delta_rew_scale
        self.closest_fingertip_dist = torch.minimum(self.closest_fingertip_dist, self.curr_fingertip_distances)
        self.closest_keypoint_max_dist = torch.minimum(self.closest_keypoint_max_dist, self.keypoints_max_dist)

        joint_speed = state.joint_vel.abs()
        arm_penalty = -reward_cfg.kuka_actions_penalty_scale * joint_speed[:, self.robot.arm_joint_ids].sum(dim=-1)
        hand_penalty = -reward_cfg.hand_actions_penalty_scale * joint_speed[:, self.robot.hand_joint_ids].sum(dim=-1)

        fold_progress = self._fold_progress(view) * self.finger_count.progress_share() * self._pinch_hold_share()
        fold_bonus = self.fold_bonus_mask.float() * float(reward_cfg.reach_goal_bonus)

        policy_dt = float(self.cfg.sim.dt) * int(self.cfg.decimation)
        # Capped per step: a sheet thrown off the table must not outweigh the task.
        slide = torch.clamp(self.slide_step - float(reward_cfg.slide_deadband) * policy_dt, 0.0, float(reward_cfg.slide_step_cap))
        _, slide_scale = self.gate()
        slide_penalty = -slide_scale * slide

        reward = fingertip_approach + fold_progress + fold_bonus + arm_penalty + hand_penalty
        if slide_scale != 0.0:
            reward = reward + slide_penalty
        # ``fold_hold`` was counted by this step's dones.
        hold = (self.fold_hold > self.longest_fold_hold).float() * float(reward_cfg.hold_rew)
        self.longest_fold_hold = torch.maximum(self.longest_fold_hold, self.fold_hold)
        reward = reward + hold
        pinch_rew = float(reward_cfg.pinch_rew)
        if pinch_rew > 0.0:
            pinch = self._first_pinch().float() * pinch_rew
            reward = reward + pinch
        reward = self._guard_reward(reward)
        self.reward_terms = {
            "fingertip_delta_rew": fingertip_approach,
            "keypoint_rew": fold_progress,
            "bonus_rew": fold_bonus,
            "kuka_actions_penalty": arm_penalty,
            "hand_actions_penalty": hand_penalty,
            "slide_penalty": slide_penalty,
            "hold_rew": hold,
            "total_reward": reward,
        }
        if pinch_rew > 0.0:
            self.reward_terms["pinch_rew"] = pinch
        self.extras["fold_rate"] = float(self.fold_bonus_mask.float().mean())
        if self.surface:
            # Means over the envs whose goal is frozen (the others have no distance yet).
            frozen = self.goal_is_frozen
            n_frozen = frozen.float().sum().clamp(min=1.0)
            self.extras["aligned_dist_mean"] = float(torch.where(frozen, self.aligned_dist, 0.0).sum() / n_frozen)
            if self.surface_layered:
                self.extras["layered_dist_mean"] = float(torch.where(frozen, self.layered_dist, 0.0).sum() / n_frozen)
            self.extras["in_place_dist_mean"] = float(torch.where(frozen, self.in_place_dist, 0.0).sum() / n_frozen)
            self.extras["fold_designated_rate"] = float(self.designated_folded.float().mean())
        return reward

    def fingers_against_thumb(self) -> torch.Tensor:
        """``(N,)`` how many fingers press on the moving half from the face opposite the thumb's this step;
        0 when the thumb does not press on it (module doc)."""
        if self.finger_force_vector is None:
            raise RuntimeError("reward.pinch_rew / pinch_hold_weights: the backend measures no finger contact force "
                               "(rigid backend with termination.max_finger_penetration > 0)")
        force = self.finger_force_vector                                        # (N, 5, 3)
        thumb_force = force[:, self.thumb].unsqueeze(1)                         # (N, 1, 3)
        is_pressing = force.norm(dim=-1) >= float(self.cfg.reward.pinch_force)  # (N, 5)
        cos_to_thumb = torch.cosine_similarity(force, thumb_force, dim=-1)      # (N, 5), the thumb's own is 1
        is_opposite_thumb = cos_to_thumb <= OPPOSITE_FACES_MAX_COS
        return (is_pressing & is_opposite_thumb).sum(dim=-1) * is_pressing[:, self.thumb]

    def pinched(self) -> torch.Tensor:
        """``(N,)`` bool: this step the thumb and at least ``pinch_fingers`` other fingers press on the moving
        half from opposite faces (module doc)."""
        return self.fingers_against_thumb() >= int(self.cfg.reward.pinch_fingers)

    def _pinch_hold_share(self) -> torch.Tensor | float:
        """``(N,)`` what this step's fold progress is multiplied by for folding while pinched (pinchHold,
        module doc); 1 without ``pinch_hold_weights``."""
        reward_cfg = self.cfg.reward
        if len(reward_cfg.pinch_hold_weights) == 0:
            return 1.0
        weights = torch.tensor([float(w) for w in reward_cfg.pinch_hold_weights], device=self.device)
        fingers = self.fingers_against_thumb()
        share = weights[fingers.clamp(max=weights.numel() - 1)]
        if self.crease_angle is not None:
            share = torch.where(self.crease_angle < math.radians(float(reward_cfg.pinch_hold_max_deg)), share, 1.0)
        self.extras["pinch_hold_fingers"] = float(fingers.float().mean())
        self.extras["pinch_hold_share"] = float(share.mean())
        return share

    def _first_pinch(self) -> torch.Tensor:
        """``(N,)`` bool: the envs that earn the pinch reward this step: the half has been pinched for
        ``pinch_steps`` steps in a row, for the first time this episode."""
        is_pinched = self.pinched()
        self.steps_pinched = torch.where(is_pinched, self.steps_pinched + 1, 0)
        earned = self.can_earn_pinch & (self.steps_pinched >= int(self.cfg.reward.pinch_steps))
        self.can_earn_pinch = self.can_earn_pinch & ~earned
        self.extras["pinched_rate"] = float(is_pinched.float().mean())
        return earned

    def _fold_progress(self, view: FoldView) -> torch.Tensor:
        """``(N,)`` this step's fold progress reward before the finger count's share. Ratcheted on the best
        fold this episode: regression is free, and oscillating cannot farm it. Both measures are tracked (the
        logs); ``reward.fold_progress`` says which one pays. A diverged sheet (reset this step anyway) counts
        as a flat one, so it can neither pay nor poison the ratchet."""
        reward_cfg = self.cfg.reward
        fold_error = torch.where(torch.isfinite(view.fold_error), view.fold_error, self.flat_fold_err)
        self.extras["fold_err_mean"] = float(fold_error.mean())
        self.closest_fold_err = ratchet_unset(self.closest_fold_err, fold_error)
        error_drop = (self.closest_fold_err - fold_error).clamp(0.0, 100.0)
        self.closest_fold_err = torch.minimum(self.closest_fold_err, fold_error)
        if self.crease_angle is None:
            return error_drop * float(reward_cfg.keypoint_rew_scale)

        angle = torch.nan_to_num(self.crease_angle, nan=0.0, posinf=0.0, neginf=0.0)
        goal_angle = self.geometry.goal_angle
        angle = angle.clamp(max=math.pi) if goal_angle is None else torch.minimum(angle, goal_angle)
        if self.angle_progress and float(reward_cfg.progress_max_tilt_deg) > 0.0:
            angle = torch.where(self._stationary_level(view) & ~self._moving_half_droops(view), angle, 0.0)
        self.best_crease_angle = ratchet_unset(self.best_crease_angle, angle)
        angle_gain = (angle - self.best_crease_angle).clamp(min=0.0)
        self.best_crease_angle = torch.maximum(self.best_crease_angle, angle)
        if self.angle_progress:
            return angle_gain / math.pi * float(reward_cfg.angle_rew)
        return error_drop * float(reward_cfg.keypoint_rew_scale)

    def _guard_reward(self, reward: torch.Tensor) -> torch.Tensor:
        """Zero a non-finite or implausibly large reward and flag the env for reset.

        Finiteness alone is not enough: a diverging articulation drives the joint-speed penalties to
        -1e5 .. -1e11 while every value is still finite (seen in jobs 197715 and 199350). Either way
        the number would reach the advantage and the gradient, so it contributes nothing and the env
        resets through the normal path (the dones consume ``nonfinite_envs``).
        """
        nonfinite = ~torch.isfinite(reward)
        if bool(nonfinite.any()):
            reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
            self.nonfinite_envs |= nonfinite
            print(f"[cloth] non-finite REWARD in {int(nonfinite.sum())}/{self.num_envs} envs -- zeroed and flagged for reset", flush=True)
        self.extras["nonfinite_reward"] = float(nonfinite.float().mean())

        insane = reward.abs() > REWARD_SANITY_LIMIT
        if bool(insane.any()):
            worst = float(reward[insane].abs().max())
            reward = torch.where(insane, torch.zeros_like(reward), reward)
            self.nonfinite_envs |= insane
            print(
                f"[cloth] INSANE REWARD in {int(insane.sum())}/{self.num_envs} envs (worst |r|={worst:.3e}, "
                f"limit {REWARD_SANITY_LIMIT:.0e}) -- zeroed and flagged for reset",
                flush=True,
            )
        self.extras["insane_reward"] = float(insane.float().mean())
        self.insane_count += int(insane.sum())
        self.extras["insane_total"] = float(self.insane_count)
        return reward
