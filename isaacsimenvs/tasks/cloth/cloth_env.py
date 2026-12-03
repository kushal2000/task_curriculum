"""``ClothEnv``: the fold task's lifecycle, shared by both backends.

Isaac Lab's ``DirectRLEnv`` steps the physics and resets finished envs; this class connects its
hooks to four parts, which hand each other the dataclasses of ``mdp/state.py``:

    controller     mdp/actions.JointController         policy action -> joint targets (+ passive spring)
    task           mdp/task.ClothTask                  episode start, dones, reward, fold goal
    observations   mdp/observations.ObservationBuilder policy and critic vectors (keypoints or a point
                                                       cloud, obs.object), observation DR
    dr             mdp/randomization.DomainRandomization  per-episode DR draws

    _pre_physics_step   controller.process
    _apply_action       targets + spring effort to the robot (every physics step)
    _get_dones          task.compute_dones(state, view)
    _get_rewards        task.compute_reward(state, view)
    _reset_idx          backend.begin_reset, controller / task draws written to the scene, DR draws,
                        backend.end_reset
    _get_observations   task.update_goal, observations.build

The simulator side is a backend object (``backends/base.ClothBackend``) the env owns:
``backends/rigid/backend.RigidBackend`` (PhysX, the fold-shape pool of hinged plates) or
``backends/vbd/backend.VbdBackend`` (Newton, a VBD cloth). It builds the scene (robot, table, goal
marker, sheet), reads the sheet's points and writes resets; the task never sees which one it is.
"""

from __future__ import annotations

import torch
from isaaclab.envs import DirectRLEnv

from isaacsimenvs.robots import robot_spec

from . import compiled
from .backends.base import ClothBackend
from .mdp.actions import JointController
from .mdp.observations import ObservationBuilder, obs_dim
from .mdp.randomization import DomainRandomization
from .mdp.robot import RobotLayout, to_torch
from .mdp.state import FoldView, SimState
from .mdp.task import ClothTask
from .perception.keypoints import OBJECT_FIELDS

__all__ = ["ClothEnv"]


class ClothEnv(DirectRLEnv):
    """Fold half a sheet onto the other half."""

    def __init__(self, cfg, render_mode: str | None = None, *, backend: type[ClothBackend], **kwargs) -> None:
        cfg.check()  # after every override (task.yaml, recipe, command line)
        compiled.configure(bool(getattr(cfg, "torch_compile", False)))  # [torch_compile] before anything runs
        self.robot_spec = robot_spec(cfg.hand_sysid)
        n_joints = self.robot_spec.num_joints
        cfg.action_space = n_joints
        cfg.observation_space = obs_dim(cfg.obs.obs_list, n_joints)
        if cfg.obs.object == "pointcloud":  # [proprio | points (M x D) | mask (M)]
            from .perception.pointcloud_obs import point_cloud_layout

            m, d = point_cloud_layout(cfg.obs.pointcloud)
            cfg.observation_space = obs_dim([f for f in cfg.obs.obs_list if f not in OBJECT_FIELDS], n_joints) + m * d + m
        cfg.state_space = obs_dim(cfg.obs.state_list, n_joints)
        if cfg.obs.object == "pointcloud" and int(cfg.obs.pointcloud.critic_grid_side) > 0:
            cfg.state_space += 3 * 3 * int(cfg.obs.pointcloud.critic_grid_side) ** 2   # three clean grids (ObservationBuilder)
        self.backend = backend(cfg, self.robot_spec)
        if float(cfg.termination.max_finger_penetration) > 0.0 and not self.backend.measures_finger_penetration:
            raise ValueError(f"termination.max_finger_penetration: {backend.__name__} cannot measure finger penetration")
        with self.backend.construction_context():
            super().__init__(cfg, render_mode, **kwargs)  # builds the scene (_setup_scene)
        self._check_env_order()
        dev, n = self.device, self.num_envs
        self.robot_layout = RobotLayout(
            self.robot, self.robot_spec, num_joints=n_joints, robot_urdf=cfg.assets.robot_urdf, device=dev
        )
        layout = self.backend.sheet_layout()
        self.task = ClothTask(
            cfg, layout, self.robot_layout, num_envs=n, device=dev, env_origins=self.scene.env_origins,
            extras=self.extras, observed_goal_quat=self.backend.observed_goal_quat,
        )
        # Observed by the critic (`reward`) from the first reset on, before any step has paid one.
        self.reward_buf = torch.zeros(n, device=dev)
        self.dr = DomainRandomization(cfg, self.robot_layout, self.robot, num_envs=n, device=dev)
        self.controller = JointController(cfg, self.robot_layout, self.dr, step_dt=self.step_dt, num_envs=n, device=dev)
        self.observations = ObservationBuilder(
            cfg, self.robot_layout, self.controller, self.task, self.dr, num_envs=n, device=dev,
            env_origins=self.scene.env_origins, extras=self.extras,
        )
        self.backend.finish_setup()
        view = self._derive_sheet()
        # Fold error of a flat sheet: the stand-in for a non-finite one (ClothTask.compute_reward).
        self.task.flat_fold_err = float(view.fold_error.nan_to_num(nan=0.0).max().item())
        self._write_goal(view)
        self._step_state: tuple[SimState, FoldView] | None = None
        self.backend.start(self._reset_table)
        #: goal_random (``fold_pool.goal_task.placement: random``): each episode's problem and fixed goal.
        self.goal_random = None
        gtc = getattr(getattr(cfg, "fold_pool", None), "goal_task", None)
        if gtc is not None and str(getattr(gtc, "placement", "live")) == "random":
            from .mdp.goal_random import GoalRandom

            self.goal_random = GoalRandom(self)

    def _check_env_order(self) -> None:
        """Row i of every PhysX asset view must be env i: Isaac Lab indexes asset data by env id."""
        for name, asset in (("robot", self.robot), ("table", self.table), ("goal_viz", self.goal_viz)):
            view = getattr(asset, "root_physx_view", None)
            paths = getattr(view, "prim_paths", None)
            if paths is None:  # Newton: environments are separate worlds, indexed by env id
                continue
            wrong = [(i, p) for i, p in enumerate(paths) if f"/env_{i}/" not in p]
            if wrong:
                raise RuntimeError(f"{name}: PhysX view rows are not in env order, e.g. row {wrong[0][0]} is {wrong[0][1]}")

    # ------------------------------------------------------------------ the scene, as the backend built it

    @property
    def robot(self):
        return self.backend.robot

    @property
    def table(self):
        return self.backend.table

    @property
    def goal_viz(self):
        return self.backend.goal_viz

    # ------------------------------------------------------------------ state reads

    def sim_state(self) -> SimState:
        """The robot and the sheet now (``mdp/state.SimState``)."""
        data = self.robot.data
        points, velocities = self.backend.read_points()
        return SimState(
            joint_pos=to_torch(data.joint_pos),
            joint_vel=to_torch(data.joint_vel),
            body_state_w=to_torch(data.body_state_w),
            body_pos_w=to_torch(data.body_pos_w),
            body_quat_w=to_torch(data.body_quat_w),
            points_w=points,
            points_vel_w=velocities,
        )

    def _to_world(self, env_ids: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """An env-frame pose (n, 7) in the world frame."""
        return torch.cat([pose[:, :3] + self.scene.env_origins[env_ids], pose[:, 3:]], dim=-1)

    def _reset_table(self, env_ids: torch.Tensor) -> None:
        """Draw the table's pose and move it there."""
        self.table.write_root_pose_to_sim(self._to_world(env_ids, self.task.sample_table(env_ids)), env_ids=env_ids)

    def _table_top_w(self, ids: torch.Tensor) -> torch.Tensor:
        """``(n,)`` world height of the table tops of ``ids`` this episode (their drawn table pose + half its box)."""
        return self.task.table_z[ids] + self.scene.env_origins[ids, 2] + float(self.cfg.reset.table_half_height)

    def _set_goal_height(self, ids: torch.Tensor) -> None:
        """``goal_task.on_table``: the goal of ``ids`` on this episode's table (world z of its top + half the slab)."""
        g = self.task.geometry.goal_tasks
        if g is None or not g.on_table:
            return
        if not hasattr(self, "_slab_t"):
            slab = getattr(self.backend, "env_slab_np", None)
            self._slab_t = torch.as_tensor(slab, device=self.device, dtype=torch.float32)
        self.task.geometry.set_goal_height(ids, self._table_top_w(ids), self._slab_t[ids])

    def _derive_sheet(self) -> FoldView:
        """The fold from the sheet alone (no robot read): at startup and after a reset's writes."""
        return self.task.geometry.derive(*self.backend.read_points())

    def _write_goal(self, view: FoldView) -> None:
        """Refresh the goal pose and move the goal marker onto it (all envs)."""
        self.goal_viz.write_root_pose_to_sim(self.task.update_goal(view))

    # ------------------------------------------------------------------ Isaac Lab hooks

    def _setup_scene(self) -> None:
        self.backend.build_scene(self.scene, self.sim)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.controller.process(actions, self.task.episode_start(self.episode_length_buf))
        self.backend.pre_physics_step()

    def _apply_action(self) -> None:
        # Every physics step (decimation times per policy step).
        self.robot.set_joint_position_target(self.controller.targets)
        spring = self.controller.spring_effort(to_torch(self.robot.data.joint_pos))
        if spring is not None:
            self.robot.set_joint_effort_target(spring)
        substep = getattr(self.backend, "physics_substep", None)
        if substep is not None:
            substep()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The physics state of this step, read once for the dones and the reward that follows.
        state = self.sim_state()
        view = self.task.derive(state)
        self._step_state = (state, view)
        self._reset_since_dones = False  # [torch_compile] derive once: _get_observations reuses it
        max_penetration = float(self.cfg.termination.max_finger_penetration)
        finger_penetrated = self.backend.finger_penetration() > max_penetration if max_penetration > 0.0 else None
        # reward.all_fingertips_contact_window_s: the fingertip pads on the sheet (logged whenever the backend
        # measures them, the condition on or off).
        touch = self.backend.fingertip_touch() if hasattr(self.backend, "fingertip_touch") else None
        dones = self.task.compute_dones(
            state, view, self.episode_length_buf, self.max_episode_length, finger_penetrated=finger_penetrated,
            fingertip_touch=touch,
        )
        self.backend.add_termination_reasons(self.task.termination_reasons)
        return dones

    def _get_rewards(self) -> torch.Tensor:
        state, view = self._step_state
        reward = self.task.compute_reward(state, view)
        self._publish_metrics()
        self._publish_goal_random()
        self.backend.add_episode_final(self.extras["episode_final"], self.task.termination_reasons, self.episode_length_buf)
        return reward

    def _reset_idx(self, env_ids) -> None:
        self._reset_since_dones = True  # [torch_compile] the sim changed: _get_observations reads it again
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        gr = getattr(self, "goal_random", None)
        if gr is not None:  # before task.reset: the ended episodes' successes go to their curriculum buckets
            gr.pre_reset(ids)
        self.backend.begin_reset(ids)
        super()._reset_idx(env_ids)
        # Draws in a fixed order (it sets the random stream): robot, table, sheet, then DR.
        joint_pos, joint_vel = self.controller.sample_reset(ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)
        self.controller.reset(ids, joint_pos)
        self._reset_table(ids)
        if gr is not None:
            gr.set_start(ids)
        self.backend.write_sheet(ids, self._to_world(ids, self.task.sample_sheet(ids)), table_top_w=self._table_top_w(ids),
                                 yaw=gr.start_yaw(ids) if gr is not None else None)
        no_offset = gr.place_goals(ids) if gr is not None else None
        self.task.reset(ids)
        self.dr.reset(ids)
        self.observations.reset(ids)
        self._set_goal_height(ids)
        if not compiled.DERIVE_ONCE:  # [torch_compile] _get_observations, which always follows, refreshes the goal of every env
            self._write_goal(self._derive_sheet())
        self.backend.end_reset(ids)
        if gr is not None and no_offset.numel():
            # A move with no feasible offset (rare): flat, folded in place, not recorded.
            gr.as_fold(no_offset)
            gr.set_start(no_offset)
            self.backend.write_sheet(no_offset, self._to_world(no_offset, self.task.sample_sheet(no_offset)),
                                     table_top_w=self._table_top_w(no_offset), yaw=gr.start_yaw(no_offset))
            gr.place_goals(no_offset)
        if gr is not None:
            gr.started = True

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if self._step_state is not None and not getattr(self, "_reset_since_dones", True) and compiled.DERIVE_ONCE:
            state, view = self._step_state  # [torch_compile] nothing wrote to the sim since the dones read it
        else:
            state = self.sim_state()
            view = self.task.derive(state)
        # The goal rides on the stationary half's live frame: refreshed before it is observed.
        self._write_goal(view)
        start = self.task.episode_start(self.episode_length_buf)
        obs = self.observations.build(state, view, self.episode_length_buf, self.reward_buf, start)
        self.observations.guard_finite(obs, state, view, self.episode_length_buf)
        return obs

    def _publish_goal_random(self) -> None:
        gr = getattr(self, "goal_random", None)
        if gr is not None:
            gr.tick()   # the SGS step clock: outcomes are stamped with it (the most recent across GPUs)
        if gr is not None and getattr(self.task, "_metric_step", 1) % 16 == 0:
            gr.sync()   # pool the SGS estimates over GPUs (every rank reaches this step together)
            self.extras.update(gr.stats())  # wandb keys as named: sgs_fold/..., sgs_move/..., sgs_by_*/..., sgs_share/...

    def _publish_metrics(self) -> None:
        """Step extras for the RL-Games observer and the evaluation harness: per-step reward terms
        (``episode_cumulative``), per-episode outcomes (``episode_final``, one ``done_<reason>``
        per termination reason)."""
        task = self.task
        final = {"successes": task.successes.float()}
        final.update({f"done_{name}": value.float() for name, value in task.termination_reasons.items()})
        # Not `done_*` (the evaluation reads those as booleans). Copies: the reset that follows this
        # step zeroes the task's own tensors before the extras are read.
        final["stationary_drift"] = task.drift.clone()
        final["stationary_drift_max"] = task.drift_max.clone()
        final["stationary_yaw"] = task.yaw.clone()
        if task.surface:
            final["aligned_dist"] = task.aligned_dist.clamp(max=1.0)          # inf: no frozen goal yet
            if task.surface_layered:
                final["layered_dist"] = task.layered_dist.clamp(max=1.0)
            final["in_place_dist"] = task.in_place_dist.clamp(max=1.0)
        self.extras["episode_cumulative"] = task.reward_terms
        self.extras["episode_final"] = final
        self.extras["successes"] = task.prev_episode_successes.float()

    # ------------------------------------------------------------------ queries (eval, viewers)

    def fold_view(self, state: SimState | None = None) -> FoldView:
        """The fold now, or of ``state`` (``mdp/state.FoldView``): the sheet's points, the
        stationary half's frame, the corners and their targets, fold error, footprint."""
        return self._derive_sheet() if state is None else self.task.derive(state)

    def fold_error(self) -> torch.Tensor:
        """``(N,)`` max distance of a moving-half corner from its fold target."""
        return self.fold_view().fold_error

    def fold_targets_w(self) -> torch.Tensor:
        """``(N, 4, 3)`` where the moving half's corners belong when folded."""
        return self.fold_view().targets_w

    def cloth_keypoints_w(self) -> torch.Tensor:
        """``(N, 4, 3)`` the moving half's corners."""
        return self.fold_view().keypoints_w

    def footprint_ratio(self) -> torch.Tensor:
        """``(N,)`` the sheet's extent along its fold axis over its size."""
        return self.fold_view().footprint

    def is_folded(self) -> torch.Tensor:
        return self.task.is_folded(self.fold_view())

    def folded_half_w(self) -> torch.Tensor:
        """``(N, M, 3)`` where every point of the moving half belongs when folded (the ghost goal)."""
        return self.task.geometry.folded_half_w(self.fold_view())

    def folded_half_topology(self) -> list[int]:
        return self.task.geometry.folded_half_topology()

    def object_pos_w(self) -> torch.Tensor:
        """``(N, 3)`` the moving half's centre: the sheet as the policy's rigid object."""
        return self.fold_view().object_pos_w

    def cloth_points_w(self) -> torch.Tensor:
        """``(N, P, 3)`` the sheet's grid points."""
        return self.backend.read_points()[0]
