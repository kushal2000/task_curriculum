"""Thin DirectRLEnv wrapper for Play.

The env owns Isaac Lab hook wiring and state buffers. Task math lives in the
utility modules called from each hook.
"""

from __future__ import annotations

import torch

from isaaclab.envs import DirectRLEnv

from .perception.pointcloud_obs import PointCloudObs, pc_layout
from .play_env_cfg import PlayEnvCfg
from .robots import get_robot_spec
from .utils.action_utils import apply_action_pipeline, apply_wrench_dr
from .utils.logging_utils import log_step_metrics
from .utils.obs_utils import (
    build_observations,
    compute_intermediate_values,
    compute_obs_dim,
)
from .utils.reset_utils import allocate_state_buffers, reset_env_state
from .utils.reward_utils import compute_rewards
from .utils.scene_utils import apply_physx_material_properties, setup_scene
from .utils.curriculum_state import get_tolerance_curriculum_state, set_tolerance_curriculum_state
from .utils.termination_utils import compute_terminations, update_tolerance_curriculum


__all__ = ["PlayEnv", "PlayEnvCfg"]


class PlayEnv(DirectRLEnv):
    cfg: PlayEnvCfg

    def __init__(
        self, cfg: PlayEnvCfg, render_mode: str | None = None, **kwargs
    ) -> None:
        self.robot_spec = get_robot_spec(cfg.robot)
        # Size the spaces before DirectRLEnv / rl_games observes the configclass.
        cfg.action_space = self.robot_spec.num_joints
        self.pc = None  # obs.mode=pointcloud: perception/pointcloud_obs.PointCloudObs, built after the scene
        if cfg.obs.mode == "keypoints":
            cfg.observation_space = compute_obs_dim(cfg.obs.obs_list)
            cfg.state_space = compute_obs_dim(cfg.obs.state_list)
        elif cfg.obs.mode == "pointcloud":
            layout = pc_layout(cfg)
            cfg.observation_space, cfg.state_space = layout["policy_dim"], layout["critic_dim"]
            # Goals the two cameras can see (obs.pointcloud.target_volume_*).
            cfg.reset.target_volume_mins = tuple(cfg.obs.pointcloud.target_volume_mins)
            cfg.reset.target_volume_maxs = tuple(cfg.obs.pointcloud.target_volume_maxs)
        else:
            raise ValueError(f"obs.mode must be keypoints or pointcloud, got {cfg.obs.mode!r}")

        super().__init__(cfg, render_mode, **kwargs)  # runs _setup_scene
        apply_physx_material_properties(self)
        allocate_state_buffers(self)
        if cfg.obs.mode == "pointcloud":
            self.pc = PointCloudObs(self)

    def _setup_scene(self) -> None:
        setup_scene(self)

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        reset_env_state(
            self,
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long),
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        apply_action_pipeline(self, actions)
        apply_wrench_dr(self)

    def _apply_action(self) -> None:
        # Called decimation times per policy step; idempotent.
        self.robot.set_joint_position_target(self._cur_targets)
        # The hand's passive spring, from this physics step's joint positions. An implicit actuator
        # does not clip an effort target, so the torque limit applies to the PD alone, as the
        # firmware's current limit does on the real hand.
        self.robot.set_joint_effort_target(
            self._spring_k * (self._spring_ref - self.robot.data.joint_pos)
        )

    # rl_games checkpoints these (rlgames_utils.register_rlgames_env) so a resume keeps the curriculum.
    def get_env_state(self) -> dict:
        return get_tolerance_curriculum_state(self)

    def set_env_state(self, env_state: dict | None) -> None:
        set_tolerance_curriculum_state(self, env_state)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        update_tolerance_curriculum(self)
        compute_intermediate_values(self)
        return compute_terminations(self)

    def _get_rewards(self) -> torch.Tensor:
        reward = compute_rewards(self)
        log_step_metrics(self)
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return build_observations(self)
