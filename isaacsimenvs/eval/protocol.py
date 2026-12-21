"""Settings that define the evaluation protocol, applied identically by every evaluator.

These are not task configuration and not tuning. Each one removes a source of variation that would
otherwise make two runs' numbers incomparable, so they live in one module.
"""

from __future__ import annotations


def disable_randomization(cfg) -> None:
    """Turn off every DR and reset-noise source, and pin the object's start pose.

    Domain randomisation is *on* by default in ``cfg/task/Play.yaml`` because that is the
    training regime. For evaluation it has to be off: obs/action delays, object-state noise and
    random wrench impulses all inject variance that has nothing to do with the policy under test.
    """
    dr = cfg.domain_randomization
    dr.use_obs_delay = False
    dr.use_action_delay = False
    dr.use_object_state_delay_noise = False
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = 0.0
    dr.torque_scale = 0.0
    dr.force_prob_range = (0.0001, 0.0001)
    dr.torque_prob_range = (0.0001, 0.0001)
    # obs.mode=pointcloud: the camera errors and delays (occlusion and the crop stay: they are the cameras).
    pc = cfg.obs.pointcloud
    pc.depth_noise_std_range = (0.0, 0.0)
    pc.drop_prob_range = (0.0, 0.0)
    pc.calib_xyz = (0.0, 0.0, 0.0)
    pc.calib_rot_deg = 0.0
    pc.delay_max = 0
    pc.proprio_delay_max = 0

    rs = cfg.reset
    rs.reset_position_noise_x = 0.0
    rs.reset_position_noise_y = 0.0
    rs.reset_position_noise_z = 0.0
    rs.reset_dof_pos_random_interval_arm = 0.0
    rs.reset_dof_pos_random_interval_fingers = 0.0
    rs.reset_dof_vel_random_interval = 0.0
    rs.table_reset_z_range = 0.0
    rs.fixed_start_pose = (
        rs.table_reset_xy[0],
        rs.table_reset_xy[1],
        rs.table_reset_z + rs.table_object_z_offset,
        1.0,
        0.0,
        0.0,
        0.0,
    )


def use_single_object_variant() -> None:
    """Give every environment the same object, by truncating the spawn list to its first entry.

    A control: it removes object diversity as a variable. Wraps the shared
    ``scene_utils.build_rigid_object_cfg``. Idempotent; call before the env is built.
    """
    from isaacsimenvs.tasks.play.utils import scene_utils

    current = scene_utils.build_rigid_object_cfg
    if getattr(current, "_single_variant", False):
        return

    def one_variant(prim_path, usd_paths):
        return current(prim_path, list(usd_paths)[:1])

    one_variant._single_variant = True
    scene_utils.build_rigid_object_cfg = one_variant


__all__ = ["disable_randomization", "use_single_object_variant"]
