"""``PointCloudCfg``: the ``obs.pointcloud`` section of ``PlayEnvCfg`` (``obs.mode: pointcloud``).

A plain dataclass rather than an Isaac Lab configclass, so the perception code and its tests run
without Kit. ``PlayEnvCfg`` nests it like any section: Hydra overrides reach it as ``env.obs.pointcloud.*``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PointCloudCfg:
    """``obs.mode: pointcloud``: the tool observed as the two depth cameras' point cloud (perception/).

    The actor reads ``[proprio | live cloud | goal cloud | mask]``: the proprioceptive ``obs_list``
    fields (every field but the tool's), then the cameras' cloud of the tool (``n_points``; occlusion
    by the robot and by the tool itself, depth noise, drops, a per-episode delay, the crop box), then
    ``n_goal`` clean points on the tool's whole surface at the goal pose, then which slots are valid.
    Each cloud has its own PointNet (``isaacsimenvs/utils/pc_network.py``). Every point is
    ``(xyz - origin) * scale``, in the robot base frame. The critic reads the privileged state
    without the keypoint fields, plus ``n_critic`` clean points on the tool at its pose and at the goal.

    Success and the keypoint reward term read the two-sided (Hausdorff) surface distance between the
    tool where it is and where the goal puts it (``perception/object_surface.py``): symmetry-invariant,
    so a goal reached through a symmetry of the tool counts. The camera extrinsics are the robot's
    (``cameras:`` in its YAML).
    """

    n_points: int = 64
    """Live (camera) points per step."""
    n_goal: int = 64
    """Goal points: the tool's whole surface at the goal pose, clean, redrawn every step."""
    n_critic: int = 64
    """Points per cloud of the critic's clean current and goal clouds."""
    n_object_cand: int = 768
    """Tool surface candidates drawn per step before the camera model."""
    n_score: int = 256
    """Surface samples per tool the goal distance is scored on."""
    tool_only: bool = True
    """Keep only the tool's points (as after segmentation on the real setup). The robot still hides
    the tool from the cameras; its own pose is in the proprioception."""
    visibility: bool = True
    """False: no camera model -- ``n_points`` clean samples on the tool's whole surface, all valid."""
    use_warp: bool = True
    """Run the cameras' visibility test as fused Warp kernels (same result as the torch path, faster)."""

    cameras: tuple[str, ...] = ("left_camera_nov7", "right_camera_nov30")
    """The two cameras, by name in the robot YAML's ``cameras:``."""
    fov_h_deg: float = 65.0
    fov_v_deg: float = 40.0
    """RealSense D415 depth field of view."""
    img_w: int = 208
    """Depth-image width for the visibility test (one pixel is ~6 mm at 1 m)."""
    depth_tol: float = 0.02
    """A candidate is hidden when a surface in its 3x3 pixel neighbourhood is nearer by more than this [m]."""
    min_depth: float = 0.2

    crop_min: tuple[float, float, float] = (-0.5, -0.95, 0.31)
    crop_max: tuple[float, float, float] = (0.5, -0.2, 1.0)
    """The crop box, robot base frame [m]: over the table (bare top z 0.291, foam pad top 0.327)."""
    origin: tuple[float, float, float] = (0.0, -0.5, 0.33)
    """Points are given relative to this point of the robot base frame (about the foam pad's centre)."""
    scale: float = 10.0

    # Per-episode camera errors and delays.
    depth_noise_std_range: tuple[float, float] = (0.001, 0.004)
    drop_prob_range: tuple[float, float] = (0.0, 0.3)
    calib_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    calib_rot_deg: float = 0.0
    """Rigid calibration error of each camera's cloud (uniform, per axis), about the crop box centre."""
    delay_max: int = 6
    """The cloud is 0..delay_max policy steps old (one draw per episode)."""
    proprio_delay_max: int = 3
    """The proprioception is 0..proprio_delay_max policy steps old (one draw per episode)."""

    target_volume_mins: tuple[float, float, float] = (-0.25, 0.13, 0.397)
    target_volume_maxs: tuple[float, float, float] = (0.25, 0.49, 0.60)
    """The goal volume in this mode (replaces reset.target_volume_*; env frame). Above ~0.6 m the
    tool leaves both cameras' view: 46% of goals in reset's z 0.6-0.747 band are seen by neither."""
    spawn_min_clearance: float = 0.01
    """A tool spawns with its lowest surface point at least this far above the table top (a long tool
    spawned near vertical otherwise starts inside it)."""

    pointnet_widths: tuple[int, ...] = (32, 64, 128)
    """The per-point MLP of each PointNet."""
    pointnet_feat_dim: int = 64
    compile_pointnet: bool = True
    """torch.compile the PointNets' per-point MLP + pool."""
