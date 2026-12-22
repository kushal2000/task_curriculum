"""``obs.mode: pointcloud``: Play's observations with the tool as point clouds, and its goal distance.

* ``policy`` (the actor; what the real robot has): ``[proprio | live (n_points x 3) | goal (n_goal x 3) | mask]``

  - proprio: the ``obs_list`` fields that are not the tool's (``OBJECT_FIELDS``), with Play's joint
    velocity noise, one lag per episode (0..``proprio_delay_max``);
  - live: the two depth cameras' cloud of the tool (``cameras.Cameras``);
  - goal: the tool's whole surface at the goal pose, clean, redrawn every step (no correspondence
    with the live points);
  - mask: which slots of live | goal hold a point (the goal's always do).

* ``critic`` (privileged): ``state_list`` without the tool's keypoint fields, then ``n_critic`` clean
  points on the tool's surface at its pose and at the goal (the same points every step).

* the goal distance: the two-sided surface distance (``object_surface``), which success and the
  keypoint reward term read in place of the keypoint distance.

Every point is ``(xyz - origin) * scale`` with xyz in the robot base frame (``obs.pointcloud`` in Play.yaml).
"""

from __future__ import annotations

import torch

from ..robots import REPO_ROOT, ROBOT_ROOT_POS, get_robot_spec
from . import robot_surface
from .cameras import Cameras
from .delay import DelayLine
from .object_surface import EnvShapes, ShapeBank

__all__ = ["OBJECT_FIELDS", "pc_layout", "PointCloudObs"]

#: The tool's fields of the keypoint observation: what the clouds replace for the actor.
OBJECT_FIELDS = ("object_rot", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales")
#: State fields the critic does not read in this mode (the tool's keypoint view; its clouds stand in).
CRITIC_DROP = ("object_rot", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales")


def pc_layout(cfg) -> dict:
    """The observation layout of ``cfg`` (a ``PlayEnvCfg``) in this mode. No simulator needed."""
    from ..utils.obs_fields import compute_obs_dim

    pc = cfg.obs.pointcloud
    proprio = [f for f in cfg.obs.obs_list if f not in OBJECT_FIELDS]
    critic = [f for f in cfg.obs.state_list if f not in CRITIC_DROP]
    n_p, n_live, n_goal = compute_obs_dim(proprio), int(pc.n_points), int(pc.n_goal)
    m = n_live + n_goal
    return {
        "proprio_fields": proprio, "critic_fields": critic,
        "n_proprio": n_p, "n_live": n_live, "n_goal": n_goal, "num_points": m, "point_dim": 3,
        "policy_dim": n_p + 4 * m,
        "critic_dim": compute_obs_dim(critic) + 6 * int(pc.n_critic),
    }


class PointCloudObs:
    """Built once the scene exists: the tools' shapes, the cameras, the delay lines."""

    def __init__(self, env) -> None:
        self.env, self.cfg = env, env.cfg.obs.pointcloud
        pc, dev, n = self.cfg, env.device, env.num_envs
        self.layout = pc_layout(env.cfg)

        # The tools: surface samples and SDFs. Every env keeps its tool for the run.
        bank = ShapeBank(env._object_urdf_paths, dev, k_fixed=max(int(pc.n_score), int(pc.n_critic)))
        self.shapes = EnvShapes(bank, env._object_asset_index_per_env)

        # The cameras, the crop box and the points' origin: robot base frame -> env frame.
        root = torch.as_tensor(ROBOT_ROOT_POS, dtype=torch.float32, device=dev)
        spec = get_robot_spec(env.cfg.robot)
        missing = [c for c in pc.cameras if c not in spec.cameras]
        if len(pc.cameras) != 2 or missing:
            raise ValueError(f"obs.pointcloud.cameras must name two of {list(spec.cameras)} "
                             f"(the cameras: block of {spec.name}.yaml), got {list(pc.cameras)}")
        cam_pos = torch.tensor([spec.cameras[c][0] for c in pc.cameras], device=dev) + root
        cam_rot = torch.tensor([spec.cameras[c][1] for c in pc.cameras], device=dev).view(2, 3, 3)
        box_lo = torch.tensor(pc.crop_min, device=dev) + root
        box_hi = torch.tensor(pc.crop_max, device=dev) + root
        self.origin = torch.tensor(pc.origin, device=dev) + root
        self.scale = float(pc.scale)
        surf = robot_surface.load(REPO_ROOT / spec.urdf, list(env.robot.body_names))
        hand = [not name.startswith("link") for name in surf["links"]]          # the arm's links are link1-7
        self.cameras = Cameras(pc, n, cam_pos, cam_rot, box_lo, box_hi, surf["body"], surf["offset"], surf["weight"], dev,
                               pool_hand=[hand[i] for i in surf["link"]])

        self.proprio_delay = DelayLine(n, int(pc.proprio_delay_max), self.layout["n_proprio"], dev)
        self.proprio_lag = torch.zeros(n, dtype=torch.long, device=dev)
        self.goal_dist_mean = torch.zeros(n, device=dev)
        self.last_goal_xyz = torch.zeros(n, int(pc.n_goal), 3, device=dev)

        # The goal snapshot (goal: snapshot): when a goal is issued, snapshot_points of the live points,
        # p (where the cameras saw them, env frame), each paired with g (where that bit of the tool is
        # at the goal). Fixed until the next goal. Under snapshot_min_points tool points in view, the
        # snapshot is clean surface samples at the tool's pose instead (``snap_fallback``).
        if pc.goal not in ("cloud", "snapshot"):
            raise ValueError(f"obs.pointcloud.goal must be cloud or snapshot, got {pc.goal!r}")
        self.use_snapshot = pc.goal == "snapshot"
        self.cameras.keep_candidates = self.use_snapshot
        s = int(pc.snapshot_points)
        self.snap_min = int(pc.snapshot_min_points)
        self.snap_p = torch.zeros(n, s, 3, device=dev)
        self.snap_g = torch.zeros(n, s, 3, device=dev)
        self.snap_local = torch.zeros(n, s, 3, device=dev)
        # g as the policy is given it: through the pose error of the camera that saw its p (on the real
        # robot the goal is computed from that same cloud). snap_g, the true one, scores the goal.
        self.snap_g_obs = torch.zeros(n, s, 3, device=dev)
        self.snap_cam = torch.zeros(n, s, dtype=torch.long, device=dev)
        self.snap_fallback = torch.zeros(n, dtype=torch.bool, device=dev)
        # The episode's first snapshot is of the tool falling onto the table: it is retaken once the tool
        # has rested for rest_steps (speeds under rest_lin_vel / rest_ang_vel), or at rest_timeout_s.
        self.rest_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rest_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.rest_timeout = int(round(float(pc.rest_timeout_s) / env.step_dt))
        print(
            f"[pointcloud] {pc.n_points} live points (points of {list(pc.detect)}, "
            f"{'camera model' if pc.visibility else 'no camera model'}; cameras {list(pc.cameras)}; "
            f"{pc.n_object_cand} tool + {self.cameras.pool_body.numel()} robot candidates), {pc.n_goal} goal points, "
            f"critic {pc.n_critic}+{pc.n_critic} clean points, {len(env._object_urdf_paths)} tools; "
            f"policy {self.layout['policy_dim']} / critic {self.layout['critic_dim']} columns",
            flush=True,
        )

    # ------------------------------------------------------------------ scoring

    def poses(self):
        env = self.env
        org = env.scene.env_origins
        return (env.object.data.root_pos_w - org, env.object.data.root_quat_w,
                env.goal_viz.data.root_pos_w - org, env.goal_viz.data.root_quat_w)

    def goal_distance(self) -> torch.Tensor:
        """The tool's distance from its goal [m], the max over points (the mean is kept for logging).

        goal: cloud -- the two-sided surface distance (``EnvShapes.surface_distance``): 0 when the
        surfaces coincide, whichever bit of the tool lands where.
        goal: snapshot -- by correspondence: each snapshot point is a known bit of the tool, so the
        distance is how far each of them is from its goal point g, now (the sim's true pose).
        """
        obj_pos, obj_quat, goal_pos, goal_quat = self.poses()
        if self.use_snapshot:
            gap = torch.linalg.norm(self.shapes.to_world(self.snap_local, obj_pos, obj_quat) - self.snap_g, dim=-1)
            self.goal_dist_mean = gap.mean(dim=1)
            return gap.max(dim=1).values
        d_max, self.goal_dist_mean = self.shapes.surface_distance(obj_pos, obj_quat, goal_pos, goal_quat)
        return d_max

    # ------------------------------------------------------------------ the goal snapshot

    def _retake_at_rest(self, start: torch.Tensor) -> None:
        """Mark envs whose tool has come to rest since the episode began: their snapshot is retaken."""
        env, pc = self.env, self.cfg
        data = env.object.data
        still = ((torch.linalg.norm(data.root_lin_vel_w, dim=1) < float(pc.rest_lin_vel))
                 & (torch.linalg.norm(data.root_ang_vel_w, dim=1) < float(pc.rest_ang_vel)))
        self.rest_pending = self.rest_pending | start
        self.rest_count = torch.where(still & ~start, self.rest_count + 1, torch.zeros_like(self.rest_count))
        done = self.rest_pending & ((self.rest_count >= int(pc.rest_steps)) | (env.episode_length_buf >= self.rest_timeout))
        env._goal_changed |= done
        self.rest_pending &= ~done

    def _update_snapshot(self, src_xyz, src_ok, src_local, src_cam, obj_pos, obj_quat, goal_pos, goal_quat) -> None:
        """Retake the snapshot of the envs whose goal changed (masked: no host sync). ``src_*`` (N, K):
        the tool points this frame's cameras report, where each is on the tool and which camera saw it."""
        env, cams, n = self.env, self.cameras, self.env.num_envs
        s = self.snap_p.shape[1]
        enough = src_ok.sum(dim=1) >= self.snap_min
        # s of the seen tool points, uniformly, with repeats (an env without enough draws from every
        # slot; its draw is replaced below)
        weight = src_ok.float() + (~enough).float().unsqueeze(1)
        idx = torch.multinomial(weight, s, replacement=True)
        p = torch.gather(src_xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        local = torch.gather(src_local, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        cam = torch.gather(src_cam, 1, idx) * enough.unsqueeze(1)                # the fallback: camera 0's error
        fb_local = self.shapes.pool_local(s)
        fb_p = cams.reported(self.shapes.to_world(fb_local, obj_pos, obj_quat), torch.zeros_like(idx))
        p = torch.where(enough.view(n, 1, 1), p, fb_p)
        local = torch.where(enough.view(n, 1, 1), local, fb_local)
        g = self.shapes.to_world(local, goal_pos, goal_quat)
        due = env._goal_changed.view(n, 1, 1)
        self.snap_p = torch.where(due, p, self.snap_p)
        self.snap_g = torch.where(due, g, self.snap_g)
        self.snap_g_obs = torch.where(due, cams.reported(g, cam), self.snap_g_obs)
        self.snap_cam = torch.where(due.view(n, 1), cam, self.snap_cam)
        self.snap_local = torch.where(due, local, self.snap_local)
        self.snap_fallback = torch.where(env._goal_changed, ~enough, self.snap_fallback)
        # New points, new distance: the progress reward's closest-so-far restarts from the next value.
        env._closest_keypoint_max_dist = torch.where(env._goal_changed, -1.0, env._closest_keypoint_max_dist)
        env._goal_changed[:] = False

    # ------------------------------------------------------------------ observations

    def _points(self, xyz: torch.Tensor) -> torch.Tensor:
        return (xyz - self.origin) * self.scale

    def observations(self, obs_clean: dict, obs_noisy: dict, start: torch.Tensor) -> dict[str, torch.Tensor]:
        """``{"policy", "critic"}``. ``start`` ``(N,)``: the envs on an episode's first step."""
        from ..utils.obs_utils import _stack_obs_dict

        env, pc, lay = self.env, self.cfg, self.layout
        n, dev = env.num_envs, env.device
        clip = float(env.cfg.obs.clamp_abs_observations)
        obj_pos, obj_quat, goal_pos, goal_quat = self.poses()

        # proprio, one lag per episode (masked draws: no host sync)
        self.proprio_lag = torch.where(start, torch.randint(0, int(pc.proprio_delay_max) + 1, (n,), device=dev),
                                       self.proprio_lag)
        proprio = _stack_obs_dict(obs_noisy, lay["proprio_fields"])
        proprio = self.proprio_delay.push_and_read(proprio, start, self.proprio_lag).clamp(-clip, clip)

        # the cameras' cloud of the tool
        if bool(pc.visibility):
            k = int(pc.n_object_cand)
            self.cameras.reset_mask(start)
            cand_local = self.shapes.pool_local(k)
            cand = self.shapes.to_world(cand_local, obj_pos, obj_quat)
            area = (self.shapes.area / k).view(n, 1).expand(-1, k)
            org = env.scene.env_origins.unsqueeze(1)
            live_xyz, live_mask = self.cameras.observe(cand, area, env.robot.data.body_pos_w - org, env.robot.data.body_quat_w,
                                                       tool_local=cand_local)
        else:
            live_local = self.shapes.pool_local(int(pc.n_points))
            live_xyz = self.shapes.to_world(live_local, obj_pos, obj_quat)
            live_mask = torch.ones(n, int(pc.n_points), dtype=torch.bool, device=dev)
            cams = self.cameras
            cams.last_xyz, cams.last_mask, cams.last_local, cams.last_is_tool = live_xyz, live_mask, live_local, live_mask
        if self.use_snapshot:
            self._retake_at_rest(start)
            if bool(pc.visibility):
                src = (self.cameras.cand_xyz, self.cameras.cand_ok, cand_local, self.cameras.cand_cam)
            else:
                src = (live_xyz, live_mask, live_local, torch.zeros_like(live_mask, dtype=torch.long))
            self._update_snapshot(*src, obj_pos, obj_quat, goal_pos, goal_quat)
        live = self._points(live_xyz) * live_mask.unsqueeze(-1)
        # the goal: the tool's whole surface at the goal pose, clean
        self.last_goal_xyz = self.shapes.points_w(goal_pos, goal_quat, "pool", int(pc.n_goal))
        goal = self._points(self.last_goal_xyz)
        mask = torch.cat((live_mask, torch.ones(n, int(pc.n_goal), dtype=torch.bool, device=dev)), dim=1)
        policy = torch.cat((proprio, live.flatten(1), goal.flatten(1), mask.to(live.dtype)), dim=1)

        # critic: the state without the keypoint view + the clean scored clouds
        kc = int(pc.n_critic)
        cur_c = self._points(self.shapes.points_w(obj_pos, obj_quat, "fixed", kc))
        goal_c = self._points(self.shapes.points_w(goal_pos, goal_quat, "fixed", kc))
        state = _stack_obs_dict(obs_clean, lay["critic_fields"]).clamp(-clip, clip)
        critic = torch.cat((state, cur_c.flatten(1), goal_c.flatten(1)), dim=1)
        return {"policy": torch.nan_to_num(policy).clamp(-clip, clip), "critic": torch.nan_to_num(critic).clamp(-clip, clip)}

