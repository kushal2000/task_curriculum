"""What the two real depth cameras see of the tool, computed from the sim's state without rendering.

On the real setup the two RealSense D415s' clouds are merged, cropped to a box over the table and
segmented down to the tool. This builds the same cloud from the tool's pose and the robot's:

* candidates   -- points drawn on the tool's surface every step (``object_surface``), and a baked
                  set of points on the robot's link meshes (``robot_surface``) moved by its body poses;
* visibility   -- each camera splats every candidate into a small depth image (z-buffer, 3x3
                  dilation); a candidate is seen by a camera when it is inside the image (the D415's
                  65 x 40 deg depth field of view) and within ``depth_tol`` of the nearest surface in
                  its pixel. One model for every occlusion: the tool by the hand and arm, and by itself;
* camera errors -- per episode: each camera's depth noise along the ray, a drop rate, an error in
                  its pose (the cloud is reported through a camera pose shifted up to ``calib_shift_m``
                  and turned up to ``calib_rot_deg`` about the camera, each in a random direction:
                  what it sees is still decided by where it really is), and the delay of the whole cloud
                  (uniform in 0..``delay_max`` policy steps);
* crop + count -- the box, then ``n_points`` of what is left, drawn with probability proportional
                  to the area each stands for (uniform density over the visible surface, as a voxel
                  filter gives). Fewer visible candidates than slots leave the rest masked.

``detect`` lists what the cloud keeps points of, as a segmentation would: any of ``tool``, ``hand``
and ``arm`` (e.g. ``[tool, hand]``: the arm removed, which its known pose makes easy, the hand that
touches the tool left in). The whole robot is drawn into the depth images whatever is kept, so it
always hides what is behind it. With ``detect: [tool]`` and ``use_warp`` the robot is only ever
drawn, never built as points.

Metres, env frame. Torch (+ Warp); no Isaac Lab.
"""

from __future__ import annotations

import math

import torch

from .delay import DelayLine

__all__ = ["Cameras", "quat_rotate"]


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate ``v`` (..., 3) by the unit quaternion ``q`` (..., 4), wxyz."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _random_turn(n: int, max_deg: float, device) -> torch.Tensor:
    """``(n, 3, 3)`` rotations about random axes by angles uniform in [0, ``max_deg``] (Rodrigues)."""
    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=device), dim=-1)
    ang = torch.rand(n, device=device) * math.radians(max_deg)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).view(n, 3, 3)
    s, c = torch.sin(ang).view(n, 1, 1), torch.cos(ang).view(n, 1, 1)
    return torch.eye(3, device=device) + s * k + (1.0 - c) * (k @ k)


def _random_shift(n: int, max_m: float, device) -> torch.Tensor:
    """``(n, 3)`` shifts in random directions, lengths uniform in [0, ``max_m``]."""
    d = torch.nn.functional.normalize(torch.randn(n, 3, device=device), dim=-1)
    return d * torch.rand(n, 1, device=device) * max_m


def _uniform(lo_hi, shape, device) -> torch.Tensor:
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return lo + (hi - lo) * torch.rand(shape, device=device)


class Cameras:
    """See the module doc.

    ``cfg``: Play.yaml's ``obs.pointcloud`` section. ``cam_pos`` ``(2, 3)`` the cameras' optical centres and
    ``cam_rot`` ``(2, 3, 3)`` their rotations (columns: the camera's x right, y down, z forward), env
    frame. ``box_lo`` / ``box_hi`` ``(3,)`` the crop box, env frame. ``pool_body`` ``(P,)`` the body
    index of each robot surface sample, ``pool_off`` ``(P, 3)`` its position in that body's frame,
    ``pool_w`` ``(P,)`` the area [m^2] it stands for, ``pool_hand`` ``(P,)`` whether it is on the hand.
    """

    CHUNK = 4096
    """Envs per batch of the visibility test (memory)."""

    def __init__(self, cfg, num_envs: int, cam_pos, cam_rot, box_lo, box_hi, pool_body, pool_off, pool_w, device,
                 pool_hand=None) -> None:
        self.cfg, self.n, self.device = cfg, int(num_envs), device
        n, dev = self.n, device
        self.detect = tuple(cfg.detect)
        if not self.detect or set(self.detect) - {"tool", "hand", "arm"}:
            raise ValueError(f"obs.pointcloud.detect must list some of tool, hand, arm; got {list(cfg.detect)}")
        f32 = dict(dtype=torch.float32, device=dev)
        self.pool_body = torch.as_tensor(pool_body, dtype=torch.long, device=dev)
        self.pool_off = torch.as_tensor(pool_off, **f32)
        self.pool_w = torch.as_tensor(pool_w, **f32)
        hand = (torch.ones(len(self.pool_w), dtype=torch.bool, device=dev) if pool_hand is None
                else torch.as_tensor(pool_hand, dtype=torch.bool, device=dev))
        # which robot samples the cloud keeps (the whole robot occludes either way)
        self.pool_keep = (hand & ("hand" in self.detect)) | (~hand & ("arm" in self.detect))
        self.keep_all = bool(self.pool_keep.all())
        # The Warp path's robot candidates: each step n_robot_cand of the kept samples, a stratified
        # draw (a random start, then every stride-th of a fixed shuffle), each standing for its share of
        # the kept area. (The torch path tests every robot sample.)
        kept = torch.nonzero(self.pool_keep).flatten()
        kept = kept[torch.randperm(kept.numel(), generator=torch.Generator().manual_seed(0)).to(dev)]
        self.n_robot_cand = min(int(cfg.n_robot_cand), kept.numel())
        self.keep_stride = kept.numel() // max(self.n_robot_cand, 1)
        self.keep_body, self.keep_off = self.pool_body[kept], self.pool_off[kept]
        self.keep_w = self.pool_w[kept] * (kept.numel() / max(self.n_robot_cand, 1))
        self.box_lo, self.box_hi = torch.as_tensor(box_lo, **f32), torch.as_tensor(box_hi, **f32)
        self.f = 0.5 * int(cfg.img_w) / math.tan(math.radians(cfg.fov_h_deg) / 2.0)
        self.w = int(cfg.img_w)
        self.h = 2 * int(round(self.f * math.tan(math.radians(cfg.fov_v_deg) / 2.0)))
        self.cams = torch.as_tensor(cam_pos, **f32).view(1, 2, 3).repeat(n, 1, 1)
        self.rots = torch.as_tensor(cam_rot, **f32).view(1, 2, 3, 3).repeat(n, 1, 1, 1)
        self.calib_r = torch.eye(3, device=dev).repeat(n, 2, 1, 1)
        self.calib_t = torch.zeros(n, 2, 3, device=dev)
        self.calib_on = float(cfg.calib_rot_deg) != 0.0 or float(cfg.calib_shift_m) != 0.0
        self.depth_std = torch.zeros(n, device=dev)
        self.drop_p = torch.zeros(n, device=dev)
        self.lag = torch.zeros(n, dtype=torch.long, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        # Per point: xyz and what it is (0 no point, 1 the robot's, 2 the tool's).
        self.delay = DelayLine(n, int(cfg.delay_max), (int(cfg.n_points), 4), dev, torch.float16)
        self.centre = 0.5 * (self.box_lo + self.box_hi.clamp(max=self.box_lo + 2.0))
        """Delay-line storage is relative to this (float16 precision)."""
        # For viewers and diagnostics: the last cloud, env frame, and the share of tool candidates seen.
        self.last_xyz = torch.zeros(n, int(cfg.n_points), 3, device=dev)
        self.last_mask = torch.zeros(n, int(cfg.n_points), dtype=torch.bool, device=dev)
        self.last_is_tool = torch.zeros(n, int(cfg.n_points), dtype=torch.bool, device=dev)
        # snapshot_points > 0: each observe also draws that many of this frame's tool points as the
        # cameras report them (uniformly, with repeats; no n_points budget, no delay, whatever
        # ``detect`` says), what a goal snapshot is taken from: ``draw_xyz``, ``draw_local`` (tool
        # frame), ``draw_cam`` (seen by camera 1), ``draw_enough`` (at least snapshot_min_points seen).
        self.snapshot_points, self.snapshot_min_points = 0, 1
        self.draw_xyz = self.draw_local = self.draw_cam = self.draw_enough = None
        self.last_visible_frac = torch.ones(n, device=dev)

    # ------------------------------------------------------------------ per-episode draws

    def reset_mask(self, mask: torch.Tensor) -> None:
        """New camera errors and cloud delay for the envs where ``mask`` is set (no host sync)."""
        c, dev, n = self.cfg, self.device, self.n
        turn = _random_turn(n * 2, float(c.calib_rot_deg), dev).view(n, 2, 3, 3)
        self.calib_r = torch.where(mask.view(n, 1, 1, 1), turn, self.calib_r)
        shift = _random_shift(n * 2, float(c.calib_shift_m), dev).view(n, 2, 3)
        self.calib_t = torch.where(mask.view(n, 1, 1), shift, self.calib_t)
        self.depth_std = torch.where(mask, _uniform(c.depth_noise_std_range, (n,), dev), self.depth_std)
        self.drop_p = torch.where(mask, _uniform(c.drop_prob_range, (n,), dev), self.drop_p)
        self.lag = torch.where(mask, torch.randint(0, int(c.delay_max) + 1, (n,), device=dev), self.lag)
        self.fresh = self.fresh | mask

    # ------------------------------------------------------------------ visibility

    def robot_points(self, body_pos: torch.Tensor, body_quat: torch.Tensor) -> torch.Tensor:
        """``(n, P, 3)`` the robot's surface samples, env frame."""
        return body_pos[:, self.pool_body] + quat_rotate(body_quat[:, self.pool_body], self.pool_off.unsqueeze(0))

    def visible(self, pts: torch.Tensor, cams: torch.Tensor, rots: torch.Tensor) -> torch.Tensor:
        """``(n, 2, P)``: camera c sees the point (inside its image, nearest surface in its pixel). Torch."""
        n, p = pts.shape[0], pts.shape[1]
        w, h, f = self.w, self.h, self.f
        local = torch.matmul(pts.unsqueeze(1) - cams.unsqueeze(2), rots)                        # (n, 2, P, 3): R^T d
        z = local[..., 2]
        inv = f / z.clamp(min=1e-3)
        u = torch.floor(local[..., 0] * inv + 0.5 * w)
        v = torch.floor(local[..., 1] * inv + 0.5 * h)
        ok = (z > float(self.cfg.min_depth)) & (u >= 0) & (u < w) & (v >= 0) & (v < h) & torch.isfinite(z)
        pix = torch.where(ok, v * w + u, torch.zeros_like(u)).long().view(n * 2, p)
        depth = torch.where(ok, z, torch.full_like(z, float("inf"))).view(n * 2, p)
        zbuf = torch.full((n * 2, h * w), float("inf"), device=pts.device, dtype=depth.dtype)
        zbuf.scatter_reduce_(1, pix, depth, reduce="amin", include_self=True)
        near = -torch.nn.functional.max_pool2d(-zbuf.view(n * 2, 1, h, w), 3, 1, 1).view(n * 2, h * w)
        return (ok.view(n * 2, p) & (depth <= near.gather(1, pix) + float(self.cfg.depth_tol))).view(n, 2, p)

    def _robot_cand(self, body_pos, body_quat):
        """``(n, n_robot_cand, 3)`` kept robot samples for the Warp path, and the area each stands for."""
        n, m = body_pos.shape[0], self.keep_body.numel()
        start = torch.randint(0, m, (n, 1), device=body_pos.device)
        j = (start + torch.arange(self.n_robot_cand, device=body_pos.device) * self.keep_stride) % m
        b = self.keep_body[j]
        q = torch.gather(body_quat, 1, b.unsqueeze(-1).expand(-1, -1, 4))
        x = torch.gather(body_pos, 1, b.unsqueeze(-1).expand(-1, -1, 3))
        return x + quat_rotate(q, self.keep_off[j]), self.keep_w[j]

    def _live(self, sl: slice, tool, tool_w, body_pos, body_quat, tool_local):
        """One batch of envs: ``(xyz (n, n_points, 3), mask (n, n_points), is_tool (n, n_points))``, and
        the snapshot draw, or None.

        Visibility and drops pick the candidates the cameras return; the cloud's points (and the
        snapshot's) are chosen from those first, and only the chosen get a camera, depth noise and
        that camera's pose error (then the crop box: a point the noise moves out of it is lost)."""
        c, dev = self.cfg, tool.device
        n, k = tool.shape[0], tool.shape[1]
        cams, rots = self.cams[sl], self.rots[sl]
        if c.use_warp:
            from .visibility_warp import visible_warp

            # candidates: the tool's and the kept robot samples'; the whole robot occludes, splatted
            # from its body poses without becoming candidates
            pts, weight = tool, tool_w
            if self.n_robot_cand:
                rp, rw = self._robot_cand(body_pos, body_quat)
                pts, weight = torch.cat((tool, rp), dim=1), torch.cat((tool_w, rw), dim=1)
            vis = visible_warp(pts, cams, rots, self.f, self.w, self.h, float(c.min_depth), float(c.depth_tol),
                               body_pos=body_pos, body_quat=body_quat, pool_body=self.pool_body, pool_off=self.pool_off)
            keep = None
        else:
            pts = torch.cat((tool, self.robot_points(body_pos, body_quat)), dim=1)              # (n, P, 3)
            weight = torch.cat((tool_w, self.pool_w.unsqueeze(0).expand(n, -1)), dim=1)
            vis = self.visible(pts, cams, rots)
            keep = self.pool_keep
        seen = vis[:, 0] | vis[:, 1]
        self.last_visible_frac[sl] = seen[:, :k].float().mean(dim=1)
        ok = seen & (torch.rand(seen.shape, device=dev) >= self.drop_p[sl].unsqueeze(1))
        ok = ok & ((pts >= self.box_lo) & (pts <= self.box_hi)).all(dim=-1) & torch.isfinite(pts).all(dim=-1)
        draw = None
        if self.snapshot_points:
            idx, enough = self._draw(ok[:, :k])
            dxyz, dcam = self._report(pts, vis, idx, sl)
            draw = (dxyz, torch.gather(tool_local, 1, idx.unsqueeze(-1).expand(-1, -1, 3)), dcam, enough)
        if "tool" not in self.detect:
            ok[:, :k] = False
        if keep is not None and not self.keep_all:
            ok[:, k:] &= keep
        # n_points of the candidates, probability proportional to area (Gumbel top-k = weighted, no repeats)
        gumbel = -torch.log(-torch.log(torch.rand(seen.shape, device=dev).clamp(1e-9, 1.0 - 1e-9)))
        key = torch.where(ok, torch.log(weight.clamp(min=1e-12)) + gumbel, torch.full_like(gumbel, float("-inf")))
        short = int(c.n_points) - key.shape[1]
        if short > 0:                       # fewer candidates than slots: the spare slots stay empty
            key = torch.cat((key, torch.full((n, short), float("-inf"), device=dev)), dim=1)
        top, idx = key.topk(int(c.n_points), dim=1)
        idx = idx.clamp(max=pts.shape[1] - 1)
        xyz, _ = self._report(pts, vis, idx, sl)
        mask = torch.isfinite(top) & ((xyz >= self.box_lo) & (xyz <= self.box_hi)).all(dim=-1)
        return xyz * mask.unsqueeze(-1), mask, mask & (idx < k), draw

    def _report(self, pts, vis, idx, sl):
        """The candidates ``idx`` (n, m) as the cameras report them: ``(xyz (n, m, 3), from camera 1 (n, m))``.
        A point both cameras see comes from either; then that camera's depth noise and pose error."""
        dev = pts.device
        x = torch.gather(pts, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        v0, v1 = torch.gather(vis[:, 0], 1, idx), torch.gather(vis[:, 1], 1, idx)
        use_b = v1 & (~v0 | (torch.rand(idx.shape, device=dev) < 0.5))
        cams = self.cams[sl]
        ray = torch.nn.functional.normalize(x - torch.where(use_b.unsqueeze(-1), cams[:, 1:2], cams[:, 0:1]), dim=-1)
        x = x + ray * (torch.randn(idx.shape, device=dev) * self.depth_std[sl].unsqueeze(1)).unsqueeze(-1)
        if self.calib_on:
            x = self._through_pose_error(x, use_b, sl)
        return x, use_b

    def _draw(self, ok):
        """``snapshot_points`` of the seen tool candidates ``ok`` (n, k), uniformly with repeats:
        ``(idx (n, s), enough (n,))``. Under ``snapshot_min_points`` seen: any candidates (the caller
        replaces them)."""
        n, k, s = ok.shape[0], ok.shape[1], self.snapshot_points
        enough = ok.sum(dim=1) >= self.snapshot_min_points
        cum = (ok | ~enough.unsqueeze(1)).long().cumsum(dim=1)                             # (n, k)
        r = (torch.rand(n, s, device=ok.device) * cum[:, -1:]).long() + 1                   # 1..count
        return torch.searchsorted(cum, r).clamp(max=k - 1), enough                          # the r-th seen one

    def _through_pose_error(self, x: torch.Tensor, cam: torch.Tensor, sl: slice = slice(None)) -> torch.Tensor:
        """Points ``x`` (n, P, 3), env frame, as camera ``cam`` (n, P) reports them: its pose error
        turns them about the camera and shifts them."""
        c = cam.unsqueeze(-1).bool()                     # camera 1's error, else camera 0's
        out = []
        for i in range(2):
            o = self.cams[sl][:, i:i + 1]
            out.append(torch.matmul(x - o, self.calib_r[sl][:, i].transpose(1, 2)) + o + self.calib_t[sl][:, i:i + 1])
        return torch.where(c, out[1], out[0])

    def reported(self, x: torch.Tensor, cam: torch.Tensor) -> torch.Tensor:
        """``x`` (N, P, 3) as camera ``cam`` (N, P) would report it this episode (identity without a
        pose error): for points that are not observed, such as a snapshot's goal points."""
        return self._through_pose_error(x, cam) if self.calib_on else x

    # ------------------------------------------------------------------ the cloud

    def observe(self, tool: torch.Tensor, tool_w: torch.Tensor, body_pos: torch.Tensor,
                body_quat: torch.Tensor, tool_local: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(xyz (N, n_points, 3), mask (N, n_points))``, env frame, after the cloud's delay.

        ``tool`` ``(N, K, 3)`` candidates on the tool's surface and ``tool_w`` ``(N, K)`` the area each
        stands for; ``body_pos`` ``(N, B, 3)`` / ``body_quat`` ``(N, B, 4)`` (wxyz) the robot's body
        poses, env frame. ``tool_local`` ``(N, K, 3)``: the candidates in the tool's frame (needed
        for the snapshot draw, see ``snapshot_points``).
        """
        n, ch = self.n, self.CHUNK
        if tool_local is None:
            tool_local = torch.zeros_like(tool)
        parts = [self._live(slice(lo, min(lo + ch, n)), tool[lo:lo + ch], tool_w[lo:lo + ch],
                            body_pos[lo:lo + ch], body_quat[lo:lo + ch], tool_local[lo:lo + ch]) for lo in range(0, n, ch)]
        xyz, mask, is_tool = (torch.cat([p[i] for p in parts], dim=0) for i in range(3))
        if self.snapshot_points:
            self.draw_xyz, self.draw_local, self.draw_cam, self.draw_enough = (
                torch.cat([p[3][i] for p in parts], dim=0) for i in range(4))
        if int(self.cfg.delay_max) > 0:
            what = (mask.to(xyz.dtype) + is_tool.to(xyz.dtype)).unsqueeze(-1)
            old = self.delay.push_and_read(torch.cat((xyz - self.centre, what), dim=-1), self.fresh, self.lag).float()
            mask, is_tool = old[..., 3] > 0.5, old[..., 3] > 1.5
            xyz = (old[..., :3] + self.centre) * mask.unsqueeze(-1)
        self.fresh[:] = False
        self.last_xyz, self.last_mask, self.last_is_tool = xyz, mask, is_tool
        return xyz, mask
