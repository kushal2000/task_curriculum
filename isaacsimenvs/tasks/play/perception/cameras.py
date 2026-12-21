"""What the two real depth cameras see of the tool, computed from the sim's state without rendering.

On the real setup the two RealSense D415s' clouds are merged, cropped to a box over the table and
segmented down to the tool. This builds the same cloud from the tool's pose and the robot's:

* candidates   -- points drawn on the tool's surface every step (``object_surface``), and a baked
                  set of points on the robot's link meshes (``robot_surface``) moved by its body poses;
* visibility   -- each camera splats every candidate into a small depth image (z-buffer, 3x3
                  dilation); a candidate is seen by a camera when it is inside the image (the D415's
                  65 x 40 deg depth field of view) and within ``depth_tol`` of the nearest surface in
                  its pixel. One model for every occlusion: the tool by the hand and arm, and by itself;
* camera errors -- per episode: each camera's depth noise along the ray, a drop rate, a rigid
                  calibration error, and the delay of the whole cloud (uniform in 0..``delay_max``
                  policy steps);
* crop + count -- the box, then ``n_points`` of what is left, drawn with probability proportional
                  to the area each stands for (uniform density over the visible surface, as a voxel
                  filter gives). Fewer visible candidates than slots leave the rest masked.

``tool_only`` keeps only the tool's points, as after segmentation: the robot is still drawn into the
depth images, so it still hides what is behind it. With ``use_warp`` the visibility test runs as
fused Warp kernels (``visibility_warp``) and the robot is only ever drawn, never built as points.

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


def _small_rotation(angles: torch.Tensor) -> torch.Tensor:
    """``(n, 3, 3)`` = Rz Ry Rx for per-axis angles ``(n, 3)`` [rad]."""
    cx, cy, cz = torch.cos(angles).unbind(-1)
    sx, sy, sz = torch.sin(angles).unbind(-1)
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    rx = torch.stack((one, zero, zero, zero, cx, -sx, zero, sx, cx), -1).view(-1, 3, 3)
    ry = torch.stack((cy, zero, sy, zero, one, zero, -sy, zero, cy), -1).view(-1, 3, 3)
    rz = torch.stack((cz, -sz, zero, sz, cz, zero, zero, zero, one), -1).view(-1, 3, 3)
    return rz @ ry @ rx


def _uniform(lo_hi, shape, device) -> torch.Tensor:
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return lo + (hi - lo) * torch.rand(shape, device=device)


class Cameras:
    """See the module doc.

    ``cfg``: Play.yaml's ``obs.pointcloud`` section. ``cam_pos`` ``(2, 3)`` the cameras' optical centres and
    ``cam_rot`` ``(2, 3, 3)`` their rotations (columns: the camera's x right, y down, z forward), env
    frame. ``box_lo`` / ``box_hi`` ``(3,)`` the crop box, env frame. ``pool_body`` ``(P,)`` the body
    index of each robot surface sample, ``pool_off`` ``(P, 3)`` its position in that body's frame,
    ``pool_w`` ``(P,)`` the area [m^2] it stands for.
    """

    CHUNK = 4096
    """Envs per batch of the visibility test (memory)."""

    def __init__(self, cfg, num_envs: int, cam_pos, cam_rot, box_lo, box_hi, pool_body, pool_off, pool_w, device) -> None:
        self.cfg, self.n, self.device = cfg, int(num_envs), device
        n, dev = self.n, device
        f32 = dict(dtype=torch.float32, device=dev)
        self.pool_body = torch.as_tensor(pool_body, dtype=torch.long, device=dev)
        self.pool_off = torch.as_tensor(pool_off, **f32)
        self.pool_w = torch.as_tensor(pool_w, **f32)
        self.box_lo, self.box_hi = torch.as_tensor(box_lo, **f32), torch.as_tensor(box_hi, **f32)
        self.f = 0.5 * int(cfg.img_w) / math.tan(math.radians(cfg.fov_h_deg) / 2.0)
        self.w = int(cfg.img_w)
        self.h = 2 * int(round(self.f * math.tan(math.radians(cfg.fov_v_deg) / 2.0)))
        self.cams = torch.as_tensor(cam_pos, **f32).view(1, 2, 3).repeat(n, 1, 1)
        self.rots = torch.as_tensor(cam_rot, **f32).view(1, 2, 3, 3).repeat(n, 1, 1, 1)
        self._calib_xyz = torch.as_tensor(cfg.calib_xyz, **f32)
        self.calib_r = torch.eye(3, device=dev).repeat(n, 2, 1, 1)
        self.calib_t = torch.zeros(n, 2, 3, device=dev)
        self.calib_on = float(cfg.calib_rot_deg) != 0.0 or any(float(v) != 0.0 for v in cfg.calib_xyz)
        self.depth_std = torch.zeros(n, device=dev)
        self.drop_p = torch.zeros(n, device=dev)
        self.lag = torch.zeros(n, dtype=torch.long, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.delay = DelayLine(n, int(cfg.delay_max), (int(cfg.n_points), 4), dev, torch.float16)
        self.centre = 0.5 * (self.box_lo + self.box_hi.clamp(max=self.box_lo + 2.0))
        """Delay-line storage is relative to this (float16 precision)."""
        # For viewers and diagnostics: the last cloud, env frame, and the share of tool candidates seen.
        self.last_xyz = torch.zeros(n, int(cfg.n_points), 3, device=dev)
        self.last_mask = torch.zeros(n, int(cfg.n_points), dtype=torch.bool, device=dev)
        self.last_visible_frac = torch.ones(n, device=dev)

    # ------------------------------------------------------------------ per-episode draws

    def reset_mask(self, mask: torch.Tensor) -> None:
        """New camera errors and cloud delay for the envs where ``mask`` is set (no host sync)."""
        c, dev, n = self.cfg, self.device, self.n
        ang = (2.0 * torch.rand(n, 2, 3, device=dev) - 1.0) * math.radians(float(c.calib_rot_deg))
        self.calib_r = torch.where(mask.view(n, 1, 1, 1), _small_rotation(ang.view(-1, 3)).view(n, 2, 3, 3), self.calib_r)
        self.calib_t = torch.where(mask.view(n, 1, 1), (2.0 * torch.rand(n, 2, 3, device=dev) - 1.0) * self._calib_xyz,
                                   self.calib_t)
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

    def _live(self, sl: slice, tool, tool_w, body_pos, body_quat):
        """One batch of envs: ``(xyz (n, n_points, 3), mask (n, n_points))``."""
        c, dev = self.cfg, tool.device
        n, k = tool.shape[0], tool.shape[1]
        cams, rots = self.cams[sl], self.rots[sl]
        if c.tool_only and c.use_warp:
            from .visibility_warp import visible_warp

            pts, weight = tool, tool_w
            vis = visible_warp(tool, cams, rots, self.f, self.w, self.h, float(c.min_depth), float(c.depth_tol),
                               body_pos=body_pos, body_quat=body_quat, pool_body=self.pool_body, pool_off=self.pool_off)
        else:
            pts = torch.cat((tool, self.robot_points(body_pos, body_quat)), dim=1)              # (n, P, 3)
            weight = torch.cat((tool_w, self.pool_w.unsqueeze(0).expand(n, -1)), dim=1)
            if c.use_warp:
                from .visibility_warp import visible_warp

                vis = visible_warp(pts, cams, rots, self.f, self.w, self.h, float(c.min_depth), float(c.depth_tol))
            else:
                vis = self.visible(pts, cams, rots)
        seen = vis[:, 0] | vis[:, 1]
        self.last_visible_frac[sl] = seen[:, :k].float().mean(dim=1)
        # A point both cameras see comes from either; then that camera's depth noise and calibration error.
        use_b = (vis[:, 1] & (~vis[:, 0] | (torch.rand(seen.shape, device=dev) < 0.5))).unsqueeze(-1)
        ray = torch.nn.functional.normalize(pts - torch.where(use_b, cams[:, 1:2], cams[:, 0:1]), dim=-1)
        pts = pts + ray * (torch.randn(seen.shape, device=dev) * self.depth_std[sl].unsqueeze(1)).unsqueeze(-1)
        if self.calib_on:
            rel, cr, ct = pts - self.centre, self.calib_r[sl], self.calib_t[sl]
            pts = torch.where(use_b, torch.matmul(rel, cr[:, 1].transpose(1, 2)) + ct[:, 1:2],
                              torch.matmul(rel, cr[:, 0].transpose(1, 2)) + ct[:, 0:1]) + self.centre
        ok = seen & (torch.rand(seen.shape, device=dev) >= self.drop_p[sl].unsqueeze(1))
        ok = ok & ((pts >= self.box_lo) & (pts <= self.box_hi)).all(dim=-1) & torch.isfinite(pts).all(dim=-1)
        if c.tool_only:
            ok[:, k:] = False
        # n_points candidates, probability proportional to area (Gumbel top-k = weighted, no repeats).
        gumbel = -torch.log(-torch.log(torch.rand(seen.shape, device=dev).clamp(1e-9, 1.0 - 1e-9)))
        key = torch.where(ok, torch.log(weight.clamp(min=1e-12)) + gumbel, torch.full_like(gumbel, float("-inf")))
        short = int(c.n_points) - key.shape[1]
        if short > 0:                       # fewer candidates than slots: the spare slots stay empty
            key = torch.cat((key, torch.full((n, short), float("-inf"), device=dev)), dim=1)
            pts = torch.cat((pts, torch.zeros(n, short, 3, device=dev)), dim=1)
        top, idx = key.topk(int(c.n_points), dim=1)
        mask = torch.isfinite(top)
        xyz = torch.gather(pts, 1, idx.unsqueeze(-1).expand(-1, -1, 3)) * mask.unsqueeze(-1)
        return xyz, mask

    # ------------------------------------------------------------------ the cloud

    def observe(self, tool: torch.Tensor, tool_w: torch.Tensor, body_pos: torch.Tensor,
                body_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(xyz (N, n_points, 3), mask (N, n_points))``, env frame, after the cloud's delay.

        ``tool`` ``(N, K, 3)`` candidates on the tool's surface and ``tool_w`` ``(N, K)`` the area each
        stands for; ``body_pos`` ``(N, B, 3)`` / ``body_quat`` ``(N, B, 4)`` (wxyz) the robot's body
        poses, env frame.
        """
        n, ch = self.n, self.CHUNK
        parts = [self._live(slice(lo, min(lo + ch, n)), tool[lo:lo + ch], tool_w[lo:lo + ch],
                            body_pos[lo:lo + ch], body_quat[lo:lo + ch]) for lo in range(0, n, ch)]
        xyz, mask = (torch.cat([p[i] for p in parts], dim=0) for i in range(2))
        if int(self.cfg.delay_max) > 0:
            now = torch.cat((xyz - self.centre, mask.unsqueeze(-1).to(xyz.dtype)), dim=-1)
            old = self.delay.push_and_read(now, self.fresh, self.lag).float()
            xyz, mask = (old[..., :3] + self.centre) * (old[..., 3:] > 0.5), old[..., 3] > 0.5
        self.fresh[:] = False
        self.last_xyz, self.last_mask = xyz, mask
        return xyz, mask
