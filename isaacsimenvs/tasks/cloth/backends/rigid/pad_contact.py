"""Which fingertip PADS are on the sheet: geometry, from the fingers' and the plates' poses.

``reward.all_fingertips_contact_window_s`` counts a fingertip as touching when its pad -- the tactile sensor's
palm-side surface on the distal link -- is within ``reward.fingertip_pad_contact_dist`` of any part of the sheet.

* The pad: ``PAD_SAMPLES`` points on the palm-side (+y) surface of the finger's tactile sensor mesh
  (``<finger>_tip_sensor_frame.STL``, in the distal link's frame), spread over it. The back and the sides of the
  fingertip are not the pad.
* The sheet: its plates, each a polygon (``FoldShape.plates[k].polygon``, at the nominal size, scaled per env by
  ``xy_scale``) in the plate body's own plane, ``env slab`` thick about it (``assets.py``: the slab is centred on
  the body plane). The distance from a point to a plate is exact: 0 inside the slab.

No contact reports and no PhysX contact offsets (the colliders report a pair only under ~1 mm apart): the tolerance
is this module's.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from isaacsimenvs import REPO_ROOT

__all__ = ["PadContact", "pad_points", "point_polygon_distance"]

#: Points per pad.
PAD_SAMPLES = 12


def _stl_triangles(path: Path) -> np.ndarray:
    """``(T, 3, 3)`` triangles of a binary STL."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    if len(data) < 84 + 50 * n:
        raise ValueError(f"{path}: not a binary STL")
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(np.float64)


def pad_points(robot_urdf: str, fingertip_link_names, samples: int = PAD_SAMPLES) -> np.ndarray:
    """``(F, samples, 3)`` points on each fingertip's pad, in its distal link's frame [m]: the centroids of the
    sensor mesh's triangles that face the palm side (+y: the sensor stands out of the distal link there), picked
    farthest-point first so they cover the pad."""
    mesh_dir = (REPO_ROOT / robot_urdf).parent / "wuji_hand2" / "meshes" / "right"
    out = []
    for link in fingertip_link_names:
        tri = _stl_triangles(mesh_dir / f"{link.removesuffix('_distal')}_tip_sensor_frame.STL")
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        keep = area > 0
        tri, normal = tri[keep], normal[keep] / area[keep, None]
        centre = tri.mean(axis=1)
        pad = centre[(normal[:, 1] > 0.7) & (centre[:, 1] > 0.0)]
        if len(pad) < samples:
            raise ValueError(f"{link}: {len(pad)} palm-side sensor triangles, need {samples}")
        chosen = [int(np.argmax(pad[:, 1]))]                                   # the point that stands out most
        dist = np.linalg.norm(pad - pad[chosen[0]], axis=1)
        while len(chosen) < samples:
            chosen.append(int(np.argmax(dist)))
            dist = np.minimum(dist, np.linalg.norm(pad - pad[chosen[-1]], axis=1))
        out.append(pad[chosen])
    return np.stack(out).astype(np.float32)


def point_polygon_distance(p: torch.Tensor, poly: torch.Tensor) -> torch.Tensor:
    """``(..., M)`` distance from points ``p`` ``(..., M, 2)`` to polygons ``poly`` ``(..., V, 2)`` in their plane, 0
    inside (even-odd rule; any simple polygon). A polygon with fewer vertices repeats its last one."""
    a = poly.unsqueeze(-3)                                                     # (..., 1, V, 2)
    b = torch.roll(poly, -1, dims=-2).unsqueeze(-3)
    q = p.unsqueeze(-2)                                                        # (..., M, 1, 2)
    ab = b - a
    t = (((q - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-18)).clamp(0.0, 1.0)
    edge = (q - (a + t.unsqueeze(-1) * ab)).norm(dim=-1).amin(dim=-1)          # (..., M)
    ay, by, qy = a[..., 1], b[..., 1], q[..., 1]
    span = (ay > qy) != (by > qy)
    x_at = a[..., 0] + ab[..., 0] * (qy - ay) / torch.where(span, by - ay, torch.ones_like(ay))
    inside = (span & (q[..., 0] < x_at)).sum(dim=-1) % 2 == 1
    return torch.where(inside, torch.zeros_like(edge), edge)


def _rotate_inverse(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``v`` in the frame of unit quaternion ``q`` (w, x, y, z); broadcasts."""
    w, u = q_wxyz[..., :1], -q_wxyz[..., 1:]
    u, v = torch.broadcast_tensors(u, v)
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _rotate(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q_wxyz[..., :1], q_wxyz[..., 1:]
    u, v = torch.broadcast_tensors(u, v)
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class PadContact:
    """``distance()``: ``(N, 5)`` the distance [m] from each fingertip's pad to the sheet, fingertips in
    ``RobotSpec.fingertip_link_names`` order."""

    def __init__(self, b) -> None:
        from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa   # needs the simulator

        self.b = b
        dev = b.device
        tips = list(b.robot_spec.fingertip_link_names)
        self.local = torch.as_tensor(pad_points(b.cfg.assets.robot_urdf, tips), device=dev)        # (5, S, 3)
        names = list(b.robot.body_names)
        self.tip_ids = torch.tensor([names.index(t) for t in tips], device=dev)
        variants = getattr(b, "variant_names", None) is not None
        self.groups = []   # per pool shape: (its envs by articulation row, plate body ids, polygons, half slab)
        for s, art in enumerate(b.arts):
            envs = b.pool.members(s).to(dev).long()
            if not envs.numel():
                continue
            plate_names = [pl.name for pl in b.shapes[s].plates]
            body = list(art.body_names)
            ids = torch.tensor([body.index(f"{fsa.BODY_PREFIX}{k}") for k in plate_names], device=dev)
            env_np = envs.cpu().numpy()
            design = [b.designs[int(b.env_design_np[e])] if variants else b.shapes[s] for e in env_np]
            polys = {}
            for d in design:                                                    # one padded array per design
                if d.name not in polys:
                    by = {pl.name: np.asarray(pl.polygon, np.float32) for pl in d.plates}
                    polys[d.name] = [by[k] for k in plate_names]
            vmax = max(len(pg) for v in polys.values() for pg in v)
            padded = {k: np.stack([np.concatenate([pg, np.repeat(pg[-1:], vmax - len(pg), 0)]) for pg in v])
                      for k, v in polys.items()}                                # (P, V, 2) at the nominal size
            order = {k: i for i, k in enumerate(padded)}
            table = torch.as_tensor(np.stack(list(padded.values())), device=dev)                    # (D, P, V, 2)
            idx = torch.tensor([order[d.name] for d in design], device=dev)
            poly = table[idx] * b.xy_scale[envs].to(dev).view(-1, 1, 1, 2)                          # (R, P, V, 2) [m]
            half = torch.as_tensor(b.env_slab_np[env_np], dtype=torch.float32, device=dev) * 0.5    # (R,)
            self.groups.append((art, envs, ids, poly, half))
        print(f"[pad_contact] {len(tips)} fingertip pads x {self.local.shape[1]} points against the plates "
              f"({sum(int(g[1].numel()) for g in self.groups)} envs, {len(self.groups)} pool shape(s))", flush=True)

    def distance(self) -> torch.Tensor:
        b = self.b
        robot = b.robot.data
        tip_pos = robot.body_pos_w[:, self.tip_ids]                                                 # (N, 5, 3)
        tip_quat = robot.body_quat_w[:, self.tip_ids]                                               # (N, 5, 4) wxyz
        pads = tip_pos.unsqueeze(2) + _rotate(tip_quat.unsqueeze(2), self.local.unsqueeze(0))        # (N, 5, S, 3)
        n, f, s, _ = pads.shape
        out = torch.full((n, f), float("inf"), device=b.device)
        for art, envs, ids, poly, half in self.groups:
            pos, quat = b.pool._pose(art)                                                           # (R, bodies, 3 / 4 wxyz)
            pos, quat = pos[:, ids], quat[:, ids]                                                   # (R, P, 3 / 4)
            pts = pads[envs].reshape(-1, 1, f * s, 3)                                               # (R, 1, M, 3)
            loc = _rotate_inverse(quat.unsqueeze(2), pts - pos.unsqueeze(2))                        # (R, P, M, 3)
            in_plane = point_polygon_distance(loc[..., :2], poly)                                   # (R, P, M)
            above = (loc[..., 2].abs() - half.view(-1, 1, 1)).clamp(min=0.0)
            d = torch.sqrt(in_plane**2 + above**2).amin(dim=1)                                      # (R, M): nearest plate
            out[envs] = d.view(-1, f, s).amin(dim=2)                                                # nearest pad point
        return out
