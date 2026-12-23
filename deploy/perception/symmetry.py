"""An object's symmetries from its mesh, and a colour vote between symmetric poses that works for any textured mesh.

    python -m deploy.perception.symmetry <mesh.obj> [...]     prints each mesh's groups

Symmetry(mesh_path), once per object at startup (a few seconds).
  shape group   rotations about the surface centroid that map the surface onto itself. Candidates are the 24 turns that
                send the principal axes (and the oriented bounding box's axes) onto themselves up to sign. A candidate
                is kept when the mean distance from the turned surface samples to the original surface is under
                tol_mm (3 mm, about the depth noise, so depth cannot tell the two poses apart either).
  appearance    the shape symmetries that also keep every surface sample's texture colour. No image can tell these
  group         poses apart, so they are equally right and the fuser compares poses only up to them.
  vote set      one shape symmetry per class of the appearance group (identity first). Poses T @ S for S in the vote
                set look the same to depth and differ in colour, so only colour can pick between them.
Every group element is a 4x4 transform S in the mesh frame (a turn about the centroid). T_base_obj @ S is the same
object surface in another orientation.

Symmetry.vote(T_cam_obj, K, rgb, depth). Renders the texture label of each visible surface point at T @ S for every S
in the vote set, keeps the pixels where the candidates disagree and the camera sees the object (nothing nearer, no
robot), and lets each pixel vote for the candidate whose texture colour is nearest the observed colour in rg
chromaticity (r / (r + g + b), g / (r + g + b), plus Lab lightness at weight 0.3). Chromaticity, because shading
changes brightness face by face and a texture's colours are only roughly the real ones. A label seen on pixels where
all candidates agree takes its colour from those pixels in this frame (per-frame calibration). Pixels darker than
min_sum (sum of RGB) are skipped. Abstains (all zeros) when under min_fit of the visible rendered surface lies within
1 cm of the observed depth: a vote on a misaligned pose looks at the wrong pixels.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _lab(rgb_u8):
    """(..., 3) RGB uint8 -> (..., 3) float Lab with L in 0..100 and a, b centred at 0."""
    x = np.asarray(rgb_u8, np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0
    return lab.reshape(np.asarray(rgb_u8).shape[:-1] + (3,))


def _same(R1, R2, deg=5.0) -> bool:
    return np.trace(R1.T @ R2) > 1 + 2 * np.cos(np.radians(deg))


def _feat(rgb_u8, w_light):
    """(..., 3) RGB uint8 -> (..., 3) colour feature (r / sum, g / sum, w_light * Lab lightness / 100)."""
    x = np.asarray(rgb_u8, np.float32)
    s = x.sum(-1, keepdims=True) + 1e-6
    return np.concatenate([x[..., :2] / s, w_light * _lab(rgb_u8)[..., :1] / 100.0], -1)


def canon(T: np.ndarray, R_ref: np.ndarray, group: list) -> np.ndarray:
    """T @ S for the S in group whose rotation is closest to R_ref (a 3x3 rotation or a 4x4 pose)."""
    R_ref = np.asarray(R_ref)[:3, :3]
    best = max(group, key=lambda S: np.trace(R_ref.T @ (T @ S)[:3, :3]))
    return T @ best


class Symmetry:
    def __init__(self, mesh_path, n: int = 60000, tol_mm: float = 3.0, app_tol: float = 0.01, seed: int = 0):
        import trimesh
        mesh = trimesh.load(str(mesh_path), process=False)
        rng = np.random.default_rng(seed)
        pts, fid = trimesh.sample.sample_surface(mesh, n, seed=seed)
        normals = mesh.face_normals[fid]
        # texture colour per sample: barycentric uv lookup, nearest texel
        rgb = np.full((n, 3), 200, np.uint8)
        vis = mesh.visual
        if getattr(vis, "uv", None) is not None and getattr(getattr(vis, "material", None), "image", None) is not None:
            bary = trimesh.triangles.points_to_barycentric(mesh.triangles[fid], pts)
            uv = (vis.uv[mesh.faces[fid]] * bary[:, :, None]).sum(1)
            img = np.asarray(vis.material.image.convert("RGB"))
            h, w = img.shape[:2]
            u = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
            v = np.clip((1 - uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
            rgb = img[v, u]
        elif getattr(vis, "face_colors", None) is not None:
            rgb = vis.face_colors[fid, :3]
        self.palette, lab_id = np.unique(rgb, axis=0, return_inverse=True)
        self.lab_id = lab_id.ravel().astype(np.uint8) + 1          # 0 = background in renders
        self.centre = pts.mean(0)
        P = pts - self.centre
        # candidate axes: principal axes, and the oriented bounding box's (principal axes are arbitrary across two
        # equal sides, e.g. a square cross-section, the box's follow the faces)
        _, evecs = np.linalg.eigh(P.T @ P / n)
        to_obb, _ = trimesh.bounds.oriented_bounds(P)
        frames = [to_obb[:3, :3].T, evecs]
        self.extent = 2 * np.abs(P @ frames[0]).max(0)
        tree = cKDTree(P)
        self.shape, self.app, self.err_mm = [], [], []
        for F, perm, sg in itertools.product(frames, itertools.permutations(range(3)),
                                             itertools.product((1, -1), repeat=3)):
            M = np.zeros((3, 3))
            M[range(3), perm] = sg
            if np.linalg.det(M) < 0:
                continue
            R = F @ M @ F.T
            if any(_same(R, S[:3, :3]) for S in self.shape):
                continue
            d, j = tree.query(P @ R.T)
            if d.mean() * 1000 > tol_mm:
                continue
            S = np.eye(4)
            S[:3, :3], S[:3, 3] = R, self.centre - R @ self.centre
            self.shape.append(S)
            self.err_mm.append(float(d.mean() * 1000))
            if np.mean(self.lab_id[j] != self.lab_id) < app_tol:
                self.app.append(S)
        self.vote_set = []                                          # one per class of the appearance group
        for S in self.shape:
            if not any(self._same_class(S, V) for V in self.vote_set):
                self.vote_set.append(S)
        k = rng.choice(n, min(n, 40000), replace=False)            # renderer samples, about one per square mm
        self._rp, self._rn, self._rl = pts[k], normals[k], self.lab_id[k]

    def _same_class(self, S, V) -> bool:
        R = V[:3, :3].T @ S[:3, :3]
        return any(_same(R, A[:3, :3]) for A in self.app)

    def summary(self) -> dict:
        from scipy.spatial.transform import Rotation

        def name(S):
            rv = Rotation.from_matrix(S[:3, :3]).as_rotvec()
            a = np.degrees(np.linalg.norm(rv))
            return "I" if a < 1 else f"{a:.0f}deg about {np.round(rv / np.linalg.norm(rv), 2).tolist()}"
        return {"extent_mm": (self.extent * 1000).round(1).tolist(), "centre": self.centre.round(4).tolist(),
                "colours": self.palette.tolist(), "shape": [name(S) for S in self.shape],
                "appearance": [name(S) for S in self.app], "vote_set": [name(S) for S in self.vote_set]}

    def render(self, T_cam_obj, K, H, W):
        """Label (uint8, 0 = none) and depth (m) of the visible textured surface, by point splatting (2 x 2 px)."""
        R, t = T_cam_obj[:3, :3], T_cam_obj[:3, 3]
        P = self._rp @ R.T + t
        keep = (((self._rn @ R.T) * P).sum(1) < 0) & (P[:, 2] > 0.05)
        P, L = P[keep], self._rl[keep]
        lbl = np.zeros((H, W), np.uint8)
        dep = np.zeros((H, W), np.float32)
        if not len(P):
            return lbl, dep
        uv = P @ K.T
        u = np.floor(uv[:, 0] / uv[:, 2]).astype(int)
        v = np.floor(uv[:, 1] / uv[:, 2]).astype(int)
        o = np.argsort(-P[:, 2])                                    # far first, near overwrites
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu, vv = u[o] + du, v[o] + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            lbl[vv[ok], uu[ok]] = L[o][ok]
            dep[vv[ok], uu[ok]] = P[o, 2][ok]
        return lbl, dep

    def vote(self, T_cam_obj, K, rgb, depth=None, robot_depth=None, gap: float = 0.04, w_light: float = 0.3,
             min_fit: float = 0.6, min_sum: int = 60) -> tuple[list, int]:
        """-> (score per vote-set candidate, number of pixels that tell the candidates apart).
        score[i] = votes for candidate i - votes for the others. depth in m (0 = invalid). robot_depth (m, 0 = no
        robot): pixels the robot covers do not vote."""
        H, W = rgb.shape[:2]
        rends = [self.render(T_cam_obj @ S, K, H, W) for S in self.vote_set]
        L = np.stack([r[0] for r in rends])
        D0 = rends[0][1]
        vis = (L > 0).all(0)
        if depth is not None:
            dm = depth.astype(np.float32)
            if dm.max() > 50:                                       # mm
                dm = dm / 1000.0
            vis &= ~((dm > 0.15) & (dm < D0 - 0.015))               # something nearer covers the object
            if robot_depth is not None:
                vis &= ~((robot_depth > 0) & (np.abs(dm - robot_depth) < 0.015))
            if min_fit > 0:
                rv = vis & (dm > 0.15)
                if rv.sum() < 100 or np.mean(np.abs(dm[rv] - D0[rv]) < 0.01) < min_fit:
                    return [0] * len(self.vote_set), 0
        vis &= rgb.astype(np.int32).sum(-1) >= min_sum             # too dark: chromaticity is noise
        disc = vis & (L != L[0]).any(0)
        nd = int(disc.sum())
        if nd == 0:
            return [0] * len(self.vote_set), 0
        obs = _feat(rgb[disc], w_light)
        pal = _feat(self.palette, w_light)
        agree = vis & ~disc                                         # per-frame colour of each label
        if agree.any():
            lab_a, obs_a = L[0][agree], _feat(rgb[agree], w_light)
            for c in np.unique(lab_a):
                m = lab_a == c
                if m.sum() >= 30:
                    pal[c - 1] = np.median(obs_a[m], 0)
        dist = np.stack([np.linalg.norm(obs - pal[c], axis=1) for c in range(len(pal))])     # labels x pixels
        cost = np.stack([dist[L[i][disc] - 1, np.arange(nd)] for i in range(len(self.vote_set))])
        srt = np.sort(cost, 0)
        sure = (srt[1] - srt[0]) > gap if len(self.vote_set) > 1 else np.ones(nd, bool)
        v = np.bincount(np.argmin(cost, 0)[sure], minlength=len(self.vote_set))
        return [int(2 * v[i] - v.sum()) for i in range(len(self.vote_set))], nd


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        print(Path(p).name, json.dumps(Symmetry(p).summary(), indent=1))
