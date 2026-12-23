"""SymFuser: two cameras' base-frame poses of one object -> one pose, comparing them only up to the object's
appearance symmetries (poses no image can tell apart).

Per frame, A is the first camera's pose and B_raw the second's.
  1. Canonicalise. Each camera's pose is replaced by its appearance-symmetric copy closest to the last fused pose
     (or to camera A at the start). This changes nothing that can be seen, and a 180 degree turn that looks the same
     no longer counts as a disagreement.
  2. Offset. The calibrations disagree by a near-constant few mm and degrees. The correction (second camera minus
     first) is learned only after off_learn_n consecutive frames where both cameras pass the depth-fit check and their
     raw poses agree within off_learn_mm / off_learn_deg. It is capped at off_cap_mm / off_cap_deg, refined slowly
     while both agree and are still, and dropped after off_drop_n frames where the raw cameras agree but the
     corrected ones do not. (The old PoseFuser learned it from one frame within 40 mm / 30 deg and never dropped it,
     so one bad registration made a permanent 20 degree "correction".)
  3. Both pass the fit check and agree within agree_mm / agree_deg: blend, each weighted
     quality / (sigma^2 + its own recent jitter^2). w2 is the second camera's share.
  4. Both pass but disagree: never blend, take the camera with the better fit quality, and after lost_frames such
     frames report the other as lost (restart it from the fused pose).
  5. One passes: that one alone, the other reported lost every lost_frames frames.
  6. Neither passes: hold the last pose, valid False, 'both' after 5 frames (re-registration).
Positions in mm and angles in degrees for the thresholds.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from deploy.perception.symmetry import canon


def dist(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(position gap mm, rotation gap deg)."""
    dp = 1000 * float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return dp, float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


class SymFuser:
    def __init__(self, app_group: list, sigma_mm: float = 3.0, agree_mm: float = 20.0, agree_deg: float = 15.0,
                 lost_frames: int = 10, offset_rate: float = 0.01, off_learn_mm: float = 10.0,
                 off_learn_deg: float = 5.0, off_learn_n: int = 5, off_cap_mm: float = 15.0, off_cap_deg: float = 5.0,
                 off_drop_n: int = 5) -> None:
        self.G = app_group
        self.sigma, self.agree_mm, self.agree_deg, self.lost_frames, self.rate = (sigma_mm, agree_mm, agree_deg,
                                                                                  lost_frames, offset_rate)
        self.ol_mm, self.ol_deg, self.ol_n = off_learn_mm, off_learn_deg, off_learn_n
        self.oc_mm, self.oc_deg, self.od_n = off_cap_mm, off_cap_deg, off_drop_n
        self.F = None                      # the last fused pose (first camera's frame)
        self.off_t, self.off_R = None, None
        self._ol_cnt = self._od_cnt = 0
        self.prev = None
        self.jit = np.zeros(2)
        self.disagree = 0
        self.fail = np.zeros(2, int)
        self.both_bad = 0
        self.w2 = None                     # the second camera's weight on the last frame (None: not blended)
        self.stats = {"blend": 0, "pick": 0, "single": 0, "hold": 0, "restart": [0, 0], "offset_drop": 0}

    def _canon(self, T: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
        return canon(T, R_ref, self.G)

    def _cap_offset(self) -> None:
        n = np.linalg.norm(self.off_t)
        if n * 1000 > self.oc_mm:
            self.off_t = self.off_t * (self.oc_mm / 1000 / n)
        rv = Rotation.from_matrix(self.off_R).as_rotvec()
        a = np.degrees(np.linalg.norm(rv))
        if a > self.oc_deg:
            self.off_R = Rotation.from_rotvec(rv * (self.oc_deg / a)).as_matrix()

    def _to_A(self, B_raw: np.ndarray) -> np.ndarray:
        """The second camera's pose moved into the first camera's frame by the learned offset."""
        if self.off_t is None:
            return B_raw
        B = np.eye(4)
        B[:3, :3] = self.off_R.T @ B_raw[:3, :3]
        B[:3, 3] = B_raw[:3, 3] - self.off_t
        return B

    def cam_pose(self, cam: int) -> np.ndarray:
        """The fused pose as camera cam's own T_base_obj (for restarting its tracker)."""
        if cam == 0 or self.off_t is None:
            return self.F
        T = np.eye(4)
        T[:3, :3] = self.off_R @ self.F[:3, :3]
        T[:3, 3] = self.F[:3, 3] + self.off_t
        return T

    def reset(self, T_base: np.ndarray, cam: int) -> np.ndarray:
        """Start again from a verified pose of camera cam (registration, re-registration, a flip fix)."""
        self.F = self._to_A(T_base) if cam == 1 else T_base.copy()
        self.disagree, self.both_bad, self.prev = 0, 0, None
        self.fail[:] = 0
        self.jit[:] = 0.0
        return self.F

    def fuse(self, A: np.ndarray, B_raw: np.ndarray, fitA: dict | None, fitB: dict | None):
        """-> (fused T_base_obj, lost: None | 0 | 1 | 'both', valid)."""
        okA = True if fitA is None else bool(fitA["ok"])
        okB = True if fitB is None else bool(fitB["ok"])
        qA = 1.0 if fitA is None else float(fitA["quality"])
        qB = 1.0 if fitB is None else float(fitB["quality"])
        self.w2 = None
        R_ref = self.F[:3, :3] if self.F is not None else A[:3, :3]
        A = self._canon(A, R_ref)
        B = self._canon(self._to_A(B_raw), R_ref)
        if okA and okB:                                     # learn, keep or drop the camera-to-camera offset
            Bc = self._canon(B_raw, A[:3, :3])
            dp_raw, da_raw = dist(A, Bc)
            raw_agree = dp_raw <= self.ol_mm and da_raw <= self.ol_deg
            if self.off_t is None:
                self._ol_cnt = self._ol_cnt + 1 if raw_agree else 0
                if self._ol_cnt >= self.ol_n:
                    self.off_t = Bc[:3, 3] - A[:3, 3]
                    self.off_R = Bc[:3, :3] @ A[:3, :3].T
                    self._cap_offset()
                    B = self._canon(self._to_A(B_raw), R_ref)
            else:
                dp_c, da_c = dist(A, B)
                self._od_cnt = self._od_cnt + 1 if (raw_agree and (dp_c > self.agree_mm or da_c > self.agree_deg)) else 0
                if self._od_cnt >= self.od_n:
                    self.off_t = self.off_R = None
                    self._od_cnt = self._ol_cnt = 0
                    self.stats["offset_drop"] += 1
                    B = self._canon(B_raw, R_ref)
        if self.prev is not None:
            steps = np.array([np.hypot(*dist(A, self.prev[0])), np.hypot(*dist(B, self.prev[1]))])
            self.jit = 0.7 * self.jit + 0.3 * steps
        self.prev = (A, B)
        lost = None
        if not okA and not okB:
            self.both_bad += 1
            self.stats["hold"] += 1
            return (self.F if self.F is not None else A), ("both" if self.both_bad >= 5 else None), False
        self.both_bad = 0
        if okA != okB:
            k_bad = 1 if okA else 0
            self.fail[k_bad] += 1
            self.fail[1 - k_bad] = 0
            if self.fail[k_bad] >= self.lost_frames:
                lost, self.fail[k_bad] = k_bad, 0
                self.stats["restart"][k_bad] += 1
            self.F = A if okA else B
            self.w2 = 0.0 if okA else 1.0
            self.stats["single"] += 1
            return self.F, lost, True
        self.fail[:] = 0
        dp, da = dist(A, B)
        if dp <= self.agree_mm and da <= self.agree_deg:
            self.disagree = 0
            w = np.array([max(qA, 1e-4), max(qB, 1e-4)]) / (self.sigma ** 2 + self.jit ** 2)
            w /= w.sum()
            qa, qb = _quat_wxyz(A[:3, :3]), _quat_wxyz(B[:3, :3])
            if qa @ qb < 0:
                qb = -qb
            q = w[0] * qa + w[1] * qb
            q /= np.linalg.norm(q)
            F = np.eye(4)
            F[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            F[:3, 3] = w[0] * A[:3, 3] + w[1] * B[:3, 3]
            if dp < 10 and da < 5 and self.jit.max() < 3 and self.off_t is not None:   # still and agreeing: refine
                Bc = self._canon(B_raw, self.off_R @ A[:3, :3])
                self.off_t = self.off_t + self.rate * ((Bc[:3, 3] - A[:3, 3]) - self.off_t)
                step = Rotation.from_matrix(self.off_R.T @ (Bc[:3, :3] @ A[:3, :3].T)).as_rotvec()
                self.off_R = self.off_R @ Rotation.from_rotvec(self.rate * step).as_matrix()
                self._cap_offset()
            self.F, self.w2 = F, float(w[1])
            self.stats["blend"] += 1
            return F, None, True
        self.disagree += 1                                  # disagree: never blend, take the better camera
        win = 0 if qA >= qB else 1
        self.F, self.w2 = (A, 0.0) if win == 0 else (B, 1.0)
        if self.disagree >= self.lost_frames:
            lost, self.disagree = 1 - win, 0
            self.stats["restart"][1 - win] += 1
        self.stats["pick"] += 1
        return self.F, lost, True

    def report(self) -> str:
        """One line of counts since the last report (then reset)."""
        s = self.stats
        n = s["blend"] + s["pick"] + s["single"] + s["hold"]
        if not n:
            return ""
        off = ("none" if self.off_t is None else
               f"{1000 * np.linalg.norm(self.off_t):.1f} mm / {np.degrees(Rotation.from_matrix(self.off_R).magnitude()):.1f} deg")
        msg = (f"frames: blended {s['blend']}, picked one (disagree) {s['pick']}, one passing {s['single']}, "
               f"held {s['hold']}; offset {off}; restarts first {s['restart'][0]}, second {s['restart'][1]}"
               + (f"; offset dropped {s['offset_drop']}" if s["offset_drop"] else ""))
        self.stats = {"blend": 0, "pick": 0, "single": 0, "hold": 0, "restart": [0, 0], "offset_drop": 0}
        return msg
