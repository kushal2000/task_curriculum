"""SymFuser: two cameras' base-frame poses of one object -> one pose, comparing them only up to the symmetry group it
is given (perception.py gives the mesh's shape group: every turn the depth cannot tell apart).

Per fusion, A is the first camera's pose and B_raw the second's; either can be None (that camera sent nothing). t is
the newest capture time of the two.
  1. Canonicalise. Each camera's pose is replaced by its symmetric copy closest to the last fused pose (or to camera A
     at the start), so the fused pose never switches between copies.
  2. Offset. The calibrations disagree by a near-constant few mm and degrees. The correction (second camera minus
     first) is learned only after off_learn_n consecutive fusions where both cameras pass the depth-fit check and their
     raw poses agree within off_learn_mm / off_learn_deg. It is capped at off_cap_mm / off_cap_deg, refined slowly
     while both agree and are still, and dropped after off_drop_n fusions where the raw cameras agree but the
     corrected ones do not.
  3. Both pass the fit check and agree within agree_mm / agree_deg: blend, each weighted
     quality / (sigma^2 + its own recent jitter^2). w2 is the second camera's share.
  4. Both pass but disagree: never blend. A camera whose fit quality is at least better_min and better_ratio times the
     other's is taken; with no such clear winner, the one closer to the last fused pose.
  5. One passes: that one alone.
     A camera that sent nothing for less than late_s is late, not failed: the other is taken alone only if its quality is
     at least better_min or its pose agrees with the last fused one. Otherwise the last pose is held (valid False)
     until the late one is back or late_s is over. A late camera is not on its way to 'lost', and this hold not to 'both'.
  6. Neither passes: hold the last pose, valid False, and 'both' once that has lasted both_s (re-registration).
A camera that has been failing (5) or the one not taken (4) for lost_s is reported lost (restart it from cam_pose),
and again every lost_s while that goes on. Its clock stops when it is taken alone or agrees with the other.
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


#: How a fusion chose its pose: blended; disagreeing, the clearly better fit / the one nearer the last pose; one camera
#: alone (the other failed / is late); held because one is late and the other not good enough / because none passes.
WHY = ("blend", "better", "nearest", "alone", "alone_late", "late_hold", "hold")


class SymFuser:
    def __init__(self, group: list, sigma_mm: float = 3.0, agree_mm: float = 20.0, agree_deg: float = 15.0,
                 lost_s: float = 0.3, both_s: float = 0.1, late_s: float = 0.1,
                 better_ratio: float = 4.0, better_min: float = 0.1, offset_rate: float = 0.01, off_learn_mm: float = 10.0,
                 off_learn_deg: float = 5.0, off_learn_n: int = 5, off_cap_mm: float = 15.0, off_cap_deg: float = 5.0,
                 off_drop_n: int = 5) -> None:
        self.G = group
        self.sigma, self.agree_mm, self.agree_deg, self.rate = sigma_mm, agree_mm, agree_deg, offset_rate
        self.lost_s, self.both_s, self.late_s = lost_s, both_s, late_s
        self.better_ratio, self.better_min = better_ratio, better_min
        self.ol_mm, self.ol_deg, self.ol_n = off_learn_mm, off_learn_deg, off_learn_n
        self.oc_mm, self.oc_deg, self.od_n = off_cap_mm, off_cap_deg, off_drop_n
        self.F = None                      # the last fused pose (first camera's frame)
        self.off_t, self.off_R = None, None
        self._ol_cnt = self._od_cnt = 0
        self.prev = [None, None]           # each camera's last pose (canonical), for its jitter
        self.jit = np.zeros(2)
        self.bad_since = [None, None]      # per camera: since when it has been failing or not taken
        self.both_since = None             # since when both have been failing
        self.w2 = None                     # the second camera's weight on the last frame (None: not blended)
        self.why = None                    # how the last fuse chose its pose: one of WHY
        self._zero_stats()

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
        """Start again from a verified pose of camera cam (registration, re-registration). After the first start it is
        turned to its copy nearest the last fused pose, so the copy stays the same across a loss."""
        F = self._to_A(T_base) if cam == 1 else T_base.copy()
        self.F = F if self.F is None else self._canon(F, self.F[:3, :3])
        self.prev, self.bad_since, self.both_since = [None, None], [None, None], None
        self.jit[:] = 0.0
        return self.F

    def _bad(self, cam: int, t: float):
        """Camera cam failed or was not taken at t -> cam if it is time to report it lost, else None."""
        if self.bad_since[cam] is None:
            self.bad_since[cam] = t
        if t - self.bad_since[cam] < self.lost_s:
            return None
        self.bad_since[cam] = t
        self.stats["restart"][cam] += 1
        return cam

    def _zero_stats(self) -> None:
        self.stats = {**dict.fromkeys(WHY, 0), "restart": [0, 0], "offset_drop": 0}

    def _chose(self, why: str) -> None:
        self.why = why
        self.stats[why] += 1

    def _far(self, T: np.ndarray) -> float:
        """How far T is from the last fused pose, in units of the agreement thresholds."""
        dp, da = dist(T, self.F)
        return float(np.hypot(dp / self.agree_mm, da / self.agree_deg))

    def _near(self, T: np.ndarray) -> bool:
        dp, da = dist(T, self.F)
        return dp <= self.agree_mm and da <= self.agree_deg

    def fuse(self, A: np.ndarray | None, B_raw: np.ndarray | None, fitA: dict | None, fitB: dict | None, t: float,
             silent: tuple = (np.inf, np.inf)):
        """-> (fused T_base_obj, lost: None | 0 | 1 | 'both', valid). reset() must have been called once.
        silent: for how long each camera has sent nothing (s); only used for one whose pose is None."""
        okA = A is not None and (fitA is None or bool(fitA["ok"]))
        okB = B_raw is not None and (fitB is None or bool(fitB["ok"]))
        qA = 1.0 if fitA is None else float(fitA["quality"])
        qB = 1.0 if fitB is None else float(fitB["quality"])
        self.w2 = None
        R_ref = self.F[:3, :3]
        A = self._canon(A, R_ref) if A is not None else None
        B = self._canon(self._to_A(B_raw), R_ref) if B_raw is not None else None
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
        for k, T in enumerate((A, B)):
            if T is not None and self.prev[k] is not None:
                self.jit[k] = 0.7 * self.jit[k] + 0.3 * np.hypot(*dist(T, self.prev[k]))
            self.prev[k] = T
        late = [T is None and x < self.late_s for T, x in zip((A, B), silent)]
        if late[0] or late[1]:
            k = 1 if late[0] else 0                         # the camera that did send
            T, ok, q = ((A, okA, qA), (B, okB, qB))[k]
            if ok and (q >= self.better_min or self._near(T)):
                self.both_since, self.bad_since[k] = None, None
                self.F, self.w2 = T, float(k)
                self._chose("alone_late")
                return self.F, None, True
            self._chose("late_hold")
            return self.F, None, False
        if not okA and not okB:
            if self.both_since is None:
                self.both_since = t
            self._chose("hold")
            return self.F, ("both" if t - self.both_since >= self.both_s else None), False
        self.both_since = None
        if okA != okB:
            good = 0 if okA else 1
            self.bad_since[good] = None
            self.F, self.w2 = (A, 0.0) if okA else (B, 1.0)
            self._chose("alone")
            return self.F, self._bad(1 - good, t), True
        dp, da = dist(A, B)
        if dp <= self.agree_mm and da <= self.agree_deg:
            self.bad_since = [None, None]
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
            self._chose("blend")
            return F, None, True
        win = 0 if qA >= qB else 1                          # disagree: never blend, take the clearly better fit ...
        better = max(qA, qB) >= self.better_min and max(qA, qB) >= self.better_ratio * min(qA, qB)
        if not better:                                      # ... or else the one nearer the last pose
            win = 0 if self._far(A) <= self._far(B) else 1
        self.F, self.w2 = (A, 0.0) if win == 0 else (B, 1.0)
        self._chose("better" if better else "nearest")
        return self.F, self._bad(1 - win, t), True

    def report(self) -> str:
        """One line of counts since the last report (then reset)."""
        s = self.stats
        if not sum(s[w] for w in WHY):
            return ""
        off = ("none" if self.off_t is None else
               f"{1000 * np.linalg.norm(self.off_t):.1f} mm / {np.degrees(Rotation.from_matrix(self.off_R).magnitude()):.1f} deg")
        msg = (f"fusions: blended {s['blend']}, disagreeing {s['better']} (better fit) + {s['nearest']} (nearest), one alone "
               f"{s['alone']} + {s['alone_late']} (other late), held {s['hold']} + {s['late_hold']} (one late); "
               f"offset {off}; restarts first {s['restart'][0]}, second {s['restart'][1]}"
               + (f"; offset dropped {s['offset_drop']}" if s["offset_drop"] else ""))
        self._zero_stats()
        return msg
