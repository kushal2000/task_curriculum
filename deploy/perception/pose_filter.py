"""TwoCamFilter: one object's pose from two cameras' FoundationPose poses, as one Kalman-filtered track that never
jumps between symmetric copies of the object.

Every pose from either camera, with its capture time, is one measurement of the same track.
  1. Symmetry. The measurement is replaced by its copy T @ S (S in the mesh's shape group, Symmetry.shape) whose
     rotation is nearest the filter's predicted rotation at that time. Copies of a symmetric object look the same in
     depth, so this only picks which one is published, and the published one stays the same copy over time. Which
     copy that is does not matter (its colours may be the wrong way round). The nearest copy is the right one while
     the prediction is off by less than half the smallest angle between copies (90 deg for 180 deg turns), and
     symmetry_margin_deg says what that angle is for this object.
  2. Kalman filter. The state is position, velocity, rotation and angular velocity (all in the base frame), with a
     constant-velocity prediction driven by white acceleration noise (q_acc, q_angacc). The update uses the
     position and rotation of the measurement, with noise sigma_mm / sigma_deg grown as the depth fit quality drops.
     Two good cameras are thus averaged, each weighted by its noise, and when one fails the fit check only the
     other updates.
  3. Gate. A measurement further than gate_mm / gate_deg (plus three standard deviations of the prediction) from the
     prediction is not used. The depth fit check does most of the rejecting, the gate catches poses that pass it
     but are turned wrongly (for example 90 deg about an axis that is not a symmetry).
  4. Late measurements. A measurement older than the filter's newest is put in time order: the filter goes back to
     its state just before it and re-applies the later measurements (history of window_s).
Supervision, per measurement (add returns what happened):
  lost     a camera fails the fit check or the gate lost_n times in a row while the other is being accepted: restart
           that camera's tracker from the filter pose.
  reset    both cameras are gated out but agree with each other, reset_n times: the filter was wrong (it overshot a
           sudden stop, say), so it restarts at their average, at rest.
  both     no measurement accepted for both_n measurements in a row: re-register.
After idle_s without an accepted measurement the velocities are set to zero, so a held pose does not drift.
Lengths in metres and angles in radians inside; the thresholds are given in mm and degrees.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from deploy.perception.symmetry import canon

_I3 = np.eye(3)


def hat(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (Rodrigues)."""
    th = math.sqrt(float(w @ w))
    if th < 1e-9:
        return _I3 + hat(w)
    K = hat(w / th)
    return _I3 + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector, also near 180 deg."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-3:   # sin(th) ~ 0: the axis from R + I
        B = (R + _I3) / 2.0
        k = int(np.argmax(np.diag(B)))
        axis = B[:, k] / math.sqrt(max(B[k, k], 1e-12))
        axis /= np.linalg.norm(axis)
        return th * axis
    return th / (2.0 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    c = max(-1.0, min(1.0, (float(np.trace(R1.T @ R2)) - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def symmetry_margin_deg(group: list) -> float:
    """The smallest angle between two copies in the group (inf with no symmetry). The nearest copy to the prediction
    is the right one while the prediction is off by less than half of this."""
    angles = [angle_deg(A[:3, :3], B[:3, :3]) for k, A in enumerate(group) for B in group[k + 1:]]
    return min(angles) if angles else math.inf


def quality(fit: dict | None) -> float:
    """The depth fit's quality in 0..1 (1 with no fit check)."""
    if fit is None:
        return 1.0
    return float(fit.get("quality", 1.0)) if fit.get("ok", True) else 0.0


class _State:
    """The filter's state at time t: position p, velocity v, rotation R, angular velocity w (base frame), the
    covariance P of the 12 errors (dp, dv, dtheta, dw; dtheta is a turn in the base frame: R_true = exp(dtheta) R),
    and t_acc, the time of the last accepted measurement."""
    __slots__ = ("t", "p", "v", "R", "w", "P", "t_acc")

    def __init__(self, t, p, v, R, w, P, t_acc):
        self.t, self.p, self.v, self.R, self.w, self.P, self.t_acc = t, p, v, R, w, P, t_acc

    def copy(self) -> "_State":
        return _State(self.t, self.p.copy(), self.v.copy(), self.R.copy(), self.w.copy(), self.P.copy(), self.t_acc)

    def pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.p
        return T


class TwoCamFilter:
    def __init__(self, group: list, sigma_mm: float = 5.0, sigma_deg: float = 3.0, q_acc: float = 2.0,
                 q_angacc: float = 100.0, gate_mm: float = 30.0, gate_deg: float = 45.0, lost_n: int = 10,
                 reset_n: int = 2, both_n: int = 10, idle_s: float = 0.1, window_s: float = 0.25,
                 min_quality: float = 0.2) -> None:
        self.G = group
        self.margin_deg = symmetry_margin_deg(group)
        self.sig_p, self.sig_th = sigma_mm / 1000.0, math.radians(sigma_deg)
        self.q_acc, self.q_ang = q_acc, q_angacc
        self.gate_p, self.gate_th = gate_mm / 1000.0, math.radians(gate_deg)
        # never accept a turn that could be another copy's: stay below half the angle between copies
        self.gate_th_max = math.radians(min(80.0, 0.9 * self.margin_deg / 2.0)) if math.isfinite(self.margin_deg) \
            else math.radians(80.0)
        self.lost_n, self.reset_n, self.both_n = lost_n, reset_n, both_n
        self.idle_s, self.window_s, self.min_q = idle_s, window_s, min_quality
        self.s: _State | None = None
        self.base: _State | None = None   # the state before the oldest measurement in hist
        self.hist: list = []              # time-ordered [t, cam, T, q, state after, accepted, y_mm, y_deg]
        self.fail = [0, 0]                # per camera: measurements in a row not accepted (fit or gate)
        self.last_acc = [-math.inf, -math.inf]   # per camera: time of its last accepted measurement
        self.last_gated = [None, None]    # per camera: (t, canonical pose) of its last gated-out measurement
        self.both_gated = 0
        self.miss = 0                     # measurements in a row (either camera) not accepted
        self.stats = {"accepted": [0, 0], "gated": [0, 0], "fit": [0, 0], "late": 0, "old": 0, "lost": [0, 0],
                      "reset": 0}

    # ------------------------------------------------------------------ state
    def reset(self, T_base: np.ndarray, t: float) -> np.ndarray:
        """Start at T_base (registration, re-registration), at rest. After the first start, T_base is turned to its
        copy nearest the last published rotation, so the published copy stays the same across a loss."""
        if self.s is not None:
            T_base = canon(T_base, self.s.R, self.G)
        P = np.diag(np.r_[[0.005 ** 2] * 3, [0.3 ** 2] * 3, [math.radians(5) ** 2] * 3, [3.0 ** 2] * 3])
        self.s = _State(t, T_base[:3, 3].astype(float).copy(), np.zeros(3), T_base[:3, :3].astype(float).copy(),
                        np.zeros(3), P, t)
        self.base, self.hist = self.s.copy(), []
        self.fail, self.last_gated, self.both_gated, self.miss = [0, 0], [None, None], 0, 0
        return self.pose()

    def pose(self) -> np.ndarray:
        """The filtered T_base_obj at time()."""
        return self.s.pose()

    def time(self) -> float:
        return self.s.t

    def last_accepted(self) -> float:
        return self.s.t_acc

    # ------------------------------------------------------------------ Kalman steps
    def _predict(self, s: _State, t: float) -> None:
        dt = t - s.t
        if dt <= 0.0:
            return
        if t - s.t_acc > self.idle_s:          # held: no motion, so the pose does not drift
            s.v[:] = 0.0
            s.w[:] = 0.0
        s.p = s.p + s.v * dt
        s.R = exp_so3(s.w * dt) @ s.R
        F = np.eye(12)
        F[0:3, 3:6] = _I3 * dt
        F[6:9, 9:12] = _I3 * dt
        a, b, c = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
        Q = np.zeros((12, 12))
        for (i, j), q in (((0, 3), self.q_acc), ((6, 9), self.q_ang)):
            Q[i:i + 3, i:i + 3] = _I3 * (a * q)
            Q[i:i + 3, j:j + 3] = Q[j:j + 3, i:i + 3] = _I3 * (b * q)
            Q[j:j + 3, j:j + 3] = _I3 * (c * q)
        s.P = F @ s.P @ F.T + Q
        s.t = t

    def _apply(self, s: _State, t: float, T: np.ndarray, q: float):
        """Predict s to t and update with T if it passes the gate. -> (accepted, canonical T, y mm, y deg)."""
        self._predict(s, t)
        Tc = canon(T, s.R, self.G)
        y = np.r_[Tc[:3, 3] - s.p, log_so3(Tc[:3, :3] @ s.R.T)]
        k = 1.0 / max(q, self.min_q)            # worse fit, more noise
        Rm = np.diag(np.r_[[k * self.sig_p ** 2] * 3, [k * self.sig_th ** 2] * 3])
        Pm = s.P[np.ix_([0, 1, 2, 6, 7, 8], [0, 1, 2, 6, 7, 8])]
        S = Pm + Rm
        yp, yth = float(np.linalg.norm(y[:3])), float(np.linalg.norm(y[3:]))
        thr_p = self.gate_p + 3.0 * math.sqrt(np.trace(S[:3, :3]) / 3.0)
        thr_th = min(self.gate_th + 3.0 * math.sqrt(np.trace(S[3:, 3:]) / 3.0), self.gate_th_max)
        if yp > thr_p or yth > thr_th:
            return False, Tc, 1000 * yp, math.degrees(yth)
        PHt = s.P[:, [0, 1, 2, 6, 7, 8]]
        K = PHt @ np.linalg.inv(S)
        dx = K @ y
        s.p = s.p + dx[0:3]
        s.v = s.v + dx[3:6]
        s.R = exp_so3(dx[6:9]) @ s.R
        s.w = s.w + dx[9:12]
        IKH = np.eye(12)
        IKH[:, [0, 1, 2, 6, 7, 8]] -= K
        s.P = IKH @ s.P @ IKH.T + K @ Rm @ K.T   # Joseph form
        s.t_acc = t
        return True, Tc, 1000 * yp, math.degrees(yth)

    # ------------------------------------------------------------------ measurements
    def add(self, cam: int, t: float, T_base: np.ndarray, fit: dict | None = None) -> dict:
        """One camera's pose at capture time t. -> {"accepted", "reason" (ok | fit | gate | old), "y_mm", "y_deg",
        "lost" (a camera to restart from pose(), or None), "reset" (bool), "both" (re-register)}."""
        ev = {"cam": cam, "accepted": False, "reason": "fit", "y_mm": None, "y_deg": None, "lost": None,
              "reset": False, "both": False}
        q = quality(fit)
        if fit is not None and not fit.get("ok", True):
            self.stats["fit"][cam] += 1
            return self._supervise(ev, t, None)
        if t < self.base.t:                       # older than the whole history
            self.stats["old"] += 1
            ev["reason"] = "old"
            return ev
        times = [h[0] for h in self.hist]
        k = bisect.bisect_right(times, t)
        if k < len(self.hist):                    # late: back to the state before it, re-apply what came after
            self.stats["late"] += 1
        s = (self.hist[k - 1][4] if k else self.base).copy()
        entry = [t, cam, T_base, q, None, False, None, None]
        self.hist.insert(k, entry)
        for h in self.hist[k:]:
            acc, Tc, y_mm, y_deg = self._apply(s, h[0], h[2], h[3])
            h[4], h[5], h[6], h[7] = s.copy(), acc, y_mm, y_deg
            if h is entry:
                Tc_new = Tc
        self.s = s
        while self.hist and self.hist[0][0] < self.s.t - self.window_s:
            self.base = self.hist.pop(0)[4]
        ev.update(accepted=entry[5], reason="ok" if entry[5] else "gate", y_mm=entry[6], y_deg=entry[7])
        self.stats["accepted" if entry[5] else "gated"][cam] += 1
        return self._supervise(ev, t, Tc_new)

    def _supervise(self, ev: dict, t: float, Tc: np.ndarray | None) -> dict:
        cam, other = ev["cam"], 1 - ev["cam"]
        if ev["accepted"]:
            self.fail[cam], self.miss, self.both_gated = 0, 0, 0
            self.last_acc[cam] = t
            self.last_gated[cam] = None
            return ev
        self.fail[cam] += 1
        self.miss += 1
        if ev["reason"] == "gate":
            self.last_gated[cam] = (t, Tc)
            g = self.last_gated[other]
            if (g is not None and abs(t - g[0]) <= self.idle_s and self.last_acc[other] < g[0]
                    and self._agree(Tc, g[1])):
                self.both_gated += 1
                if self.both_gated >= self.reset_n:   # both cameras agree, the filter does not: trust the cameras
                    self.s = None
                    self.reset(self._mean(Tc, g[1]), max(t, g[0]))
                    self.stats["reset"] += 1
                    ev["reset"] = True
                    return ev
        if self.fail[cam] >= self.lost_n and self.s.t - self.last_acc[other] <= self.idle_s:
            ev["lost"] = cam                          # the other camera is fine: restart this one from it
            self.fail[cam] = 0
            self.stats["lost"][cam] += 1
        if self.miss >= self.both_n:
            ev["both"] = True
        return ev

    def _agree(self, A: np.ndarray, B: np.ndarray) -> bool:
        B = canon(B, A[:3, :3], self.G)
        return (np.linalg.norm(A[:3, 3] - B[:3, 3]) <= self.gate_p
                and angle_deg(A[:3, :3], B[:3, :3]) <= math.degrees(self.gate_th))

    def _mean(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        B = canon(B, A[:3, :3], self.G)
        T = np.eye(4)
        T[:3, :3] = A[:3, :3] @ exp_so3(0.5 * log_so3(A[:3, :3].T @ B[:3, :3]))
        T[:3, 3] = 0.5 * (A[:3, 3] + B[:3, 3])
        return T

    def report(self) -> str:
        """One line of counts since the last report (then reset)."""
        s = self.stats
        msg = (f"accepted {s['accepted'][0]}/{s['accepted'][1]}, gated {s['gated'][0]}/{s['gated'][1]}, "
               f"fit failed {s['fit'][0]}/{s['fit'][1]} (first/second camera); late {s['late']}, too old {s['old']}; "
               f"lost {s['lost'][0]}/{s['lost'][1]}, filter resets {s['reset']}")
        self.stats = {"accepted": [0, 0], "gated": [0, 0], "fit": [0, 0], "late": 0, "old": 0, "lost": [0, 0],
                      "reset": 0}
        return msg


# ---------------------------------------------------------------------------------------------- self-test
def _selftest() -> None:
    """python -m deploy.perception.pose_filter: synthetic checks (no camera, no GPU)."""
    import time

    rng = np.random.default_rng(0)
    G = [np.diag(np.r_[d, 1.0]) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]   # a box's four copies

    def pose(p, R):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def truth(t, t_stop=math.inf):
        """Turning at 300 deg/s about a tilted axis and moving at 0.5 m/s, until t_stop."""
        ts = min(t, t_stop)
        axis = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
        return pose(np.array([0.5 * ts, 0.0, 0.4]), exp_so3(axis * math.radians(300) * ts))

    def measurements(T_end, t_stop=math.inf, noise=True, copies=True):
        """Both cameras at 60 Hz, 8 ms apart: (t, cam, T) with noise, each a random symmetric copy."""
        out = []
        for cam, t0 in ((0, 0.0), (1, 0.008)):
            for t in np.arange(t0, T_end, 1 / 60):
                T = truth(t, t_stop)
                if noise:
                    T = pose(T[:3, 3] + rng.normal(0, 0.002, 3), exp_so3(rng.normal(0, math.radians(1.5), 3)) @ T[:3, :3])
                if copies:
                    T = T @ G[rng.integers(4)]
                out.append((t, cam, T))
        return sorted(out, key=lambda m: m[0])

    def run(ms, **kw):
        f = TwoCamFilter(G, **kw)
        f.reset(truth(0.0), 0.0)
        pub, evs = [], []
        for t, cam, T in ms:
            evs.append(f.add(cam, t, T, {"ok": True, "quality": 1.0}))
            pub.append((f.time(), f.pose()))
        return f, pub, evs

    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    print(f"symmetry margin of the box group: {symmetry_margin_deg(G):.0f} deg")
    # 1. random symmetric copies, 300 deg/s: the published rotation follows the true copy, no jumps
    f, pub, evs = run(measurements(1.0)[1:])
    err = [angle_deg(T[:3, :3], truth(t)[:3, :3]) for t, T in pub]
    step = [angle_deg(a[1][:3, :3], b[1][:3, :3]) for a, b in zip(pub, pub[1:])]
    check("symmetric copies", max(err) < 10 and max(step) < 15,
          f"error to the true copy max {max(err):.1f} deg (median {np.median(err):.1f}), largest step {max(step):.1f} deg, "
          f"gated {sum(not e['accepted'] for e in evs)}")
    # 2. the second camera's poses arriving 30 ms late: same end state as in order
    ms = measurements(1.0)[1:]
    arrival = sorted(ms, key=lambda m: m[0] + (0.030 if m[1] == 1 else 0.0))
    f1, _, _ = run(ms)
    f2, _, e2 = run(arrival)
    dp = 1000 * np.linalg.norm(f1.pose()[:3, 3] - f2.pose()[:3, 3])
    check("late measurements", dp < 1e-6 and angle_deg(f1.pose()[:3, :3], f2.pose()[:3, :3]) < 1e-4,
          f"end pose difference {dp:.2g} mm, {sum(e['reason'] == 'old' for e in e2)} dropped as too old")
    # 3. one pose 50 mm off: gated
    ms = measurements(0.5)[1:]
    t, cam, T = ms[20]
    ms[20] = (t, cam, pose(T[:3, 3] + [0.05, 0.0, 0.0], T[:3, :3]))
    _, _, evs = run(ms)
    check("position outlier", evs[20]["reason"] == "gate" and all(e["accepted"] for k, e in enumerate(evs) if k != 20),
          f"outlier: {evs[20]['reason']} (y {evs[20]['y_mm']:.0f} mm)")
    # 4. a pose turned 90 deg about the long axis (not a symmetry): gated
    ms = measurements(0.5)[1:]
    t, cam, T = ms[20]
    ms[20] = (t, cam, T @ pose(np.zeros(3), exp_so3(np.array([0.0, 0.0, math.pi / 2]))))
    _, _, evs = run(ms)
    check("90 deg outlier", evs[20]["reason"] == "gate", f"outlier: {evs[20]['reason']} (y {evs[20]['y_deg']:.0f} deg)")
    # 5. turning at 300 deg/s, then stopping dead: followed within a few updates, nothing gated
    ms = measurements(1.0, t_stop=0.5, noise=False)[1:]   # no noise: the overshoot alone
    f, pub, evs = run(ms)
    after = [(t, angle_deg(T[:3, :3], truth(t, 0.5)[:3, :3]), 1000 * np.linalg.norm(T[:3, 3] - truth(t, 0.5)[:3, 3]))
             for t, T in pub if t >= 0.5]
    bad = [t for t, a, d in after if a >= 3 or d >= 3]
    settled = (max(bad) - 0.5) if bad else 0.0            # from here on within 3 deg / 3 mm
    peak = max(max(a for _, a, _ in after), 0.0)
    check("sudden stop", settled < 0.05 and not any(e["reset"] for e in evs) and all(e["accepted"] for e in evs),
          f"within 3 deg / 3 mm from {1000 * settled:.0f} ms after the stop on (largest error after it {peak:.1f} deg), "
          f"gated {sum(not e['accepted'] for e in evs)}, resets {sum(e['reset'] for e in evs)}")
    # 6. one camera fails the fit check: the other carries on, the failing one is reported lost
    ms = measurements(0.6)[1:]
    f = TwoCamFilter(G)
    f.reset(truth(0.0), 0.0)
    lost = []
    for t, cam, T in ms:
        e = f.add(cam, t, T, {"ok": cam == 0 or t < 0.2, "quality": 1.0})
        lost += [cam] if e["lost"] is not None else []
    err = angle_deg(f.pose()[:3, :3], truth(f.time())[:3, :3])
    check("one camera fails", lost and set(lost) == {1} and err < 10, f"lost reports {lost}, end error {err:.1f} deg")
    # cost
    ms = measurements(2.0)[1:]
    t0 = time.perf_counter()
    run(ms)
    us = 1e6 * (time.perf_counter() - t0) / len(ms)
    arrival = sorted(ms, key=lambda m: m[0] + (0.030 if m[1] == 1 else 0.0))
    t0 = time.perf_counter()
    run(arrival)
    us_late = 1e6 * (time.perf_counter() - t0) / len(ms)
    print(f"cost: {us:.0f} us per measurement in order, {us_late:.0f} us with the second camera 30 ms late")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _selftest()
