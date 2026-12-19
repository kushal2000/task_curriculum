"""Before 'go': the planned home move, played on a loop by the viewer's green target robot (joint_target).

runner.py's confirm() starts it while it waits for 'go' when the arm will go home: robot.mode=home, or
policy / openloop with run.home_at_start and the arm away from home. Nothing is enabled meanwhile, and no
policy.py runs, so joint_target is free; the recorder starts only after 'go', so nothing here is recorded.

The plan is go_home's (robot.py): the arm in a Ruckig joint-space line at robot.move_speed (acceleration 2x,
jerk 10x, as go_home passes to aioflexiv's move), then the hand at robot.hand_move_speed (aiowuji move's
default acceleration and jerk). Each loop replans from the newest joint_state. The real move replans from
where the arm is at 'go', so it is this one unless the arm was moved in between.
"""

from __future__ import annotations

import threading
import time

import numpy as np
from ruckig import InputParameter, Result, Ruckig, Trajectory

from deploy.nodes.robot import ARM, HAND, clip_hand
from .link import open_publisher, open_subscriber, recv_latest, send

RATE_HZ = 30.0          # preview frames per second
HOLD_START_S = 1.0      # each loop: this long at the start pose ...
HOLD_END_S = 1.5        # ... and this long at home
ARM_ALREADY_THERE_DEG = 0.2   # go_home skips the arm move within this


def _plan(q0: np.ndarray, q1: np.ndarray, v: float, a: float, j: float) -> Trajectory:
    n = len(q0)
    inp = InputParameter(n)
    inp.current_position, inp.target_position = q0.tolist(), q1.tolist()
    inp.max_velocity, inp.max_acceleration, inp.max_jerk = [v] * n, [a] * n, [j] * n
    traj = Trajectory(n)
    if Ruckig(n).calculate(inp, traj) not in (Result.Working, Result.Finished):
        raise RuntimeError("ruckig could not plan the home move")
    return traj


class HomePlan:
    """go_home's move from q (27, spec order): the arm, then the hand. pose(t) for t in [0, duration]."""

    def __init__(self, rc, spec, q: np.ndarray):
        self.q0 = np.asarray(q, float)
        self.home = np.r_[spec["default_q"][ARM], clip_hand(spec["default_q"][HAND])]
        v = float(rc.move_speed)
        arm_far = np.degrees(np.abs(self.q0[ARM] - self.home[ARM])).max() >= ARM_ALREADY_THERE_DEG
        self.arm = _plan(self.q0[ARM], self.home[ARM], v, 2.0 * v, 10.0 * v) if arm_far else None
        self.hand = _plan(self.q0[HAND], self.home[HAND], float(rc.hand_move_speed), 4.0, 40.0)
        self.t_arm = self.arm.duration if self.arm is not None else 0.0
        self.duration = self.t_arm + self.hand.duration

    def pose(self, t: float) -> np.ndarray:
        if t < self.t_arm:
            return np.r_[self.arm.at_time(t)[0], self.q0[HAND]]
        return np.r_[self.home[ARM], self.hand.at_time(min(t - self.t_arm, self.hand.duration))[0]]

    def summary(self, spec) -> str:
        names = spec["joint_names"]
        d = np.degrees(np.abs(self.home[ARM] - self.q0[ARM]))
        i = int(np.argmax(d))
        arm = (f"arm {self.t_arm:.1f} s (largest {names[i]} {d[i]:.1f} deg)" if self.arm is not None
               else "arm already home")
        return f"{arm}, then hand {self.hand.duration:.1f} s"


class HomePreview:
    """Plays HomePlan on joint_target in a thread until stop(). Its own sockets (zmq's are per thread)."""

    def __init__(self, cfg, spec):
        self.cfg, self.spec = cfg, spec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="home-preview", daemon=True)

    def start(self) -> "HomePreview":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        bus = self.cfg.bus
        pub = open_publisher(bus.policy_port)
        sub = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
        seq, q = 0, None
        try:
            while not self._stop.is_set():
                if (m := recv_latest(sub)) is not None:
                    q = np.asarray(m["q"], float)
                if q is None:
                    self._stop.wait(0.05)
                    continue
                plan = HomePlan(self.cfg.robot, self.spec, q)
                t0 = time.time()
                while not self._stop.is_set():
                    t = time.time() - t0 - HOLD_START_S
                    if t > plan.duration + HOLD_END_S:
                        break
                    send(pub, "joint_target", {"seq": seq, "t": time.time(),
                                               "targets": plan.pose(min(max(t, 0.0), plan.duration))})
                    seq += 1
                    self._stop.wait(1.0 / RATE_HZ)
        finally:
            sub.close(linger=0)
            pub.close(linger=0)
