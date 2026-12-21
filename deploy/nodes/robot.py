"""The robot node: Flexiv Rizon 4s arm (aioflexiv) + a right or left Wuji Hand 2 (aiowuji). Usually started by
a task's run.py (deploy/utils/runner.py); deploy/simtoolreal/README.md has the details.

robot.arm   serial number | mujoco (aioflexiv's MuJoCo Rizon, same code path)
robot.hand  serial number | auto | dry_run (connected, never enabled) | fake (deploy/utils/fake_hand.py)
robot.mode  home        to home (spec default_q, the training start pose) along a planned path, then exit
            free_drive  arm movable by hand (kp 0, Flexiv compensates gravity), with a soft wall before
                        each joint limit (deploy/utils/free_drive.py); hand never enabled
            policy      the arm must be at home; the hand is brought home; then forward policy.py's
                        joint_target, with two safety checks (check_tracking, check_target_step)
            openloop    as policy, but the targets come from a sim rollout (openloop.path, made by
                        simtoolreal/checks/record_lift.py), sent one per policy step with no feedback; this node
                        then also publishes joint_target, goal_pose and sim_object_pose itself
            watch       read only, nothing enabled: the arm over a plain RDK connection (no Enable, no
                        mode switch), the hand connected but never enabled; publishes joint_state until
                        Ctrl-C. run.py runs this before 'go', so the viewer shows the robot (and
                        perception) first; then it ends this and starts the real mode

Every mode publishes joint_state at rate_hz, and ends (Ctrl-C, or the arm's torque loop stopped:
E-stop / enabling button / fault) by holding the measured pose and then stopping both: the hand goes
limp. The Flexiv E-stop stops only the arm; this node then stops the hand. Ctrl-C never moves the robot.

Going home (robot.mode=home; run.home_at_start; run.on_done=home): go_home plans the move around the table
(deploy/utils/home_plan.py, in its own process) and moves only if every pose on the way is clear. It
publishes the plan (home_plan, on the joint_state port: the viewer plays it on the green robot) and, with
robot.home_confirm, waits for run.py's 'go' (home_answer, on bus.control_port) before it moves. It follows
exactly the planned path, and holds (a safety trip) if the arm falls robot.home_max_tracking_deg behind it.

Gains: the arm runs aioflexiv's joint impedance, tau = kp (q* - q) - kd dq (Flexiv adds gravity),
with the sim's kp, kd (Nm/rad). The Wuji firmware takes A/rad: kp, kd = sim / (hand_kp/kd_scale x Kt),
Kt per joint from the aiowuji sysid (robot.hand_gains.<side>, or robot.hand_kt).

Side: the spec's hand joint names (r_* / l_*) say which hand the policy was trained for. Both hands
take the same 20 targets in the same order and sign (aiowuji thumb_S1 ... pinky_S4, + = flexion), so
the mapping stays positional; check_side refuses a hand whose firmware reports the other side.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import load_config, repo_path                                  # noqa: E402
from deploy.utils.fake_hand import FakeHand                                             # noqa: E402
from deploy.utils.free_drive import blend_gains, wall_gains                             # noqa: E402
from deploy.utils.home_plan import TimedPath, plan_in_subprocess, scene_from            # noqa: E402
from deploy.utils.link import age, open_publisher, open_subscriber, recv_latest, send   # noqa: E402
from deploy.utils.openloop import load_rollout                                          # noqa: E402
from deploy.utils.spec import load_spec                                                 # noqa: E402

MODES = ("policy", "home", "free_drive", "openloop")
WATCH = "watch"                           # run.py's before-'go' mode, not one to run by itself
AT_HOME_MODES = ("policy", "openloop")   # refuse to start with the arm away from home
ARM, HAND = slice(0, 7), slice(7, None)   # spec joint order: 7 arm joints, then 20 hand joints
ARM_STOPPED = "arm torque loop stopped (E-stop, enabling button or fault)"
HOME_REACHED = "home reached"
CONTROL_PORT = 5565                       # bus.control_port's default: run.py -> home_answer
PLAN_SEND_S = 0.5                         # home_plan is re-sent this often while it stands


# ---------------------------------------------------------------------------------- arm and hand

def open_arm(cfg, spec):
    from aioflexiv import FlexivController
    kwargs = {}
    if cfg.arm == "mujoco":
        kwargs = dict(mujoco_viewer=cfg.mujoco_viewer, mujoco_initial_qpos=spec["default_q"][ARM])
    return FlexivController(str(cfg.arm), **kwargs)


def set_arm_gains(arm, cfg, spec) -> None:
    """The sim's gains."""
    with arm.state_lock:
        arm.kp = spec["stiffness"][ARM] * cfg.arm_gain_scale
        arm.kd = spec["damping"][ARM] * cfg.arm_gain_scale


def open_hand(cfg, spec, never_enable: bool = False):
    """aiowuji WujiController, or a FakeHand. never_enable: connect but never enable (as dry_run)."""
    if cfg.hand == "fake":
        return FakeHand(spec["default_q"][HAND])
    from aiowuji import JOINT_NAMES, WujiController
    serial = cfg.hand_sn if cfg.hand == "dry_run" else (None if cfg.hand == "auto" else str(cfg.hand))
    effort = np.full(len(JOINT_NAMES), float(cfg.hand_effort_limit))
    for name, amps in (cfg.hand_effort_limit_joints or {}).items():
        if name not in JOINT_NAMES:
            raise SystemExit(f"[robot] robot.hand_effort_limit_joints: unknown joint {name!r}; one of {JOINT_NAMES}")
        effort[JOINT_NAMES.index(name)] = float(amps)
    kp_scale, kd_scale, hand_kt, where = hand_gains(cfg, spec_side(spec))
    if set(hand_kt) != set(JOINT_NAMES):
        raise SystemExit(f"[robot] {where}kt needs exactly the aiowuji joints {JOINT_NAMES}; got {sorted(hand_kt)}")
    kt = np.array([float(hand_kt[n]) for n in JOINT_NAMES])     # N m/A
    print(f"[robot] hand gains from {where.rstrip('.')}: kp_scale {kp_scale:g}, kd_scale {kd_scale:g}", flush=True)
    # Firmware joint feed-forward lives in the hand's RAM (it cannot be read back, and a sysid run
    # leaves it off until the hand is power-cycled), so set it on every start. None leaves it as is.
    feed_forward = cfg.get("hand_feed_forward", None)
    if feed_forward is not None and not isinstance(feed_forward, bool):
        raise SystemExit(f"[robot] robot.hand_feed_forward must be true, false or null; got {feed_forward!r}")
    return WujiController(serial, kp=spec["stiffness"][HAND] / (kp_scale * kt),
                          kd=spec["damping"][HAND] / (kd_scale * kt), effort_limit=effort,
                          feed_forward=feed_forward, dry_run=cfg.hand == "dry_run" or never_enable)


def hand_gains(cfg, side: str):
    """(kp_scale, kd_scale, {joint: Kt}, where) for this hand: robot.hand_gains.<side> when the config
    has per-side blocks, else the flat robot.hand_kp_scale / hand_kd_scale / hand_kt."""
    if cfg.get("hand_gains") is None:
        return (float(cfg.hand_kp_scale), float(cfg.hand_kd_scale), dict(cfg.hand_kt or {}),
                "robot.hand_")
    stale = [k for k in ("hand_kp_scale", "hand_kd_scale", "hand_kt") if cfg.get(k) is not None]
    if stale:  # an old override string; with per-side blocks it would be silently ignored
        raise SystemExit(f"[robot] robot.{stale[0]} is not used here: the gains are per side, "
                         f"robot.hand_gains.{side}.{{kp_scale,kd_scale,kt}}")
    if side not in cfg.hand_gains:
        raise SystemExit(f"[robot] robot.hand_gains has no {side!r} block")
    g = cfg.hand_gains[side]
    return float(g.kp_scale), float(g.kd_scale), dict(g.kt or {}), f"robot.hand_gains.{side}."


def spec_side(spec) -> str:
    """'right' or 'left', from the spec's first hand joint name (r_thumb_cmc_flex / l_thumb_cmc_flex)."""
    prefix = spec["joint_names"][HAND.start][:2]
    if prefix not in ("r_", "l_"):
        raise SystemExit(f"[robot] spec hand joint {spec['joint_names'][HAND.start]!r}: no r_ / l_ prefix")
    return "right" if prefix == "r_" else "left"


def check_side(rc, spec, hand) -> None:
    """Refuse a real hand whose firmware reports the other side than the spec's (and robot.side, if set).
    Call right after hand.start(), before any move."""
    want = spec_side(spec)
    if rc.get("side") not in (None, want):
        raise SystemExit(f"[robot] robot.side={rc.side} but the spec ({spec['urdf_path'].name}) is for the {want} hand")
    if isinstance(hand, FakeHand) or not rc.get("check_side", True):
        return
    got = str(hand.hand.handedness().get()).lower()
    side = "left" if "left" in got else "right" if "right" in got else None
    if side != want:
        raise SystemExit(f"[robot] hand {hand.hand.serial_number} reports side {got!r}, the policy is for the "
                         f"{want} hand (robot.check_side=false skips this check)")
    print(f"[robot] hand {hand.hand.serial_number}: {side} hand, matches the spec", flush=True)


def read_q(arm, hand) -> np.ndarray | None:
    """All 27 joint angles, or None once the arm's torque loop has stopped. Raises if the hand's stopped."""
    if not arm.running:
        return None
    if hand.error is not None:
        raise RuntimeError(f"hand stopped: {hand.error}")
    return np.r_[arm.state["qpos"], hand.state["qpos"]].astype(float)


def command(arm, hand, q: np.ndarray) -> None:
    """Joint targets (27) to the arm and the hand."""
    arm.set_now("q_desired", q[ARM])
    hand.set_now("q_desired", clip_hand(q[HAND]))


def hold(arm, hand) -> np.ndarray | None:
    """Targets = the measured pose: stay where it is. Returns that pose (None if the arm stopped)."""
    q = read_q(arm, hand)
    if q is not None:
        command(arm, hand, q)
    return q


def clip_hand(q: np.ndarray) -> np.ndarray:
    """The sim's thumb_cmc_abd lower limit is 0.03 deg past aiowuji's documented range, which it rejects."""
    from aiowuji import JOINT_LIMITS
    return np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


def hand_velocity(q: np.ndarray, t: float, memo: dict, window_s: float) -> np.ndarray:
    """PLACEHOLDER until measured on the hand. aiowuji: the SDK's qvel can read > 0.5 rad/s on a still
    joint, so (as the old deploy) use the backward difference of the position over >= window_s
    (one policy step), held between updates. memo keeps the reference point."""
    if "q" not in memo:
        memo.update(q=q, t=t, dq=np.zeros_like(q))
    elif t - memo["t"] >= window_s:
        memo.update(dq=(q - memo["q"]) / (t - memo["t"]), q=q, t=t)
    return memo["dq"]


class Ticker:
    """A fixed-rate loop inside the arm's event loop: `await ticker.wait()` once per iteration.

    aioflexiv's torque loop is a task in this same event loop. Each of its ticks blocks about 1 ms
    (read_once waits for the next 1 kHz robot state), and every asyncio timer wake-up costs 2-3 of
    those ticks, so asyncio.sleep(0.005) takes ~7.5 ms (joint_state ran at ~125 Hz, not 200).
    Instead, yield one arm tick at a time (sleep(0)) until the deadline; deadlines advance by
    exactly one period, so the average rate holds."""

    def __init__(self, rate_hz: float):
        self.period = 1.0 / rate_hz
        self.deadline = time.perf_counter() + self.period

    async def wait(self) -> None:
        while time.perf_counter() < self.deadline:
            await asyncio.sleep(0)
        self.deadline += self.period
        if time.perf_counter() > self.deadline:   # a whole period behind: don't try to catch up
            self.deadline = time.perf_counter() + self.period


async def publish_joint_state(cfg, spec, arm, hand, status: dict) -> None:
    """joint_state at rate_hz until cancelled or the arm stops. status["tripped"]: a safety trip's reason;
    status["ready"]: policy mode has brought the hand home and now forwards joint_target."""
    pub = open_publisher(cfg.bus.joint_state_port)
    memo, seq, ticker = {}, 0, Ticker(cfg.robot.rate_hz)
    plan_sent = 0.0
    try:
        while (q := read_q(arm, hand)) is not None:
            now = time.time()
            dq = np.r_[arm.state["qvel"], hand_velocity(q[HAND], now, memo, spec["policy_dt"])]
            send(pub, "joint_state", {"seq": seq, "t": now, "q": q, "dq": dq, "tripped": status.get("tripped"),
                                     "ready": bool(status.get("ready"))})
            seq += 1
            if status.get("home_plan") is not None and now - plan_sent >= PLAN_SEND_S:
                send(pub, "home_plan", {**status["home_plan"], "t": now})
                plan_sent = now
            await ticker.wait()
    finally:
        pub.close(linger=0)


# ------------------------------------------------------------------------------- home and safety

def home_errors(cfg, spec, q: np.ndarray, check_hand: bool) -> list[str]:
    """Joints further from home (spec default_q) than the tolerance, as "name 12.3 deg"."""
    err = np.degrees(np.abs(q - spec["default_q"]))
    tol = np.r_[np.full(7, cfg.home_tolerance_arm_deg), np.full(20, cfg.home_tolerance_hand_deg)]
    joints = range(27) if check_hand else range(7)
    return [f"{spec['joint_names'][i]} {err[i]:.1f} deg" for i in joints if err[i] > tol[i]]


def check_tracking(cfg, spec, commanded: np.ndarray, q: np.ndarray) -> str | None:
    """An arm joint too far from the target it is being sent (stuck, hit something, wrong gains)."""
    err = np.degrees(np.abs(commanded[ARM] - q[ARM]))
    i = int(np.argmax(err))
    if err[i] > cfg.max_arm_tracking_deg:
        return f"arm tracking: {spec['joint_names'][i]} {err[i]:.1f} deg from its target"
    return None


def check_target_step(cfg, spec, commanded: np.ndarray, new: np.ndarray) -> str | None:
    """A new target too far from the last one sent: more than training's action pipeline can move
    in one step, so a bug (policy restarted elsewhere, wrong joint order, ...). Checked before sending."""
    step = np.degrees(np.abs(new - commanded))
    limit = np.r_[np.full(7, cfg.max_target_step_arm_deg), np.full(20, cfg.max_target_step_hand_deg)]
    i = int(np.argmax(step / limit))
    if step[i] > limit[i]:
        return f"target jump: {spec['joint_names'][i]} {step[i]:.1f} deg in one step (limit {limit[i]:.0f})"
    return None


# ----------------------------------------------------------------------------------------- modes

def home_pose(spec) -> np.ndarray:
    """Where go_home goes: spec default_q (the hand's clipped to aiowuji's range)."""
    home = np.asarray(spec["default_q"], float).copy()
    home[HAND] = clip_hand(home[HAND])
    return home


async def wait_for_answer(cfg, plan_id: str, arm) -> str:
    """run.py's answer to home_plan plan_id: "go" | "no" | why there is none."""
    sub = open_subscriber(cfg.bus.host, int(cfg.bus.get("control_port", CONTROL_PORT)), "home_answer")
    try:
        while arm.running:
            if (m := recv_latest(sub)) is not None and m.get("id") == plan_id:
                return str(m.get("answer"))
            await asyncio.sleep(0.05)
        return ARM_STOPPED
    finally:
        sub.close(linger=0)


async def follow_path(cfg, spec, arm, hand, timed: TimedPath, status: dict) -> str:
    """Send the planned path's poses at rate_hz, exactly; a safety trip (hold) if the arm falls
    robot.home_max_tracking_deg behind (it hit something, or is held). Then settle at home."""
    rc = cfg.robot
    max_lag = float(rc.get("home_max_tracking_deg", rc.max_arm_tracking_deg))
    set_arm_gains(arm, rc, spec)
    ticker, t0 = Ticker(rc.rate_hz), time.perf_counter()
    target = timed.at(0.0)
    while True:
        q = read_q(arm, hand)
        if q is None:
            return ARM_STOPPED
        err = np.degrees(np.abs(target[ARM] - q[ARM]))
        if err.max() > max_lag:
            i = int(np.argmax(err))
            status["tripped"] = f"home move: {spec['joint_names'][i]} {err[i]:.1f} deg behind the path"
            hold(arm, hand)
            print(f"[robot] SAFETY TRIP: {status['tripped']}. Holding. Ctrl-C to end.", flush=True)
            return f"SAFETY TRIP ({status['tripped']}); holding"
        t = time.perf_counter() - t0
        target = timed.at(t)
        command(arm, hand, target)
        if t >= timed.duration:
            break
        await ticker.wait()
    t_end = time.perf_counter() + 3.0                 # settle
    while (q := read_q(arm, hand)) is not None:
        far = home_errors(rc, spec, q, check_hand=not hand.dry_run)
        if not far:
            return HOME_REACHED
        if time.perf_counter() > t_end:
            return f"home NOT reached: {', '.join(far)}"
        await ticker.wait()
    return ARM_STOPPED


async def go_home(cfg, spec, arm, hand, status: dict, hand_first: bool = False) -> str:
    """Home along a path planned around the table (deploy/utils/home_plan.py), or not at all.
    hand_first (after a policy run): the hand opens where it is, letting go of the object there, then the
    arm goes home; else the arm goes home, then the hand. The plan is published (home_plan) and, with
    robot.home_confirm, run.py's 'go' awaited before anything moves; meanwhile the robot holds."""
    rc = cfg.robot
    q = hold(arm, hand)
    if q is None:
        return ARM_STOPPED
    if not home_errors(rc, spec, q, check_hand=not hand.dry_run):
        return HOME_REACHED
    plan, plan_id, summary = await plan_home_move(cfg, spec, q, arm_limits(arm), hand.dry_run, hand_first, status)
    if plan is None:
        return summary
    print(f"[robot] home planned: {summary}", flush=True)
    try:
        if bool(rc.get("home_confirm", True)):
            print("[robot] home: holding until run.py says 'go' (the green robot in the viewer shows the path)",
                  flush=True)
            answer = await wait_for_answer(cfg, plan_id, arm)
            if answer != "go":
                print(f"[robot] home: not confirmed ({answer}); holding", flush=True)
                return f"home not confirmed ({answer}); holding"
        return await run_home_plan(cfg, spec, arm, hand, plan, status)
    finally:
        status["home_plan"] = None


def arm_limits(arm) -> tuple[np.ndarray, np.ndarray]:
    """The arm's own joint limits (q_min, q_max): from aioflexiv, or a read-only ArmReader."""
    if isinstance(arm, ArmReader):
        info = arm.robot.info()
        return np.asarray(info.q_min, float), np.asarray(info.q_max, float)
    return np.asarray(arm.robot.info["q_min"], float), np.asarray(arm.robot.info["q_max"], float)


async def plan_home_move(cfg, spec, q, limits, hand_dry_run: bool, hand_first: bool, status: dict):
    """Plan the move home from q and publish it (status["home_plan"], state waiting) for the viewer and
    run.py. Moves nothing and needs nothing enabled. Returns (plan, plan_id, summary), or (None, None,
    why) when no path was found (published as refused)."""
    rc = cfg.robot
    home = home_pose(spec)
    if hand_dry_run:
        home[HAND] = q[HAND]                          # the hand does not move: plan with it as it is
    lower = np.maximum(spec["joint_lower"][ARM], limits[0]) + np.radians(2.0)
    upper = np.minimum(spec["joint_upper"][ARM], limits[1]) - np.radians(2.0)
    print("[robot] home: planning the move around the table ...", flush=True)
    plan = await plan_in_subprocess({
        "spec_path": str(repo_path(cfg.spec_path)), "q": q.tolist(), "home": home.tolist(),
        "hand_first": hand_first, "scene": scene_from(rc, spec), "lower": lower.tolist(),
        "upper": upper.tolist(), "v_arm": float(rc.move_speed), "v_hand": float(rc.hand_move_speed),
        "budget_s": float(rc.get("home_plan_budget_s", 20.0)),
        "improve_s": float(rc.get("home_plan_improve_s", 8.0))})
    plan_id = f"{time.time():.3f}"
    if not plan["ok"]:
        status["home_plan"] = {"id": plan_id, "state": "refused", "why": plan["why"]}
        print(f"[robot] home NOT planned: {plan['why']}. Holding; move it by hand (robot.mode=free_drive) "
              "or clear the way, then try again.", flush=True)
        return None, None, f"home NOT planned ({plan['why']}); holding"
    summary = (f"{plan['why']}, {plan['duration_s']:.1f} s; "
               f"{'the hand lifts ' + format(100 * plan.get('lift_m', 0), '.0f') + ' cm straight up, opens, then the arm goes home' if hand_first else 'the arm first, then the hand'}; "
               + (f"never closer to the table / pad than where it starts ({100 * plan['start_clearance']:.1f} cm, "
                  f"{plan['start_link']})" if plan["min_clearance"] >= plan["start_clearance"] - 0.002 else
                  f"closest to the table / pad {100 * plan['min_clearance']:.1f} cm ({plan['min_link']}); "
                  f"it starts {100 * plan['start_clearance']:.1f} cm away"))
    status["home_plan"] = {"id": plan_id, "state": "waiting", "summary": summary,
                           **{k: plan[k] for k in ("waypoints", "duration_s", "preview_hz", "preview_q",
                                                   "preview_wrist", "scene", "min_clearance", "threshold",
                                                   "through")}}
    return plan, plan_id, summary


async def run_home_plan(cfg, spec, arm, hand, plan: dict, status: dict) -> str:
    """Move along a confirmed plan (arm and hand enabled), if the robot is still where it was planned from."""
    rc = cfg.robot
    q_now = read_q(arm, hand)
    if q_now is None:
        return ARM_STOPPED
    moved = np.degrees(np.abs(q_now - np.asarray(plan["waypoints"][0])))
    if moved[ARM].max() > 1.0 or (not hand.dry_run and moved[HAND].max() > 10.0):
        return "home NOT started: the robot moved since the plan was made; holding"
    if status.get("home_plan"):
        status["home_plan"]["state"] = "moving"
    print("[robot] home: moving", flush=True)
    timed = TimedPath([q_now] + plan["waypoints"][1:], float(rc.move_speed), float(rc.hand_move_speed),
                      plan.get("through", []))
    return await follow_path(cfg, spec, arm, hand, timed, status)


ESTOP_PRESSED = "the E-stop is pressed: release it (nothing was enabled, nothing moved)"


async def free_drive(cfg, spec, arm, hand) -> str:
    """Arm movable by hand until Ctrl-C; prints how far each arm joint is from home every second.
    Within free_drive_limit_margin_deg of a joint limit (the robot's or the spec's, whichever is
    tighter) a soft wall pushes back, so the joint stays out of Flexiv's own, abrupt, soft limit.
    The stiffness goes, and at the end comes back, over free_drive_ramp_s, not in one step."""
    rc, names = cfg.robot, spec["joint_names"]
    lower = np.maximum(spec["joint_lower"][ARM], arm.robot.info["q_min"])
    upper = np.minimum(spec["joint_upper"][ARM], arm.robot.info["q_max"])
    margin = np.radians(rc.free_drive_limit_margin_deg)
    kp_wall, kd_wall = spec["stiffness"][ARM] * rc.arm_gain_scale, spec["damping"][ARM] * rc.arm_gain_scale
    kd_free = spec["damping"][ARM] * rc.free_drive_kd_scale
    ticker, next_print = Ticker(rc.rate_hz), time.perf_counter()
    step = 1.0 / max(rc.free_drive_ramp_s * rc.rate_hz, 1.0)   # of `a` per tick; a: 1 holding, 0 free
    a, q_start = 1.0, np.asarray(arm.q_desired, float).copy()

    def apply(q, a, q_hold) -> np.ndarray:
        *free, depth = wall_gains(q, lower, upper, margin, kp_wall, kd_free, kd_wall)
        with arm.state_lock:
            arm.q_desired, arm.kp, arm.kd = blend_gains(a, (q_hold, kp_wall, kd_wall), free)
        return depth

    try:
        while (q := read_q(arm, hand)) is not None:
            a = max(a - step, 0.0)
            depth = apply(q[ARM], a, q_start)
            if time.perf_counter() >= next_print:
                next_print += 1.0
                err = np.degrees(q[ARM] - spec["default_q"][ARM])
                i = int(np.argmax(np.abs(err)))
                near = [f"{names[j]} ({100 * depth[j]:.0f}% into the wall)" for j in np.flatnonzero(depth)]
                print(f"[robot] free drive: arm to home, worst {names[i]} {err[i]:+.1f} deg; "
                      f"all {np.round(err, 1).tolist()}"
                      + (f"; NEAR A JOINT LIMIT, move back: {', '.join(near)}" if near else ""), flush=True)
            await ticker.wait()
        return ARM_STOPPED
    finally:
        try:                              # the stiffness comes back gradually; the target follows the arm,
            while a < 1.0 and (q := read_q(arm, hand)) is not None:   # so only the damping brakes it
                a = min(a + step, 1.0)
                apply(q[ARM], a, q[ARM])
                await ticker.wait()
        finally:
            hold(arm, hand)               # targets = here
            set_arm_gains(arm, rc, spec)


async def hand_to_home(rc, spec, arm, hand, mode: str) -> str | None:
    """The hand went limp when the last run stopped: bring it home. Returns why not, or None."""
    if hand.dry_run:
        return None
    print(f"[robot] {mode}: hand to home ...", flush=True)
    await hand.move(clip_hand(spec["default_q"][HAND]), max_velocity=rc.hand_move_speed)
    q = read_q(arm, hand)
    if q is None:
        return ARM_STOPPED
    if far := home_errors(rc, spec, q, check_hand=True):
        return f"hand did not reach home: {', '.join(far)}"
    return None


async def follow_policy(cfg, spec, arm, hand, status: dict) -> str:
    """Forward joint_target to the robot until Ctrl-C, with the two safety checks.
    No new target for target_timeout_s: hold. A safety trip: hold, ignore every later target."""
    rc = cfg.robot
    if (why := await hand_to_home(rc, spec, arm, hand, "policy")) is not None:
        return why

    sub = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "joint_target")
    # run.on_done=home: policy.py's policy_done (a normal end) -> go_home (planned, confirmed), then hold
    done_sub = (open_subscriber(cfg.bus.host, cfg.bus.policy_port, "policy_done")
                if str(cfg.get("run", {}).get("on_done", "hold")) == "home" else None)
    commanded = read_q(arm, hand)         # what the robot is being sent (at start: where it is)
    status["ready"] = True                # policy.py starts only now, from this pose (not mid hand-move)
    target, last_seq, following = None, None, False
    ticker = Ticker(rc.rate_hz)
    try:
        while (q := read_q(arm, hand)) is not None:
            if done_sub is not None and (done := recv_latest(done_sub)) is not None:
                if status.get("tripped"):
                    print(f"[robot] policy done ({done.get('reason')}), but tripped: holding, no home", flush=True)
                else:
                    print(f"[robot] policy done ({done.get('reason')}): run.on_done=home", flush=True)
                    why = await go_home(cfg, spec, arm, hand, status, hand_first=True)
                    print(f"[robot] {why}" + ("; holding home" if why == HOME_REACHED else "")
                          + ". Ctrl-C to end.", flush=True)
                    commanded = hold(arm, hand)
                done_sub.close(linger=0)
                done_sub, following = None, False
                sub.close(linger=0)
                sub = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "_none")   # follow nothing more
                target = None
            target = recv_latest(sub) or target
            fresh = target is not None and age(target) < rc.target_timeout_s
            if not status.get("tripped"):
                trip = check_tracking(rc, spec, commanded, q)
                if trip is None and fresh and target["seq"] != last_seq:
                    trip = check_target_step(rc, spec, commanded, target["targets"])
                    last_seq = target["seq"]
                if trip:
                    status["tripped"] = trip
                    print(f"[robot] SAFETY TRIP: {trip}. Holding; targets ignored. Ctrl-C to end.", flush=True)
                    commanded = hold(arm, hand)
                elif fresh:
                    if not following:
                        print("[robot] following joint_target", flush=True)
                        following = True
                    commanded = target["targets"]
                    command(arm, hand, commanded)
                elif following:           # targets stopped
                    print(f"[robot] no joint_target for {rc.target_timeout_s} s: holding", flush=True)
                    following = False
                    commanded = hold(arm, hand)
            await ticker.wait()
        return ARM_STOPPED
    finally:
        sub.close(linger=0)
        if done_sub is not None:
            done_sub.close(linger=0)


def send_openloop(pub, roll: dict, k: int, seq: int, targets: bool = True) -> None:
    """Step k of the rollout on the bus: its joint targets, the sim's goal, where the sim object was."""
    now = time.time()
    if targets:
        send(pub, "joint_target", {"seq": seq, "t": now, "targets": roll["targets"][k]})
    if roll.get("goals") is not None:   # a goal sequence (record_lift.py --goals train)
        pos, quat = roll["goals"][0][k], roll["goals"][1][k]
        index = int(np.count_nonzero(np.any(np.diff(roll["goals"][0][:k + 1], axis=0) != 0, axis=1)))
    else:
        pos, quat, index = roll["goal"][0], roll["goal"][1], 0
    send(pub, "goal_pose", {"seq": seq, "t": now, "pos": pos, "quat_wxyz": quat, "goal_index": index})
    send(pub, "sim_object_pose", {"seq": seq, "t": now, "pos": roll["object_pos"][k],
                                  "quat_wxyz": roll["object_quat"][k], "step": k})


async def play_openloop(cfg, spec, arm, hand, status: dict) -> str:
    """Send the rollout's joint targets, target k from k * dt after the start, with the two safety
    checks; after the last one, keep holding it (the object stays lifted) until Ctrl-C.
    A safety trip: hold the measured pose, send nothing more."""
    rc = cfg.robot
    roll = load_rollout(repo_path(cfg.openloop.path), spec)
    targets, dt, n = roll["targets"], roll["dt"], len(roll["targets"])
    pub = open_publisher(cfg.bus.policy_port)

    async def announce() -> None:   # the viewer shows where the object goes while the hand moves home
        seq = 0
        while True:
            send_openloop(pub, roll, 0, seq, targets=False)
            seq += 1
            await asyncio.sleep(0.1)

    announcer = asyncio.create_task(announce())
    try:
        why = await hand_to_home(rc, spec, arm, hand, "openloop")
        announcer.cancel()
        if why is not None:
            return why
        print(f"[robot] openloop: sending {n} targets ({n * dt:.1f} s) from {roll['path']}", flush=True)
        commanded = read_q(arm, hand)
        t0, sent, ended = time.perf_counter(), -1, False
        ticker = Ticker(rc.rate_hz)
        while (q := read_q(arm, hand)) is not None:
            tick = int((time.perf_counter() - t0) / dt)
            k = min(tick, n - 1)
            if not status.get("tripped"):
                trip = check_tracking(rc, spec, commanded, q)
                if trip is None and tick != sent:
                    trip = check_target_step(rc, spec, commanded, targets[k])
                if trip:
                    status["tripped"] = trip
                    print(f"[robot] SAFETY TRIP at {tick * dt:.2f} s: {trip}. Holding. Ctrl-C to end.", flush=True)
                    commanded = hold(arm, hand)
                elif tick != sent:
                    commanded = targets[k]
                    command(arm, hand, commanded)
                    send_openloop(pub, roll, k, tick)
                    sent = tick
                    if k == n - 1 and not ended:
                        ended = True
                        print("[robot] openloop: last target sent; holding it. Ctrl-C to end.", flush=True)
            await ticker.wait()
        return ARM_STOPPED
    finally:
        announcer.cancel()
        pub.close(linger=0)


# ----------------------------------------------------------------------------------------- watch

class ArmReader:
    """The arm, read only (robot.mode=watch): a plain flexivrdk.Robot, never enabled, no mode switch,
    as `python -m aioflexiv status` does. Only the parts read_q / publish_joint_state use."""

    def __init__(self, serial) -> None:
        import flexivrdk
        from aioflexiv.config import resolve_robot_sn
        self.robot = flexivrdk.Robot(resolve_robot_sn(str(serial)), [], False)
        self.running = True

    @property
    def state(self) -> dict:
        s = self.robot.states()
        return {"qpos": np.asarray(s.q, float), "qvel": np.asarray(s.dtheta, float)}   # as aioflexiv


async def watch(cfg, spec) -> None:
    """Publish joint_state from the read-only arm and the never-enabled hand until Ctrl-C."""
    rc = cfg.robot
    if rc.arm == "mujoco":
        raise SystemExit("[robot] robot.mode=watch needs the real arm")
    arm = ArmReader(rc.arm)
    hand = open_hand(rc, spec, never_enable=True)
    await hand.start()
    try:
        check_side(rc, spec, hand)
        q = read_q(arm, hand)
        far = home_errors(rc, spec, q, check_hand=not hand.dry_run)
        print(f"[robot] watch (nothing enabled); arm {rc.arm}, hand {rc.hand}; "
              f"{'at home' if not far else 'away from home: ' + ', '.join(far)}", flush=True)
        status: dict = {}
        publisher = asyncio.create_task(publish_joint_state(cfg, spec, arm, hand, status))
        which = rc.get("watch_plan_home")          # run.py: "arm" (policy / openloop) | "all" (home) | null
        if which:
            # the hand is checked only for robot.mode=home: policy and openloop bring it home themselves
            hand_dry = rc.hand in ("dry_run", "fake")
            away = home_errors(rc, spec, q, check_hand=which == "all" and not hand_dry)
            if not away:
                status["home_plan"] = {"id": "at_home", "state": "at_home"}
            else:
                status["home_plan"] = {"id": "planning", "state": "planning"}
                await plan_home_move(cfg, spec, q, arm_limits(arm), hand_dry, False, status)
        await publisher
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await hand.stop()
        del arm.robot                     # disconnects


# ------------------------------------------------------------------------------------------ main

def home_at_start(cfg) -> bool:
    """run.home_at_start: policy / openloop go home first instead of refusing to start away from it."""
    return bool(cfg.get("run", {}).get("home_at_start", False))


async def main() -> None:
    cfg = load_config()
    rc = cfg.robot
    if rc.mode not in (*MODES, WATCH):
        raise SystemExit(f"[robot] robot.mode={rc.mode}: {' | '.join(MODES)}")
    spec = load_spec(repo_path(cfg.spec_path))
    if rc.mode == WATCH:
        return await watch(cfg, spec)

    # robot.mode=home robot.home_plan_file=<json>: a path planned in watch (nothing enabled) and confirmed
    # with run.py's HOME-stage 'go': move along exactly that one (run_home_plan checks it still starts here)
    plan = None
    if rc.get("home_plan_file"):
        if rc.mode != "home":
            raise SystemExit("[robot] robot.home_plan_file needs robot.mode=home")
        plan = json.loads(Path(rc.home_plan_file).read_text())

    arm = open_arm(rc, spec)
    hand = open_hand(rc, spec, never_enable=rc.mode == "free_drive")
    try:
        await arm.start()                 # enables; holds where it is
    except RuntimeError as e:
        if "E-stop" in str(e):
            raise SystemExit(f"[robot] {ESTOP_PRESSED}") from None
        raise
    set_arm_gains(arm, rc, spec)
    try:
        await hand.start()
        check_side(rc, spec, hand)
    except BaseException:
        await hand.stop()
        await arm.stop()
        raise
    status = {}
    publisher = asyncio.create_task(publish_joint_state(cfg, spec, arm, hand, status))
    reason = "?"
    try:
        # policy and openloop check only the arm here: they bring the hand home themselves
        far = home_errors(rc, spec, read_q(arm, hand), check_hand=not hand.dry_run and rc.mode not in AT_HOME_MODES)
        print(f"[robot] mode {rc.mode}; arm {rc.arm}, hand {rc.hand}; "
              f"{'at home' if not far else 'away from home: ' + ', '.join(far)}. Ctrl-C stops.", flush=True)
        if plan is not None:              # confirmed in watch, before anything was enabled
            reason = await run_home_plan(cfg, spec, arm, hand, plan, status)
        if rc.mode in AT_HOME_MODES and far:
            if not home_at_start(cfg):
                raise SystemExit("[robot] not at home: run robot.mode=home (or free_drive) first")
            print("[robot] run.home_at_start: going home first", flush=True)
            why = await go_home(cfg, spec, arm, hand, status)
            if why != HOME_REACHED:
                raise SystemExit(f"[robot] {why}")
        if rc.mode == "home":
            if plan is None:
                reason = await go_home(cfg, spec, arm, hand, status)
        elif rc.mode == "free_drive":
            reason = await free_drive(cfg, spec, arm, hand)
        elif rc.mode == "openloop":
            reason = await play_openloop(cfg, spec, arm, hand, status)
        else:
            reason = await follow_policy(cfg, spec, arm, hand, status)
    except (KeyboardInterrupt, asyncio.CancelledError):
        reason = "Ctrl-C"
    finally:
        publisher.cancel()
        try:
            hold(arm, hand)
        except RuntimeError:              # the hand already stopped
            pass
        await hand.stop()                 # disables it: the fingers go limp
        await arm.stop()
        print(f"[robot] stopped: {reason}", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
