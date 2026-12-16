"""The robot node: Flexiv Rizon 4s arm (aioflexiv) + right Wuji Hand 2 (aiowuji). Usually started by
a task's run.py (deploy/utils/runner.py); deploy/simtoolreal/README.md has the details.

robot.arm   serial number | mujoco (aioflexiv's MuJoCo Rizon, same code path)
robot.hand  serial number | auto | dry_run (connected, never enabled) | fake (deploy/utils/fake_hand.py)
robot.mode  home        arm, then hand, to home (spec default_q, the training start pose), then exit
            free_drive  arm movable by hand (kp 0, Flexiv compensates gravity), with a soft wall before
                        each joint limit (deploy/utils/free_drive.py); hand never enabled
            policy      the arm must be at home; the hand is brought home; then forward policy.py's
                        joint_target, with three safety checks (check_tracking, check_target_step,
                        check_workspace: the config's `workspace`, deploy/utils/workspace.py)
            openloop    as policy, but the targets come from a sim rollout (openloop.path, made by
                        simtoolreal/checks/record_lift.py), sent one per policy step with no feedback; this node
                        then also publishes joint_target, goal_pose and sim_object_pose itself
            watch       read only, nothing enabled: the arm over a plain RDK connection (no Enable, no
                        mode switch), the hand connected but never enabled; publishes joint_state until
                        Ctrl-C. run.py runs this before 'go', so the viewer shows the robot (and
                        perception) first; then it ends this and starts the real mode

Every mode publishes joint_state at rate_hz, and ends (Ctrl-C, or the arm's torque loop stopped:
E-stop / enabling button / fault) by holding the measured pose and then stopping both: the hand goes
limp. The Flexiv E-stop stops only the arm; this node then stops the hand.

Gains: the arm runs aioflexiv's joint impedance, tau = kp (q* - q) - kd dq (Flexiv adds gravity),
with the sim's kp, kd (Nm/rad). The Wuji firmware takes A/rad: kp, kd = sim / (hand_kp/kd_scale x Kt),
Kt per joint from the aiowuji sysid (robot.hand_kt).
"""

import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import load_config, repo_path                                  # noqa: E402
from deploy.utils.fake_hand import FakeHand                                             # noqa: E402
from deploy.utils.free_drive import blend_gains, wall_gains                             # noqa: E402
from deploy.utils.link import age, open_publisher, open_subscriber, recv_latest, send   # noqa: E402
from deploy.utils.openloop import load_rollout                                          # noqa: E402
from deploy.utils.spec import load_spec                                                 # noqa: E402
from deploy.utils.workspace import Workspace                                            # noqa: E402

MODES = ("policy", "home", "free_drive", "openloop")
WATCH = "watch"                           # run.py's before-'go' mode, not one to run by itself
AT_HOME_MODES = ("policy", "openloop")   # refuse to start with the arm away from home
ARM, HAND = slice(0, 7), slice(7, None)   # spec joint order: 7 arm joints, then 20 hand joints
ARM_STOPPED = "arm torque loop stopped (E-stop, enabling button or fault)"
SIM_ARMS = ("mujoco", "sim")             # robot.arm values that are not the real arm


# ---------------------------------------------------------------------------------- arm and hand

def open_arm(cfg, spec):
    """aioflexiv FlexivController: the real arm, aioflexiv's MuJoCo arm (mujoco: no hand on it), or the
    arm of the arm + hand world (sim: deploy/sim/robot_sim.py)."""
    if cfg.arm == "none":                 # deploy/basic_control.py only: no arm connected
        from deploy.utils.absent_arm import AbsentArm
        lo, hi = spec["joint_lower"][ARM], spec["joint_upper"][ARM]
        return AbsentArm(spec["default_q"][ARM], lo, hi)
    if cfg.arm == "sim":
        if cfg.hand != "sim":
            raise SystemExit("[robot] robot.arm=sim needs robot.hand=sim (the hand is part of its world)")
        from deploy.sim.robot_sim import open_sim_arm
        return open_sim_arm(cfg, cfg.sim.table, spec)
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
    """aiowuji WujiController (the real hand, or sim: the hand of the arm + hand world), or a FakeHand.
    never_enable: connect but never enable (as dry_run)."""
    if cfg.hand in ("fake", "none"):      # none (deploy/basic_control.py): no hand connected
        return FakeHand(spec["default_q"][HAND], absent=cfg.hand == "none")
    if cfg.hand == "sim" and cfg.arm != "sim":
        raise SystemExit("[robot] robot.hand=sim needs robot.arm=sim (the hand is part of its world)")
    from aiowuji import JOINT_NAMES, WujiController
    serial = cfg.hand_sn if cfg.hand == "dry_run" else (None if cfg.hand == "auto" else str(cfg.hand))
    effort = np.full(len(JOINT_NAMES), float(cfg.hand_effort_limit))
    for name, amps in (cfg.hand_effort_limit_joints or {}).items():
        if name not in JOINT_NAMES:
            raise SystemExit(f"[robot] robot.hand_effort_limit_joints: unknown joint {name!r}; one of {JOINT_NAMES}")
        effort[JOINT_NAMES.index(name)] = float(amps)
    hand_kt = dict(cfg.hand_kt or {})
    if set(hand_kt) != set(JOINT_NAMES):
        raise SystemExit(f"[robot] robot.hand_kt needs exactly the aiowuji joints {JOINT_NAMES}; got {sorted(hand_kt)}")
    kt = np.array([float(hand_kt[n]) for n in JOINT_NAMES])     # N m/A
    kp, kd = spec["stiffness"][HAND] / (cfg.hand_kp_scale * kt), spec["damping"][HAND] / (cfg.hand_kd_scale * kt)
    dry_run = cfg.hand == "dry_run" or never_enable
    if cfg.hand == "sim":
        from deploy.sim.robot_sim import open_sim_hand
        return open_sim_hand(cfg, cfg.sim.table, spec, kp, kd, effort, dry_run)
    return WujiController(serial, kp=kp, kd=kd, effort_limit=effort, dry_run=dry_run)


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


async def shut_down(arm, hand, tag: str) -> None:
    """Hold, disable the hand, stop the arm. The arm is held and stopped even if the hand has failed
    (e.g. its link dropped: its stop then raises, unable to confirm the disable)."""
    try:
        hold(arm, hand)
    except RuntimeError:                  # the hand stopped: hold the arm alone
        if arm.running:
            arm.set_now("q_desired", np.asarray(arm.state["qpos"], float))
    try:
        await hand.stop()                 # disables it: the fingers go limp
    except Exception as error:
        print(f"[{tag}] hand stop failed: {error}", flush=True)
    finally:
        await arm.stop()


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
    memo, seq, last_ep, ticker = {}, 0, status.get("episode", 0), Ticker(cfg.robot.rate_hz)
    try:
        while (q := read_q(arm, hand)) is not None:
            ep = status.get("episode", 0)
            if ep != last_ep:
                memo.clear()              # instant sim reset jumped q: don't spike finite-diff hand velocity
                last_ep = ep
            now = time.time()
            dq = np.r_[arm.state["qvel"], hand_velocity(q[HAND], now, memo, spec["policy_dt"])]
            send(pub, "joint_state", {"seq": seq, "t": now, "q": q, "dq": dq, "tripped": status.get("tripped"),
                                     "ready": bool(status.get("ready")), "episode": ep})
            seq += 1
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


def check_workspace(ws, target: np.ndarray, q: np.ndarray) -> str | None:
    """A new target (the hand may press below the table top) and the measured pose then, inside the
    workspace: the hand over the table, nothing below its top. Checked before sending, at policy rate."""
    if ws is None:
        return None
    if (why := ws.check(target, press=True)[1]) is not None:
        return f"workspace, target: {why}"
    if (why := ws.check(q)[1]) is not None:
        return f"workspace, measured: {why}"
    return None


def open_workspace(cfg, spec):
    """The config's workspace, or None (and say so) if it has none."""
    if "workspace" not in cfg:
        print(f"[robot] {cfg.config} has no `workspace`: NO workspace check", flush=True)
        return None
    return Workspace(spec, cfg.workspace)


# ----------------------------------------------------------------------------------------- modes

async def go_home(cfg, spec, arm, hand, hand_first: bool = False) -> str:
    """Arm first, then the hand (opens, lets go), jerk-limited; the arm in a straight joint-space line.
    hand_first (run.on_done=home, after a policy run): the hand opens where it is first, letting go of the
    object there, then the arm goes home empty."""
    rc, home = cfg.robot, spec["default_q"]
    v = rc.move_speed
    if hand_first and not hand.dry_run:
        print("[robot] home: hand (lets go here) ...", flush=True)
        await hand.move(clip_hand(home[HAND]), max_velocity=rc.hand_move_speed)
    q_now = read_q(arm, hand)
    if q_now is not None and np.degrees(np.abs(q_now[ARM] - home[ARM])).max() < 0.2:
        print("[robot] home: arm already there", flush=True)   # ruckig rejects a zero-length move
    else:
        print("[robot] home: arm ...", flush=True)
        await arm.move(home[ARM], max_velocity=v, max_acceleration=2.0 * v, max_jerk=10.0 * v)
    set_arm_gains(arm, rc, spec)          # move() keeps the gains, but make sure
    if not hand_first and not hand.dry_run:
        print("[robot] home: hand ...", flush=True)
        await hand.move(clip_hand(home[HAND]), max_velocity=rc.hand_move_speed)
    q = read_q(arm, hand)
    if q is None:
        return ARM_STOPPED
    far = home_errors(rc, spec, q, check_hand=not hand.dry_run)
    return f"home NOT reached: {', '.join(far)}" if far else "home reached"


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


def sim_hand_home(rc, spec) -> np.ndarray:
    """The hand's home in the sim: spec default_q, plus robot.sim.hand_home_offset_deg (20, spec hand order) if set:
    where the real hand settles short of home (its springs and joint friction against the PD), so the policy
    starts from the hand pose it starts from on the real robot. The real robot: default_q."""
    q = np.asarray(spec["default_q"][HAND], float)
    off = rc.sim.get("hand_home_offset_deg") if rc.arm == "sim" and "sim" in rc else None
    return clip_hand(q + np.radians(np.asarray(off, float)) if off is not None else q)


async def hand_to_home(rc, spec, arm, hand, mode: str) -> str | None:
    """The hand went limp when the last run stopped: bring it home. Returns why not, or None."""
    if hand.dry_run:
        return None
    print(f"[robot] {mode}: hand to home ...", flush=True)
    await hand.move(sim_hand_home(rc, spec), max_velocity=rc.hand_move_speed)
    q = read_q(arm, hand)
    if q is None:
        return ARM_STOPPED
    if far := home_errors(rc, spec, q, check_hand=True):
        return f"hand did not reach home: {', '.join(far)}"
    return None


async def sim_reset(cfg, spec, arm, hand, world, status: dict, episode: int, pose=None) -> np.ndarray:
    """Instant sim reset (no trajectory playback): teleports arm, hand and sheet to home / `pose`,
    clears any safety trip, waits a couple ms for controller states to refresh, and holds home."""
    rc, home = cfg.robot, spec["default_q"]
    q_home_hand = clip_hand(home[HAND])
    status["ready"] = False
    set_arm_gains(arm, rc, spec)
    command(arm, hand, np.r_[home[ARM], q_home_hand])
    pose = world.reset_all(home[ARM], q_home_hand, episode, pose=pose)
    # wait briefly until FlexivController and WujiController have read the teleported home state
    for _ in range(100):
        await asyncio.sleep(0.002)
        q = read_q(arm, hand)
        if q is not None and not home_errors(rc, spec, q, check_hand=True):
            break
    status.pop("tripped", None)
    status["episode"], status["ready"] = episode, True
    print(f"[robot] sim instant reset: the sheet at x {pose[0]:+.3f}, y {pose[1]:+.3f}, fold direction "
          f"{pose[2]:+.0f} deg; episode {episode} ready", flush=True)
    return hold(arm, hand)


async def sim_reset_scene(cfg, spec, arm, hand, world, status: dict, object_pose) -> np.ndarray:
    """The viewer's Reset scene (sim with robot.sim.object): arm and hand home and the object at object_pose
    ([x, y, z, qw, qx, qy, qz], base frame), instantly, as sim_reset; then a new episode number in
    joint_state, which tells policy.py to start over (memory cleared, goal 0)."""
    rc, home = cfg.robot, spec["default_q"]
    q_home_hand = sim_hand_home(rc, spec)
    episode = int(status.get("episode", 0)) + 1
    status["ready"] = False
    set_arm_gains(arm, rc, spec)
    command(arm, hand, np.r_[home[ARM], q_home_hand])
    world.reset_all(home[ARM], q_home_hand, episode, pose=(0.0, 0.0, 0.0))   # no sheet: the pose is unused
    world.reset_object(object_pose)
    for _ in range(100):
        await asyncio.sleep(0.002)
        q = read_q(arm, hand)
        if q is not None and not home_errors(rc, spec, q, check_hand=True):
            break
    status.pop("tripped", None)
    status["episode"], status["ready"] = episode, True
    p = np.asarray(object_pose, float)
    print(f"[robot] sim scene reset: robot home, object at x {p[0]:+.3f} y {p[1]:+.3f} z {p[2]:.3f}; "
          f"episode {episode}", flush=True)
    return hold(arm, hand)


async def follow_policy(cfg, spec, arm, hand, status: dict, ws) -> str:
    """Forward joint_target to the robot until Ctrl-C, with the three safety checks.
    No new target for target_timeout_s: hold. A safety trip: hold, ignore every later target.
    In the sim with a sheet, a sim_reset from policy.py starts its next episode (sim_reset())."""
    rc = cfg.robot
    if (why := await hand_to_home(rc, spec, arm, hand, "policy")) is not None:
        return why

    world, resets, controls = None, None, None
    sim_object = rc.arm == "sim" and rc.sim.get("object") is not None and bool(rc.sim.object.get("enabled", False))
    if rc.arm == "sim" and (rc.sim.sheet.enabled or sim_object):
        from deploy.sim import robot_sim
        world = robot_sim._WORLD
        if rc.sim.sheet.enabled:
            resets = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "sim_reset")
        if rc.sim.get("control_port"):
            controls = open_subscriber(cfg.bus.host, int(rc.sim.control_port), "sim_control", latest_only=False)
    sub = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "joint_target")
    # run.on_done=home: policy.py's policy_done (a normal end) -> the hand lets go, the arm goes home, then hold
    on_done = str(cfg.get("run", {}).get("on_done", "hold")) if rc.arm != "sim" else "hold"
    done_sub = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "policy_done") if on_done == "home" else None
    commanded = read_q(arm, hand)         # what the robot is being sent (at start: where it is)
    status["ready"] = True                # policy.py starts only now, from this pose (not mid hand-move)
    target, last_seq, following = None, None, False
    target_timeout = max(0.5, float(rc.target_timeout_s)) if rc.arm == "sim" else float(rc.target_timeout_s)
    ticker = Ticker(rc.rate_hz)
    try:
        while (q := read_q(arm, hand)) is not None:
            while controls is not None and (ctrl := recv_latest(controls)) is not None:
                if ctrl.get("action") == "physics":
                    world.set_scene_params(ctrl)
                elif ctrl.get("action") == "object_reset":         # viewer's Sim eraser panel
                    world.reset_object(ctrl["pose"])
                elif ctrl.get("action") == "scene_reset":
                    commanded = await sim_reset_scene(cfg, spec, arm, hand, world, status, ctrl["pose"])
                    target, last_seq, following = None, None, False
                    recv_latest(sub)          # drop the last episode's last target
                elif ctrl.get("action") == "object_physics":
                    world.set_object_params(ctrl.get("friction"), ctrl.get("fingertip_friction"), ctrl.get("mass"))
            reset = recv_latest(resets) if resets is not None else None
            if reset is not None and reset["episode"] != status.get("episode", 0):
                commanded = await sim_reset(cfg, spec, arm, hand, world, status, int(reset["episode"]),
                                            pose=reset.get("pose"))
                target, last_seq, following = None, None, False
                recv_latest(sub)          # drop the last episode's last target
                continue
            if done_sub is not None and (done := recv_latest(done_sub)) is not None:
                if status.get("tripped"):
                    print(f"[robot] policy done ({done.get('reason')}), but tripped: holding, no home", flush=True)
                else:
                    print(f"[robot] policy done ({done.get('reason')}): run.on_done=home", flush=True)
                    print(f"[robot] {await go_home(cfg, spec, arm, hand, hand_first=True)}; holding home. Ctrl-C to end.",
                          flush=True)
                    commanded = hold(arm, hand)
                done_sub.close(linger=0)
                done_sub, following = None, False
                sub.close(linger=0)
                sub = open_subscriber(cfg.bus.host, cfg.bus.policy_port, "_none")   # follow nothing more
                target = None
            target = recv_latest(sub) or target
            fresh = target is not None and age(target) < target_timeout
            if not status.get("tripped"):
                trip = check_tracking(rc, spec, commanded, q)
                if trip is None and fresh and target["seq"] != last_seq:
                    # In sim, ZMQ CONFLATE can merge 2-5 policy ticks during a busy physics step; scale per-step limit
                    n_steps = (min(max(1, int(target["seq"]) - int(last_seq)), 6)
                               if (rc.arm == "sim" and last_seq is not None) else 1)
                    step_err = check_target_step(rc, spec, commanded, target["targets"])
                    if step_err is not None and n_steps > 1:
                        # check per-tick rate instead of rejecting coalesced sim packets
                        step = np.degrees(np.abs(target["targets"] - commanded)) / n_steps
                        lim = np.r_[np.full(7, rc.max_target_step_arm_deg), np.full(20, rc.max_target_step_hand_deg)]
                        if (step <= lim).all():
                            step_err = None
                    trip = step_err or check_workspace(ws, target["targets"], q)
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
        if resets is not None:
            resets.close(linger=0)
        if controls is not None:
            controls.close(linger=0)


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


async def play_openloop(cfg, spec, arm, hand, status: dict, ws) -> str:
    """Send the rollout's joint targets, target k from k * dt after the start, with the three safety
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
                    trip = check_target_step(rc, spec, commanded, targets[k]) or check_workspace(ws, targets[k], q)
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
    if rc.arm in SIM_ARMS:
        raise SystemExit("[robot] robot.mode=watch needs the real arm")
    arm = ArmReader(rc.arm)
    hand = open_hand(rc, spec, never_enable=True)
    await hand.start()
    try:
        far = home_errors(rc, spec, read_q(arm, hand), check_hand=not hand.dry_run)
        print(f"[robot] watch (nothing enabled); arm {rc.arm}, hand {rc.hand}; "
              f"{'at home' if not far else 'away from home: ' + ', '.join(far)}", flush=True)
        await publish_joint_state(cfg, spec, arm, hand, {})
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        try:
            await hand.stop()
        finally:
            del arm.robot                 # disconnects


# ------------------------------------------------------------------------------------------ main

def home_at_start(cfg) -> bool:
    """run.home_at_start (real robot): policy / openloop go home first instead of refusing to start away from it."""
    return cfg.robot.arm != "sim" and bool(cfg.get("run", {}).get("home_at_start", False))


def on_interrupt(cfg) -> str:
    """run.on_interrupt (real robot): hold (Ctrl-C stops where it is) | home (lets go, the arm home, then stops)."""
    return str(cfg.get("run", {}).get("on_interrupt", "hold")) if cfg.robot.arm != "sim" else "hold"


async def main() -> None:
    cfg = load_config()
    rc = cfg.robot
    if rc.mode not in (*MODES, WATCH):
        raise SystemExit(f"[robot] robot.mode={rc.mode}: {' | '.join(MODES)}")
    spec = load_spec(repo_path(cfg.spec_path))
    if rc.mode == WATCH:
        return await watch(cfg, spec)

    ws = open_workspace(cfg, spec) if rc.mode in AT_HOME_MODES else None   # before the arm's loop: ~1 s
    if "none" in (rc.arm, rc.hand):
        raise SystemExit("[robot] robot.arm/hand=none is for deploy/basic_control.py; robot.py needs both")
    arm = open_arm(rc, spec)
    hand = open_hand(rc, spec, never_enable=rc.mode == "free_drive")
    await arm.start()                     # holds where it is
    set_arm_gains(arm, rc, spec)
    await hand.start()
    status = {}
    publisher = asyncio.create_task(publish_joint_state(cfg, spec, arm, hand, status))
    reason = "?"
    try:
        # policy and openloop check only the arm here: they bring the hand home themselves
        far = home_errors(rc, spec, read_q(arm, hand), check_hand=not hand.dry_run and rc.mode not in AT_HOME_MODES)
        print(f"[robot] mode {rc.mode}; arm {rc.arm}, hand {rc.hand}; "
              f"{'at home' if not far else 'away from home: ' + ', '.join(far)}. Ctrl-C stops.", flush=True)
        if rc.mode in AT_HOME_MODES and far:
            if not home_at_start(cfg):
                raise SystemExit("[robot] not at home: run robot.mode=home (or free_drive) first")
            print(f"[robot] run.home_at_start: going home first", flush=True)
            why = await go_home(cfg, spec, arm, hand)
            if why != "home reached":
                raise SystemExit(f"[robot] {why}")
        if rc.mode == "home":
            reason = await go_home(cfg, spec, arm, hand)
        elif rc.mode == "free_drive":
            reason = await free_drive(cfg, spec, arm, hand)
        elif rc.mode == "openloop":
            reason = await play_openloop(cfg, spec, arm, hand, status, ws)
        else:
            reason = await follow_policy(cfg, spec, arm, hand, status, ws)
    except (KeyboardInterrupt, asyncio.CancelledError):
        reason = "Ctrl-C"
        if rc.mode in AT_HOME_MODES and on_interrupt(cfg) == "home" and arm.running:
            # run.on_interrupt=home: let go where it is, then the arm home, before stopping (run.py waits for it)
            task = asyncio.current_task()
            while task is not None and task.uncancel() > 0:   # the Ctrl-C was taken: let the home move's awaits run
                pass
            try:
                print("[robot] Ctrl-C: run.on_interrupt=home", flush=True)
                reason = f"Ctrl-C; {await go_home(cfg, spec, arm, hand, hand_first=True)}"
            except (KeyboardInterrupt, asyncio.CancelledError):
                reason = "Ctrl-C; home interrupted"
    finally:
        publisher.cancel()
        await shut_down(arm, hand, "robot")
        print(f"[robot] stopped: {reason}", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
