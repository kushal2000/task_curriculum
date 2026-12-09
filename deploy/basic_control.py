"""Basic control of the arm and hand: typed commands, or the page it starts (deploy/control_gui.py: sliders,
buttons, the robot and a ghost of the slider pose). Same arm / hand setup and gains as deploy/nodes/robot.py
(rigid2deform's config), and the same end: hold, then stop (the hand goes limp).

    .venv_deploy/bin/python deploy/basic_control.py                       # the real arm + hand (control.arm, .hand)
    .venv_deploy/bin/python deploy/basic_control.py robot.hand=none       # the real arm, no hand connected
    .venv_deploy/bin/python deploy/basic_control.py robot.arm=none        # the real hand, no arm connected
    .venv_deploy/bin/python deploy/basic_control.py robot.arm=sim robot.hand=sim   # the physics sim
    # then http://<robot PC>:8095 (control.gui_port; control.gui=false: no page)

Commands (angles in degrees; joint numbers / names as `q` prints them), typed or from the page:
    q                    every joint now, and its target
    arm <1-7> <deg>      move one arm joint by deg (arm 7 -15), or to it with =deg (arm 7 =120)
    hand <0..1>          close the hand that much: 0 open (home), 1 the CLOSED pose below
    joint <name> <deg>   any joint to deg, by (part of) its name: joint index_finger_pip 45
    pose <27 x deg>      every joint (spec order: 7 arm, 20 hand) at once
    ghost <27 x deg>     the same without the 45 deg cap: the page's "move to the ghost" (seen before)
    home                 arm, then hand, to home (spec default_q, the training start pose); no 45 deg cap
    home arm / home hand that one only to home; the other stays as it is

robot.arm=none / robot.hand=none: that part is not connected; it is taken to be at home for the
workspace checks, every move of it is refused, and `home` homes the other one (with a warning).
    stop                 end the move under way: hold where it is
    quit / Ctrl-C        hold, stop (also on kill / SIGTERM and a closed terminal)

One move at a time (another is refused until it ends, or `stop`). Arm moves are straight lines in joint
space at robot.move_speed (NOT around the table), refused within LIMIT_MARGIN_DEG of a joint limit (the
spec's or the robot's, whichever is tighter) or (arm, joint, pose) bigger than MAX_ARM_STEP_DEG at once. Every move is refused
if any point of its path leaves the config's workspace (deploy/utils/workspace.py: the hand over the table,
nothing below its top); started outside it, only moves that never go further out. Publishes joint_state
(deploy/nodes/viewer.py shows the robot too) and control_status (what it is doing, for the page).
"""

import asyncio
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for deploy.*
from deploy.nodes.robot import (ARM, HAND, SIM_ARMS, clip_hand, hold, open_arm, open_hand, publish_joint_state, shut_down,  # noqa: E402
                                read_q, set_arm_gains)
from deploy.utils.config import load_config, repo_path   # noqa: E402
from deploy.utils.link import open_publisher, send, start_node, stop_node   # noqa: E402
from deploy.utils.spec import load_spec                  # noqa: E402
from deploy.utils.workspace import Workspace             # noqa: E402

CONFIG = "deploy/rigid2deform/config.yaml"   # robot gains, hand Kt, speeds, workspace; command-line overrides apply
LIMIT_MARGIN_DEG = 5.0
MAX_ARM_STEP_DEG = 45.0
STATUS_TOPIC = "control_status"
# hand 1 = closed, by joint name ending; the other hand joints (abduction) stay at home
CLOSED_DEG = {"thumb_cmc_flex": 30, "thumb_mcp": 40, "thumb_ip": 40, "mcp_flex": 70, "pip": 80, "dip": 60}
HELP = ("q | arm <1-7> <deg>|=<deg> | hand <0..1> | joint <name> <deg> | pose|ghost <27 deg> | home [arm|hand] | stop | quit")


def closed_pose(spec) -> np.ndarray:
    q = spec["default_q"].copy()
    for i, name in enumerate(spec["joint_names"]):
        if i >= 7:
            ending = next((e for e in CLOSED_DEG if name.endswith(e)), None)
            if ending is not None:
                q[i] = np.radians(CLOSED_DEG[ending])
    return q


def print_joints(spec, q: np.ndarray, target: np.ndarray) -> None:
    for i, name in enumerate(spec["joint_names"]):
        label = f"arm {i + 1}" if i < 7 else "hand"
        print(f"  {label:5s} {name:26s} {np.degrees(q[i]):8.1f}   target {np.degrees(target[i]):8.1f}")


def find_joint(spec, text: str) -> int:
    hits = [i for i, n in enumerate(spec["joint_names"]) if text in n]
    exact = [i for i in hits if spec["joint_names"][i] in (text, "r_" + text)]
    if len(exact) == 1 or len(hits) == 1:
        return (exact or hits)[0]
    raise ValueError(f"joint {text!r}: " + (f"which one? {[spec['joint_names'][i] for i in hits]}" if hits
                                             else "no such joint (q lists them)"))


def read_lines(loop, queue: asyncio.Queue) -> None:
    """stdin -> queue, in a daemon thread: the arm's torque loop shares the event loop, so no input() there."""
    for line in sys.stdin:
        loop.call_soon_threadsafe(queue.put_nowait, line)
    loop.call_soon_threadsafe(queue.put_nowait, "quit")


async def read_page(sock: zmq.Socket, queue: asyncio.Queue) -> None:
    """The page's command lines -> queue."""
    while True:
        try:
            while True:
                queue.put_nowait(sock.recv_string(zmq.NOBLOCK))
        except zmq.Again:
            pass
        await asyncio.sleep(0.02)


def load():
    """The config + the command line; robot.arm / robot.hand default to control.arm / control.hand (the
    real robot), not to robot: (the sim, which run.py uses)."""
    given = {o.split("=", 1)[0] for o in sys.argv[1:] if "=" in o}
    base = load_config([], path=CONFIG)
    defaults = [f"robot.{k}={base.control[k]}" for k in ("arm", "hand") if f"robot.{k}" not in given]
    return load_config(defaults + sys.argv[1:], path=CONFIG)


async def main() -> None:
    cfg = load()
    rc, cc = cfg.robot, cfg.control
    spec = load_spec(repo_path(cfg.spec_path))
    real = [f"arm {rc.arm}"] * (rc.arm not in (*SIM_ARMS, "none")) + \
           [f"hand {rc.hand}"] * (rc.hand not in ("sim", "fake", "none", "dry_run"))
    if real:
        answer = input(f"[control] REAL {', '.join(real)}: enabled, holds where it is; arm moves go straight in "
                       "joint space, NOT around the table. Type 'go': ")
        if answer.strip() != "go":
            raise SystemExit("[control] not confirmed")

    ws = Workspace(spec, cfg.workspace)   # before the arm's torque loop runs: ~1 s
    arm = open_arm(rc, spec)
    hand = open_hand(rc, spec)
    await arm.start()                     # holds where it is
    set_arm_gains(arm, rc, spec)
    await hand.start()
    publisher = asyncio.create_task(publish_joint_state(cfg, spec, arm, hand, {}))
    status_pub = open_publisher(cc.status_port)
    commands = zmq.Context.instance().socket(zmq.PULL)
    commands.bind(f"tcp://*:{cc.command_port}")
    gui = start_node(Path(__file__).resolve().parent / "control_gui.py", f"config={CONFIG}") if cc.gui else None
    lower = np.maximum(spec["joint_lower"][ARM], arm.robot.info["q_min"]) + np.radians(LIMIT_MARGIN_DEG)
    upper = np.minimum(spec["joint_upper"][ARM], arm.robot.info["q_max"]) - np.radians(LIMIT_MARGIN_DEG)
    v = rc.move_speed
    ARM_ABSENT, HAND_ABSENT = getattr(arm, "absent", False), getattr(hand, "absent", False)
    st = {"hand_target": read_q(arm, hand)[HAND], "move": None, "seq": 0}

    def report(text: str, busy: bool | None = None, error: bool = False, warning: bool = False) -> None:
        print(f"  {'WARNING: ' if warning else ''}{text}", flush=True)
        if busy is None:
            busy = st["move"] is not None and not st["move"].done()
        send(status_pub, STATUS_TOPIC, {"seq": st["seq"], "t": time.time(), "text": text, "busy": busy,
                                        "error": error, "warning": warning})
        st["seq"] += 1

    def arm_target() -> np.ndarray:
        return np.asarray(arm.q_desired, float).copy()

    def check_arm(q_arm: np.ndarray, step_cap: bool) -> None:
        now = read_q(arm, hand)[ARM]
        i = int(np.argmax(np.abs(q_arm - now)))
        if step_cap and np.degrees(abs(q_arm[i] - now[i])) > MAX_ARM_STEP_DEG:
            raise ValueError(f"arm {i + 1}: {np.degrees(q_arm[i] - now[i]):+.1f} deg at once "
                             f"(more than {MAX_ARM_STEP_DEG:.0f}); go in steps")
        tol = np.radians(0.01)            # a typed or page value rounded to the limit itself is fine
        bad = np.flatnonzero((q_arm < lower - tol) | (q_arm > upper + tol))
        if len(bad):
            j = int(bad[0])
            raise ValueError(f"arm {j + 1} to {np.degrees(q_arm[j]):.1f} deg: outside "
                             f"[{np.degrees(lower[j]):.1f}, {np.degrees(upper[j]):.1f}] (limits - {LIMIT_MARGIN_DEG:.0f})")

    async def check_path(q_goal: np.ndarray) -> None:
        """Every point of the joint-space line from here to q_goal inside the workspace (or, from outside,
        never further out than now). ~0.6 ms a point: yield to the arm's torque loop between them."""
        q_now = read_q(arm, hand)
        start = ws.check(q_now)[0]
        for k, q in enumerate(ws.path(q_now, q_goal)):
            depth, why = ws.check(q)
            if depth > start + 1e-3:
                raise ValueError(f"refused, the path leaves the workspace: {why}")
            if k % 2:
                await asyncio.sleep(0)

    async def move(q_goal: np.ndarray, arm_first: bool = False, step_cap: bool = True) -> None:
        """Arm and hand to q_goal (27): both at once, or the arm first (home). step_cap: refuse more than
        MAX_ARM_STEP_DEG on a joint (a typo guard for typed commands; the page's ghost is seen first)."""
        q_arm, q_hand = np.clip(q_goal[ARM], lower, upper), clip_hand(q_goal[HAND])
        moves_hand = not np.allclose(q_hand, st["hand_target"])
        if moves_hand and hand.dry_run:
            raise ValueError(f"robot.hand={rc.hand}: the hand is never enabled")
        if moves_hand and HAND_ABSENT:
            raise ValueError("robot.hand=none: the hand is not connected")
        if ARM_ABSENT and not np.allclose(q_arm, arm_target()):
            raise ValueError("robot.arm=none: the arm is not connected")
        check_arm(q_goal[ARM], step_cap)
        if arm_first:
            await check_path(np.r_[q_arm, st["hand_target"]])
        else:
            await check_path(np.r_[q_arm, q_hand])
        arm_move = arm.move(q_arm, max_velocity=v, max_acceleration=2.0 * v, max_jerk=10.0 * v)
        if arm_first:
            await arm_move
            if moves_hand:
                await check_path(np.r_[q_arm, q_hand])
        if moves_hand:
            st["hand_target"] = q_hand
            hand_move = hand.move(q_hand, max_velocity=rc.hand_move_speed)
            await (hand_move if arm_first else asyncio.gather(arm_move, hand_move))
        elif not arm_first:
            await arm_move
        set_arm_gains(arm, rc, spec)      # move() keeps the gains, but make sure

    async def run(goal: np.ndarray, label: str, arm_first: bool = False, step_cap: bool = True) -> None:
        try:
            await move(goal, arm_first, step_cap)
            report(f"done: {label}", busy=False)
        except (ValueError, RuntimeError) as e:
            report(str(e), busy=False, error=True)

    def parse(cmd: str, args: list[str]) -> tuple[np.ndarray, bool, bool] | None:
        """A move command -> (its 27-joint goal, arm first, step cap), or None if it is not one."""
        goal = np.r_[arm_target(), st["hand_target"]]
        if cmd == "arm" and len(args) == 2:
            j = int(args[0]) - 1
            if not 0 <= j < 7:
                raise ValueError("arm joint: 1 to 7")
            goal[j] = np.radians(float(args[1][1:])) if args[1].startswith("=") else goal[j] + np.radians(float(args[1]))
        elif cmd == "hand" and len(args) == 1:
            f = float(args[0])
            if not 0.0 <= f <= 1.0:
                raise ValueError("hand: 0 (open) to 1 (closed)")
            home, closed = spec["default_q"][HAND], closed_pose(spec)[HAND]
            goal[HAND] = home + f * (closed - home)
        elif cmd == "joint" and len(args) == 2:
            goal[find_joint(spec, args[0])] = np.radians(float(args[1]))
        elif cmd in ("pose", "ghost") and len(args) == 27:
            goal = np.radians([float(a) for a in args])
            if cmd == "ghost":            # the page's "move to the ghost": no 45 deg cap, it was seen first
                return goal, False, False
        elif cmd == "home" and args in (["arm"], ["hand"]):   # one part only; the other stays as it is
            part = args[0]
            if (ARM_ABSENT, HAND_ABSENT)[part == "hand"]:
                raise ValueError(f"robot.{part}=none: the {part} is not connected")
            goal[ARM if part == "arm" else HAND] = spec["default_q"][ARM if part == "arm" else HAND]
            return goal, False, False
        elif cmd == "home" and not args:     # a known pose, path-checked: no 45 deg cap
            if ARM_ABSENT and HAND_ABSENT:
                raise ValueError("neither the arm nor the hand is connected")
            for part, absent, joints in (("arm", ARM_ABSENT, ARM), ("hand", HAND_ABSENT, HAND)):
                if absent:
                    report(f"the {part} is not connected (robot.{part}=none): homing the "
                           f"{'hand' if part == 'arm' else 'arm'} only", warning=True)
                else:
                    goal[joints] = spec["default_q"][joints]
            return goal, True, False
        else:
            return None
        return goal, False, True

    queue: asyncio.Queue = asyncio.Queue()
    threading.Thread(target=read_lines, args=(asyncio.get_running_loop(), queue), daemon=True).start()
    page = asyncio.create_task(read_page(commands, queue))
    print(f"[control] arm {rc.arm}, hand {rc.hand}. Commands: {HELP}", flush=True)
    if gui is not None:
        print(f"[control] page: http://localhost:{cc.gui_port}", flush=True)
    for part, absent in (("arm", ARM_ABSENT), ("hand", HAND_ABSENT)):
        if absent:
            report(f"the {part} is not connected (robot.{part}=none): it is taken to be at home for the "
                   f"workspace checks, and every move of it is refused", warning=True)
    if (why := ws.check(read_q(arm, hand))[1]) is not None:
        report(f"OUTSIDE the workspace now: {why}. Only moves that go back in.")
    # kill (SIGTERM) and a closed terminal (SIGHUP) stop as Ctrl-C does: hold, disable the hand, stop the arm
    loop, me = asyncio.get_running_loop(), asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, me.cancel)
    try:
        while True:
            words = (await queue.get()).split()
            if read_q(arm, hand) is None:
                report("the arm's torque loop stopped (E-stop, enabling button or fault)")
                break
            if not words:
                continue
            cmd, args = words[0], words[1:]
            busy = st["move"] is not None and not st["move"].done()
            try:
                if cmd in ("quit", "exit"):
                    break
                elif cmd == "q":
                    print_joints(spec, read_q(arm, hand), np.r_[arm_target(), st["hand_target"]])
                elif cmd == "stop":
                    if busy:
                        st["move"].cancel()
                        try:
                            await st["move"]
                        except asyncio.CancelledError:
                            pass
                    q = hold(arm, hand)
                    st["hand_target"] = q[HAND]
                    report("stopped: holding here")
                elif (parsed := parse(cmd, args)) is None:
                    report(f"? {' '.join(words)}: {HELP}", error=True)
                elif busy:
                    report(f"busy (another move): {words[0]} refused; stop first", error=True)
                else:
                    goal, arm_first, step_cap = parsed
                    st["move"] = asyncio.create_task(run(goal, " ".join(words), arm_first, step_cap))
                    report(f"moving: {' '.join(words)}")
            except ValueError as e:
                report(str(e), error=True)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        for task in (st["move"], page, publisher):
            if task is not None:
                task.cancel()
        await shut_down(arm, hand, "control")
        stop_node(gui)
        commands.close(linger=0)
        status_pub.close(linger=0)
        print("[control] stopped", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
