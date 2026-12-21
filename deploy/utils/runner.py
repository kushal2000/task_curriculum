"""A task's run.py: the shared nodes (deploy/nodes/) + the task's policy node, on one config.

    run(config_path, policy_script)     # deploy/<task>/run.py calls this, nothing else

robot.py in the chosen robot.mode, plus the viewer and the recorder, plus the task's policy in policy
mode. Every node gets this process's command line and config=<the task's config>, so all of them
read the same config.

| robot.mode | starts                                   | the robot                                  |
|------------|------------------------------------------|--------------------------------------------|
| policy     | viewer, recorder, robot, then policy     | home first (run.home_at_start); follows    |
| home       | viewer, recorder, robot                  | moves to home, then robot.py exits          |
| free_drive | viewer, recorder, robot                  | movable by hand until Ctrl-C               |
| openloop   | viewer, recorder, robot                  | home first (run.home_at_start); sends a    |
|            |                                          | sim rollout's targets (openloop.path)      |
(recorder only with record.name; viewer unless run.viewer=false.) On real hardware (run.confirm_hardware),
first the viewer and robot.py robot.mode=watch (read only: the arm not enabled, the hand never
enabled), so the viewer shows the robot and perception's object; then run asks for 'go', ends the
watch and starts recorder, robot (policy). The policy waits for the robot's first joint_state.

'go' is asked only right before a stage that moves the robot, and each prompt names it: HOME stage,
POLICY stage (or OPEN-LOOP / FREE-DRIVE). Planning and showing need no 'go'.
  - Start, away from home (robot.mode=home, or run.home_at_start): the watch (nothing enabled; the E-stop
    may be pressed) plans the move around the table and the viewer's green robot plays it. HOME-stage 'go':
    robot.py robot.mode=home moves along exactly that plan (it enables the robot: refused with the E-stop
    pressed, or if the robot moved since the plan; the tracking trip on the way), then run checks again.
  - At home: POLICY-stage 'go' starts the run (robot.py brings the hand home, then the policy drives).
  - After the run (run.on_done=home): robot.py, still enabled, holds and plans; HOME-stage 'go' moves it.
  Without a collision-free plan nothing moves.

While it runs:
  - the policy ends normally (duration, goals, timeout, object off the table): with run.on_done=home,
    the move home above; else, or after a safety trip or stale inputs, the robot holds where it is;
  - robot.py exits (home reached, or the Flexiv E-stop / enabling button / a fault): the policy
    stops too;
  in both cases the viewer and the recorder stay up. Ctrl-C ends everything: policy, robot (holds,
  then stops: the hand goes limp; it never moves on Ctrl-C), recorder, viewer.
"""

import os
import signal
import time
from pathlib import Path

from deploy.nodes.robot import CONTROL_PORT, MODES

from .config import REPO, load_config, repo_path
from .link import age, open_publisher, open_subscriber, recv_latest, send, start_node, stop_node

WATCH_TIMEOUT_S = 30.0       # for robot.py robot.mode=watch's first joint_state

# asked before real hardware moves
CONFIRM_WARNINGS = {"home": "the robot plans a path home around the table, then asks 'go' again before it moves",
                    "free_drive": "the arm goes soft: the hand must be the Flexiv tool payload, or it sags",
                    "policy": "the policy drives the robot",
                    "openloop": "a sim rollout's joint targets drive the robot, blind: the object must be "
                                "where the sim had it"}


def run(config_path: Path, policy_script: Path, check=None) -> None:
    """Load config_path (+ the command line), then check(cfg) if given (a task's own tests, e.g. its
    task name), then start and watch the nodes until Ctrl-C."""
    cfg = load_config(path=config_path)
    if check is not None:
        check(cfg)
    config_arg = f"config={Path(config_path).resolve().relative_to(REPO)}"
    mode = cfg.robot.mode
    if mode not in MODES:
        raise SystemExit(f"[run] robot.mode={mode}: {' | '.join(MODES)}")
    if mode == "openloop":                              # where to put the object, before 'go'
        if "openloop" not in cfg:
            raise SystemExit(f"[run] robot.mode=openloop: {cfg.config} has no openloop section")
        from .openloop import load_rollout, placement_text
        from .spec import load_spec
        print(placement_text(load_rollout(repo_path(cfg.openloop.path), load_spec(repo_path(cfg.spec_path)))),
              flush=True)
    nodes = {}
    control = open_publisher(int(cfg.bus.get("control_port", CONTROL_PORT)))   # -> robot.py: home_answer
    try:
        if cfg.run.viewer:
            nodes["viewer"] = start_node("viewer.py", config_arg)
        if cfg.robot.arm != "mujoco" and cfg.run.confirm_hardware:
            if not confirm(cfg, nodes, config_arg):
                return                                  # robot.mode=home: at home
        if cfg.record.name:
            nodes["recorder"] = start_node("recorder.py", config_arg)
        nodes["robot"] = start_node("robot.py", config_arg)
        if mode == "policy":
            nodes["policy"] = start_node(Path(policy_script).resolve(), config_arg)
        watch_nodes(cfg, nodes, control)
    except KeyboardInterrupt:
        pass
    finally:
        print("[run] stopping ...", flush=True)
        stop_node(nodes.get("watch"))
        stop_node(nodes.get("policy"))                  # stops sending targets
        stop_node(nodes.get("robot"))                   # holds, then stops arm and hand
        if "recorder" in nodes:
            time.sleep(0.3)                             # the last messages
            stop_node(nodes["recorder"], signal.SIGTERM)
        stop_node(nodes.get("viewer"))
        control.close(linger=0)
        print("[run] done", flush=True)


STAGE = {"home": "HOME stage", "free_drive": "FREE-DRIVE stage", "policy": "POLICY stage",
         "openloop": "OPEN-LOOP stage"}
STAGE_GO = {"free_drive": "make the arm soft",
            "policy": "enable the robot and start the policy (the hand goes home first)",
            "openloop": "enable the robot and start sending the rollout's targets (the hand goes home first)"}
PLAN_WAIT_S = 90.0           # robot.py (watch) planning the move home: budget + improve + start-up


def ask_go(prompt: str) -> bool:
    try:
        return input(prompt).strip() == "go"
    except EOFError:
        return False


def confirm(cfg, nodes: dict, config_arg: str) -> bool:
    """Before anything is enabled: robot.py robot.mode=watch (read only) so the viewer shows the robot and
    perception's object. Away from home (robot.mode=home, or run.home_at_start): watch plans the move home and
    shows it; 'go' (HOME stage) then runs robot.py robot.mode=home on exactly that plan, and it starts over.
    At home: 'go' (POLICY / OPEN-LOOP / FREE-DRIVE stage) ends the watch, and run starts the run (True);
    robot.mode=home at home: nothing to do (False). 'go' is asked only for a stage that moves the robot."""
    mode = cfg.robot.mode
    which = "all" if mode == "home" else ("arm" if mode in ("policy", "openloop") and cfg.run.get("home_at_start")
                                          else None)
    if which and "watch_plan_home" not in cfg.robot:
        which = None                                    # a task config without it: robot.py plans in the run
    while True:
        verdict = watch_robot(cfg, nodes, config_arg, which)
        if verdict is None or verdict["state"] == "at_home":
            if mode == "home":
                stop_node(nodes.pop("watch"))
                if verdict is None:                     # no planning in watch: robot.py plans in the run
                    return True
                print("[run] the robot is at home: nothing to move", flush=True)
                return False
            ok = ask_go(f"[run] {STAGE[mode]}, arm {cfg.robot.arm}, hand {cfg.robot.hand}: {CONFIRM_WARNINGS[mode]}. "
                        f"Type 'go' to {STAGE_GO[mode]}: ")
            stop_node(nodes.pop("watch"))               # releases arm and hand for the real robot.py
            if not ok:
                raise SystemExit("[run] not confirmed; nothing enabled, nothing moved")
            return True
        if verdict["state"] == "refused":
            stop_node(nodes.pop("watch"))
            raise SystemExit(f"[run] home NOT planned: {verdict.get('why')}; nothing enabled, nothing moved. "
                             "Move it by hand (robot.mode=free_drive) or clear the way, then run again.")
        print(f"[run] home planned (nothing enabled): {verdict.get('summary')}", flush=True)
        ok = ask_go("[run] HOME stage: the green robot in the viewer plays the path (the red plate: the table it "
                    "avoids). Type 'go' to enable the robot and move home along it: ")
        stop_node(nodes.pop("watch"))
        if not ok:
            raise SystemExit("[run] HOME stage not confirmed; nothing enabled, nothing moved")
        run_home_stage(cfg, nodes, config_arg, verdict)
        print("[run] checking the robot again ...", flush=True)


def watch_robot(cfg, nodes: dict, config_arg: str, which: str | None) -> dict | None:
    """Start robot.py robot.mode=watch (nodes["watch"]), wait for its joint_state, say what perception
    sends; with `which`, wait for watch's home_plan verdict: at_home | waiting (a plan to show) | refused."""
    extra = [f"robot.watch_plan_home={which}"] if which else []
    nodes["watch"] = start_node("robot.py", config_arg, "robot.mode=watch", *extra)
    state_sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "joint_state")
    plan_sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "home_plan")
    object_subs = [open_subscriber(cfg.bus.host, cfg.bus.object_pose_port, t) for t in ("object_pose", "object_points")]

    def alive() -> None:
        if nodes["watch"].poll() is not None:
            raise SystemExit(f"[run] robot.py (watch) exited (code {nodes['watch'].returncode}): cannot read the robot")
    try:
        deadline = time.time() + WATCH_TIMEOUT_S
        while recv_latest(state_sub) is None:
            alive()
            if time.time() > deadline:
                raise SystemExit(f"[run] no joint_state from robot.py (watch) in {WATCH_TIMEOUT_S:.0f} s")
            time.sleep(0.05)
        time.sleep(1.0)                                 # perception's newest pose / points, if it runs
        got = [(t, m) for t, m in zip(("object_pose", "object_points"), map(recv_latest, object_subs))
               if m is not None and age(m) < 1.0]
        perception = (f"{got[0][0]} OK" if got
                      else "NO object_pose / object_points (perception not running, or object not seen)")
        viewer = f"viewer http://localhost:{cfg.viewer.port}; " if "viewer" in nodes else ""
        print(f"[run] reading robot (nothing enabled); {perception}. {viewer}check it there.", flush=True)
        if not which:
            return None
        deadline, said = time.time() + PLAN_WAIT_S, False
        while True:
            alive()
            m = recv_latest(plan_sub)
            if m is not None and m.get("state") in ("at_home", "waiting", "refused"):
                return m
            if m is not None and m.get("state") == "planning" and not said:
                print("[run] away from home: planning the move home (nothing enabled) ...", flush=True)
                said = True
            if time.time() > deadline:
                raise SystemExit(f"[run] robot.py (watch) gave no home plan in {PLAN_WAIT_S:.0f} s")
            time.sleep(0.05)
    finally:
        for sub in (state_sub, plan_sub, *object_subs):
            sub.close(linger=0)


def run_home_stage(cfg, nodes: dict, config_arg: str, plan: dict) -> None:
    """The HOME stage: robot.py robot.mode=home on the confirmed plan (it enables the robot, refuses if the
    E-stop is pressed or the robot moved since the plan, trips if the arm falls behind), until it exits."""
    import json
    import tempfile
    fd, path = tempfile.mkstemp(prefix="home_plan_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({k: plan[k] for k in ("waypoints", "through") if k in plan}, f,
                  default=lambda o: o.tolist())       # the bus decodes arrays as numpy
    try:
        nodes["robot"] = start_node("robot.py", config_arg, "robot.mode=home", f"robot.home_plan_file={path}")
        code = nodes["robot"].wait()
        nodes.pop("robot")
        print(f"[run] HOME stage: robot.py exited (code {code})", flush=True)
    finally:
        os.unlink(path)


def answer_home_plan(control, plan: dict) -> None:
    """robot.py planned a move home and holds: show it, ask 'go', send the answer."""
    print(f"[run] home: {plan.get('summary')}", flush=True)
    try:
        answer = input("[run] the green robot in the viewer plays the path (the red plate: the table the plan "
                       "avoids). HOME stage: type 'go' to move home along it, anything else to stay holding: ").strip()
    except EOFError:
        answer = "no stdin"
    for _ in range(10):                                  # PUB/SUB drops nothing once connected; resend anyway
        send(control, "home_answer", {"t": time.time(), "id": plan["id"], "answer": "go" if answer == "go" else answer or "no"})
        time.sleep(0.05)


def watch_nodes(cfg, nodes: dict, control) -> None:
    """Until Ctrl-C: report robot.py / policy.py exiting (robot gone: stop the policy too), and ask 'go'
    for each home move robot.py plans."""
    watched = [n for n in ("robot", "policy") if n in nodes]
    exited = set()
    plan_sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "home_plan")
    seen = set()
    while True:
        plan = recv_latest(plan_sub)
        if plan is not None and plan.get("id") not in seen and "robot" not in exited:
            seen.add(plan.get("id"))
            if plan.get("state") == "waiting":
                answer_home_plan(control, plan)
            elif plan.get("state") == "refused":
                print(f"[run] home NOT planned: {plan.get('why')}; the robot holds", flush=True)
        for name in watched:
            if name not in exited and nodes[name].poll() is not None:
                exited.add(name)
                print(f"[run] {name}.py exited (code {nodes[name].returncode})", flush=True)
                if name == "robot":
                    stop_node(nodes.get("policy"))   # it would stop by itself (no joint_state), sooner
                if exited == set(watched):
                    still = [n for n in ("viewer", "recorder") if n in nodes]
                    print(f"[run] {' and '.join(watched)} stopped; {' and '.join(still) or 'nothing'} "
                          "still running. Ctrl-C to quit.", flush=True)
        time.sleep(0.2)
