"""A task's run.py: the shared nodes (deploy/nodes/) + the task's policy node, on one config.

    run(config_path, policy_script)     # deploy/<task>/run.py calls this, nothing else

robot.py in the chosen robot.mode, plus the viewer and the recorder, plus the task's policy in policy
mode. Every node gets this process's command line and config=<the task's config>, so all of them
read the same config.

| robot.mode | starts                                   | the robot                                  |
|------------|------------------------------------------|--------------------------------------------|
| policy     | viewer, recorder, robot, then policy     | refuses to start away from home; follows   |
| home       | viewer, recorder, robot                  | moves to home, then robot.py exits          |
| free_drive | viewer, recorder, robot                  | movable by hand until Ctrl-C               |
| openloop   | viewer, recorder, robot                  | refuses to start away from home; sends a   |
|            |                                          | sim rollout's targets (openloop.path)      |
(recorder only with record.name; viewer unless run.viewer=false.) On real hardware (run.confirm_hardware),
first the viewer and robot.py robot.mode=watch (read only: the arm not enabled, the hand never
enabled), so the viewer shows the robot and perception's object; then run asks for 'go', ends the
watch and starts recorder, robot (policy). The policy waits for the robot's first joint_state.

While it runs:
  - the policy ends (duration, goals, timeout, object off the table, safety trip): the robot holds
    where it is;
  - robot.py exits (home reached, or the Flexiv E-stop / enabling button / a fault): the policy
    stops too;
  in both cases the viewer and the recorder stay up. Ctrl-C ends everything: policy, robot (holds,
  then stops: the hand goes limp), recorder, viewer.
"""

import signal
import time
from pathlib import Path

import numpy as np

from deploy.nodes.robot import MODES

from .config import REPO, load_config, repo_path
from .link import age, open_subscriber, recv_latest, start_node, stop_node

WATCH_TIMEOUT_S = 30.0       # for robot.py robot.mode=watch's first joint_state

# asked before real hardware moves
CONFIRM_WARNINGS = {"home": "the arm moves in a straight joint-space line, NOT around the table",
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
    try:
        if cfg.run.viewer:
            nodes["viewer"] = start_node("viewer.py", config_arg)
        if cfg.robot.arm != "mujoco" and cfg.run.confirm_hardware:
            confirm(cfg, nodes, config_arg)
        if cfg.record.name:
            nodes["recorder"] = start_node("recorder.py", config_arg)
        nodes["robot"] = start_node("robot.py", config_arg)
        if mode == "policy":
            nodes["policy"] = start_node(Path(policy_script).resolve(), config_arg)
        watch_nodes(nodes)
    except KeyboardInterrupt:
        pass
    finally:
        print("[run] stopping ...", flush=True)
        stop_node(nodes.get("watch"))
        stop_node(nodes.get("policy"))                  # stops sending targets
        homes = str(cfg.get("run", {}).get("on_interrupt", "hold")) == "home"
        stop_node(nodes.get("robot"), timeout_s=30.0 if homes else 10.0)   # holds (or goes home), then stops
        if "recorder" in nodes:
            time.sleep(0.3)                             # the last messages
            stop_node(nodes["recorder"], signal.SIGTERM)
        stop_node(nodes.get("viewer"))
        print("[run] done", flush=True)


def start_home_preview(cfg, state: dict, viewer: bool):
    """If 'go' starts a home move (robot.mode=home, or policy / openloop with run.home_at_start and the arm
    away from home): print its plan and, with the viewer, play it on the green target robot until 'go'."""
    from deploy.nodes.robot import home_errors
    from .home_preview import HomePlan, HomePreview
    from .spec import load_spec
    spec = load_spec(repo_path(cfg.spec_path))
    mode, q = cfg.robot.mode, np.asarray(state["q"], float)
    at_start = (mode in ("policy", "openloop") and bool(cfg.get("run", {}).get("home_at_start", False))
                and home_errors(cfg.robot, spec, q, check_hand=False))
    if mode != "home" and not at_start:
        return None
    what = "robot.mode=home" if mode == "home" else "run.home_at_start (the arm is away from home)"
    print(f"[run] {what}: 'go' moves {HomePlan(cfg.robot, spec, q).summary(spec)}"
          + ("; the green robot in the viewer plays it on a loop" if viewer else ""), flush=True)
    return HomePreview(cfg, spec).start() if viewer else None


def confirm(cfg, nodes: dict, config_arg: str) -> None:
    """Before anything is enabled: robot.py robot.mode=watch (read only) so the viewer shows the robot
    and perception's object; wait for its joint_state, then ask for 'go'; then end the watch."""
    mode = cfg.robot.mode
    nodes["watch"] = start_node("robot.py", config_arg, "robot.mode=watch")
    preview = None
    state_sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "joint_state")
    object_subs = [open_subscriber(cfg.bus.host, cfg.bus.object_pose_port, t) for t in ("object_pose", "object_points")]
    try:
        deadline = time.time() + WATCH_TIMEOUT_S
        while (state := recv_latest(state_sub)) is None:
            if nodes["watch"].poll() is not None:
                raise SystemExit(f"[run] robot.py (watch) exited (code {nodes['watch'].returncode}): "
                                 "cannot read the robot")
            if time.time() > deadline:
                raise SystemExit(f"[run] no joint_state from robot.py (watch) in {WATCH_TIMEOUT_S:.0f} s")
            time.sleep(0.05)
        time.sleep(1.0)                                 # perception's newest pose / points, if it runs
        got = [(t, m) for t, m in zip(("object_pose", "object_points"), map(recv_latest, object_subs))
               if m is not None and age(m) < 1.0]
        perception = (f"{got[0][0]} OK" if got
                      else "NO object_pose / object_points (perception not running, or object not seen)")
        viewer = f"viewer http://localhost:{cfg.viewer.port}; " if "viewer" in nodes else ""
        preview = start_home_preview(cfg, state, "viewer" in nodes)
        print(f"[run] reading robot (nothing enabled); {perception}. {viewer}check, then:", flush=True)
        answer = input(f"[run] {mode}, arm {cfg.robot.arm}, hand {cfg.robot.hand}: {CONFIRM_WARNINGS[mode]}. "
                       "Type 'go': ")
    finally:
        if preview is not None:
            preview.stop()
        state_sub.close(linger=0)
        for s in object_subs:
            s.close(linger=0)
    if answer.strip() != "go":
        raise SystemExit("[run] not confirmed")
    stop_node(nodes.pop("watch"))                       # releases arm and hand for the real robot.py


def watch_nodes(nodes: dict) -> None:
    """Until Ctrl-C: report robot.py / policy.py exiting (robot gone: stop the policy too)."""
    watched = [n for n in ("robot", "policy") if n in nodes]
    exited = set()
    while True:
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
