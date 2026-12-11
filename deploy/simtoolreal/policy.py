"""The policy node: object pose + joint state in, joint targets out, at 60 Hz.

    .venv_deploy/bin/python deploy/simtoolreal/policy.py config=deploy/simtoolreal/config.yaml [overrides]
Usually started by run.py (with the robot, viewer and recorder, deploy/nodes/).

Subscribes  object_pose (perception), joint_state (robot)
Publishes   joint_target (to the robot), goal_pose (for the viewer and the recorder)

Every step (1/60 s):
  1. take the newest joint_state and object_pose; stop if either is too old
  2. goal test on the state the last targets produced: reached -> next goal;
     too long on one goal or object off the table -> the episode ends (run.on_episode_end)
  3. observation -> network -> action -> joint targets
  4. publish the targets and the goal

The policy works in the env frame (the training env's); the bus carries robot-base-frame poses.
When this node stops, it simply stops publishing: the robot node holds its last target.

In the MuJoCo deploy sim (robot.arm=sim) the run does not end with an episode: after a goal timeout, the
object off the table, a safety trip or the last rollout goal it stops sending and waits; the viewer's
Reset scene (robot.py: robot home, the object placed, a new joint_state episode) starts a new episode
(memory cleared, goal 0, timers restarted), also in the middle of one. Ctrl-C ends it.
"""

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))    # repo root, for deploy.*
from deploy.simtoolreal.goals import first_goal, is_near, next_goal, object_corners, rollout_goals   # noqa: E402
from deploy.utils.config import load_config, object_names, repo_path                                # noqa: E402
from deploy.utils.link import age, open_publisher, open_subscriber, recv_latest, send               # noqa: E402
from deploy.utils.observation import build_keypoints_obs                                             # noqa: E402
from deploy.utils.policy_net import (OBJECT_LOST_BELOW_TABLE, action_to_targets,         # noqa: E402
                                     load_policy_net, wait_for_inputs, wait_step)
from deploy.utils.robot_model import load_robot_model                                                # noqa: E402
from deploy.utils.quat import quat_from_angle_axis, quat_mul                                         # noqa: E402
from deploy.utils.spec import base_to_env, env_to_base, load_spec                                    # noqa: E402


def main() -> None:
    cfg = load_config(path=HERE / "config.yaml")
    # publish port first: subscribers (recorder, viewer) connect while the network loads,
    # so they get the first message too
    pub = open_publisher(cfg.bus.policy_port)
    spec = load_spec(repo_path(cfg.spec_path))
    model = load_robot_model(spec)
    net = load_policy_net(cfg, num_actions=len(spec["joint_names"]), kinds=("keypoints",))
    rng = np.random.default_rng(cfg.run.seed)

    obj_cfg = cfg.objects[object_names(cfg)[0]]   # with several objects: the first
    scales = np.asarray(obj_cfg.scale, dtype=np.float64)
    corners = object_corners(repo_path(obj_cfg.mesh))

    dt = spec["policy_dt"]
    max_steps = int(round(cfg.run.duration_s / dt))
    timeout_steps = cfg.goals.timeout_steps or spec["episode_length_steps"]
    tolerance = cfg.goals.success_tolerance or spec["success_tolerance_final"]
    if cfg.run.on_episode_end not in ("stop", "next_goal"):
        raise SystemExit(f"[policy] run.on_episode_end={cfg.run.on_episode_end}: only stop | next_goal so far")

    bus = cfg.bus
    sub_state = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
    sub_object = open_subscriber(bus.host, bus.object_pose_port, "object_pose")

    print("[policy] waiting for robot.py ready (hand home) and object_pose ...", flush=True)
    state, obj = wait_for_inputs(sub_state, sub_object)

    sim = cfg.robot.arm == "sim"     # episodes restart on the viewer's Reset scene (module docstring)
    if cfg.goals.from_rollout:
        # a sim rollout's goals, in its order; after the last one the run stops
        fixed_goals, _ = rollout_goals(repo_path(cfg.goals.from_rollout))
        print(f"[policy] {len(fixed_goals)} goals from {cfg.goals.from_rollout}", flush=True)
    else:
        fixed_goals = None
    net.warm_up()   # the first call is slow; then forgotten

    relative = [list(map(float, d)) for d in (cfg.goals.get("relative") or [])]
    for d in relative:
        if len(d) not in (3, 4, 6):
            raise SystemExit(f"[policy] goals.relative entry {d}: [dx, dy, dz] | [dx, dy, dz, yaw] | "
                             "[dx, dy, dz, roll, pitch, yaw] (m, deg, base frame)")
    if relative:
        print(f"[policy] relative goals (m, deg, base frame, from the object's start pose): {relative}", flush=True)

    def turned(quat_wxyz: np.ndarray, angles) -> np.ndarray:
        """The start orientation turned by [yaw] or [roll, pitch, yaw] (deg) about the base frame's fixed x, y,
        z axes (yaw last, about z); [] keeps it."""
        if len(angles) == 0:
            return quat_wxyz
        r, p, y = (0.0, 0.0, angles[0]) if len(angles) == 1 else angles
        q = quat_wxyz
        for axis, deg in (((1.0, 0.0, 0.0), r), ((0.0, 1.0, 0.0), p), ((0.0, 0.0, 1.0), y)):
            if deg:
                q = quat_mul(quat_from_angle_axis(np.radians(deg), np.array(axis)), q)
        return q

    def new_episode(state: dict, obj: dict):
        """Targets = where the robot is; the first goal; empty LSTM memory; counters at zero. goals.relative:
        this episode's goals, from where the object is now."""
        nonlocal fixed_goals
        net.reset()
        if relative:
            pos, quat = np.asarray(obj["pos"], float), np.asarray(obj["quat_wxyz"], float)
            fixed_goals = [base_to_env(spec, pos + np.asarray(d[:3], float), turned(quat, d[3:])) for d in relative]
        gp, gq = fixed_goals[0] if fixed_goals is not None else first_goal(spec, rng, corners,
                                                                           cfg.goals.table_clearance_m)
        return state["q"].copy(), gp, gq, int(state.get("episode", 0))

    prev_targets, goal_pos, goal_quat, episode = new_episode(state, obj)
    goal_index = near_steps = steps_on_goal = goals_reached = ep_step = 0
    waiting = None                   # sim: why this episode ended, while waiting for Reset scene
    stop_reason = "duration"
    print(f"[policy] running {'until Ctrl-C (sim: Reset scene in the viewer restarts)' if sim else f'for {cfg.run.duration_s} s'}"
          "; Ctrl-C stops", flush=True)
    t_next = time.perf_counter()
    step = 0
    try:
        while sim or step < max_steps:
            # 1. newest inputs
            state = recv_latest(sub_state) or state
            obj = recv_latest(sub_object) or obj
            if sim and int(state.get("episode", 0)) != episode and state.get("ready"):
                obj = recv_latest(sub_object) or obj         # where the reset put the object
                prev_targets, goal_pos, goal_quat, episode = new_episode(state, obj)
                goal_index = near_steps = steps_on_goal = goals_reached = ep_step = 0
                waiting = None
                print(f"[policy] episode {episode}: started over (memory cleared, goal 1 of "
                      f"{len(fixed_goals) if fixed_goals is not None else 'sampled'})", flush=True)
            why = None
            if state.get("tripped"):
                why = f"robot safety trip: {state['tripped']}"
            elif age(state) > cfg.policy.joint_state_max_age_s:
                why = f"joint_state {1000 * age(state):.0f} ms old"
            elif age(obj) > cfg.perception.max_age_s:
                why = f"object_pose {1000 * age(obj):.0f} ms old"
            if waiting is not None or (why is not None and sim and not why.startswith(("joint_state", "object_pose"))):
                if waiting is None:
                    waiting = why
                    print(f"[policy] episode {episode} ended ({why}); waiting for Reset scene", flush=True)
                t_next = wait_step(t_next, dt, step)
                step += 1
                continue
            if why is not None:
                stop_reason = why
                break
            obj_pos, obj_quat = base_to_env(spec, obj["pos"], obj["quat_wxyz"])

            # 2. goal test
            if ep_step > 0:
                near_steps += is_near(spec, obj_pos, obj_quat, goal_pos, goal_quat, tolerance)
                steps_on_goal += 1
                reached = near_steps >= spec["success_steps"]
                ended = None
                if not reached and obj_pos[2] < spec["table_top_z_env"] - OBJECT_LOST_BELOW_TABLE:
                    ended = "object off the table"
                elif not reached and steps_on_goal >= timeout_steps:
                    ended = "goal timeout"
                t_ep = ep_step * dt
                if reached:
                    goals_reached += 1
                    print(f"[policy] t={t_ep:6.1f} s  goal {goals_reached} reached", flush=True)
                    if goals_reached == cfg.run.max_goals:
                        if sim:
                            waiting = "max_goals"
                            print(f"[policy] episode {episode} ended (max_goals); waiting for Reset scene", flush=True)
                            continue
                        stop_reason = "max_goals"
                        break
                if ended:
                    print(f"[policy] t={t_ep:6.1f} s  episode ended: {ended}", flush=True)
                    if cfg.run.on_episode_end == "stop":
                        if sim:
                            waiting = ended
                            print(f"[policy] episode {episode}: {goals_reached} goals reached; waiting for Reset scene",
                                  flush=True)
                            continue
                        stop_reason = ended
                        break
                if reached or ended:
                    goal_index += 1
                    if fixed_goals is None:
                        goal_pos, goal_quat = next_goal(spec, rng, corners, goal_pos, goal_quat,
                                                        cfg.goals.table_clearance_m)
                    elif goal_index == len(fixed_goals):
                        if sim:
                            waiting = "all rollout goals done"
                            print(f"[policy] episode {episode}: all {goals_reached} goals done; "
                                  "waiting for Reset scene", flush=True)
                            continue
                        stop_reason = "all rollout goals done"
                        break
                    else:
                        goal_pos, goal_quat = fixed_goals[goal_index]
                    near_steps = steps_on_goal = 0

            # 3. observation -> network -> targets
            obs = build_keypoints_obs(spec, model, state["q"], state["dq"], prev_targets, obj_pos, obj_quat,
                                      goal_pos, goal_quat, scales)
            action = net.act(obs)
            targets = action_to_targets(spec, prev_targets, action)
            prev_targets = targets

            # 4. publish
            now = time.time()
            send(pub, "joint_target", {"seq": step, "t": now, "targets": targets})
            goal_pos_base, goal_quat_base = env_to_base(spec, goal_pos, goal_quat)
            send(pub, "goal_pose", {"seq": step, "t": now, "pos": goal_pos_base, "quat_wxyz": goal_quat_base,
                                    "goal_index": goals_reached})

            t_next = wait_step(t_next, dt, step)   # -> 60 Hz
            step += 1
            ep_step += 1
    except KeyboardInterrupt:
        stop_reason = "Ctrl-C"
    finally:
        # a normal end: tell robot.py (run.on_done=home sends the robot home); not after a trip, stale inputs or Ctrl-C
        if not sim and stop_reason in ("all rollout goals done", "max_goals", "goal timeout", "object off the table",
                                       "duration"):
            for _ in range(5):
                send(pub, "policy_done", {"t": time.time(), "reason": stop_reason})
                time.sleep(0.05)
            time.sleep(0.2)
        pub.close(linger=0)

    print(f"[policy] stopped ({stop_reason}) after {step * dt:.1f} s, {goals_reached} goals reached", flush=True)


if __name__ == "__main__":
    main()
