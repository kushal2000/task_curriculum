"""The rigid2deform policy node: perception + joint state in, joint targets out, at 60 Hz.

    .venv_deploy/bin/python deploy/rigid2deform/policy.py config=deploy/rigid2deform/config.yaml [overrides]
Usually started by run.py (with the robot, viewer and recorder, deploy/nodes/). config.yaml's `task`
and `mode` (mode.py: the kind of network, keypoints | pointcloud; policy.checkpoint, null = the mode's
default, must be of that kind) pick the loop (TASKS below).

task=fold, a keypoint checkpoint (run_fold_keypoints): a fold-pool policy. The objects' perception (object.name) picks the sheet source
(sheets/: two FoundationPose plates on object_poses, or CoTracker cloth points), which turns each
perception message into the sheet's grid points; fold.py turns those into the observation (the moving
half gives the object, the stationary half the goal) and the success test. Subscribes the source's
topic and joint_state. The run stops when the sheet is folded (the training episode ends there too),
on timeout (fold.timeout_steps), or when the source says its tracking is lost (rigid plates: their
hinge edges drift apart). Publishes joint_target, and goal_pose (where the moving half lands when folded) with fold_error / footprint, the source's numbers,
object_kp / goal_kp (4, 3) (the observed keypoints and their goals, base frame) and a status line for the viewer
and recorder.

task=fold, a point-cloud checkpoint (run_fold_cloud): a distilled point-cloud student. Its perception
(perception/pc_node.py) sends point_cloud: the live cloud, at most 1024 points already sampled (a
network with fewer live points, 512: a random n_points of them, pc_obs.live_pick, sent back in
goal_pose as taken_idx), base frame, t = its older camera frame, cameras = the ones it came from
(perception's perception.pointcloud.cameras; they must be the checkpoint's, pc_obs.cameras_of: checked
in the first message, before any target), manipuland_only =
the robot's points dropped (perception.pointcloud.manipuland_only; it must be the checkpoint's, checked
there too); and in every message the same non-live group, taken once at the start (a network with fewer
non-live slots, n_ref 64: a random n_ref of them, pc_obs.non_live_points), which one the checkpoint's
mode says (pc_obs.mode_of):
  label  the reference, the flat cloth alone (clicked corners -> each point's half): ref_xyz (R <= 192, 3)
         base frame, ref_moving (R,) bool (True = on the half that folds over)
  goal   the goal, the sheet folded by hand and photographed before the run (then unfolded where it
         was): goal_xyz (R <= 192, 3) base frame
Each step: build_proprio (103) + pc_obs.featurize (live + that group, which the network gets only
from step ref_step on, 12: training masked it before) -> the network -> action_to_targets.
There is no success test (no tracked sheet), except on the sim's sheet (perception.source=sim:
training's, robot.sim.sheet.success_tolerance_m): the run stops on timeout (fold.timeout_steps),
run.duration_s, a safety trip, or a stale joint_state / point_cloud (perception.max_age_s). Publishes
joint_target, and goal_pose with a status line for the viewer (its pose: where the moving half lands,
the reference's stationary half's centre or the goal cloud's centre; identity orientation).

The policy works in the env frame (the training env's); the bus carries robot-base-frame poses.
When this node stops, it simply stops publishing: the robot node holds its last target.
"""

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))    # repo root, for deploy.*
from deploy.rigid2deform import pc_obs                                                            # noqa: E402
from deploy.rigid2deform.mode import cloud_mode, kind_of, resolve                                  # noqa: E402
from deploy.rigid2deform.fold import fold_geometry, observe, score                                  # noqa: E402
from deploy.rigid2deform.sheets import sheet_perception, sheet_source                                                 # noqa: E402
from deploy.utils.config import load_config, repo_path                                              # noqa: E402
from deploy.utils.link import (CLOUD_PORT, CLOUD_TOPIC, age, open_publisher, open_subscriber,      # noqa: E402
                               recv_cloud, recv_latest, send)
from deploy.utils.observation import build_keypoints_obs, build_proprio                              # noqa: E402
from deploy.utils.policy_net import (action_to_targets, checkpoint_kind,                 # noqa: E402
                                     load_policy_net, wait_for_inputs, wait_step)
from deploy.utils.robot_model import load_robot_model                                                # noqa: E402
from deploy.utils.spec import env_to_base, load_spec                                                 # noqa: E402

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
REF_RESEND_STEPS = 60   # goal_pose carries the (frozen) reference / goal the network took once a second


def run_fold_keypoints(cfg, spec, model, net, pub) -> None:
    """task=fold: the moving half is the object, the stationary half gives the goal; see the docstring."""
    src = sheet_source(cfg)
    size = src.sheet_size(cfg)   # None: the source measures it (cloth: its clicked corners), from the first message

    dt = spec["policy_dt"]
    max_steps = int(round(cfg.run.duration_s / dt))
    timeout_steps = cfg.fold.timeout_steps or spec["episode_length_steps"]

    bus = cfg.bus
    sub_state = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
    sub_object = open_subscriber(bus.host, bus.object_pose_port, src.TOPIC)

    print(f"[policy] fold: waiting for robot.py ready (hand home) and {src.TOPIC} ...", flush=True)
    joints, msg = wait_for_inputs(sub_state, sub_object)
    if size is None:
        size = src.measured_size(msg)
    geom = fold_geometry(spec, size)
    if cfg.fold.success_tolerance_m is not None:   # the success test's corner distance (training: keypoint_tolerance)
        geom["tolerance"] = float(cfg.fold.success_tolerance_m)
    sheet = src.init(cfg, spec, geom)
    lift = sheet["target_lift"]
    # older perception = lost: the source's own limit if it has one (CoTracker answers in batches)
    max_age = src.max_age_s(sheet) if hasattr(src, "max_age_s") else cfg.perception.max_age_s

    def status(sc: dict, s: dict) -> str:
        """goal_pose's line for the viewer."""
        return (f"fold error (corners, worst): **{100 * sc['fold_error_real']:.1f} cm** "
                f"(success below {100 * geom['tolerance']:.1f} cm) · footprint {sc['footprint']:.2f} "
                f"(at most {geom['max_footprint']:.2f}) · {s['status']}")

    print(f"[policy] fold: {sheet['describe']}, sheet {100 * geom['size']:.1f} cm", flush=True)
    s = src.start(sheet, msg)
    sc = score(geom, observe(geom, s["particles"]), lift)
    print(f"[policy] fold: sheet found ({s['status']}), fold error {100 * sc['fold_error_real']:.1f} cm, "
          f"footprint {sc['footprint']:.2f}", flush=True)

    prev_targets = joints["q"].copy()
    net.warm_up()   # the first call is slow; then forgotten

    stop_reason = "duration"
    step = 0
    print(f"[policy] running for {cfg.run.duration_s} s (episode {timeout_steps * dt:.0f} s); Ctrl-C stops", flush=True)
    t_next = time.perf_counter()
    try:
        for step in range(max_steps):
            # 1. newest inputs
            joints = recv_latest(sub_state) or joints
            msg = recv_latest(sub_object) or msg
            if joints.get("tripped"):
                stop_reason = f"robot safety trip: {joints['tripped']}"
                break
            if age(joints) > max_state_age:
                stop_reason = f"joint_state {1000 * age(joints):.0f} ms old"
                break
            if age(msg) > max_age:
                stop_reason = f"{src.TOPIC} {1000 * age(msg):.0f} ms old"
                break
            s = src.update(sheet, msg, s)
            if s["stop"]:
                stop_reason = s["stop"]
                break
            o = observe(geom, s["particles"])
            sc = score(geom, o, lift)

            # 2. the state the last targets produced: folded / timeout end the episode
            if step > 0:
                if sc["folded"]:
                    stop_reason = "folded"
                    break
                if step >= timeout_steps:
                    stop_reason = "episode timeout"
                    break

            # 3. observation -> network -> targets
            obs = build_keypoints_obs(spec, model, joints["q"], joints["dq"], prev_targets, o["object_pos"], o["object_quat"],
                                      o["goal_pos"], o["goal_quat_obs"], geom["object_scales"],
                                      keypoints=(o["object_kp"], o["goal_kp"]))
            action = net.act(obs)
            targets = action_to_targets(spec, prev_targets, action)
            prev_targets = targets

            # 4. publish
            now = time.time()
            send(pub, "joint_target", {"seq": step, "t": now, "targets": targets})
            goal = {"seq": step, "t": now, "goal_index": 0, "fold_error": sc["fold_error_real"],
                    "fold_error_train": sc["fold_error"], "footprint": sc["footprint"],
                    "status": status(sc, s), **s["info"]}
            if s["goal_mesh_pose"] is not None:
                goal["pos"], goal["quat_wxyz"] = env_to_base(spec, *s["goal_mesh_pose"])
            else:   # no mesh for the goal: the fold target's centre, the folded orientation
                goal["pos"], goal["quat_wxyz"] = env_to_base(spec, o["goal_pos"], o["goal_quat_true"])
            # the 4 keypoints the policy observed and their goals (keypoints_rel_goal), base frame
            goal["object_kp"] = env_to_base(spec, o["object_kp"], IDENTITY)[0]
            goal["goal_kp"] = env_to_base(spec, o["goal_kp"], IDENTITY)[0]
            send(pub, "goal_pose", goal)

            t_next = wait_step(t_next, dt, step)   # -> 60 Hz
    except KeyboardInterrupt:
        stop_reason = "Ctrl-C"
    finally:
        pub.close(linger=0)

    print(f"[policy] stopped ({stop_reason}) after {step * dt:.1f} s: fold error {100 * sc['fold_error_real']:.1f} cm "
          f"(success below {100 * geom['tolerance']:.1f}), footprint {sc['footprint']:.2f} "
          f"(success at most {geom['max_footprint']:.2f})", flush=True)


def wait_for_sim_reset(sub_state, sub_cloud, pub, episode: int, pose=None,
                       timeout_s: float = 120.0) -> tuple[dict, dict]:
    """Ask robot.py for the sim's next episode (sim_reset, again every second) and wait for it: a ready
    joint_state and a point_cloud (with its new goal / reference) of that episode."""
    state = cloud = None
    t_end, ask = time.time() + timeout_s, 0.0
    payload = {"seq": episode, "episode": episode}
    if pose is not None:
        payload["pose"] = [float(v) for v in pose]
    while state is None or cloud is None or age(state) > 0.04 or age(cloud) > 0.2:
        now = time.time()
        if now > t_end:
            raise SystemExit(f"[policy] no sim reset for episode {episode} after {timeout_s:.0f} s")
        if now >= ask:
            send(pub, "sim_reset", {**payload, "t": now})
            ask = now + 1.0
        new = recv_latest(sub_state)
        if new is not None and new.get("ready") and new.get("episode") == episode:
            state = new
        got = recv_cloud(sub_cloud, newest=True)
        if got is not None and got.get("sim_episode") == episode:
            cloud = got
        time.sleep(0.005)
    return state, cloud


def non_live_group(msg: dict, pc: dict) -> dict:
    """point_cloud's reference (mode label) or goal (mode goal), as pc_obs.featurize's keyword arguments
    ("group"), with "centre" (where the moving half lands, base frame) and "describe"; SystemExit if the
    message does not carry it."""
    def points(key: str) -> np.ndarray:
        xyz = np.asarray(msg[key], dtype=np.float64).reshape(-1, 3)
        if not 0 < len(xyz) <= pc_obs.N_REF:
            raise SystemExit(f"[policy] point_cloud {key}: {len(xyz)} points (want 1 to {pc_obs.N_REF})")
        return xyz

    if pc_obs.mode_of(pc) == "label":
        if "ref_xyz" not in msg or "ref_moving" not in msg:
            raise SystemExit("[policy] point_cloud carries no reference (ref_xyz, ref_moving), which this "
                             "mode label checkpoint needs: the perception node takes it at its start (click the "
                             "flat cloth's corners); see this file's docstring")
        xyz, moving = points("ref_xyz"), np.asarray(msg["ref_moving"], dtype=bool).reshape(-1)
        if len(moving) != len(xyz):
            raise SystemExit(f"[policy] point_cloud reference: {len(xyz)} points, {len(moving)} labels")
        if moving.all() or not moving.any():
            raise SystemExit(f"[policy] point_cloud reference: all {len(xyz)} points on one half")
        return {"group": {"ref_base": xyz, "ref_moving": moving}, "centre": xyz[~moving].mean(axis=0),
                "name": "reference", "describe": f"reference {len(xyz)} points ({int(moving.sum())} moving, "
                                                 f"{int((~moving).sum())} stationary)"}
    if "goal_xyz" not in msg:
        raise SystemExit("[policy] point_cloud carries no goal (goal_xyz), which this mode goal checkpoint "
                         "needs: the perception node takes it at its start (the sheet folded by hand); see this "
                         "file's docstring")
    xyz = points("goal_xyz")
    return {"group": {"goal_base": xyz}, "centre": xyz.mean(axis=0), "name": "goal",
            "describe": f"goal {len(xyz)} points (the folded sheet)"}


def taken_points(pick: np.ndarray, group: dict, step: int, ref_step: int) -> dict:
    """What the network took this step, for goal_pose (the viewer's "only the points the policy takes"):
    taken_idx, the live points' rows in the cloud of cloud_seq (pc_obs.live_pick; indices, as the points
    themselves would double a recording); and, every REF_RESEND_STEPS from ref_step, the reference / goal
    group as featurize got it (taken_ref_xyz base frame, 0.1 mm; taken_ref_moving in mode label)."""
    out = {"taken_idx": pick}
    ref = group.get("ref_base", group.get("goal_base"))   # group is {} before ref_step
    if ref is not None and (step - ref_step) % REF_RESEND_STEPS == 0:
        out["taken_ref_xyz"] = np.round(ref, 4)
        if "ref_moving" in group:
            out["taken_ref_moving"] = group["ref_moving"]
    return out


def check_cameras(pc: dict, cameras, where: str) -> None:
    """SystemExit unless the live cloud comes from the cameras the checkpoint's was trained on."""
    want = pc_obs.cameras_of(pc)
    if tuple(cameras) != want:
        raise SystemExit(f"[policy] {where}: the live cloud from camera(s) {list(cameras)}, the network was trained "
                         f"on {list(want)}: give perception/main.py perception.pointcloud.cameras=[{','.join(want)}]")


def check_manipuland_only(pc: dict, msg: dict, where: str) -> None:
    """SystemExit unless the live cloud has the robot's points dropped exactly when the checkpoint's had."""
    def what(cloth_only: bool) -> str:
        return "the cloth alone" if cloth_only else "cloth, hand and arm"

    want = pc_obs.manipuland_only(pc)
    got = bool(msg.get("manipuland_only", False))   # older messages carry no flag: the robot was kept
    if got != want:
        raise SystemExit(f"[policy] {where}: the live cloud is {what(got)}, the network was trained on "
                         f"{what(want)}: give perception/main.py perception.pointcloud.manipuland_only="
                         f"{str(want).lower()}")


def run_fold_cloud(cfg, spec, model, net, pub) -> None:
    """task=fold with a point-cloud policy; see the docstring."""
    pc = net.cloud
    n_live = pc_obs.n_live(pc)
    ref_step = int(pc["ref_step"])
    dt = spec["policy_dt"]
    max_steps = int(round(cfg.run.duration_s / dt))
    timeout_steps = cfg.fold.timeout_steps or spec["episode_length_steps"]
    # Real hardware uses strict staleness cutoffs; sim allows brief physics/raycast spikes
    max_age = (max(0.5, float(cfg.perception.max_age_s))
               if cfg.robot.arm == "sim" else float(cfg.perception.max_age_s))
    max_state_age = (max(0.5, float(cfg.policy.joint_state_max_age_s))
                     if cfg.robot.arm == "sim" else float(cfg.policy.joint_state_max_age_s))

    bus = cfg.bus
    sub_state = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
    sub_cloud = open_subscriber(bus.host, bus[CLOUD_PORT], CLOUD_TOPIC, latest_only=False)

    # the sim with a sheet: run.episodes of them, robot.py resetting the robot and the sheet between them
    # (run.episodes=0: interactive mode, waiting for viewer.py's Sim Scene controls between episodes)
    sim_sheet = cfg.robot.arm == "sim" and cfg.robot.sim.sheet.enabled
    raw_episodes = cfg.run.get("episodes")
    interactive = sim_sheet and raw_episodes == 0
    episodes = 1 if not sim_sheet else (0 if interactive else int(raw_episodes or 1))
    ctrl_port = cfg.robot.sim.get("control_port") if sim_sheet else None
    sub_ctrl = open_subscriber(bus.host, int(ctrl_port), "sim_control", latest_only=False) if ctrl_port else None
    rng = np.random.default_rng()
    ctrl_state = {"paused": False, "auto_repeat": False, "pending_reset": None}

    def poll_control() -> None:
        while sub_ctrl is not None and (msg := recv_latest(sub_ctrl)) is not None:
            act = msg.get("action")
            if act == "pause":
                ctrl_state["paused"] = bool(msg.get("paused", True))
            elif act == "auto_repeat":
                ctrl_state["auto_repeat"] = bool(msg.get("enabled", False))
            elif act in ("reset_run", "random_run"):
                ctrl_state["pending_reset"] = {"pose": msg.get("pose"), "start_paused": False}
                ctrl_state["paused"] = False
            elif act == "place_only":
                ctrl_state["pending_reset"] = {"pose": msg.get("pose"), "start_paused": True}
                ctrl_state["paused"] = True

    def play(joints: dict, cloud: dict, non_live: dict) -> tuple[str, int, float | None, dict, dict]:
        """One episode from (joints, cloud): (why it stopped, steps, the mean point_cloud age, last joints, last cloud)."""
        net.reset()                                           # fresh LSTM hidden state for every episode
        ref_seq = cloud["seq"]
        centre, name = non_live["centre"], non_live["name"]   # goal_pose: where the moving half lands
        prev_targets = joints["q"].copy()
        stop_reason, step, n_ages, sum_age = "duration", 0, 0, 0.0
        was_paused = ctrl_state["paused"]
        t_next = time.perf_counter()
        while step < max_steps:
            # 1. newest inputs + interactive controls
            poll_control()
            joints = recv_latest(sub_state) or joints
            cloud = recv_cloud(sub_cloud, newest=True) or cloud
            if ctrl_state["pending_reset"] is not None:
                stop_reason = "user reset"
                break
            if age(joints) > max_state_age:
                stop_reason = f"joint_state {1000 * age(joints):.0f} ms old"
                break
            if age(cloud) > max_age:
                stop_reason = f"{CLOUD_TOPIC} {1000 * age(cloud):.0f} ms old"
                break
            if ctrl_state["paused"]:
                was_paused = True
                now = time.time()
                send(pub, "goal_pose", {
                    "seq": step, "t": now, "goal_index": 0, "pos": centre, "quat_wxyz": IDENTITY,
                    "status": f"**PAUSED** (episode {episode + 1}) · uncheck Pause or click Reset & Run in Sim Scene"})
                time.sleep(dt)
                t_next = time.perf_counter()
                continue
            if was_paused:
                was_paused = False
                prev_targets = joints["q"].copy()     # resume smoothly from measured pose
                t_next = time.perf_counter()
            if joints.get("tripped"):
                stop_reason = f"robot safety trip: {joints['tripped']}"
                break
            if step >= timeout_steps:
                stop_reason = "episode timeout"
                break
            if cloud.get("sim_folded"):               # perception.source=sim: training's success test held
                stop_reason = (f"folded: the sim sheet's corners {100 * cloud['sim_fold_error']:.1f} cm from "
                               f"their targets, footprint {cloud['sim_footprint']:.2f}")
                break

            # 2. observation -> network -> targets
            proprio = build_proprio(spec, model, joints["q"], joints["dq"], prev_targets)
            group = non_live["group"] if step >= ref_step else {}
            xyz = np.asarray(cloud["xyz"])
            pick = pc_obs.live_pick(len(xyz), pc, rng)
            points, mask = pc_obs.featurize(xyz[pick], pc, **group)
            action = net.act((proprio, points, mask))
            targets = action_to_targets(spec, prev_targets, action)
            prev_targets = targets

            # 3. publish
            now = time.time()
            n_ages, sum_age = n_ages + 1, sum_age + age(cloud)
            send(pub, "joint_target", {"seq": step, "t": now, "targets": targets})
            ep_label = (f" · episode {episode + 1}" if interactive
                        else (f" · episode {episode + 1} of {episodes}" if episodes > 1 else ""))
            send(pub, "goal_pose", {
                "seq": step, "t": now, "goal_index": 0, "pos": centre, "quat_wxyz": IDENTITY,
                "cloud_points": int(mask[:n_live].sum()), "cloud_seq": cloud["seq"],
                "cloud_age": age(cloud), "reference_in": bool(step >= ref_step), "reference_seq": ref_seq,
                **taken_points(pick, group, step, ref_step),
                "status": (f"point-cloud policy · live cloud **{int(mask[:n_live].sum())}** points, "
                           f"{1000 * age(cloud):.0f} ms old · {name} "
                           f"{int(mask[n_live:].sum()) if step >= ref_step else 0} points "
                           f"({'in' if step >= ref_step else f'from step {ref_step}'}) · "
                           + (f"sim sheet: corners **{100 * cloud['sim_fold_error']:.1f} cm** off, footprint "
                              f"{cloud['sim_footprint']:.2f}" if "sim_fold_error" in cloud else "no success test")
                           + ep_label)})

            t_next = wait_step(t_next, dt, step)   # -> 60 Hz
            step += 1
        return stop_reason, step, (sum_age / n_ages if n_ages else None), joints, cloud

    results = []
    episode = 0
    try:
        while interactive or episode < episodes or ctrl_state["pending_reset"] is not None:
            if episode == 0:
                print(f"[policy] fold (point cloud): waiting for robot.py ready (hand home) and {CLOUD_TOPIC} ...",
                      flush=True)
                joints, cloud = wait_for_inputs(sub_state, sub_cloud, recv_object=lambda s: recv_cloud(s, newest=True),
                                                what=CLOUD_TOPIC)
                # older recordings' messages carry no cameras: they all came from both
                check_cameras(pc, cloud.get("cameras", pc_obs.CAMERAS), CLOUD_TOPIC)
                check_manipuland_only(pc, cloud, CLOUD_TOPIC)
            else:
                req = ctrl_state["pending_reset"]
                ctrl_state["pending_reset"] = None
                pose = req["pose"] if req is not None else None
                if req is not None:
                    ctrl_state["paused"] = req["start_paused"]
                which = f"episode {episode + 1}" if interactive else f"episode {episode + 1} of {episodes}"
                print(f"[policy] {which}: asking robot.py for a sim reset ...", flush=True)
                joints, cloud = wait_for_sim_reset(sub_state, sub_cloud, pub, episode, pose=pose)
            non_live = non_live_group(cloud, pc)   # frozen for the episode: taken once, at its start
            non_live["group"] = pc_obs.non_live_points(non_live["group"], pc, rng)
            print(f"[policy] fold (point cloud, mode {pc_obs.mode_of(pc)}): {non_live['describe']}, the network gets it "
                  f"from step {ref_step} ({pc_obs.n_ref(pc)} of them); live cloud {len(cloud['xyz'])} points (the "
                  f"network takes {n_live}, camera(s) {', '.join(pc_obs.cameras_of(pc))}"
                  f"{', the cloth alone' if pc_obs.manipuland_only(pc) else ''})", flush=True)
            if episode == 0:
                net.warm_up()
                test = ("the sim sheet's fold test ends it" if "sim_fold_error" in cloud
                        else "no success test: stop it yourself")
                mode_str = "; interactive mode (Sim Scene in viewer)" if interactive else (
                    f"; {episodes} episodes" if episodes > 1 else "")
                print(f"[policy] running for {cfg.run.duration_s} s (episode {timeout_steps * dt:.0f} s; {test}"
                      f"{mode_str}); Ctrl-C stops", flush=True)
            stop_reason, step, mean, joints, cloud = play(joints, cloud, non_live)
            results.append((stop_reason, step * dt))
            mean_age = f", point_cloud {1000 * mean:.0f} ms old on average" if mean is not None else ""
            which = (f" episode {episode + 1}" if interactive
                     else (f" episode {episode + 1} of {episodes}" if episodes > 1 else ""))
            print(f"[policy]{which} stopped ({stop_reason}) after {step * dt:.1f} s{mean_age}", flush=True)
            if stop_reason.startswith(("joint_state", CLOUD_TOPIC)):   # a node is gone: no more episodes
                break
            episode += 1
            if interactive and ctrl_state["pending_reset"] is None and not ctrl_state["auto_repeat"]:
                print("[policy] interactive: waiting for Reset & Run in viewer (Ctrl-C stops) ...", flush=True)
                idle_seq, last_send = 0, 0.0
                while ctrl_state["pending_reset"] is None and not ctrl_state["auto_repeat"]:
                    poll_control()
                    joints = recv_latest(sub_state) or joints
                    cloud = recv_cloud(sub_cloud, newest=True) or cloud
                    if age(joints) > max(1.0, cfg.policy.joint_state_max_age_s) or age(cloud) > max(1.0, max_age):
                        stop_reason = "node stopped"
                        break
                    now = time.time()
                    if now - last_send >= 0.1:
                        send(pub, "goal_pose", {
                            "seq": idle_seq, "t": now, "goal_index": 0, "pos": non_live["centre"],
                            "quat_wxyz": IDENTITY,
                            "status": f"**IDLE** ({stop_reason}) · click Reset & Run or Random & Run in Sim Scene"})
                        idle_seq, last_send = idle_seq + 1, now
                    time.sleep(0.01)
                if stop_reason == "node stopped":
                    break
    except KeyboardInterrupt:
        print("[policy] stopped (Ctrl-C)", flush=True)
    finally:
        pub.close(linger=0)
        if sub_ctrl is not None:
            sub_ctrl.close(linger=0)
    if (interactive or episodes > 1) and results:
        folded = [t for why, t in results if why.startswith("folded")]
        print(f"[policy] {len(folded)} of {len(results)} episodes folded"
              + (f", in {np.mean(folded):.1f} s on average" if folded else "") + "; the others: "
              + (", ".join(why.split(":")[0] for why, _ in results if not why.startswith("folded")) or "none"),
              flush=True)


# config.yaml `task` -> the loop of each kind of network (policy_net.py) -> fn(cfg, spec, model, net, pub)
TASKS = {"fold": {"keypoints": run_fold_keypoints, "pointcloud": run_fold_cloud}}


def check(cfg) -> None:
    """The config's task, mode, checkpoint and object, before anything starts (run.py calls it too)."""
    if cfg.task not in TASKS:
        raise SystemExit(f"[policy] task={cfg.task}: {' | '.join(TASKS)}")
    mode = resolve(cfg)
    kind = checkpoint_kind(repo_path(cfg.policy.checkpoint))
    if kind != kind_of(mode):
        raise SystemExit(f"[policy] mode={mode} takes a {kind_of(mode)} network; {cfg.policy.checkpoint} is a {kind} "
                         "one: give another mode, or policy.checkpoint=null for the mode's default")
    if kind not in TASKS[cfg.task]:
        raise SystemExit(f"[policy] task={cfg.task} has no loop for a {kind} policy ({cfg.policy.checkpoint})")
    if kind == "keypoints":
        sheet_source(cfg).check(cfg)   # object.name: one implemented perception, the objects it needs
        if sheet_perception(cfg) != mode:
            raise SystemExit(f"[policy] mode={mode}, but object.name={list(cfg.object.name)} is tracked by "
                             f"{sheet_perception(cfg)}: give mode={sheet_perception(cfg)} or other objects")
        return
    if CLOUD_PORT not in cfg.bus:
        raise SystemExit(f"[policy] a point-cloud policy needs bus.{CLOUD_PORT} (its perception's port)")
    spec = load_spec(repo_path(cfg.spec_path))
    net = load_policy_net(cfg, num_actions=len(spec["joint_names"]), kinds=("pointcloud",))
    pc_obs.check_supported(net.cloud, net.point_dim)   # a cloud pc_obs.py builds
    if pc_obs.mode_of(net.cloud) != cloud_mode(mode):
        raise SystemExit(f"[policy] mode={mode}, but {cfg.policy.checkpoint} is a {pc_obs.mode_of(net.cloud)} "
                         f"network: give mode=pc_{pc_obs.mode_of(net.cloud)} or policy.checkpoint=null")


def main() -> None:
    cfg = load_config(path=HERE / "config.yaml")
    check(cfg)
    # publish port first: subscribers (recorder, viewer) connect while the network loads,
    # so they get the first message too
    pub = open_publisher(cfg.bus.policy_port)
    spec = load_spec(repo_path(cfg.spec_path))
    model = load_robot_model(spec)
    net = load_policy_net(cfg, num_actions=len(spec["joint_names"]), kinds=tuple(TASKS[cfg.task]))
    TASKS[cfg.task][net.kind](cfg, spec, model, net, pub)


if __name__ == "__main__":
    main()
