"""The perception node: the object pose in the robot base frame, published over ZMQ (object_pose).

perception.source=camera (default): RealSense -> FoundationPose. Runs in the FoundationPose
environment on the robot PC (needs its GPU), from the repo root:

    ~/miniconda3/envs/foundationpose/bin/python deploy/nodes/perception.py config=deploy/<task>/config.yaml

  It opens the camera the extrinsics file was calibrated for (its camera_serial), and refuses another.
  1. First frame: an OpenCV window opens; click 4 corners of a box around the object, SAM turns it
     into a mask, FoundationPose registers the pose. The window then closes. With a list in
     object.name, once per object, in the list's order (the terminal says which).
  2. Every later frame: FoundationPose tracks from the last pose; the pose goes out over ZMQ, and
     the color image (camera_image) at image_hz for the viewer. object_pose is the first object's (the
     policy's); with a list in object.name, object_poses also carries every tracked object. Each object
     costs one FoundationPose step per frame; perception.parallel_track runs them in threads, one CUDA
     stream each, so they overlap on the GPU. The status line prints the tracking time per frame.
  3. With perception.frame_stream (default on), a thread sends every camera frame raw (camera_frame,
     camera_frame_port) at the camera's fps, whatever FoundationPose's speed; recorder.py
     record.camera=true encodes them to an mp4. Nothing listening: the frames are dropped.

  Follows upstream's live_tracking.py (github.com/kushal2000/FoundationPose, RealSense, UDP), with
  ZMQ instead of UDP. Frames: FoundationPose gives T_cam_obj (cam =
  the color optical frame, as calibrate_compare.py calibrates it); T_base_obj = T_base_cam @ T_cam_obj.

perception.source=fake: a fixed pose (perception.fake_pose_base), no camera, to test without one:

    .venv_deploy/bin/python deploy/nodes/perception.py config=deploy/simtoolreal/config.yaml perception.source=fake

  Objects after the first: 15 cm further along base x each. An object whose perception
  (objects.<name>.perception) is not foundationpose is refused. A task that needs its objects placed
  relative to each other has its own fake sender (deploy/rigid2deform/fake_perception.py).

perception.source=sim: the rigid object of the MuJoCo deploy sim (robot.arm=sim robot.hand=sim with
robot.sim.object.enabled), from robot.py's sim_state, so the policy runs closed loop in the sim:

    .venv_deploy/bin/python deploy/nodes/perception.py config=deploy/simtoolreal/config.yaml perception.source=sim
"""

import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import load_config, object_meshes, object_names, repo_path                      # noqa: E402
from deploy.utils.link import DEPTH_PORT, FRAME_PORT, encode_jpeg, open_publisher, send, send_frame, send_object_poses   # noqa: E402


def publish_fake(cfg, pub) -> None:
    """A fixed pose at fake_hz, until Ctrl-C. Objects after the first: 15 cm further along base x each."""
    p = cfg.perception
    names = object_names(cfg)
    pose = np.asarray(p.fake_pose_base, dtype=float)
    pos = np.array([pose[:3] + [0.15 * i, 0.0, 0.0] for i in range(len(names))])
    quat = np.tile(pose[3:] / np.linalg.norm(pose[3:]), (len(names), 1))
    print(f"[perception] fake: {names}, pos {pos.tolist()}, quat_wxyz {quat[0]} at {p.fake_hz} Hz. "
          "Ctrl-C stops.", flush=True)
    seq = 0
    while True:
        send_object_poses(pub, seq, time.time(), names, pos, quat)
        seq += 1
        time.sleep(1.0 / p.fake_hz)


def publish_sim(cfg, pub) -> None:
    """perception.source=sim: the rigid object of the MuJoCo deploy sim (robot.arm=sim, robot.sim.object), as
    object_pose, from robot.py's sim_state (robot.sim.state_port), every state message, until Ctrl-C. The
    pose is the sim body's, which is the mesh's own frame: what FoundationPose reports on the real robot."""
    from deploy.utils.link import open_subscriber, recv_latest
    names = object_names(cfg)[:1]
    sub = open_subscriber(cfg.bus.host, int(cfg.robot.sim.state_port), "sim_state")
    print(f"[perception] sim: {names[0]} from sim_state on port {cfg.robot.sim.state_port}. Ctrl-C stops.", flush=True)
    # optional realism (perception.sim_delay_s / sim_pos_noise_m / sim_rot_noise_deg): the pose published this
    # long after the sim had it, with Gaussian position and rotation noise, as FoundationPose's
    p = cfg.perception
    delay = float(p.get("sim_delay_s") or 0.0)
    pos_sd, rot_sd = float(p.get("sim_pos_noise_m") or 0.0), np.radians(float(p.get("sim_rot_noise_deg") or 0.0))
    if delay or pos_sd or rot_sd:
        print(f"[perception] sim: delay {delay * 1e3:.0f} ms, noise {pos_sd * 1e3:.1f} mm / {np.degrees(rot_sd):.1f} deg",
              flush=True)
    rng, queue = np.random.default_rng(), []
    seq, warned = 0, False
    while True:
        msg = recv_latest(sub)
        now = time.time()
        if msg is not None:
            if msg.get("object") is None:
                if not warned:
                    print("[perception] sim_state has no object: is robot.sim.object.enabled true?", flush=True)
                    warned = True
            else:
                queue.append((now, np.asarray(msg["object"], dtype=float)))
        if not queue or queue[0][0] > now - delay:
            time.sleep(0.002)
            continue
        while len(queue) > 1 and queue[1][0] <= now - delay:   # the newest pose at least `delay` old
            queue.pop(0)
        o = queue.pop(0)[1]
        pos, quat = o[:3], o[3:] / np.linalg.norm(o[3:])
        if pos_sd:
            pos = pos + rng.normal(0.0, pos_sd, 3)
        if rot_sd:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            half = 0.5 * rng.normal(0.0, rot_sd)
            dq = np.r_[np.cos(half), np.sin(half) * axis]
            w1, x1, y1, z1 = dq
            w2, x2, y2, z2 = quat
            quat = np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                             w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])
        send_object_poses(pub, seq, now, names, pos[None], quat[None])
        seq += 1


def track_camera(cfg, pub) -> None:
    """RealSense -> FoundationPose, until Ctrl-C."""
    from deploy.calibration.realsense import RealSense

    p = cfg.perception
    if p.foundationpose_dir is None or p.extrinsics is None:
        raise SystemExit("[perception] set perception.foundationpose_dir and perception.extrinsics "
                         "(config.yaml or the command line)")
    fp_dir = Path(p.foundationpose_dir).expanduser()
    if not (fp_dir / "estimater.py").is_file():
        raise SystemExit(f"[perception] perception.foundationpose_dir={fp_dir}: no estimater.py there")
    calib_path = repo_path(p.extrinsics)
    calib = json.loads(calib_path.read_text())
    T_base_cam = np.asarray(calib["T_base_cam"], dtype=float)  # extrinsics
    calib_serial = calib.get("camera_serial")
    names, mesh_paths = object_names(cfg), object_meshes(cfg)

    # the extrinsics belong to one camera: open that one, and refuse another
    serial = p.camera_serial or calib_serial
    if calib_serial is not None and serial != calib_serial:
        raise SystemExit(f"[perception] perception.camera_serial={serial}, but {calib_path.name} is for "
                         f"camera {calib_serial}")
    cam = RealSense(serial=serial, width=p.camera_width, height=p.camera_height, fps=p.camera_fps)
    cam.start()
    K = cam.K()  # intrinsics
    print(f"[perception] {cam.name} {cam.serial}, {p.camera_width}x{p.camera_height} at {p.camera_fps} fps, "
          f"extrinsics {calib_path.name}, meshes {[m.name for m in mesh_paths]}", flush=True)
    # perception.extrinsics_second: a second camera, its own FoundationPose per object; the two poses fused (PoseFuser)
    second = None
    if p.get("extrinsics_second"):
        calib2_path = repo_path(p.extrinsics_second)
        calib2 = json.loads(calib2_path.read_text())
        serial2 = calib2.get("camera_serial")
        if serial2 is None or serial2 == serial:
            raise SystemExit(f"[perception] {calib2_path.name}: camera_serial {serial2}, it must be another camera")
        cam2 = RealSense(serial=serial2, width=p.camera_width, height=p.camera_height, fps=p.camera_fps)
        cam2.start()
        second = {"cam": cam2, "K": cam2.K(), "T_base_cam": np.asarray(calib2["T_base_cam"], dtype=float),
                  "name": calib2_path.name}
        print(f"[perception] second camera {cam2.name} {cam2.serial}, extrinsics {calib2_path.name}; "
              f"poses fused (PoseFuser: learned offset, jump-weighted blend, lost-tracker restart)",
              flush=True)
    parallel = p.parallel_track and len(names) > 1
    ests = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=parallel)
    if second is not None:
        second["ests"] = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=False)
    tracker = ParallelTracker(ests) if parallel else None
    stop_frames = threading.Event()
    debug = DebugRecorder(repo_path(p.debug_dir), names, mesh_paths, p.camera_fps) if p.get("debug_dir") else None

    # Foam pad geometry (used by workspace bounds check and depth-mask auto re-registration)
    foam_cfg = cfg.robot.sim.get("foam") if cfg.get("robot") and cfg.robot.get("sim") else None
    pad_center = tuple(float(v) for v in (foam_cfg.get("center") or (0.018, -0.512))) if foam_cfg else (0.018, -0.512)
    pad_size = tuple(float(v) for v in (foam_cfg.get("size") or (0.57, 0.39))) if foam_cfg else (0.57, 0.39)
    tbl_cfg = cfg.robot.sim.get("table") if cfg.get("robot") and cfg.robot.get("sim") else None
    pad_z = float(tbl_cfg.get("table_top_z", 0.327)) if tbl_cfg else 0.327

    use_fit = bool(p.get("fit_check", True))
    fit_checker = (DepthFitChecker(mesh_paths, pad_center=pad_center, pad_size=pad_size, pad_z=pad_z,
                                   tol_m=float(p.get("fit_tol_mm", 10.0)) * 1e-3,
                                   min_inlier=float(p.get("fit_min_inlier", 0.30)),
                                   max_bg=float(p.get("fit_max_bg", 0.30)),
                                   min_vis_inlier=float(p.get("fit_min_vis_inlier", 0.55)))
                   if use_fit else None)
    auto_reg = bool(p.get("auto_register", False))
    auto_rereg = bool(p.get("auto_reregister", True)) and use_fit
    rereg_period = float(p.get("reregister_period_s", 0.4))
    hold_s = float(p.get("fuse_hold_s", 0.30))
    detectors = [PadObjectDetector(m, pad_center=pad_center, pad_size=pad_size) for m in mesh_paths] if (auto_reg or auto_rereg) else None
    planes1 = [None] * len(names)
    planes2 = [None] * len(names)

    if p.frame_stream:
        threading.Thread(target=stream_frames, args=(cam, cfg.bus[FRAME_PORT], stop_frames), daemon=True).start()
    if p.get("depth_stream"):
        threading.Thread(target=stream_depth, args=(cam, cfg.bus[DEPTH_PORT], K, stop_frames), daemon=True).start()
    try:
        # 1. register on the first frame (and fit each camera's foam pad plane for automatic recovery)
        T_cam_last = [None] * len(names)   # each object's newest T_cam_obj
        for i, (name, est) in enumerate(zip(names, ests)):
            rgb, depth, t = cam.latest_rgbd()
            if detectors is not None and planes1[i] is None:
                planes1[i] = detectors[i].fit_plane(depth, K, T_base_cam)
            mask = None
            if auto_reg and detectors is not None and planes1[i] is not None:
                mask, dinfo = detectors[i].detect(depth, K, T_base_cam, planes1[i])
                if mask is not None:
                    print(f"[perception] {name}: auto-detected mask on first camera ({dinfo})", flush=True)
            if mask is None:
                print(f"[perception] object {i + 1}/{len(names)}: {name}. Click 4 corners of a box around it.",
                      flush=True)
                mask = select_mask(rgb)
            t0 = time.time()
            T_cam_last[i] = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=p.register_iters)
            fit_msg = ""
            if fit_checker is not None:
                fc = fit_checker.check(i, est, T_cam_last[i], T_base_cam @ T_cam_last[i], depth, K)
                fit_msg = f" (fit ok={fc['ok']} inlier={fc['inlier']:.2f} bg={fc['bg']:.2f})"
            print(f"[perception] {name} registered in {time.time() - t0:.2f} s{fit_msg}.", flush=True)
            if second is not None:
                rgb2, depth2, _ = second["cam"].latest_rgbd()
                if detectors is not None and planes2[i] is None:
                    planes2[i] = detectors[i].fit_plane(depth2, second["K"], second["T_base_cam"])
                mask2 = None
                if auto_reg and detectors is not None and planes2[i] is not None:
                    mask2, dinfo2 = detectors[i].detect(depth2, second["K"], second["T_base_cam"], planes2[i])
                    if mask2 is not None:
                        print(f"[perception] {name}: auto-detected mask on second camera ({dinfo2})", flush=True)
                if mask2 is None:
                    print(f"[perception] {name}, SECOND camera ({second['name']}): click 4 corners of a box around it.",
                          flush=True)
                    mask2 = select_mask(rgb2)
                T2_init = second["ests"][i].register(K=second["K"], rgb=rgb2, depth=depth2, ob_mask=mask2,
                                                     iteration=p.register_iters)
                fit_msg2 = ""
                if fit_checker is not None:
                    fc2 = fit_checker.check(i, second["ests"][i], T2_init, second["T_base_cam"] @ T2_init, depth2, second["K"])
                    fit_msg2 = f" (fit ok={fc2['ok']} inlier={fc2['inlier']:.2f} bg={fc2['bg']:.2f})"
                print(f"[perception] {name} registered on the second camera{fit_msg2}.", flush=True)
        print(f"[perception] tracking{' in parallel' if parallel else ''}"
              f"{' with both cameras' if second is not None else ''}"
              f"{' [depth fit + auto-recovery]' if use_fit else ''}. Ctrl-C stops.", flush=True)
        fuser = (PoseFuser(len(names), p.fuse_sigma_mm, p.fuse_lost_mm, p.fuse_lost_deg, p.fuse_lost_frames)
                 if second is not None else None)
        last_good = [T_base_cam @ T for T in T_cam_last]
        last_valid_t = [t] * len(names)
        last_rereg_t = [0.0] * len(names)
        single_bad = [0] * len(names)
        rereg_count = [0] * len(names)
        held_warned = [False] * len(names)

        # 2. track every new frame
        seq, last_t, n, t_print, t_image, track_s = 0, t, 0, time.time(), 0.0, 0.0
        while True:
            rgb, depth, t = cam.latest_rgbd()
            if t == last_t:            # no new camera frame yet
                time.sleep(0.002)
                continue
            last_t = t
            t0 = time.perf_counter()
            if tracker is not None:
                T_cam_last = tracker.track(rgb, depth, K, p.track_iters)
            else:
                T_cam_last = [est.track_one(rgb=rgb, depth=depth, K=K, iteration=p.track_iters) for est in ests]
            T_base_objs = [T_base_cam @ T for T in T_cam_last]
            fit1 = ([fit_checker.check(i, ests[i], T_cam_last[i], T_base_objs[i], depth, K) for i in range(len(names))]
                    if fit_checker is not None else None)
            base1, T2, T2_cam, _t2, w2, fit2 = T_base_objs, None, None, None, None, None
            valid_objs = [True] * len(names)

            if second is not None:
                rgb2, depth2, _t2 = second["cam"].latest_rgbd()
                T2_cam = [est.track_one(rgb=rgb2, depth=depth2, K=second["K"], iteration=p.track_iters)
                          for est in second["ests"]]
                T2 = [second["T_base_cam"] @ T for T in T2_cam]
                fit2 = ([fit_checker.check(i, second["ests"][i], T2_cam[i], T2[i], depth2, second["K"])
                         for i in range(len(names))] if fit_checker is not None else None)
                fused = []
                for i, (A, B) in enumerate(zip(T_base_objs, T2)):
                    fA = fit1[i] if fit1 is not None else None
                    fB = fit2[i] if fit2 is not None else None
                    F, lost, is_valid = fuser.fuse(i, A, B, fitA=fA, fitB=fB)
                    if is_valid:
                        last_good[i] = F
                        last_valid_t[i] = t
                        held_warned[i] = False
                        fused.append(F)
                        valid_objs[i] = True
                        if lost in (0, 1):   # restart the failing/lost camera ONLY from the passing one
                            T_base_cam_lost = T_base_cam if lost == 0 else second["T_base_cam"]
                            est_lost = ests[i] if lost == 0 else second["ests"][i]
                            restart_tracker(est_lost, np.linalg.inv(T_base_cam_lost) @ fuser.restart_pose(i, lost))
                            print(f"[perception] {names[i]}: the {('first', 'second')[lost]} camera lost it; "
                                  f"restarted from the passing camera", flush=True)
                    else:
                        valid_objs[i] = False
                        fused.append(last_good[i])
                        if not held_warned[i] and (t - last_valid_t[i]) > hold_s:
                            print(f"[perception] {names[i]}: BOTH cameras failed fit check "
                                  f"(c1 in={fA['inlier']:.2f}/bg={fA['bg']:.2f}, c2 in={fB['inlier']:.2f}/bg={fB['bg']:.2f}); "
                                  f"holding/pausing publish until auto re-registration", flush=True)
                            held_warned[i] = True
                        if auto_rereg and lost == "both" and (t - last_rereg_t[i]) >= rereg_period:
                            last_rereg_t[i] = t
                            # Try camera 1 first, then camera 2; accept only if depth fit check passes!
                            for c_idx, (c_rgb, c_depth, c_K, c_Tbc, c_est, c_plane) in enumerate((
                                (rgb, depth, K, T_base_cam, ests[i], planes1[i]),
                                (rgb2, depth2, second["K"], second["T_base_cam"], second["ests"][i], planes2[i]),
                            )):
                                if c_plane is None:
                                    continue
                                m_auto, minfo = detectors[i].detect(c_depth, c_K, c_Tbc, c_plane)
                                if m_auto is None:
                                    continue
                                T_new_cam = c_est.register(K=c_K, rgb=c_rgb, depth=c_depth, ob_mask=m_auto,
                                                           iteration=p.register_iters)
                                T_new_base = c_Tbc @ T_new_cam
                                fc_new = fit_checker.check(i, c_est, T_new_cam, T_new_base, c_depth, c_K)
                                if fc_new["ok"]:
                                    F_new = fuser.reset_from_camera(i, c_idx, T_new_base)
                                    # Immediately sync the other camera to the newly registered pose
                                    other = 1 - c_idx
                                    T_bc_other = second["T_base_cam"] if other == 1 else T_base_cam
                                    est_other = second["ests"][i] if other == 1 else ests[i]
                                    restart_tracker(est_other, np.linalg.inv(T_bc_other) @ fuser.restart_pose(i, other))
                                    last_good[i] = F_new
                                    last_valid_t[i] = t
                                    held_warned[i] = False
                                    fused[-1] = F_new
                                    valid_objs[i] = True
                                    rereg_count[i] += 1
                                    print(f"[perception] {names[i]}: auto re-registered on {('first', 'second')[c_idx]} "
                                          f"camera ({minfo}, inlier={fc_new['inlier']:.2f}, bg={fc_new['bg']:.2f}); "
                                          f"synced both trackers", flush=True)
                                    break
                w2 = fuser.stats["w2"][-len(T2):]
                T_base_objs = fused
            elif fit1 is not None:
                # Single-camera mode with depth fit check & automatic re-registration
                for i in range(len(names)):
                    if fit1[i]["ok"]:
                        last_good[i] = T_base_objs[i]
                        last_valid_t[i] = t
                        single_bad[i] = 0
                        held_warned[i] = False
                        valid_objs[i] = True
                    else:
                        single_bad[i] += 1
                        valid_objs[i] = False
                        T_base_objs[i] = last_good[i]
                        if not held_warned[i] and (t - last_valid_t[i]) > hold_s:
                            print(f"[perception] {names[i]}: lost (inlier={fit1[i]['inlier']:.2f}, bg={fit1[i]['bg']:.2f}); "
                                  f"pausing publish until auto re-registration", flush=True)
                            held_warned[i] = True
                        if auto_rereg and single_bad[i] >= int(p.get("fuse_lost_frames", 10)) and (t - last_rereg_t[i]) >= rereg_period and planes1[i] is not None:
                            last_rereg_t[i] = t
                            m_auto, minfo = detectors[i].detect(depth, K, T_base_cam, planes1[i])
                            if m_auto is not None:
                                T_new_cam = ests[i].register(K=K, rgb=rgb, depth=depth, ob_mask=m_auto,
                                                             iteration=p.register_iters)
                                T_new_base = T_base_cam @ T_new_cam
                                fc_new = fit_checker.check(i, ests[i], T_new_cam, T_new_base, depth, K)
                                if fc_new["ok"]:
                                    last_good[i] = T_new_base
                                    last_valid_t[i] = t
                                    single_bad[i] = 0
                                    held_warned[i] = False
                                    T_base_objs[i] = T_new_base
                                    valid_objs[i] = True
                                    rereg_count[i] += 1
                                    print(f"[perception] {names[i]}: auto re-registered ({minfo}, "
                                          f"inlier={fc_new['inlier']:.2f}, bg={fc_new['bg']:.2f})", flush=True)

            if debug is not None:
                inv1 = np.linalg.inv(T_base_cam)
                debug.put({"t": t, "t2": _t2, "base1": base1, "base2": T2, "fused": T_base_objs,
                           "w2": w2, "fit1": fit1, "fit2": fit2, "valid": valid_objs,
                           "cam1": (rgb, K, T_cam_last,
                                    [inv1 @ T if v else None for T, v in zip(T_base_objs, valid_objs)] if second is not None else None),
                           "cam2": (rgb2, second["K"], T2_cam, None) if second is not None else None})
            track_s += time.perf_counter() - t0
            pos = np.array([T[:3, 3] for T in T_base_objs])
            # Publish object_pose while valid OR within the brief hold_s bridge; stop publishing if lost > hold_s
            can_publish = all(v or (t - lv) <= hold_s for v, lv in zip(valid_objs, last_valid_t))
            if can_publish:
                send_object_poses(pub, seq, t, names, pos, np.array([matrix_to_quat_wxyz(T[:3, :3]) for T in T_base_objs]))
                seq += 1
            if p.image_hz > 0 and t - t_image >= 1.0 / p.image_hz:   # JPEG costs a few ms per frame
                send(pub, "camera_image", {"seq": seq, "t": t, "jpeg": encode_jpeg(rgb, p.image_jpeg_quality)})
                t_image = t

            n += 1
            if time.time() - t_print > 5.0:
                status_tag = "" if all(valid_objs) else " [LOST/HOLD]"
                print(f"[perception] {n / (time.time() - t_print):.1f} Hz, track {1000 * track_s / n:.1f} ms/frame, "
                      f"pos {np.round(pos, 3).tolist()}, latency {1000 * (time.time() - t):.0f} ms{status_tag}", flush=True)
                msg = fuser.report() if fuser is not None else ""
                if msg:
                    if sum(rereg_count):
                        msg += f"; auto_rereg {rereg_count}"
                    print(f"[perception] {msg}", flush=True)
                n, t_print, track_s = 0, time.time(), 0.0
    finally:
        if debug is not None:
            debug.close()
        if tracker is not None:
            tracker.close()
        stop_frames.set()
        cam.stop()
        if second is not None:
            second["cam"].stop()


class DebugRecorder:
    """perception.debug_dir: what each camera saw and tracked, for finding which one lost the object and why.
    <dir>/cam1.mp4, cam2.mp4: every tracked frame, each object's box drawn where THAT camera's own FoundationPose
    puts it (green; the fused pose in the first camera: yellow). <dir>/poses.jsonl: per frame t, t2, and per object
    cam1 / cam2 (raw) / fused base-frame pose [x y z qw qx qy qz] and w2 (the second camera's weight). Written on a thread
    (frames dropped, and counted, if it falls behind), so tracking keeps its rate."""

    def __init__(self, out_dir, names, mesh_paths, fps: float) -> None:
        import queue
        import trimesh
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names, self.fps = names, fps
        self.corners = []
        for m in mesh_paths:
            lo, hi = trimesh.load(m, force="mesh").bounds
            self.corners.append(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                          for z in (lo[2], hi[2])]))
        self.q = queue.Queue(maxsize=60)
        self.dropped = 0
        self.log = open(self.dir / "poses.jsonl", "w")
        self.videos = {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        print(f"[perception] debug recording -> {self.dir}", flush=True)

    def put(self, item: dict) -> None:
        try:
            self.q.put_nowait(item)
        except Exception:
            self.dropped += 1

    def _box(self, img, K, T_cam_obj, corners, color):
        import cv2
        P = (T_cam_obj[:3, :3] @ corners.T).T + T_cam_obj[:3, 3]
        if np.any(P[:, 2] <= 0.01):
            return
        uv = (K @ P.T).T
        uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:   # the 12 edges: corners differing in one coordinate
                    cv2.line(img, tuple(map(int, uv[a])), tuple(map(int, uv[b])), color, 2)

    def _run(self) -> None:
        from deploy.utils.video import VideoWriter
        while True:
            item = self.q.get()
            if item is None:
                break
            row = {"t": item["t"], "t2": item.get("t2"), "objects": {}}
            for i, name in enumerate(self.names):
                o = {k: (np.r_[T[i][:3, 3], matrix_to_quat_wxyz(T[i][:3, :3])].round(5).tolist() if T is not None
                         else None) for k, T in (("cam1", item["base1"]), ("cam2", item.get("base2")),
                                                 ("fused", item["fused"]))}
                o["w2"] = round(float(item["w2"][i]), 3) if item.get("w2") else 0.0   # the second camera's weight
                if item.get("valid") is not None:
                    o["valid"] = bool(item["valid"][i])
                for fk, fkey in (("fit1", "fit1"), ("fit2", "fit2")):
                    if item.get(fkey) is not None:
                        f = item[fkey][i]
                        o[fk] = {"ok": bool(f["ok"]), "inlier": round(float(f["inlier"]), 3),
                                 "occ": round(float(f["occ"]), 3), "bg": round(float(f["bg"]), 3)}
                row["objects"][name] = o
            self.log.write(json.dumps(row) + "\n")
            for cam in ("cam1", "cam2"):
                if item.get(cam) is None:
                    continue
                rgb, K, T_cam, T_fused_cam = item[cam]
                fit_cam = item.get("fit1" if cam == "cam1" else "fit2")
                img = np.ascontiguousarray(rgb).copy()
                for i in range(len(self.names)):
                    ok = True if fit_cam is None else bool(fit_cam[i]["ok"])
                    self._box(img, K, T_cam[i], self.corners[i], (0, 255, 0) if ok else (255, 0, 0))
                    if T_fused_cam is not None and T_fused_cam[i] is not None:
                        self._box(img, K, T_fused_cam[i], self.corners[i], (255, 255, 0))
                try:
                    if cam not in self.videos:
                        h, w = img.shape[:2]   # libx264: this env's ffmpeg needs a newer driver for NVENC
                        self.videos[cam] = VideoWriter(self.dir / f"{cam}.mp4", w, h, self.fps, codec="libx264",
                                                       quality=23)
                    if self.videos[cam] is not None:
                        self.videos[cam].write(img)
                except (BrokenPipeError, OSError) as e:
                    print(f"[perception] debug video {cam} stopped: {e!r}", flush=True)
                    self.videos[cam] = None

    def close(self) -> None:
        self.q.put(None)
        self.thread.join(timeout=30)
        self.log.close()
        for v in self.videos.values():
            if v is not None:
                v.close()
        print(f"[perception] debug recording saved in {self.dir} ({self.dropped} frames dropped)", flush=True)


class DepthFitChecker:
    """Per-camera GPU depth fit check (~0.8 ms/cam on RTX 5090 via FoundationPose's nvdiffrast).
    Renders each object's expected depth at T_cam_obj and compares against the observed D415 depth:
      - inlier: |z_obs - z_rend| <= tol_m (surface agrees with mesh)
      - occ:    z_obs < z_rend - tol_m    (closer object, e.g. hand occluding view)
      - bg:     z_obs > z_rend + tol_m    (empty space behind mesh -> tracker drifted off object!)
    Also rejects poses whose mesh centroid falls outside generous workspace bounds."""

    def __init__(self, mesh_paths: list[Path], pad_center=(0.018, -0.512), pad_size=(0.57, 0.39),
                 pad_z: float = 0.327, tol_m: float = 0.010, min_inlier: float = 0.30,
                 max_bg: float = 0.30, min_vis_inlier: float = 0.55) -> None:
        import trimesh
        self.pad_center = (float(pad_center[0]), float(pad_center[1]))
        self.pad_half = (float(pad_size[0]) / 2.0 + 0.14, float(pad_size[1]) / 2.0 + 0.14)
        self.z_lo, self.z_hi = float(pad_z) - 0.045, float(pad_z) + 0.55
        self.tol_m = float(tol_m)
        self.min_inlier = float(min_inlier)
        self.max_bg = float(max_bg)
        self.min_vis_inlier = float(min_vis_inlier)
        self.centroids = [np.asarray(trimesh.load(m, force="mesh").bounds.mean(axis=0), dtype=float)
                          for m in mesh_paths]

    def check(self, i: int, est, T_cam_obj: np.ndarray, T_base_obj: np.ndarray,
              depth: np.ndarray, K: np.ndarray) -> dict:
        import torch
        from Utils import nvdiffrast_render

        c_base = T_base_obj[:3, :3] @ self.centroids[i] + T_base_obj[:3, 3]
        in_bounds = bool(
            abs(c_base[0] - self.pad_center[0]) <= self.pad_half[0]
            and abs(c_base[1] - self.pad_center[1]) <= self.pad_half[1]
            and self.z_lo <= c_base[2] <= self.z_hi
        )
        if not in_bounds:
            return {"ok": False, "quality": 0.0, "inlier": 0.0, "vis_inlier": 0.0,
                    "occ": 0.0, "bg": 1.0, "n_rend": 0, "in_bounds": False}

        H, W = depth.shape
        tf_c = est.get_tf_to_centered_mesh()
        pose_c = (torch.as_tensor(T_cam_obj, dtype=torch.float, device="cuda") @ torch.linalg.inv(tf_c)).reshape(1, 4, 4)
        _, z_rend, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=pose_c, glctx=est.glctx,
                                         mesh_tensors=est.mesh_tensors)
        z_r = z_rend[0]
        z_o = torch.as_tensor(depth, dtype=torch.float, device="cuda")
        m = z_r > 0.05
        n_rend = int(m.sum().item())
        if n_rend < 150:
            return {"ok": False, "quality": 0.0, "inlier": 0.0, "vis_inlier": 0.0,
                    "occ": 0.0, "bg": 1.0, "n_rend": n_rend, "in_bounds": True}
        valid = m & (z_o > 0.10) & (z_o < 3.0)
        n_val = int(valid.sum().item())
        if n_val < 80:
            return {"ok": False, "quality": 0.0, "inlier": 0.0, "vis_inlier": 0.0,
                    "occ": 0.0, "bg": 1.0, "n_rend": n_rend, "in_bounds": True}
        dz = z_o[valid] - z_r[valid]
        tol = self.tol_m
        n_in = int((dz.abs() <= tol).sum().item())
        n_occ = int((dz < -tol).sum().item())
        n_bg = int((dz > tol).sum().item())
        inlier = n_in / n_rend
        vis_inlier = n_in / max(n_in + n_bg, 1)
        occ = n_occ / n_val
        bg = n_bg / n_val
        ok = (inlier >= self.min_inlier) and (bg <= self.max_bg) and (vis_inlier >= self.min_vis_inlier)
        in_norm = max(0.0, (inlier - self.min_inlier) / max(1.0 - self.min_inlier, 1e-6))
        bg_norm = max(0.0, 1.0 - bg / max(self.max_bg, 1e-6))
        quality = (in_norm ** 2) * bg_norm if ok else 0.0
        return {"ok": ok, "quality": float(quality), "inlier": float(inlier), "vis_inlier": float(vis_inlier),
                "occ": float(occ), "bg": float(bg), "n_rend": n_rend, "in_bounds": True}


class PadObjectDetector:
    """Automatic depth-mask detector for an isolated object proud of the black foam pad (no manual click).
    Fits each camera's own pad plane z = a*x + b*y + c (absorbing small calibration tilt), extracts proud blobs
    inside the pad outline, rejects anything connected to a tall object (hand/arm > 7.5 cm above pad), and
    checks 3D planar PCA dimensions + height against the mesh's physical extents."""

    def __init__(self, mesh_path: Path, pad_center=(0.018, -0.512), pad_size=(0.57, 0.39),
                 margin: float = 0.015) -> None:
        import trimesh
        self.pad_center = (float(pad_center[0]), float(pad_center[1]))
        self.pad_half = (float(pad_size[0]) / 2.0 - margin, float(pad_size[1]) / 2.0 - margin)
        ext = sorted(float(v) for v in trimesh.load(mesh_path, force="mesh").extents)  # [H, W, L]
        self.h_min, self.h_max = max(0.015, 0.55 * ext[0]), max(0.065, 1.35 * ext[1])
        self.w_min, self.w_max = max(0.022, 0.45 * ext[1]), max(0.115, 2.35 * ext[1])
        self.l_min, self.l_max = max(0.075, 0.60 * ext[2]), max(0.180, 1.50 * ext[2])
        self._uv_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _base_xyz(self, depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray):
        H, W = depth.shape
        if (H, W) not in self._uv_cache:
            self._uv_cache[(H, W)] = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        u, v = self._uv_cache[(H, W)]
        z_c = depth.astype(np.float32, copy=False)
        x_c = (u - float(K[0, 2])) * z_c / float(K[0, 0])
        y_c = (v - float(K[1, 2])) * z_c / float(K[1, 1])
        R, t = T_bc[:3, :3].astype(np.float32), T_bc[:3, 3].astype(np.float32)
        xb = R[0, 0] * x_c + R[0, 1] * y_c + R[0, 2] * z_c + t[0]
        yb = R[1, 0] * x_c + R[1, 1] * y_c + R[1, 2] * z_c + t[1]
        zb = R[2, 0] * x_c + R[2, 1] * y_c + R[2, 2] * z_c + t[2]
        return xb, yb, zb

    def fit_plane(self, depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray) -> np.ndarray | None:
        xb, yb, zb = self._base_xyz(depth, K, T_bc)
        valid = (depth > 0.15) & (depth < 2.0)
        pad_m = (valid & (np.abs(xb - self.pad_center[0]) <= self.pad_half[0])
                 & (np.abs(yb - self.pad_center[1]) <= self.pad_half[1])
                 & (zb > 0.28) & (zb < 0.365))
        if int(pad_m.sum()) < 1500:
            return None
        pts_p = np.c_[xb[pad_m][::10], yb[pad_m][::10], np.ones(int(pad_m.sum()), dtype=np.float32)[::10]]
        zp = zb[pad_m][::10]
        coef, *_ = np.linalg.lstsq(pts_p, zp, rcond=None)
        inlier = np.abs(zp - pts_p @ coef) < 0.008
        if int(inlier.sum()) < 100:
            return None
        coef, *_ = np.linalg.lstsq(pts_p[inlier], zp[inlier], rcond=None)
        return coef.astype(np.float32)

    def detect(self, depth: np.ndarray, K: np.ndarray, T_bc: np.ndarray,
               plane_coef: np.ndarray) -> tuple[np.ndarray | None, dict]:
        import cv2
        xb, yb, zb = self._base_xyz(depth, K, T_bc)
        valid = (depth > 0.15) & (depth < 2.0)
        in_pad = (valid & (np.abs(xb - self.pad_center[0]) <= self.pad_half[0])
                  & (np.abs(yb - self.pad_center[1]) <= self.pad_half[1]))
        z_rel = zb - (plane_coef[0] * xb + plane_coef[1] * yb + plane_coef[2])
        proud = in_pad & (z_rel >= 0.010) & (z_rel <= 0.075)
        tall = in_pad & (z_rel > 0.075) & (z_rel < 0.35)
        tall_dil = (cv2.dilate(tall.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
                    if tall.any() else np.zeros_like(proud))
        proud_u8 = cv2.morphologyEx(proud.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(proud_u8, connectivity=8)
        if n_lbl <= 1:
            return None, {"n_blobs": 0}
        for k in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < 500 or area > 18000:
                continue
            blob = (labels == k)
            if int((blob & tall_dil).sum()) > 25:
                continue   # touching or under a hand/arm -> reject
            pts_xy = np.c_[xb[blob], yb[blob]]
            c = pts_xy.mean(axis=0)
            _, evecs = np.linalg.eigh(np.cov((pts_xy - c).T))
            proj = (pts_xy - c) @ evecs
            sw = float(np.percentile(proj[:, 0], 98) - np.percentile(proj[:, 0], 2))
            sl = float(np.percentile(proj[:, 1], 98) - np.percentile(proj[:, 1], 2))
            h95 = float(np.percentile(z_rel[blob], 95))
            if (self.l_min <= sl <= self.l_max and self.w_min <= sw <= self.w_max
                    and self.h_min <= h95 <= self.h_max):
                mask = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                return mask, {"area": area, "L_cm": round(sl * 100, 1), "W_cm": round(sw * 100, 1),
                              "H_cm": round(h95 * 100, 1)}
        return None, {"n_blobs": n_lbl - 1}


class PoseFuser:
    """Two cameras' base-frame poses of each object -> one pose, without jumps, and which camera (if either) has lost
    the object. Positions in mm, angles in deg, 1 deg counted as 1 mm.
    1. Offset: the calibrations disagree by a near-constant amount (2026-12-16: 15-19 mm, 3-4 deg). The second
       camera's pose is moved into the first camera's frame by an offset learned ONLY from frames where BOTH cameras
       pass the depth fit check, agree, and are still.
    2. Blend: each passing camera weighted by quality / (sigma^2 + e^2), where quality comes from the GPU depth fit
       check and e is its own recent jitter. A camera that is occluded or drifts loses weight smoothly before failing;
       a camera that fails fit_check gets weight 0 immediately.
    3. Lost & safe restarts:
       - If one camera fails fit_check while the other passes, restart the failing camera from the passing one (every
         lost_frames frames so it snaps back as soon as occlusion clears).
       - If both pass fit_check but disagree > lost_mm / lost_deg for lost_frames, restart the lower-quality / jumpier
         camera from the better one.
       - If NEITHER passes fit_check, NEVER copy one bad pose onto the other: hold the last good pose, return
         valid=False and lost='both' to trigger automatic depth-mask re-registration."""

    def __init__(self, n: int, sigma_mm: float = 3.0, lost_mm: float = 40.0, lost_deg: float = 30.0,
                 lost_frames: int = 10, offset_rate: float = 0.01) -> None:
        self.sigma, self.lost_mm, self.lost_deg, self.lost_frames, self.rate = (sigma_mm, lost_mm, lost_deg,
                                                                                 lost_frames, offset_rate)
        self.F = [None] * n          # the last good fused pose
        self.off_t = [None] * n      # second - first, base frame (m)
        self.off_R = [None] * n      # R_second @ R_first^T
        self.bad = [0] * n
        self.bad_e = [np.zeros(2) for _ in range(n)]
        self.fail_cnt = [np.zeros(2, dtype=int) for _ in range(n)]
        self.both_bad = [0] * n
        self.prev = [None] * n       # the last raw (A, B_raw)
        self.jit = [np.zeros(2) for _ in range(n)]
        self.stats = {"n": 0, "w2": [], "d": [], "lost": [0, 0], "both_lost": 0}

    @staticmethod
    def _dist(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
        from scipy.spatial.transform import Rotation
        dp = 1000 * float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
        da = float(np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()))
        return dp, da

    def reset_from_camera(self, i: int, cam: int, T_base: np.ndarray) -> np.ndarray:
        """Reset fused state from a verified auto re-registration on camera `cam` (0 or 1)."""
        if cam == 1 and self.off_t[i] is not None:
            F = np.eye(4)
            F[:3, :3] = self.off_R[i].T @ T_base[:3, :3]
            F[:3, 3] = T_base[:3, 3] - self.off_t[i]
        else:
            F = T_base.copy()
        self.F[i] = F
        self.bad[i], self.bad_e[i] = 0, np.zeros(2)
        self.fail_cnt[i][:] = 0
        self.both_bad[i] = 0
        self.prev[i] = None
        self.jit[i][:] = 0.0
        return F

    def fuse(self, i: int, A: np.ndarray, B_raw: np.ndarray,
             fitA: dict | None = None, fitB: dict | None = None) -> tuple[np.ndarray, int | str | None, bool]:
        """A, B_raw: first / second camera's T_base_obj -> (fused T_base_obj, lost: 0 | 1 | 'both' | None, valid)."""
        from scipy.spatial.transform import Rotation
        okA = True if fitA is None else bool(fitA["ok"])
        okB = True if fitB is None else bool(fitB["ok"])
        qA = 1.0 if fitA is None else float(fitA["quality"])
        qB = 1.0 if fitB is None else float(fitB["quality"])

        if self.off_t[i] is None:                       # learn the offset from the first frame both pass & roughly agree
            if okA and okB:
                dp0, da0 = self._dist(A, B_raw)
                if dp0 <= self.lost_mm and da0 <= self.lost_deg:
                    self.off_t[i] = B_raw[:3, 3] - A[:3, 3]
                    self.off_R[i] = B_raw[:3, :3] @ A[:3, :3].T
            if self.off_t[i] is None:
                if okA:
                    self.F[i] = A
                    return A, None, True
                if okB:
                    self.F[i] = B_raw
                    return B_raw, None, True
                return (self.F[i] if self.F[i] is not None else A), "both", False

        B = np.eye(4)
        B[:3, :3] = self.off_R[i].T @ B_raw[:3, :3]
        B[:3, 3] = B_raw[:3, 3] - self.off_t[i]
        if self.prev[i] is not None:
            steps = np.array([np.hypot(*self._dist(A, self.prev[i][0])), np.hypot(*self._dist(B_raw, self.prev[i][1]))])
            self.jit[i] = 0.7 * self.jit[i] + 0.3 * steps
        self.prev[i] = (A, B_raw)
        e = self.jit[i]
        dp, da = self._dist(A, B)

        # Case 1: NEITHER camera passes the depth fit check -> hold last good pose, never cross-contaminate!
        if not okA and not okB:
            self.both_bad[i] += 1
            self.bad[i], self.bad_e[i] = 0, np.zeros(2)
            self.stats["n"] += 1
            self.stats["w2"].append(0.5)
            self.stats["d"].append((dp, da))
            self.stats["both_lost"] += 1
            lost = "both" if self.both_bad[i] >= max(3, self.lost_frames // 2) else None
            return (self.F[i] if self.F[i] is not None else A), lost, False

        self.both_bad[i] = 0
        lost: int | None = None

        # Case 2: Exactly one camera passes -> trust ONLY the passing one; periodically restart the failing one from it
        if okA and not okB:
            self.fail_cnt[i][0] = 0
            self.fail_cnt[i][1] += 1
            self.bad[i], self.bad_e[i] = 0, np.zeros(2)
            w = np.array([1.0, 0.0])
            if self.fail_cnt[i][1] >= self.lost_frames:
                lost = 1
                self.stats["lost"][1] += 1
                self.fail_cnt[i][1] = 0
        elif okB and not okA:
            self.fail_cnt[i][1] = 0
            self.fail_cnt[i][0] += 1
            self.bad[i], self.bad_e[i] = 0, np.zeros(2)
            w = np.array([0.0, 1.0])
            if self.fail_cnt[i][0] >= self.lost_frames:
                lost = 0
                self.stats["lost"][0] += 1
                self.fail_cnt[i][0] = 0
        else:
            # Case 3: Both cameras pass -> blend by quality / (sigma^2 + jitter^2)
            self.fail_cnt[i][:] = 0
            w = np.array([max(qA, 1e-4), max(qB, 1e-4)]) / (self.sigma ** 2 + e ** 2)
            w /= w.sum()
            if dp > self.lost_mm or da > self.lost_deg:
                self.bad[i] += 1
                # Prefer keeping the higher-quality, lower-jitter camera
                self.bad_e[i] += np.array([(1.0 + e[0]) / max(qA, 0.05), (1.0 + e[1]) / max(qB, 0.05)])
                if self.bad[i] >= self.lost_frames:
                    lost = int(np.argmax(self.bad_e[i]))
                    self.stats["lost"][lost] += 1
                    w = np.array([0.0, 1.0]) if lost == 0 else np.array([1.0, 0.0])
                    self.bad[i], self.bad_e[i] = 0, np.zeros(2)
            else:
                self.bad[i], self.bad_e[i] = 0, np.zeros(2)
                if dp < 10.0 and da < 5.0 and e.max() < 3.0:   # both pass, agree and still: refine offset
                    r = self.rate
                    self.off_t[i] = self.off_t[i] + r * ((B_raw[:3, 3] - A[:3, 3]) - self.off_t[i])
                    step = Rotation.from_matrix(self.off_R[i].T @ (B_raw[:3, :3] @ A[:3, :3].T)).as_rotvec()
                    self.off_R[i] = self.off_R[i] @ Rotation.from_rotvec(r * step).as_matrix()

        qa, qb = matrix_to_quat_wxyz(A[:3, :3]), matrix_to_quat_wxyz(B[:3, :3])
        if qa @ qb < 0:
            qb = -qb
        q = w[0] * qa + w[1] * qb
        q /= np.linalg.norm(q)
        F = np.eye(4)
        F[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        F[:3, 3] = w[0] * A[:3, 3] + w[1] * B[:3, 3]
        self.F[i] = F
        self.stats["n"] += 1
        self.stats["w2"].append(w[1])
        self.stats["d"].append((dp, da))
        return F, lost, True

    def restart_pose(self, i: int, cam: int) -> np.ndarray:
        """The fused pose as camera cam's own T_base_obj (the second camera's: with the offset put back)."""
        F = self.F[i]
        if cam == 0 or self.off_t[i] is None:
            return F
        T = np.eye(4)
        T[:3, :3] = self.off_R[i] @ F[:3, :3]
        T[:3, 3] = F[:3, 3] + self.off_t[i]
        return T

    def report(self) -> str:
        s = self.stats
        if not s["n"]:
            return ""
        d = np.array(s["d"])
        off = [f"{1000 * np.linalg.norm(o):.1f} mm / "
               f"{np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))):.1f} deg"
               for o, R in zip(self.off_t, self.off_R) if o is not None]
        msg = (f"cameras: offset learned {off}; after it, apart {np.median(d[:, 0]):.1f} mm / "
               f"{np.median(d[:, 1]):.1f} deg (median); second camera's weight {np.mean(s['w2']):.2f}; "
               f"restarts first {s['lost'][0]}, second {s['lost'][1]}, both_lost_frames {s['both_lost']}")
        self.stats = {"n": 0, "w2": [], "d": [], "lost": s["lost"], "both_lost": 0}
        return msg


def restart_tracker(est, T_cam_obj: np.ndarray) -> None:
    """Restart a FoundationPose tracker at T_cam_obj (the pose track_one would return): its pose_last is kept for the
    mesh centred at its origin, track_one returns pose_last @ get_tf_to_centered_mesh()."""
    import torch
    tf = est.get_tf_to_centered_mesh()
    est.pose_last = torch.as_tensor(T_cam_obj, dtype=torch.float, device="cuda") @ torch.linalg.inv(tf)


class ParallelTracker:
    """track_one for every object at once: one thread and one CUDA stream per object, so their GPU work
    overlaps (the Python between kernels still takes turns). The objects share the refiner network,
    which keeps no state between calls that matters; each has its own rasterizer (own_rasterizer)."""

    def __init__(self, ests: list) -> None:
        import torch
        from concurrent.futures import ThreadPoolExecutor

        self.ests = ests
        self.streams = [torch.cuda.Stream() for _ in ests]
        self.pool = ThreadPoolExecutor(max_workers=len(ests), thread_name_prefix="track")
        self._torch = torch

    def _one(self, i: int, rgb, depth, K, iters: int) -> np.ndarray:
        with self._torch.cuda.stream(self.streams[i]):
            return self.ests[i].track_one(rgb=rgb, depth=depth, K=K, iteration=iters)   # ends in .cpu(): synced

    def track(self, rgb, depth, K, iters: int) -> list:
        """-> T_cam_obj per object, all tracked on the same frame."""
        futures = [self.pool.submit(self._one, i, rgb, depth, K, iters) for i in range(len(self.ests))]
        return [f.result() for f in futures]

    def close(self) -> None:
        self.pool.shutdown(wait=True)


def stream_frames(cam, port: int, stop: threading.Event) -> None:
    """Every new camera frame -> camera_frame (raw RGB), until stop. Its own socket (one per thread)."""
    pub = open_publisher(port)
    seq, last_t = 0, None
    while not stop.is_set():
        rgb, t = cam.latest_color()
        if t == last_t:
            time.sleep(0.002)
            continue
        last_t = t
        send_frame(pub, seq, t, rgb)
        seq += 1


def stream_depth(cam, port: int, K: np.ndarray, stop: threading.Event) -> None:
    """Every new depth frame (aligned to color) -> camera_depth (uint16 mm, with K), until stop."""
    from deploy.utils.link import send_depth
    pub = open_publisher(port)
    seq, last_t = 0, None
    while not stop.is_set():
        _rgb, depth, t = cam.latest_rgbd()
        if t == last_t:
            time.sleep(0.002)
            continue
        last_t = t
        send_depth(pub, seq, t, depth, K)
        seq += 1


def load_foundationpose(fp_dir: Path, mesh_paths: list[Path], own_rasterizer: bool = False) -> list:
    """One FoundationPose per mesh (each keeps its own last pose), sharing the networks, and the
    rasterizer unless own_rasterizer (needed to track in parallel threads). Imports from the
    FoundationPose checkout."""
    sys.path.insert(0, str(fp_dir))
    import nvdiffrast.torch as dr
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    from Utils import set_logging_format

    set_logging_format(level=logging.WARNING)   # its INFO lines: dozens per frame

    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    ests = []
    for mesh_path in mesh_paths:
        mesh = trimesh.load(str(mesh_path), process=False)   # process=False: keep the mesh frame as is
        ests.append(FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                   scorer=scorer, refiner=refiner,
                                   glctx=dr.RasterizeCudaContext() if own_rasterizer else glctx, debug=0,
                                   debug_dir="/tmp/foundationpose"))
    return ests


def select_mask(rgb: np.ndarray) -> np.ndarray:
    """OpenCV window: click 4 corners of a box around the object -> SAM mask (H, W) bool. The window
    closes itself.

    FoundationPose's refiner makes CUDA the default tensor type, which stops transformers from loading
    SAM. CPU defaults while SAM runs, then back (as upstream live_tracking.py).
    """
    import cv2
    import torch
    from generate_mask import generate_binary_mask_box   # from the FoundationPose checkout

    cuda_default = torch.tensor(0.0).is_cuda
    if cuda_default:
        torch.set_default_tensor_type(torch.FloatTensor)
    try:
        mask = generate_binary_mask_box(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), polygon_refinement=True)
    finally:
        if cuda_default:
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
    if mask is None or not np.any(mask):
        raise SystemExit("[perception] empty mask, nothing selected")
    return mask > 0


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()   # scipy is xyzw
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def check_perception(cfg) -> None:
    """Every object in object.name must be one this node tracks: objects.<name>.perception
    foundationpose, or unset (a plain mesh)."""
    for n in object_names(cfg):
        kind = cfg.objects[n].get("perception", "foundationpose")
        if kind != "foundationpose":
            raise SystemExit(f"[perception] objects.{n}.perception={kind}: this node is FoundationPose; "
                             f"that object needs its own perception node")


def main() -> None:
    cfg = load_config()
    check_perception(cfg)
    sources = {"camera": track_camera, "fake": publish_fake, "sim": publish_sim}
    if cfg.perception.source not in sources:
        raise SystemExit(f"[perception] perception.source={cfg.perception.source}: camera | fake | sim")
    pub = open_publisher(cfg.bus.object_pose_port)
    try:
        sources[cfg.perception.source](cfg, pub)
    except KeyboardInterrupt:
        pass
    finally:
        pub.close(linger=0)


if __name__ == "__main__":
    main()
