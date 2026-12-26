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
     With two cameras (perception.async_cameras, default true), each camera tracks in a child process of its own
     (CameraProcess, perception.camera_workers=process; =thread: a thread and CUDA stream of this process,
     CameraWorker), taking its newest frame as soon as it is done with the last one. Every pose from either
     camera goes into a Kalman filter as it arrives (TwoCamFilter, deploy/perception/pose_filter.py: one track on one
     symmetric copy, the cameras averaged when both pass the fit check), and the filtered pose is published. The
     status line prints each camera's rate and stage times and the filter's counts. The colour flip check runs only
     at the first registration. async_cameras=false: the old loop, second camera tracked after the first, SymFuser.
  Symmetry (deploy/perception). At startup each object's symmetry groups come from its mesh and texture
     (which turns leave its shape the same, and which also leave its colours the same). With two cameras,
     SymFuser fuses them comparing poses only up to the turns that look the same, and at registration the
     second camera is turned onto the first camera's copy. perception.flip_check: a colour vote picks which
     symmetric copy the cameras see, at registration, after re-registration and every frame (switching after
     flip_frames agreeing frames).
  3. With perception.frame_stream (default on), a thread sends every camera frame raw (camera_frame,
     camera_frame_port) at the camera's fps, whatever FoundationPose's speed; recorder.py
     record.camera=true encodes them to an mp4. Nothing listening: the frames are dropped.
     perception.frame_depth=true: each frame also carries its depth (aligned to color, mm) and K, and
     the recorder writes them to <name>.depth.mkv: the full RGB-D input, to rerun FoundationPose offline.

  Follows upstream's live_tracking.py (github.com/kushal2000/FoundationPose, RealSense, UDP), with
  ZMQ instead of UDP. Frames: FoundationPose gives T_cam_obj (cam =
  the color optical frame, as calibrate_compare.py calibrates it); T_base_obj = T_base_cam @ T_cam_obj.

perception.source=fake: a fixed pose (perception.fake_pose_base), no camera, to test without one:

    .venv_deploy/bin/python deploy/nodes/perception.py config=deploy/simtoolreal/config.yaml perception.source=fake

  Objects after the first: 15 cm further along base x each. An object whose perception
  (objects.<name>.perception) is not foundationpose is refused. A task that needs its objects placed
  relative to each other needs its own fake sender.
"""

import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import load_config, object_meshes, object_names, repo_path                      # noqa: E402
from deploy.utils.link import FRAME_PORT, encode_jpeg, open_publisher, send, send_frame, send_object_poses   # noqa: E402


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
    # perception.extrinsics_second: a second camera, its own FoundationPose per object; the two poses fused (SymFuser)
    second, workers = None, []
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
              f"poses fused (SymFuser: up to the object's symmetry, learned offset, jitter-weighted blend)",
              flush=True)
    parallel = p.parallel_track and len(names) > 1
    ests = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=parallel)
    if second is not None:
        second["ests"] = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=parallel)   # its own glctx either way
    tracker = ParallelTracker(ests) if parallel else None
    from deploy.perception.flip import FlipCheck
    from deploy.perception.fusion import SymFuser
    from deploy.perception.symmetry import Symmetry, canon
    syms = [Symmetry(m) for m in mesh_paths]
    for name, sym in zip(names, syms):
        sm = sym.summary()
        print(f"[perception] {name}: shape symmetries {sm['shape']}, look-alike {sm['appearance']}, "
              f"colour vote between {sm['vote_set']}", flush=True)
    use_flip = bool(p.get("flip_check", True))
    flips = [FlipCheck(sym, share=float(p.get("flip_share", 0.3)), frames=int(p.get("flip_frames", 3))) for sym in syms]

    def views_of(rgb_1, depth_1, rgb_2=None, depth_2=None) -> list:
        """The cameras' images for the colour vote: (K, T_base_cam, rgb, depth, robot depth) per camera."""
        v = [(K, T_base_cam, rgb_1, depth_1, None)]
        if second is not None and rgb_2 is not None:
            v.append((second["K"], second["T_base_cam"], rgb_2, depth_2, None))
        return v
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
        depth_K = K if p.get("frame_depth", False) else None
        threading.Thread(target=stream_frames, args=(cam, cfg.bus[FRAME_PORT], stop_frames, depth_K),
                         daemon=True).start()
        if second is not None:
            # the second camera's frames on its `cameras` entry's port (matched by serial), so recorder.py
            # record.extra_cameras=[<name>] records it; camera_stream.py cannot open a camera this process holds
            match = [n for n, c in (cfg.get("cameras") or {}).items() if str(c.serial) == str(second["cam"].serial)]
            if match:
                port2 = cfg.cameras[match[0]].port
                depth_K2 = second["K"] if p.get("frame_depth", False) else None
                threading.Thread(target=stream_frames, args=(second["cam"], port2, stop_frames, depth_K2),
                                 daemon=True).start()
                print(f"[perception] second camera's frames -> port {port2} (record.extra_cameras=[{match[0]}])",
                      flush=True)
            else:
                print(f"[perception] second camera {second['cam'].serial}: not in `cameras`, its frames are not "
                      "streamed (nothing to record)", flush=True)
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
                else:
                    print(f"[perception] {name}: auto-detection found no object on the pad: "
                          f"{'; '.join(dinfo.get('rejected', [])) or dinfo}", flush=True)
            elif auto_reg and detectors is not None:
                print(f"[perception] {name}: auto-detection: no pad found in depth (fewer than 1500 points "
                      "at the pad's place and height): extrinsics off, or the pad moved", flush=True)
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
                # turn the second camera's pose onto the first camera's copy (over the shape symmetries)
                T2_base = canon(second["T_base_cam"] @ T2_init, T_base_cam @ T_cam_last[i], syms[i].shape)
                restart_tracker(second["ests"][i], np.linalg.inv(second["T_base_cam"]) @ T2_base)
            if use_flip:
                T1_base = T_base_cam @ T_cam_last[i]
                T1_new = flips[i].at_registration(
                    T1_base, views_of(rgb, depth, *((rgb2, depth2) if second is not None else ())))
                if not np.allclose(T1_new, T1_base):
                    S = np.linalg.inv(T1_base) @ T1_new             # the symmetry the vote chose
                    T_cam_last[i] = np.linalg.inv(T_base_cam) @ T1_new
                    restart_tracker(est, T_cam_last[i])
                    if second is not None:
                        restart_tracker(second["ests"][i], np.linalg.inv(second["T_base_cam"]) @ T2_base @ S)
                    print(f"[perception] {name}: colour vote turned the registered pose to another symmetric copy "
                          f"(votes {flips[i].last[0]}, {flips[i].last[1]} px)", flush=True)
        print(f"[perception] tracking{' in parallel' if parallel else ''}"
              f"{' with both cameras' if second is not None else ''}"
              f"{' [depth fit + auto-recovery]' if use_fit else ''}. Ctrl-C stops.", flush=True)
        fusers = ([SymFuser(sym.app, sigma_mm=float(p.get("fuse_sigma_mm", 3.0)),
                            agree_mm=float(p.get("fuse_agree_mm", 20.0)), agree_deg=float(p.get("fuse_agree_deg", 15.0)),
                            lost_frames=int(p.get("fuse_lost_frames", 10))) for sym in syms]
                  if second is not None else None)
        last_good = [T_base_cam @ T for T in T_cam_last]
        last_valid_t = [t] * len(names)
        last_rereg_t = [0.0] * len(names)
        single_bad = [0] * len(names)
        rereg_count = [0] * len(names)
        held_warned = [False] * len(names)

        if second is not None and p.get("async_cameras", True):
            # 2. two cameras: one tracking process (CameraProcess) or thread (CameraWorker) each, every result
            #    filtered here as it arrives
            import torch
            torch.cuda.synchronize()   # registration's poses are ready before the workers' own streams read them
            wake = threading.Event()
            detectors2 = ([PadObjectDetector(m, pad_center=pad_center, pad_size=pad_size) for m in mesh_paths]
                          if detectors is not None else None)   # their own: PadObjectDetector caches per instance
            # perception.camera_workers: process (default) = each camera's FoundationPose in a child process of its
            # own (CameraProcess); thread = on a thread of this process (CameraWorker; hangs with torch 2.0.0)
            in_process = str(p.get("camera_workers", "process")) == "process"
            if in_process:
                from functools import partial
                Worker = partial(CameraProcess, mesh_paths=mesh_paths, fp_dir=fp_dir)
            else:
                Worker = CameraWorker
            workers = [Worker("first", cam, K, T_base_cam, ests, p.track_iters, p.register_iters, fit_checker,
                              detectors, planes1, tracker, wake),
                       Worker("second", second["cam"], second["K"], second["T_base_cam"], second["ests"],
                              p.track_iters, p.register_iters, fit_checker, detectors2, planes2,
                              ParallelTracker(second["ests"]) if parallel else None, wake)]
            tracker = None   # the first worker owns it now
            for w in workers:
                w.start()
            from deploy.perception.pose_filter import TwoCamFilter
            filters = []
            for i, (name, sym) in enumerate(zip(names, syms)):
                f = TwoCamFilter(sym.shape, sigma_mm=float(p.get("filter_sigma_mm", 5.0)),
                                 sigma_deg=float(p.get("filter_sigma_deg", 3.0)), q_acc=float(p.get("filter_q_acc", 2.0)),
                                 q_angacc=float(p.get("filter_q_angacc", 100.0)),
                                 gate_mm=float(p.get("filter_gate_mm", 30.0)), gate_deg=float(p.get("filter_gate_deg", 45.0)),
                                 lost_n=int(p.get("fuse_lost_frames", 10)))
                f.reset(last_good[i], t)   # the first camera's registered pose (after the colour vote, if on)
                filters.append(f)
                warn = ("  WARNING: under 120 deg, a fast turn could land on the wrong copy"
                        if f.margin_deg < 120 else "")
                print(f"[perception] {name}: filter on {len(sym.shape)} symmetric copies, smallest angle between two "
                      f"{f.margin_deg:.0f} deg (rotation gate capped at {np.degrees(f.gate_th_max):.0f} deg){warn}",
                      flush=True)
            print(f"[perception] each camera tracks in its own {'process' if in_process else 'thread'}; every pose "
                  "goes into the filter as it arrives", flush=True)
            fuse_two_cameras(p, pub, names, workers, wake, filters, auto_rereg, rereg_period, hold_s, debug)
            return

        # 2. track every new frame
        seq, last_t, n, t_print, t_image, track_s = 0, t, 0, time.time(), 0.0, 0.0
        stages = StageTimes()
        while True:
            rgb, depth, t = cam.latest_rgbd()
            if t == last_t:            # no new camera frame yet
                time.sleep(0.002)
                continue
            last_t = t
            t0 = time.perf_counter()
            stages.start()
            if tracker is not None:
                T_cam_last = tracker.track(rgb, depth, K, p.track_iters)
            else:
                T_cam_last = [est.track_one(rgb=rgb, depth=depth, K=K, iteration=p.track_iters) for est in ests]
            T_base_objs = [T_base_cam @ T for T in T_cam_last]
            stages.mark("track1")
            fit1 = ([fit_checker.check(i, ests[i], T_cam_last[i], T_base_objs[i], depth, K) for i in range(len(names))]
                    if fit_checker is not None else None)
            stages.mark("fit1")
            base1, T2, T2_cam, _t2, w2, fit2 = list(T_base_objs), None, None, None, None, None
            valid_objs = [True] * len(names)

            if second is not None:
                rgb2, depth2, _t2 = second["cam"].latest_rgbd()
                stages.mark("grab2")
                T2_cam = [est.track_one(rgb=rgb2, depth=depth2, K=second["K"], iteration=p.track_iters)
                          for est in second["ests"]]
                T2 = [second["T_base_cam"] @ T for T in T2_cam]
                stages.mark("track2")
                fit2 = ([fit_checker.check(i, second["ests"][i], T2_cam[i], T2[i], depth2, second["K"])
                         for i in range(len(names))] if fit_checker is not None else None)
                stages.mark("fit2")
                fused = []
                for i, (A, B) in enumerate(zip(T_base_objs, T2)):
                    fA = fit1[i] if fit1 is not None else None
                    fB = fit2[i] if fit2 is not None else None
                    F, lost, is_valid = fusers[i].fuse(A, B, fA, fB)
                    if is_valid:
                        last_good[i] = F
                        last_valid_t[i] = t
                        held_warned[i] = False
                        fused.append(F)
                        valid_objs[i] = True
                        if lost in (0, 1):   # restart the failing/lost camera ONLY from the passing one
                            T_base_cam_lost = T_base_cam if lost == 0 else second["T_base_cam"]
                            est_lost = ests[i] if lost == 0 else second["ests"][i]
                            restart_tracker(est_lost, np.linalg.inv(T_base_cam_lost) @ fusers[i].cam_pose(lost))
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
                                    if use_flip:   # which symmetric copy, by colour in both cameras
                                        T_flip = flips[i].at_registration(T_new_base, views_of(rgb, depth, rgb2, depth2))
                                        if not np.allclose(T_flip, T_new_base):
                                            T_new_base = T_flip
                                            restart_tracker(c_est, np.linalg.inv(c_Tbc) @ T_new_base)
                                    F_new = fusers[i].reset(T_new_base, c_idx)
                                    # Immediately sync the other camera to the newly registered pose
                                    other = 1 - c_idx
                                    T_bc_other = second["T_base_cam"] if other == 1 else T_base_cam
                                    est_other = second["ests"][i] if other == 1 else ests[i]
                                    restart_tracker(est_other, np.linalg.inv(T_bc_other) @ fusers[i].cam_pose(other))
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
                w2 = [f.w2 for f in fusers]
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
                                    if use_flip:   # which symmetric copy, by colour
                                        T_flip = flips[i].at_registration(T_new_base, views_of(rgb, depth))
                                        if not np.allclose(T_flip, T_new_base):
                                            T_new_base = T_flip
                                            restart_tracker(ests[i], np.linalg.inv(T_base_cam) @ T_new_base)
                                    last_good[i] = T_new_base
                                    last_valid_t[i] = t
                                    single_bad[i] = 0
                                    held_warned[i] = False
                                    T_base_objs[i] = T_new_base
                                    valid_objs[i] = True
                                    rereg_count[i] += 1
                                    print(f"[perception] {names[i]}: auto re-registered ({minfo}, "
                                          f"inlier={fc_new['inlier']:.2f}, bg={fc_new['bg']:.2f})", flush=True)

            stages.mark("fuse")   # fusion, restarts and re-registration (or the one-camera hold logic)
            if use_flip:
                # every frame: switch to another symmetric copy when the colour vote clearly prefers it
                v = views_of(rgb, depth, *((rgb2, depth2) if second is not None else ()))
                for i in range(len(names)):
                    if not valid_objs[i]:
                        flips[i].reset()
                        continue
                    T_new = flips[i].step(T_base_objs[i], v)
                    if T_new is None:
                        continue
                    print(f"[perception] {names[i]}: colour vote turned the pose to another symmetric copy "
                          f"(votes {flips[i].last[0]}, {flips[i].last[1]} px)", flush=True)
                    T_base_objs[i] = last_good[i] = T_new
                    if second is not None:
                        fusers[i].reset(T_new, 0)
                        restart_tracker(ests[i], np.linalg.inv(T_base_cam) @ fusers[i].cam_pose(0))
                        restart_tracker(second["ests"][i], np.linalg.inv(second["T_base_cam"]) @ fusers[i].cam_pose(1))
                    else:
                        restart_tracker(ests[i], np.linalg.inv(T_base_cam) @ T_new)

            stages.mark("flip")
            if debug is not None:
                inv1 = np.linalg.inv(T_base_cam)
                debug.put({"t": t, "t2": _t2, "ms": dict(stages.cur), "base1": base1, "base2": T2, "fused": T_base_objs,
                           "w2": w2, "fit1": fit1, "fit2": fit2, "valid": valid_objs,
                           "cam1": (rgb, K, T_cam_last,
                                    [inv1 @ T if v else None for T, v in zip(T_base_objs, valid_objs)] if second is not None else None),
                           "cam2": (rgb2, second["K"], T2_cam, None) if second is not None else None})
            stages.mark("debug")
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
            stages.mark("publish")
            stages.end()

            n += 1
            if time.time() - t_print > 5.0:
                status_tag = "" if all(valid_objs) else " [LOST/HOLD]"
                print(f"[perception] {n / (time.time() - t_print):.1f} Hz, track {1000 * track_s / n:.1f} ms/frame, "
                      f"pos {np.round(pos, 3).tolist()}, latency {1000 * (time.time() - t):.0f} ms{status_tag}", flush=True)
                print(f"[perception] ms/step: {stages.report()}", flush=True)
                msg = ("; ".join(f"{nm}: {f.report()}" for nm, f in zip(names, fusers) if f.stats["blend"] + f.stats["pick"]
                                 + f.stats["single"] + f.stats["hold"]) if fusers is not None else "")
                if msg:
                    if sum(rereg_count):
                        msg += f"; auto_rereg {rereg_count}"
                    print(f"[perception] {msg}", flush=True)
                n, t_print, track_s = 0, time.time(), 0.0
    finally:
        for w in workers:   # before the cameras and the debug recorder they feed
            w.stop()
        if debug is not None:
            debug.close()
        if tracker is not None:
            tracker.close()
        stop_frames.set()
        cam.stop()
        if second is not None:
            second["cam"].stop()


_REGISTER_LOCK = threading.Lock()   # one register at a time: both cameras' estimators share the scorer


@dataclass
class CamResult:
    """One camera's tracking of one frame (CameraWorker)."""
    seq: int                 # the worker's step count: a new result has a new seq
    gen: int                 # commands the worker had run before tracking this frame (CameraWorker.fresh)
    t: float                 # the frame's capture time
    rgb: np.ndarray
    depth: np.ndarray
    T_cam: list              # T_cam_obj per object
    T_base: list             # T_base_obj per object
    fit: list | None         # DepthFitChecker.check per object, None: fit check off


@dataclass
class RegResult:
    """A re-registration a CameraWorker ran on its newest frame. ok: an object was detected and the registered pose
    passes the depth fit check."""
    i: int
    ok: bool
    info: dict
    t: float = 0.0
    T_cam: np.ndarray | None = None
    T_base: np.ndarray | None = None
    fit: dict | None = None
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None


class CameraWorker:
    """One camera's FoundationPose on its own thread and CUDA stream. It takes the camera's newest frame, tracks every
    object on it (track_one, then the depth fit check), keeps the result as latest(), wakes the fusion thread, and
    takes the next newest frame. The two cameras' workers run at the same time, each at its own rate.

    Only the worker touches its estimators. The fusion thread changes them through commands (restart, reregister),
    which the worker runs between frames on its own stream. Each command bumps gen, and fresh(result) says whether a
    result was tracked after every command posted so far (a result tracked from the pose before a restart is not)."""

    def __init__(self, name: str, cam, K: np.ndarray, T_base_cam: np.ndarray, ests: list, track_iters: int,
                 register_iters: int, fit_checker=None, detectors=None, planes=None, tracker=None,
                 wake: threading.Event | None = None) -> None:
        import torch
        self.name, self.cam, self.K, self.T_base_cam, self.ests = name, cam, K, T_base_cam, ests
        self.iters, self.reg_iters = track_iters, register_iters
        self.fit_checker, self.detectors, self.planes, self.tracker = fit_checker, detectors, planes, tracker
        self.wake = wake if wake is not None else threading.Event()
        self.stream = torch.cuda.Stream()
        self.stages = StageTimes()
        self.steps = 0              # frames tracked
        self.error: BaseException | None = None
        self._lock = threading.Lock()
        self._cmds: list = []
        self._regs: list = []
        self._latest: CamResult | None = None
        self._gen = 0               # commands run (worker thread)
        self._posted = 0            # commands posted (fusion thread)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"track-{name}", daemon=True)

    # the fusion thread's side
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self.tracker is not None:
            self.tracker.close()

    def restart(self, i: int, T_cam_obj: np.ndarray) -> None:
        """Restart object i's tracker at T_cam_obj (restart_tracker), before the worker's next frame."""
        self._post(("restart", i, np.array(T_cam_obj, dtype=float)))

    def reregister(self, i: int) -> None:
        """Detect object i on the pad and register it on the newest frame; the answer comes from take_regs()."""
        self._post(("reregister", i))

    def _post(self, cmd: tuple) -> None:
        with self._lock:
            self._cmds.append(cmd)
            self._posted += 1

    def latest(self) -> CamResult | None:
        with self._lock:
            return self._latest

    def fresh(self, res: CamResult) -> bool:
        with self._lock:
            return res.gen >= self._posted

    def take_regs(self) -> list:
        with self._lock:
            regs, self._regs = self._regs, []
        return regs

    def check(self) -> None:
        """Raise the worker thread's error, if it stopped on one."""
        if self.error is not None:
            raise RuntimeError(f"[perception] the {self.name} camera's tracking thread failed") from self.error

    def report(self) -> str:
        with self._lock:
            return self.stages.report()

    # the worker thread
    def _run(self) -> None:
        import torch
        last_t = None
        try:
            with torch.cuda.stream(self.stream):
                while not self._stop.is_set():
                    self._run_commands(torch)
                    if self.cam.latest_color()[1] == last_t:   # no new camera frame yet (latest_rgbd copies depth)
                        time.sleep(0.002)
                        continue
                    rgb, depth, t = self.cam.latest_rgbd()
                    last_t = t
                    gen = self._gen
                    self.stages.start()
                    if self.tracker is not None:
                        T_cam = self.tracker.track(rgb, depth, self.K, self.iters)
                    else:
                        T_cam = [est.track_one(rgb=rgb, depth=depth, K=self.K, iteration=self.iters)
                                 for est in self.ests]
                    T_base = [self.T_base_cam @ T for T in T_cam]
                    self.stages.mark("track")
                    fit = ([self.fit_checker.check(i, self.ests[i], T_cam[i], T_base[i], depth, self.K)
                            for i in range(len(self.ests))] if self.fit_checker is not None else None)
                    self.stages.mark("fit")
                    with self._lock:
                        self.stages.end()
                        self.steps += 1
                        self._latest = CamResult(self.steps, gen, t, rgb, depth, T_cam, T_base, fit)
                    self.wake.set()
        except BaseException as e:   # noqa: BLE001 (re-raised in the fusion thread by check())
            self.error = e
            self.wake.set()

    def _run_commands(self, torch) -> None:
        with self._lock:
            cmds, self._cmds = self._cmds, []
        if not cmds:
            return
        for cmd in cmds:
            if cmd[0] == "restart":
                restart_tracker(self.ests[cmd[1]], cmd[2])
            else:
                reg = self._register(cmd[1])
                with self._lock:
                    self._regs.append(reg)
            self._gen += 1
        torch.cuda.current_stream().synchronize()   # the new poses are ready for a ParallelTracker's own streams
        self.wake.set()

    def _register(self, i: int) -> RegResult:
        if self.detectors is None or self.fit_checker is None or self.planes[i] is None:
            return RegResult(i, False, {"rejected": ["no pad plane, detector or fit check on this camera"]})
        rgb, depth, t = self.cam.latest_rgbd()
        mask, info = self.detectors[i].detect(depth, self.K, self.T_base_cam, self.planes[i])
        if mask is None:
            return RegResult(i, False, info, t)
        with _REGISTER_LOCK:
            T_cam = self.ests[i].register(K=self.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=self.reg_iters)
        T_base = self.T_base_cam @ T_cam
        fit = self.fit_checker.check(i, self.ests[i], T_cam, T_base, depth, self.K)
        return RegResult(i, bool(fit["ok"]), info, t, T_cam, T_base, fit, rgb, depth)


class _FrameBuffer:
    """One camera frame (rgb uint8 H x W x 3, depth float32 H x W in metres) in shared memory, for CameraProcess. A
    16-byte header holds a sequence number (odd while the frame is being written) and the capture time."""

    def __init__(self, H: int, W: int, name: str | None = None) -> None:
        from multiprocessing import shared_memory
        self.H, self.W = H, W
        # name None: create it (the creator unlinks it); else attach (a spawned child shares the creator's resource
        # tracker, which then still unlinks it once if the creator dies without close(unlink=True))
        self.shm = (shared_memory.SharedMemory(create=True, size=16 + H * W * 7) if name is None
                    else shared_memory.SharedMemory(name=name))
        buf = self.shm.buf
        self.seq = np.ndarray((1,), np.int64, buf, 0)
        self.t = np.ndarray((1,), np.float64, buf, 8)
        self.rgb = np.ndarray((H, W, 3), np.uint8, buf, 16)
        self.depth = np.ndarray((H, W), np.float32, buf, 16 + H * W * 3)

    def write(self, rgb: np.ndarray, depth: np.ndarray, t: float) -> None:
        self.seq[0] += 1                 # odd: being written
        self.rgb[...] = rgb
        self.depth[...] = depth
        self.t[0] = t
        self.seq[0] += 1                 # even: complete

    def read(self, last_seq: int):
        """(seq, rgb, depth, t), copies of the newest complete frame, or None while it is still last_seq."""
        while True:
            s = int(self.seq[0])
            if s == last_seq or s == 0:
                return None
            if s % 2:
                time.sleep(0.0002)
                continue
            rgb, depth, t = self.rgb.copy(), self.depth.copy(), float(self.t[0])
            if int(self.seq[0]) == s:
                return s, rgb, depth, t

    def close(self, unlink: bool = False) -> None:
        del self.seq, self.t, self.rgb, self.depth
        self.shm.close()
        if unlink:
            self.shm.unlink()


class _StageMeans:
    """Mean ms of each stage over the results since the last report, in StageTimes.report's format (CameraProcess:
    the child times its stages and sends them with each result)."""

    def __init__(self) -> None:
        self.sum: dict = {}
        self.n = 0

    def add(self, ms: dict) -> None:
        for k, v in ms.items():
            self.sum[k] = self.sum.get(k, 0.0) + v
        self.n += 1

    def report(self) -> str:
        if not self.n:
            return ""
        busy = sum(v for k, v in self.sum.items() if k != "wait") / self.n
        msg = ", ".join(f"{k} {v / self.n:.1f}" for k, v in self.sum.items()) + f" | busy {busy:.1f} ms/step"
        self.sum, self.n = {}, 0
        return msg


class CameraProcess:
    """CameraWorker's interface (fuse_two_cameras uses either), with the camera's FoundationPose in a child process of
    its own (perception.camera_workers=process, the default). Two FoundationPose trackers on two threads of one
    process hang or corrupt the heap (torch 2.0.0 + nvdiffrast 0.4.0: two threads that only call track_one, each with
    its own estimator, networks and rasterizer, deadlock in the refiner; with the depth fit check the process aborts
    on a heap corruption). A child process has its own CUDA context and Python interpreter, so nothing is shared and
    the two cameras' Python work runs in parallel as well.

        parent                                            child (spawned, one per camera)
          camera -> feeder thread -> shared memory  --->    newest frame -> track_one -> depth fit check
          keeps about the last second of frames             its own FoundationPose for every mesh
          reader thread <- results, registrations   <---    capture time, T_cam per object, fit, stage ms
          restart / reregister / stop               --->    run between frames

    Same arguments as CameraWorker, plus mesh_paths and fp_dir, from which the child loads FoundationPose
    (load_foundationpose). ests gives each object's starting pose (its tracker's pose now, after registration); a
    tracker (ParallelTracker, several objects) makes the child track its objects with its own ParallelTracker. A
    result's CamResult carries the parent's own copy of that frame (rgb, depth), as with CameraWorker."""

    def __init__(self, name: str, cam, K: np.ndarray, T_base_cam: np.ndarray, ests: list, track_iters: int,
                 register_iters: int, fit_checker=None, detectors=None, planes=None, tracker=None,
                 wake: threading.Event | None = None, *, mesh_paths: list, fp_dir) -> None:
        import collections
        import multiprocessing as mp
        self.name, self.cam, self.K, self.T_base_cam = name, cam, K, T_base_cam
        self.wake = wake if wake is not None else threading.Event()
        self.steps = 0
        self.error: BaseException | None = None
        self._parent_tracker = tracker
        self._lock = threading.Lock()
        self._latest: CamResult | None = None
        self._regs: list = []
        self._posted = 0
        self._stages = _StageMeans()
        self._frames: collections.OrderedDict = collections.OrderedDict()   # capture time -> (rgb, depth)
        self._stop = threading.Event()
        _, depth, _ = cam.latest_rgbd()
        self._buf = _FrameBuffer(*depth.shape)
        ctx = mp.get_context("spawn")   # CUDA cannot be used in a forked child
        self._cmd_q, self._res_q = ctx.Queue(), ctx.Queue()
        spec = {"name": name, "K": np.asarray(K, float), "T_base_cam": np.asarray(T_base_cam, float),
                "mesh_paths": [str(m) for m in mesh_paths], "fp_dir": str(fp_dir), "track_iters": int(track_iters),
                "register_iters": int(register_iters), "fit_checker": fit_checker, "detectors": detectors,
                "planes": planes, "parallel": tracker is not None, "T0": [_pose_of(est) for est in ests],
                "shm": self._buf.shm.name, "H": self._buf.H, "W": self._buf.W}
        self._proc = ctx.Process(target=_camera_process_main, args=(spec, self._cmd_q, self._res_q),
                                 name=f"track-{name}", daemon=True)
        self._proc.start()
        self._feeder = threading.Thread(target=self._feed, name=f"feed-{name}", daemon=True)
        self._reader = threading.Thread(target=self._read, name=f"read-{name}", daemon=True)

    # the fusion thread's side
    def start(self) -> None:
        self._feeder.start()
        self._reader.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._cmd_q.put(("stop",))
        except (OSError, ValueError):
            pass
        self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
        for th in (self._feeder, self._reader):
            if th.is_alive():
                th.join(timeout=2.0)
        self._buf.close(unlink=True)
        for q in (self._cmd_q, self._res_q):
            q.close()
            q.cancel_join_thread()
        if self._parent_tracker is not None:
            self._parent_tracker.close()

    def restart(self, i: int, T_cam_obj: np.ndarray) -> None:
        """Restart object i's tracker at T_cam_obj (restart_tracker), before the child's next frame."""
        self._post(("restart", i, np.array(T_cam_obj, dtype=float)))

    def reregister(self, i: int) -> None:
        """Detect object i on the pad and register it on the newest frame; the answer comes from take_regs()."""
        self._post(("reregister", i))

    def _post(self, cmd: tuple) -> None:
        with self._lock:
            self._posted += 1
        self._cmd_q.put(cmd)

    def latest(self) -> CamResult | None:
        with self._lock:
            return self._latest

    def fresh(self, res: CamResult) -> bool:
        with self._lock:
            return res.gen >= self._posted

    def take_regs(self) -> list:
        with self._lock:
            regs, self._regs = self._regs, []
        return regs

    def check(self) -> None:
        """Raise the child's error, if it stopped on one, or if it exited."""
        if self.error is not None:
            raise RuntimeError(f"[perception] the {self.name} camera's tracking process failed") from self.error
        if not self._proc.is_alive() and not self._stop.is_set():
            raise RuntimeError(f"[perception] the {self.name} camera's tracking process exited "
                               f"(code {self._proc.exitcode})")

    def report(self) -> str:
        with self._lock:
            return self._stages.report()

    # the parent's threads
    def _feed(self) -> None:
        """Every new camera frame -> the shared memory, and kept here by capture time."""
        last_t = None
        while not self._stop.is_set():
            if self.cam.latest_color()[1] == last_t:   # no new camera frame yet (latest_rgbd copies depth)
                time.sleep(0.001)
                continue
            rgb, depth, t = self.cam.latest_rgbd()
            last_t = t
            depth = np.asarray(depth, np.float32)
            with self._lock:
                self._frames[t] = (rgb, depth)
                while len(self._frames) > 90:
                    self._frames.popitem(last=False)
            self._buf.write(rgb, depth, t)

    def _frame(self, t: float) -> tuple:
        with self._lock:
            return self._frames.get(t, (None, None))

    def _read(self) -> None:
        """The child's messages -> latest(), take_regs(), check()."""
        import queue
        while not self._stop.is_set():
            try:
                msg = self._res_q.get(timeout=0.1)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break
            if msg[0] == "result":
                _, seq, gen, t, T_cam, fit, ms = msg
                rgb, depth = self._frame(t)
                res = CamResult(seq, gen, t, rgb, depth, T_cam, [self.T_base_cam @ T for T in T_cam], fit)
                with self._lock:
                    self.steps += 1
                    self._latest = res
                    self._stages.add(ms)
                self.wake.set()
            elif msg[0] == "reg":
                _, i, ok, info, t, T_cam, fit = msg
                rgb, depth = self._frame(t)
                T_base = self.T_base_cam @ T_cam if T_cam is not None else None
                with self._lock:
                    self._regs.append(RegResult(i, ok, info, t, T_cam, T_base, fit, rgb, depth))
                self.wake.set()
            elif msg[0] == "ready":
                print(f"[perception] {self.name} camera: tracking process ready ({msg[1]:.1f} s to load)", flush=True)
            elif msg[0] == "error":
                self.error = RuntimeError(msg[1])
                self.wake.set()


def _pose_of(est) -> np.ndarray:
    """T_cam_obj that est.track_one would return now (restart_tracker's inverse)."""
    import torch
    with torch.no_grad():
        return (est.pose_last.reshape(4, 4) @ est.get_tf_to_centered_mesh()).detach().cpu().numpy().astype(float)


def _camera_process_main(spec: dict, cmd_q, res_q) -> None:
    """CameraProcess's child: load FoundationPose, start every object at its pose, then track the newest frame in the
    shared memory (and run commands between frames) until 'stop'."""
    import queue
    import signal
    import traceback
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C reaches the whole process group: the parent stops it
    buf = None
    try:
        t_load = time.time()
        ests = load_foundationpose(Path(spec["fp_dir"]), [Path(m) for m in spec["mesh_paths"]],
                                   own_rasterizer=spec["parallel"])
        tracker = ParallelTracker(ests) if spec["parallel"] else None
        for est, T in zip(ests, spec["T0"]):
            restart_tracker(est, T)
        buf = _FrameBuffer(spec["H"], spec["W"], name=spec["shm"])
        K, T_bc, iters = spec["K"], spec["T_base_cam"], spec["track_iters"]
        fit_checker = spec["fit_checker"]
        res_q.put(("ready", time.time() - t_load))
        gen, seq, last, t_end = 0, 0, 0, None
        while True:
            stop = False
            while True:   # commands, between frames
                try:
                    cmd = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if cmd[0] == "stop":
                    stop = True
                    break
                if cmd[0] == "restart":
                    restart_tracker(ests[cmd[1]], cmd[2])
                else:
                    res_q.put(("reg",) + _child_register(cmd[1], ests, buf.read(-1), spec))
                gen += 1
            if stop:
                break
            got = buf.read(last)
            if got is None:
                time.sleep(0.0005)
                continue
            t0 = time.perf_counter()
            last, rgb, depth, t = got
            ms = {"wait": 1000 * (t0 - t_end)} if t_end is not None else {}
            if tracker is not None:
                T_cam = tracker.track(rgb, depth, K, iters)
            else:
                T_cam = [est.track_one(rgb=rgb, depth=depth, K=K, iteration=iters) for est in ests]
            T_cam = [np.asarray(T, float) for T in T_cam]
            t1 = time.perf_counter()
            ms["track"] = 1000 * (t1 - t0)
            fit = ([fit_checker.check(i, ests[i], T_cam[i], T_bc @ T_cam[i], depth, K) for i in range(len(ests))]
                   if fit_checker is not None else None)
            t_end = time.perf_counter()
            ms["fit"] = 1000 * (t_end - t1)
            seq += 1
            res_q.put(("result", seq, gen, t, T_cam, fit, ms))
    except BaseException:   # noqa: BLE001 (the parent raises it in check())
        res_q.put(("error", traceback.format_exc()))
    finally:
        if buf is not None:
            buf.close()


def _child_register(i: int, ests: list, got, spec: dict) -> tuple:
    """(i, ok, info, t, T_cam, fit): detect object i on the pad in the newest frame and register it (CameraProcess)."""
    detectors, planes, fit_checker = spec["detectors"], spec["planes"], spec["fit_checker"]
    if detectors is None or fit_checker is None or planes is None or planes[i] is None:
        return i, False, {"rejected": ["no pad plane, detector or fit check on this camera"]}, 0.0, None, None
    if got is None:
        return i, False, {"rejected": ["no frame yet"]}, 0.0, None, None
    _, rgb, depth, t = got
    K, T_bc = spec["K"], spec["T_base_cam"]
    mask, info = detectors[i].detect(depth, K, T_bc, planes[i])
    if mask is None:
        return i, False, info, t, None, None
    T_cam = np.asarray(ests[i].register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=spec["register_iters"]),
                       float)
    fit = fit_checker.check(i, ests[i], T_cam, T_bc @ T_cam, depth, K)
    return i, bool(fit["ok"]), info, t, T_cam, fit


def fuse_two_cameras(p, pub, names, workers, wake, filters, auto_rereg: bool, rereg_period: float, hold_s: float,
                     debug) -> None:
    """Two cameras, each tracked on its own thread (CameraWorker). Each new pose from either camera goes into that
    object's TwoCamFilter (deploy/perception/pose_filter.py) as soon as it arrives, and the filtered pose is published:
    one track that stays on one symmetric copy of the object, averages the cameras when both pass the depth fit check
    and follows the passing one otherwise. The filter's reports restart a lost camera's tracker from the filtered pose
    and ask both cameras to re-register when neither has been accepted for a while. Until Ctrl-C."""
    n_obj = len(names)
    inv = [np.linalg.inv(w.T_base_cam) for w in workers]
    last_rereg_t = [0.0] * n_obj
    held_warned = [False] * n_obj
    rereg_count = [0] * n_obj
    rereg_open = [0] * n_obj       # re-registrations posted and not answered yet
    rereg_want = [False] * n_obj   # still looking for one (the first that passes the fit check is taken)
    used = [None, None]            # seq of each camera's result given to the filters last
    last_ev = [[None, None] for _ in range(n_obj)]   # each object's last filter report per camera (debug log)
    t_new = filters[0].time()      # the newest capture time seen
    seq, n, t_print, t_image, busy_s = 0, 0, time.time(), 0.0, 0.0
    steps0 = [w.steps for w in workers]
    stages = StageTimes()

    while True:
        wake.wait(0.05)
        wake.clear()
        for w in workers:
            w.check()

        # re-registration answers: the first that passes the fit check restarts the filter (on the same copy)
        for c, w in enumerate(workers):
            for reg in w.take_regs():
                i = reg.i
                rereg_open[i] -= 1
                if not (rereg_want[i] and reg.ok):
                    continue
                rereg_want[i] = False
                T_pub = filters[i].reset(reg.T_base, reg.t)
                other = 1 - c   # the other camera starts from the registered pose too
                workers[other].restart(i, inv[other] @ T_pub)
                rereg_count[i] += 1
                print(f"[perception] {names[i]}: auto re-registered on {w.name} camera ({reg.info}, "
                      f"inlier={reg.fit['inlier']:.2f}, bg={reg.fit['bg']:.2f}); filter restarted, other camera synced",
                      flush=True)

        # every new camera result -> the filters
        res = [w.latest() for w in workers]
        new = False
        t0 = time.perf_counter()
        stages.start()
        for c, (w, r) in enumerate(zip(workers, res)):
            if r is None or r.seq == used[c] or not w.fresh(r):
                continue   # nothing new, or tracked from the pose before a restart
            used[c], new = r.seq, True
            t_new = max(t_new, r.t)
            for i in range(n_obj):
                ev = filters[i].add(c, r.t, r.T_base[i], r.fit[i] if r.fit is not None else None)
                last_ev[i][c] = ev
                if ev["lost"] is not None:   # this camera kept failing while the other was fine: restart it
                    k = ev["lost"]
                    workers[k].restart(i, inv[k] @ filters[i].pose())
                    print(f"[perception] {names[i]}: the {workers[k].name} camera lost it; restarted from the filter",
                          flush=True)
                if ev["reset"]:
                    print(f"[perception] {names[i]}: both cameras agree but the filter did not; filter restarted at "
                          f"their average", flush=True)
                if (ev["both"] and auto_rereg and rereg_open[i] == 0 and r.t - last_rereg_t[i] >= rereg_period):
                    last_rereg_t[i] = r.t
                    rereg_want[i] = True
                    rereg_open[i] = len(workers)
                    for wk in workers:   # both try at once; the first that passes is taken
                        wk.reregister(i)
        if not new:
            continue
        stages.mark("filter")

        T_base_objs = [f.pose() for f in filters]
        t = max(f.time() for f in filters)
        held = [t_new - f.last_accepted() for f in filters]   # how long since a camera pose was accepted
        valid_objs = [h <= filters[0].idle_s for h in held]
        for i in range(n_obj):
            if held[i] > hold_s and not held_warned[i]:
                print(f"[perception] {names[i]}: no camera pose accepted for {1000 * held[i]:.0f} ms; "
                      f"pausing publish until a camera finds it again (or auto re-registration)", flush=True)
                held_warned[i] = True
            elif held[i] <= hold_s:
                held_warned[i] = False
        if debug is not None and all(r is not None for r in res):
            A_res, B_res = res
            debug.put({"t": A_res.t, "t2": B_res.t, "ms": dict(stages.cur), "base1": A_res.T_base,
                       "base2": B_res.T_base, "fused": T_base_objs, "w2": None, "fit1": A_res.fit, "fit2": B_res.fit,
                       "valid": valid_objs, "filter": [[_ev_log(e) for e in evs] for evs in last_ev],
                       "cam1": (A_res.rgb, workers[0].K, A_res.T_cam,
                                [inv[0] @ T if ok else None for T, ok in zip(T_base_objs, valid_objs)]),
                       "cam2": (B_res.rgb, workers[1].K, B_res.T_cam, None)})
        stages.mark("debug")
        pos = np.array([T[:3, 3] for T in T_base_objs])
        if all(h <= hold_s for h in held):   # stop publishing once no camera pose was accepted for hold_s
            send_object_poses(pub, seq, t, names, pos,
                              np.array([matrix_to_quat_wxyz(T[:3, :3]) for T in T_base_objs]))
            seq += 1
        A_res = res[0]
        if A_res is not None and p.image_hz > 0 and A_res.t - t_image >= 1.0 / p.image_hz:   # JPEG: a few ms
            send(pub, "camera_image", {"seq": seq, "t": A_res.t, "jpeg": encode_jpeg(A_res.rgb, p.image_jpeg_quality)})
            t_image = A_res.t
        stages.mark("publish")
        stages.end()
        busy_s += time.perf_counter() - t0
        n += 1

        if time.time() - t_print > 5.0:
            dt = time.time() - t_print
            hz = [(w.steps - s0) / dt for w, s0 in zip(workers, steps0)]
            status_tag = "" if all(valid_objs) else " [LOST/HOLD]"
            print(f"[perception] published {n / dt:.1f} Hz (cameras {hz[0]:.1f} / {hz[1]:.1f} Hz), "
                  f"filter+publish {1000 * busy_s / max(n, 1):.1f} ms/step, pos {np.round(pos, 3).tolist()}, "
                  f"latency {1000 * (time.time() - t):.0f} ms{status_tag}", flush=True)
            print(f"[perception] ms/step: {workers[0].name} camera {workers[0].report()} || {workers[1].name} camera "
                  f"{workers[1].report()} || fusion {stages.report()}", flush=True)
            msg = "; ".join(f"{nm}: {f.report()}" for nm, f in zip(names, filters))
            if sum(rereg_count):
                msg += f"; auto_rereg {rereg_count}"
            print(f"[perception] {msg}", flush=True)
            n, t_print, busy_s = 0, time.time(), 0.0
            steps0 = [w.steps for w in workers]


def _ev_log(ev: dict | None) -> dict | None:
    """A filter report, for the debug log."""
    if ev is None:
        return None
    return {"accepted": bool(ev["accepted"]), "reason": ev["reason"],
            "y_mm": None if ev["y_mm"] is None else round(float(ev["y_mm"]), 1),
            "y_deg": None if ev["y_deg"] is None else round(float(ev["y_deg"]), 1)}


class StageTimes:
    """Wall time of each stage of one perception step, in ms, for finding where a step's time goes. GPU stages end in
    a host sync (track_one returns on the CPU, the fit check reads .item()), so each stage includes its GPU work.
    "wait" is the time between the end of the last step and the arrival of this step's camera frame."""

    def __init__(self) -> None:
        self.sum: dict = {}
        self.n = 0
        self.cur: dict = {}
        self.t = self.t_end = None

    def start(self) -> None:
        now = time.perf_counter()
        self.cur = {"wait": 1000 * (now - self.t_end)} if self.t_end is not None else {}
        self.t = now

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.cur[name] = self.cur.get(name, 0.0) + 1000 * (now - self.t)
        self.t = now

    def end(self) -> None:
        self.t_end = time.perf_counter()
        for k, v in self.cur.items():
            self.sum[k] = self.sum.get(k, 0.0) + v
        self.n += 1

    def report(self) -> str:
        """Mean ms per step of each stage since the last report (then reset)."""
        if not self.n:
            return ""
        busy = sum(v for k, v in self.sum.items() if k != "wait") / self.n
        msg = ", ".join(f"{k} {v / self.n:.1f}" for k, v in self.sum.items()) + f" | busy {busy:.1f} ms/step"
        self.sum, self.n = {}, 0
        return msg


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
            if item.get("ms"):   # this step's stage times so far (StageTimes): wait, track1, fit1, grab2, ..., flip
                row["ms"] = {k: round(float(v), 1) for k, v in item["ms"].items()}
            for i, name in enumerate(self.names):
                o = {k: (np.r_[T[i][:3, 3], matrix_to_quat_wxyz(T[i][:3, :3])].round(5).tolist() if T is not None
                         else None) for k, T in (("cam1", item["base1"]), ("cam2", item.get("base2")),
                                                 ("fused", item["fused"]))}
                w2 = item["w2"][i] if item.get("w2") else None   # the second camera's weight, None: not weighed
                o["w2"] = None if w2 is None else round(float(w2), 3)
                if item.get("valid") is not None:
                    o["valid"] = bool(item["valid"][i])
                if item.get("filter") is not None:   # TwoCamFilter's last report per camera: accepted, reason, y
                    o["filter"] = item["filter"][i]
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
            return None, {"n_blobs": 0, "rejected": ["nothing 1-7.5 cm above the pad, 1.5 cm inside its edges"]}
        rejected = []
        for k in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < 500 or area > 18000:
                if area >= 100:
                    rejected.append(f"{area} px: {'too small' if area < 500 else 'too big'} (500-18000)")
                continue
            blob = (labels == k)
            if int((blob & tall_dil).sum()) > 25:
                rejected.append(f"{area} px: touches something taller (hand/arm within 35 cm above the pad)")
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
            rejected.append(f"{area} px: {sl * 100:.1f} x {sw * 100:.1f} x {h95 * 100:.1f} cm (L x W x H), want "
                            f"L {self.l_min * 100:.1f}-{self.l_max * 100:.1f}, W {self.w_min * 100:.1f}-"
                            f"{self.w_max * 100:.1f}, H {self.h_min * 100:.1f}-{self.h_max * 100:.1f}")
        return None, {"n_blobs": n_lbl - 1, "rejected": rejected[:5]}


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


def stream_frames(cam, port: int, stop: threading.Event, depth_K: np.ndarray | None = None) -> None:
    """Every new camera frame -> camera_frame (raw RGB), until stop. Its own socket (one per thread).
    depth_K (perception.frame_depth): also the depth FoundationPose sees (aligned to color, uint16 mm,
    0 = no depth) and these intrinsics, so the recorder keeps the full RGB-D input."""
    pub = open_publisher(port)
    seq, last_t = 0, None
    while not stop.is_set():
        if depth_K is None:
            rgb, t = cam.latest_color()
            depth_mm = None
        else:
            rgb, depth, t = cam.latest_rgbd()
        if t == last_t:
            time.sleep(0.002)
            continue
        last_t = t
        if depth_K is not None:
            depth_mm = np.clip(np.rint(depth * 1000.0), 0, 65535).astype(np.uint16)
        send_frame(pub, seq, t, rgb, depth_mm, depth_K)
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
    if cfg.perception.source not in ("camera", "fake"):
        raise SystemExit(f"[perception] perception.source={cfg.perception.source}: camera | fake")
    pub = open_publisher(cfg.bus.object_pose_port)
    try:
        (publish_fake if cfg.perception.source == "fake" else track_camera)(cfg, pub)
    except KeyboardInterrupt:
        pass
    finally:
        pub.close(linger=0)


if __name__ == "__main__":
    main()
