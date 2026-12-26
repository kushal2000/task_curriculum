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
     With two cameras (perception.extrinsics_second), each camera tracks in a child process of its own
     (CameraProcess), taking its newest frame as soon as it is done with the last one, and the processes share the
     GPU through an MPS daemon this node starts for itself and stops at the end (start_mps), so their GPU work
     overlaps. The main process waits until both cameras have a new pose and fuses the pair (SymFuser,
     deploy/perception/fusion.py: blended when they agree, the passing one when the other fails its fit check); a camera
     that sent nothing for pair_stale_s is late and the other goes on alone if its pose is good enough. The status line
     prints each camera's rate and stage times, the pair rate and the fusion's counts.
  Symmetry (deploy/perception). At startup each object's symmetry groups come from its mesh and texture
     (which turns leave its shape the same, and which also leave its colours the same). Two cameras: the fused pose stays
     on the shape copy the first camera registered, whatever its colours. One camera: perception.flip_check, a colour
     vote that picks which copy the camera sees, at registration, after re-registration and every frame (switching
     after flip_frames agreeing frames).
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
    """RealSense -> FoundationPose, until Ctrl-C. Everything that runs on its own (cameras, threads, processes) is put
    in `cleanup` as it starts, and stopped here in the opposite order, whenever Ctrl-C comes, also while loading."""
    cleanup: list = []
    try:
        _track_camera(cfg, pub, cleanup)
    finally:
        CtrlC.ignore()
        for name, stop in reversed(cleanup):
            try:
                stop()
            except Exception as e:   # one failing must not keep the others running
                if not CtrlC.asked:
                    print(f"[perception] stopping {name}: {type(e).__name__}: {e}", flush=True)


def _track_camera(cfg, pub, cleanup: list) -> None:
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
    cleanup.append(("the first camera", cam.stop))
    cam.start()
    K = cam.K()  # intrinsics
    print(f"[perception] {cam.name} {cam.serial}, {p.camera_width}x{p.camera_height} at {p.camera_fps} fps, "
          f"extrinsics {calib_path.name}, meshes {[m.name for m in mesh_paths]}", flush=True)
    # perception.extrinsics_second: a second camera, its own FoundationPose per object; the poses are fused (SymFuser)
    second = None
    if p.get("extrinsics_second"):
        calib2_path = repo_path(p.extrinsics_second)
        calib2 = json.loads(calib2_path.read_text())
        serial2 = calib2.get("camera_serial")
        if serial2 is None or serial2 == serial:
            raise SystemExit(f"[perception] {calib2_path.name}: camera_serial {serial2}, it must be another camera")
        cam2 = RealSense(serial=serial2, width=p.camera_width, height=p.camera_height, fps=p.camera_fps)
        cleanup.append(("the second camera", cam2.stop))
        cam2.start()
        second = {"cam": cam2, "K": cam2.K(), "T_base_cam": np.asarray(calib2["T_base_cam"], dtype=float),
                  "name": calib2_path.name}
        print(f"[perception] second camera {cam2.name} {cam2.serial}, extrinsics {calib2_path.name}; "
              "one tracking process per camera, poses fused (SymFuser)", flush=True)
        start_mps()   # before anything uses CUDA: this process and its children join it when they first do
    parallel = p.parallel_track and len(names) > 1
    ests = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=parallel)
    if second is not None:
        second["ests"] = load_foundationpose(fp_dir, mesh_paths, own_rasterizer=parallel)   # its own glctx either way
    tracker = ParallelTracker(ests) if parallel and second is None else None   # two cameras: the children's own
    if tracker is not None:
        cleanup.append(("the tracker", tracker.close))
    from deploy.perception.flip import FlipCheck
    from deploy.perception.symmetry import Symmetry, canon
    syms = [Symmetry(m) for m in mesh_paths]
    use_flip = bool(p.get("flip_check", True)) and second is None   # one camera only
    for name, sym in zip(names, syms):
        sm = sym.summary()
        print(f"[perception] {name}: shape symmetries {sm['shape']}"
              + (f", look-alike {sm['appearance']}, colour vote between {sm['vote_set']}" if use_flip else ""), flush=True)
    flips = [FlipCheck(sym, share=float(p.get("flip_share", 0.3)), frames=int(p.get("flip_frames", 3))) for sym in syms]

    def views_of(rgb, depth) -> list:
        """The camera's image for the colour vote: (K, T_base_cam, rgb, depth, robot depth)."""
        return [(K, T_base_cam, rgb, depth, None)]
    debug = DebugRecorder(repo_path(p.debug_dir), names, mesh_paths, p.camera_fps) if p.get("debug_dir") else None

    if debug is not None:
        cleanup.append(("the debug recorder", debug.close))
    stop_frames, streams = threading.Event(), []   # the threads sending the cameras' frames (stream_frames)

    def end_streams() -> None:   # they read the cameras, and must not be sending while Python exits (zmq aborts)
        stop_frames.set()
        for th in streams:
            th.join(timeout=2.0)
    cleanup.append(("the frame streams", end_streams))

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
                                   min_vis_inlier=float(p.get("fit_min_vis_inlier", 0.55)),
                                   max_buried=float(p.get("fit_max_buried_mm", 12.0)) * 1e-3)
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
        streams.append(threading.Thread(target=stream_frames, args=(cam, cfg.bus[FRAME_PORT], stop_frames, depth_K),
                                        daemon=True))
        streams[-1].start()
        if second is not None:
            # the second camera's frames on its `cameras` entry's port (matched by serial), so recorder.py
            # record.extra_cameras=[<name>] records it; camera_stream.py cannot open a camera this process holds
            match = [n for n, c in (cfg.get("cameras") or {}).items() if str(c.serial) == str(second["cam"].serial)]
            if match:
                port2 = cfg.cameras[match[0]].port
                depth_K2 = second["K"] if p.get("frame_depth", False) else None
                streams.append(threading.Thread(target=stream_frames,
                                                args=(second["cam"], port2, stop_frames, depth_K2), daemon=True))
                streams[-1].start()
                print(f"[perception] second camera's frames -> port {port2} (record.extra_cameras=[{match[0]}])",
                      flush=True)
            else:
                print(f"[perception] second camera {second['cam'].serial}: not in `cameras`, its frames are not "
                      "streamed (nothing to record)", flush=True)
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
            T1_new = flips[i].at_registration(T1_base, views_of(rgb, depth))
            if not np.allclose(T1_new, T1_base):
                T_cam_last[i] = np.linalg.inv(T_base_cam) @ T1_new
                restart_tracker(est, T_cam_last[i])
                print(f"[perception] {name}: colour vote turned the registered pose to another symmetric copy "
                      f"(votes {flips[i].last[0]}, {flips[i].last[1]} px)", flush=True)
    print(f"[perception] tracking{' in parallel' if parallel else ''}"
          f"{' with both cameras' if second is not None else ''}"
          f"{' [depth fit + auto-recovery]' if use_fit else ''}. Ctrl-C stops.", flush=True)
    last_good = [T_base_cam @ T for T in T_cam_last]
    last_valid_t = [t] * len(names)
    last_rereg_t = [0.0] * len(names)
    single_bad = [0] * len(names)
    rereg_count = [0] * len(names)
    held_warned = [False] * len(names)

    if second is not None:
        # 2. two cameras: one tracking process each, their results fused here in pairs
        wake = threading.Event()
        workers = []

        def end_workers() -> None:
            for w in workers:   # both at once: each takes a second or two to end
                w.request_stop()
            for w in workers:
                w.stop()
        cleanup.append(("the tracking processes", end_workers))
        for name, c, K_c, T_bc, es, planes in (
                ("first", cam, K, T_base_cam, ests, planes1),
                ("second", second["cam"], second["K"], second["T_base_cam"], second["ests"], planes2)):
            workers.append(CameraProcess(name, c, K_c, T_bc, es, p.track_iters, p.register_iters, fit_checker,
                                         detectors, planes, parallel, wake, mesh_paths, fp_dir))
        for w in workers:
            w.start()
        from deploy.perception.fusion import SymFuser
        fusers = [SymFuser(sym.shape, sigma_mm=float(p.get("fuse_sigma_mm", 3.0)),
                           agree_mm=float(p.get("fuse_agree_mm", 20.0)), agree_deg=float(p.get("fuse_agree_deg", 15.0)),
                           lost_s=float(p.get("fuse_lost_s", 0.3)), both_s=float(p.get("fuse_both_s", 0.1)),
                           late_s=float(p.get("pair_late_s", 0.1)), better_ratio=float(p.get("fuse_better_ratio", 4.0)),
                           better_min=float(p.get("fuse_better_min", 0.1)))
                  for sym in syms]
        for f, T in zip(fusers, last_good):
            f.reset(T, 0)   # the first camera's registered pose: the copy it is on is the one published from here on
        print("[perception] each camera tracks in its own process; their poses are fused in pairs", flush=True)
        fuse_two_cameras(p, pub, names, workers, wake, fusers, t, auto_rereg, rereg_period, hold_s, debug)
        return

    # 2. one camera: track every new frame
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
        base1 = list(T_base_objs)
        valid_objs = [True] * len(names)

        if fit1 is not None:
            # depth fit check & automatic re-registration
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

        stages.mark("hold")   # hold and re-registration
        if use_flip:
            # every frame: switch to another symmetric copy when the colour vote clearly prefers it
            v = views_of(rgb, depth)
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
                restart_tracker(ests[i], np.linalg.inv(T_base_cam) @ T_new)

        stages.mark("flip")
        if debug is not None:
            debug.put({"t": t, "t2": None, "ms": dict(stages.cur), "base1": base1, "base2": None,
                       "fused": T_base_objs, "w2": None, "fit1": fit1, "fit2": None, "valid": valid_objs,
                       "cam1": (rgb, K, T_cam_last, None), "cam2": None})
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
            if sum(rereg_count):
                print(f"[perception] auto_rereg {rereg_count}", flush=True)
            n, t_print, track_s = 0, time.time(), 0.0


@dataclass
class CamResult:
    """One camera's tracking of one frame (CameraProcess)."""
    seq: int                 # the worker's step count: a new result has a new seq
    gen: int                 # commands the worker had run before tracking this frame (CameraProcess.fresh)
    t: float                 # the frame's capture time
    rgb: np.ndarray
    depth: np.ndarray
    T_cam: list              # T_cam_obj per object
    T_base: list             # T_base_obj per object
    fit: list | None         # DepthFitChecker.check per object, None: fit check off


@dataclass
class RegResult:
    """A re-registration a CameraProcess ran on its newest frame. ok: an object was detected and the registered pose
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


def start_mps() -> None:
    """Start an MPS daemon for this process and its children, so the two cameras' processes use the GPU at the same
    time instead of taking turns (tracking + fit check 15 -> 10.6 ms per frame, RTX 5090). Call it before the first
    use of CUDA.

    The daemon is private: its own pipe folder, which only this process's environment names, so no other program on
    the GPU joins it. It cannot be stopped from here (this process stays its client until it exits), so a small shell
    waits for this process to end, however it ends, then stops the daemon and removes the folder. Without a working
    daemon the cameras still track, only slower: a warning, not an error."""
    import os
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("nvidia-cuda-mps-control")
    if exe is None:
        print("[perception] WARNING: no nvidia-cuda-mps-control: tracking without MPS (about 5 ms slower)", flush=True)
        return
    folder = tempfile.mkdtemp(prefix="perception_mps_")   # short: the pipe is a unix socket (path under 108 bytes)
    mps_env = {"CUDA_MPS_PIPE_DIRECTORY": folder, "CUDA_MPS_LOG_DIRECTORY": folder}
    env = {**os.environ, **mps_env}
    try:
        r = subprocess.run([exe, "-d"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, start_new_session=True)
        ok = r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if not ok:
        print("[perception] WARNING: the MPS daemon did not start: tracking without it (about 5 ms slower)", flush=True)
        shutil.rmtree(folder, ignore_errors=True)
        return
    subprocess.Popen(["/bin/sh", "-c", 'while kill -0 "$1" 2>/dev/null; do sleep 0.5; done; '
                      'echo "quit -t 5" | "$2"; rm -rf -- "$3"', "sh", str(os.getpid()), exe, folder],
                     env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)   # its own session: Ctrl-C does not reach it
    os.environ.update(mps_env)
    print("[perception] MPS daemon started for the tracking processes", flush=True)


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
    """One camera's FoundationPose in a child process of its own, tracking the camera's newest frame, then taking the
    next newest. The two cameras' processes run at the same time, each at its own rate. A child has its own CUDA
    context and Python interpreter, so nothing is shared between the cameras but the GPU (through MPS: start_mps).

        parent                                            child (spawned, one per camera)
          camera -> feeder thread -> shared memory  --->    newest frame -> track_one -> depth fit check
          keeps about the last second of frames             its own FoundationPose for every mesh
          reader thread <- results, registrations   <---    capture time, T_cam per object, fit, stage ms
          restart / reregister / stop               --->    run between frames

    ests gives each object's starting pose (its tracker's pose now, after registration); the child loads its own
    FoundationPose from mesh_paths and fp_dir. parallel (several objects): the child tracks them with a
    ParallelTracker. A result's CamResult carries the parent's own copy of that frame (rgb, depth).

    The estimators are changed through commands (restart, reregister), which the child runs between frames. Each
    command bumps gen, and fresh(result) says whether a result was tracked after every command posted so far (a
    result tracked from the pose before a restart is not)."""

    def __init__(self, name: str, cam, K: np.ndarray, T_base_cam: np.ndarray, ests: list, track_iters: int,
                 register_iters: int, fit_checker, detectors, planes, parallel: bool, wake: threading.Event,
                 mesh_paths: list, fp_dir) -> None:
        import collections
        import multiprocessing as mp
        self.name, self.cam, self.K, self.T_base_cam = name, cam, K, T_base_cam
        self.wake = wake
        self.steps = 0
        self.error: BaseException | None = None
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
                "planes": planes, "parallel": parallel, "T0": [_pose_of(est) for est in ests],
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

    def request_stop(self) -> None:
        """Ask the child to end, without waiting for it."""
        if not self._stop.is_set():
            self._stop.set()
            self._cmd_q.put(("stop",))

    def stop(self) -> None:
        self.request_stop()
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
    shared memory (and run commands between frames) until 'stop', or until the parent is gone (killed: no 'stop')."""
    import multiprocessing as mp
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
                if not mp.parent_process().is_alive():
                    break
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


def fuse_two_cameras(p, pub, names, workers, wake, fusers, t_start: float, auto_rereg: bool, rereg_period: float,
                     hold_s: float, debug) -> None:
    """Two cameras, each tracked in its own process (CameraProcess), fused in pairs, one SymFuser per object. Until
    Ctrl-C.

    When. A fusion waits until both cameras have a new result since the last one, and takes the newest of each. A camera
    whose last result was captured more than pair_stale_s before the other's new one is late, and after pair_late_s it
    counts as failed: the other is fused without it (SymFuser's rule 5). Results tracked before a restart are not
    used (CameraProcess.fresh).
    After. A camera SymFuser reports lost restarts from the fused pose. When both have failed, both re-register: the
    first result that passes the fit check is taken (on the same symmetric copy) and the other camera restarts from it.
    Publish. A valid pose at the pair's newest capture time. While both fail, or neither sends anything (they are
    re-registering), the last pose is held for up to hold_s after the last valid one, at the newest capture time; then
    nothing is published."""
    n_obj = len(names)
    inv = [np.linalg.inv(w.T_base_cam) for w in workers]
    stale_s = float(p.get("pair_stale_s", 0.035))
    last_rereg_t = [0.0] * n_obj
    rereg_count = [0] * n_obj
    rereg_open = [0] * n_obj       # re-registrations posted and not answered yet
    rereg_want = [False] * n_obj   # still looking for one (the first that passes the fit check is taken)
    held_warned = [False] * n_obj
    last_valid_t = [t_start] * n_obj
    T_fused = [f.F for f in fusers]
    used = [None, None]            # seq of each camera's last fused result
    last_t = [t_start + 10.0] * 2   # its capture time; at the start, wait up to 10 s for a camera still loading
    t_pub = t_start                # the newest capture time published
    seq, n_pair, n_pub, n, t_print, t_image, busy_s = 0, 0, 0, 0, time.time(), 0.0, 0.0
    steps0 = [w.steps for w in workers]
    stages = StageTimes()

    def publish(t: float) -> None:
        """The fused poses at capture time t, unless an object has had no valid pose for hold_s."""
        nonlocal seq, n_pub, t_pub
        for i in range(n_obj):
            held = t - last_valid_t[i]
            if held > hold_s and not held_warned[i]:
                print(f"[perception] {names[i]}: no camera has a good pose for {1000 * held:.0f} ms; pausing publish until "
                      f"one finds it again (or auto re-registration)", flush=True)
            held_warned[i] = held > hold_s
        if t <= t_pub or any(held_warned):
            return
        send_object_poses(pub, seq, t, names, np.array([T[:3, 3] for T in T_fused]),
                          np.array([matrix_to_quat_wxyz(T[:3, :3]) for T in T_fused]))
        t_pub = t
        seq += 1
        n_pub += 1

    while True:
        woken = wake.wait(1.0 / p.camera_fps)
        wake.clear()
        for w in workers:
            w.check()

        # re-registration answers: the first that passes the fit check restarts the fusion (on the same copy)
        for c, w in enumerate(workers):
            for reg in w.take_regs():
                i = reg.i
                rereg_open[i] -= 1
                if not (rereg_want[i] and reg.ok):
                    continue
                rereg_want[i] = False
                T_fused[i] = fusers[i].reset(reg.T_base, c)
                last_valid_t[i] = max(last_valid_t[i], reg.t)
                other = 1 - c   # the other camera starts from the registered pose too
                workers[other].restart(i, inv[other] @ fusers[i].cam_pose(other))
                rereg_count[i] += 1
                print(f"[perception] {names[i]}: auto re-registered on {w.name} camera ({reg.info}, "
                      f"inlier={reg.fit['inlier']:.2f}, bg={reg.fit['bg']:.2f}); other camera synced", flush=True)

        # pair the cameras' new results
        res = [w.latest() for w in workers]
        res = [r if r is not None and r.seq != used[c] and w.fresh(r) else None
               for c, (w, r) in enumerate(zip(workers, res))]
        t_new = max((r.t for r in res if r is not None), default=None)
        t_cam = t_new if woken else max(w.cam.latest_color()[1] for w in workers)   # nothing sent for a frame: the clock
        if t_new is None:                                                           # goes on with the cameras' frames
            if not woken and None not in used and t_cam - max(last_t) > stale_s:
                publish(t_cam)   # neither sends anything: hold the last pose
            continue
        if any(r is None and t_cam - last_t[c] <= stale_s for c, r in enumerate(res)):
            continue   # the other camera's is on its way
        t0 = time.perf_counter()
        stages.start()
        A, B = res
        silent = tuple(t_cam - x for x in last_t)   # since each camera's last result, before this one
        for c, r in enumerate(res):
            if r is not None:
                used[c], last_t[c] = r.seq, r.t
        n_pair += A is not None and B is not None

        valid = [False] * n_obj
        for i in range(n_obj):
            T_fused[i], lost, valid[i] = fusers[i].fuse(
                *(r.T_base[i] if r is not None else None for r in res),
                *(r.fit[i] if r is not None and r.fit is not None else None for r in res), t_new, silent)
            if valid[i]:
                last_valid_t[i] = max(last_valid_t[i], t_new)
            if lost in (0, 1):
                workers[lost].restart(i, inv[lost] @ fusers[i].cam_pose(lost))
                print(f"[perception] {names[i]}: the {workers[lost].name} camera lost it; restarted from the fused pose",
                      flush=True)
            elif lost == "both" and auto_rereg and rereg_open[i] == 0 and t_new - last_rereg_t[i] >= rereg_period:
                last_rereg_t[i] = t_new
                rereg_want[i] = True
                rereg_open[i] = len(workers)
                for w in workers:   # both try at once; the first that passes is taken
                    w.reregister(i)
        stages.mark("fuse")
        publish(t_new)
        stages.mark("publish")

        if debug is not None:
            debug.put({"t": A.t if A is not None else t_new, "t2": B.t if B is not None else None,
                       "ms": dict(stages.cur), "base1": A.T_base if A is not None else None,
                       "base2": B.T_base if B is not None else None, "fused": list(T_fused),
                       "w2": [f.w2 for f in fusers], "why": [f.why for f in fusers], "fit1": A.fit if A is not None else None,
                       "fit2": B.fit if B is not None else None, "valid": valid,
                       "cam1": (A.rgb, workers[0].K, A.T_cam,
                                [inv[0] @ T if ok else None for T, ok in zip(T_fused, valid)]) if A is not None else None,
                       "cam2": (B.rgb, workers[1].K, B.T_cam, None) if B is not None else None})
        if A is not None and p.image_hz > 0 and A.t - t_image >= 1.0 / p.image_hz:   # JPEG: a few ms
            send(pub, "camera_image", {"seq": seq, "t": A.t, "jpeg": encode_jpeg(A.rgb, p.image_jpeg_quality)})
            t_image = A.t
        stages.mark("image+debug")
        stages.end()
        busy_s += time.perf_counter() - t0
        n += 1

        if time.time() - t_print > 5.0:
            dt = time.time() - t_print
            hz = [(w.steps - s0) / dt for w, s0 in zip(workers, steps0)]
            print(f"[perception] published {n_pub / dt:.1f} Hz, pairs {n_pair / dt:.1f} Hz (cameras {hz[0]:.1f} / "
                  f"{hz[1]:.1f} Hz), fuse+publish {1000 * busy_s / n:.1f} ms/step, "
                  f"pos {np.round([T[:3, 3] for T in T_fused], 3).tolist()}, latency {1000 * (time.time() - t_new):.0f} ms"
                  f"{'' if all(valid) else ' [LOST/HOLD]'}", flush=True)
            print(f"[perception] ms/step: {workers[0].name} camera {workers[0].report()} || {workers[1].name} camera "
                  f"{workers[1].report()} || fusion {stages.report()}", flush=True)
            msg = "; ".join(f"{nm}: {f.report()}" for nm, f in zip(names, fusers))
            if sum(rereg_count):
                msg += f"; auto_rereg {rereg_count}"
            print(f"[perception] {msg}", flush=True)
            n_pair, n_pub, n, t_print, busy_s = 0, 0, 0, time.time(), 0.0
            steps0 = [w.steps for w in workers]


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
                if item.get("why") is not None:   # how the fusion chose the pose (fusion.WHY)
                    o["why"] = item["why"][i]
                if item.get("valid") is not None:
                    o["valid"] = bool(item["valid"][i])
                for fk, fkey in (("fit1", "fit1"), ("fit2", "fit2")):
                    if item.get(fkey) is not None:
                        f = item[fkey][i]
                        o[fk] = {"ok": bool(f["ok"]), "inlier": round(float(f["inlier"]), 3),
                                 "occ": round(float(f["occ"]), 3), "bg": round(float(f["bg"]), 3),
                                 "buried": bool(f.get("buried", False))}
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
        import queue
        try:
            self.q.put(None, timeout=5)   # full: the thread is still writing, or it stopped on an error
        except queue.Full:
            print("[perception] debug recording: the writer is stuck, its last frames are lost", flush=True)
        self.thread.join(timeout=5 if self.q.full() else 30)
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
    Also rejects poses whose mesh centroid falls outside generous workspace bounds, and buried ones: a corner of the
    mesh's box more than max_buried below the pad's top (or the table's, off the pad). The depth alone can pass those:
    the part inside the pad counts as hidden behind something closer."""

    def __init__(self, mesh_paths: list[Path], pad_center=(0.018, -0.512), pad_size=(0.57, 0.39),
                 pad_z: float = 0.327, tol_m: float = 0.010, min_inlier: float = 0.30,
                 max_bg: float = 0.30, min_vis_inlier: float = 0.55,
                 max_buried: float = 0.012, table_z: float = 0.291) -> None:
        import trimesh
        self.pad_center = (float(pad_center[0]), float(pad_center[1]))
        self.pad_half = (float(pad_size[0]) / 2.0 + 0.14, float(pad_size[1]) / 2.0 + 0.14)
        self.z_lo, self.z_hi = float(pad_z) - 0.045, float(pad_z) + 0.55
        self.tol_m = float(tol_m)
        self.min_inlier = float(min_inlier)
        self.max_bg = float(max_bg)
        self.min_vis_inlier = float(min_vis_inlier)
        bounds = [np.asarray(trimesh.load(m, force="mesh").bounds, dtype=float) for m in mesh_paths]
        self.centroids = [b.mean(axis=0) for b in bounds]
        self.corners = [np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]]) for b in bounds]
        # the pad 1 cm in from its edges: a corner beside the pad may go down to the table
        self.pad_in = (float(pad_size[0]) / 2.0 - 0.01, float(pad_size[1]) / 2.0 - 0.01)
        self.pad_z, self.table_z, self.max_buried = float(pad_z), float(table_z), float(max_buried)

    def buried(self, i: int, T_base_obj: np.ndarray) -> bool:
        """Is object i at T_base_obj inside the pad or the table?"""
        c = self.corners[i] @ T_base_obj[:3, :3].T + T_base_obj[:3, 3]
        on_pad = ((np.abs(c[:, 0] - self.pad_center[0]) <= self.pad_in[0])
                  & (np.abs(c[:, 1] - self.pad_center[1]) <= self.pad_in[1]))
        return bool(np.any(c[:, 2] < np.where(on_pad, self.pad_z, self.table_z) - self.max_buried))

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
        buried = self.buried(i, T_base_obj)
        ok = ((inlier >= self.min_inlier) and (bg <= self.max_bg) and (vis_inlier >= self.min_vis_inlier)
              and not buried)
        in_norm = max(0.0, (inlier - self.min_inlier) / max(1.0 - self.min_inlier, 1e-6))
        bg_norm = max(0.0, 1.0 - bg / max(self.max_bg, 1e-6))
        quality = (in_norm ** 2) * bg_norm if ok else 0.0
        return {"ok": ok, "quality": float(quality), "inlier": float(inlier), "vis_inlier": float(vis_inlier),
                "occ": float(occ), "bg": float(bg), "n_rend": n_rend, "in_bounds": True, "buried": buried}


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


class CtrlC:
    """Ctrl-C stops the node (KeyboardInterrupt) until its cleanup starts; from then on it is ignored, since it would
    cut the cleanup short and leave threads sending while Python exits. Not ignored before that: a library can swallow
    the interrupt (kornia's lazy imports do), and the next Ctrl-C must still work. The cleanup's waits have timeouts."""
    asked = False

    @classmethod
    def install(cls) -> None:
        import signal
        signal.signal(signal.SIGINT, cls._on_sigint)

    @classmethod
    def _on_sigint(cls, _sig, _frame) -> None:
        if not cls.asked:
            print("\n[perception] stopping (a few seconds) ...", flush=True)
        cls.asked = True
        raise KeyboardInterrupt

    @staticmethod
    def ignore() -> None:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def main() -> None:
    cfg = load_config()
    CtrlC.install()
    check_perception(cfg)
    if cfg.perception.source not in ("camera", "fake"):
        raise SystemExit(f"[perception] perception.source={cfg.perception.source}: camera | fake")
    pub = open_publisher(cfg.bus.object_pose_port)
    try:
        (publish_fake if cfg.perception.source == "fake" else track_camera)(cfg, pub)
    except KeyboardInterrupt:
        pass
    except Exception:
        if not CtrlC.asked:   # else: an interrupted import or call failing on the way out
            raise
    finally:
        CtrlC.ignore()
        pub.close(linger=0)
        print("[perception] stopped", flush=True)


if __name__ == "__main__":
    main()
