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
    if p.frame_stream:
        threading.Thread(target=stream_frames, args=(cam, cfg.bus[FRAME_PORT], stop_frames), daemon=True).start()
    try:
        # 1. register on the first frame
        T_cam_last = [None] * len(names)   # each object's newest T_cam_obj
        for i, (name, est) in enumerate(zip(names, ests)):
            print(f"[perception] object {i + 1}/{len(names)}: {name}. Click 4 corners of a box around it.",
                  flush=True)
            rgb, depth, t = cam.latest_rgbd()
            mask = select_mask(rgb)
            t0 = time.time()
            T_cam_last[i] = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=p.register_iters)
            print(f"[perception] {name} registered in {time.time() - t0:.2f} s.", flush=True)
            if second is not None:
                print(f"[perception] {name}, SECOND camera ({second['name']}): click 4 corners of a box around it.",
                      flush=True)
                rgb2, depth2, _ = second["cam"].latest_rgbd()
                second["ests"][i].register(K=second["K"], rgb=rgb2, depth=depth2, ob_mask=select_mask(rgb2),
                                           iteration=p.register_iters)
                print(f"[perception] {name} registered on the second camera.", flush=True)
        print(f"[perception] tracking{' in parallel' if parallel else ''}"
              f"{' with both cameras' if second is not None else ''}. Ctrl-C stops.", flush=True)
        fuser = (PoseFuser(len(names), p.fuse_sigma_mm, p.fuse_lost_mm, p.fuse_lost_deg, p.fuse_lost_frames)
                 if second is not None else None)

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
            base1, T2, T2_cam, _t2, w2 = T_base_objs, None, None, None, None
            if second is not None:
                rgb2, depth2, _t2 = second["cam"].latest_rgbd()
                T2_cam = [est.track_one(rgb=rgb2, depth=depth2, K=second["K"], iteration=p.track_iters)
                          for est in second["ests"]]
                T2 = [second["T_base_cam"] @ T for T in T2_cam]
                fused = []
                for i, (A, B) in enumerate(zip(T_base_objs, T2)):
                    F, lost = fuser.fuse(i, A, B)
                    fused.append(F)
                    if lost is not None:   # restart that camera's tracker from the other's pose
                        T_base_cam_lost = T_base_cam if lost == 0 else second["T_base_cam"]
                        est = ests[i] if lost == 0 else second["ests"][i]
                        restart_tracker(est, np.linalg.inv(T_base_cam_lost) @ fuser.restart_pose(i, lost))
                        print(f"[perception] {names[i]}: the {('first', 'second')[lost]} camera lost it "
                              f"(disagreed > {p.fuse_lost_mm:.0f} mm / {p.fuse_lost_deg:.0f} deg for "
                              f"{p.fuse_lost_frames} frames): its tracker restarted from the other's pose", flush=True)
                w2 = fuser.stats["w2"][-len(T2):]
                T_base_objs = fused
            if debug is not None:
                inv1 = np.linalg.inv(T_base_cam)
                debug.put({"t": t, "t2": _t2, "base1": base1, "base2": T2, "fused": T_base_objs,
                           "w2": w2,
                           "cam1": (rgb, K, T_cam_last, [inv1 @ T for T in T_base_objs] if second is not None else None),
                           "cam2": (rgb2, second["K"], T2_cam, None) if second is not None else None})
            track_s += time.perf_counter() - t0
            pos = np.array([T[:3, 3] for T in T_base_objs])
            send_object_poses(pub, seq, t, names, pos, np.array([matrix_to_quat_wxyz(T[:3, :3]) for T in T_base_objs]))
            seq += 1
            if p.image_hz > 0 and t - t_image >= 1.0 / p.image_hz:   # JPEG costs a few ms per frame
                send(pub, "camera_image", {"seq": seq, "t": t, "jpeg": encode_jpeg(rgb, p.image_jpeg_quality)})
                t_image = t

            n += 1
            if time.time() - t_print > 5.0:
                print(f"[perception] {n / (time.time() - t_print):.1f} Hz, track {1000 * track_s / n:.1f} ms/frame, "
                      f"pos {np.round(pos, 3).tolist()}, latency {1000 * (time.time() - t):.0f} ms", flush=True)
                msg = fuser.report() if fuser is not None else ""
                if msg:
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
                row["objects"][name] = o
            self.log.write(json.dumps(row) + "\n")
            for cam in ("cam1", "cam2"):
                if item.get(cam) is None:
                    continue
                rgb, K, T_cam, T_fused_cam = item[cam]
                img = np.ascontiguousarray(rgb).copy()
                for i in range(len(self.names)):
                    self._box(img, K, T_cam[i], self.corners[i], (0, 255, 0))
                    if T_fused_cam is not None:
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


class PoseFuser:
    """Two cameras' base-frame poses of each object -> one pose, without jumps, and which camera (if either) has lost
    the object. Positions in mm, angles in deg, 1 deg counted as 1 mm.
    1. Offset: the calibrations disagree by a near-constant amount (2026-12-16: 15-19 mm, 3-4 deg). The second
       camera's pose is moved into the first camera's frame by an offset learned from the frames where both agree
       and are still (slowly, so it follows the object's position). Absolute accuracy is the first camera's, as
       before; the first camera alone was used for every robot run up to 2026-12-16.
    2. Blend: each camera weighted by 1 / (sigma^2 + e^2), e its own recent jitter (its frame-to-frame jump, smoothed
       over a few frames). A camera whose view is blocked jumps around and loses weight smoothly, so the output never
       switches between cameras; at rest both count about equally.
    3. Lost: if the two (offset-corrected) stay further apart than lost_mm / lost_deg for lost_frames frames, the
       camera that jumped more over those frames has lost the object: fuse() names it and restart_pose() gives the
       pose to restart its tracker from (the other camera's)."""

    def __init__(self, n: int, sigma_mm: float = 3.0, lost_mm: float = 40.0, lost_deg: float = 30.0,
                 lost_frames: int = 10, offset_rate: float = 0.01) -> None:
        self.sigma, self.lost_mm, self.lost_deg, self.lost_frames, self.rate = (sigma_mm, lost_mm, lost_deg,
                                                                                 lost_frames, offset_rate)
        self.F = [None] * n          # the last fused pose
        self.off_t = [None] * n      # second - first, base frame (m)
        self.off_R = [None] * n      # R_second @ R_first^T
        self.bad = [0] * n
        self.bad_e = [np.zeros(2) for _ in range(n)]
        self.prev = [None] * n       # the last raw (A, B_raw)
        self.jit = [np.zeros(2) for _ in range(n)]
        self.stats = {"n": 0, "w2": [], "d": [], "lost": [0, 0]}

    @staticmethod
    def _dist(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
        from scipy.spatial.transform import Rotation
        dp = 1000 * float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
        da = float(np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()))
        return dp, da

    def fuse(self, i: int, A: np.ndarray, B_raw: np.ndarray) -> tuple[np.ndarray, int | None]:
        """A, B_raw: the first / second camera's T_base_obj -> (fused T_base_obj, the lost camera 0 / 1 or None)."""
        from scipy.spatial.transform import Rotation
        if self.off_t[i] is None:                       # learn the offset from the first frame they roughly agree on
            dp, da = self._dist(A, B_raw)
            if dp > self.lost_mm or da > self.lost_deg:
                self.F[i] = A
                return A, None
            self.off_t[i] = B_raw[:3, 3] - A[:3, 3]
            self.off_R[i] = B_raw[:3, :3] @ A[:3, :3].T
        B = np.eye(4)
        B[:3, :3] = self.off_R[i].T @ B_raw[:3, :3]
        B[:3, 3] = B_raw[:3, 3] - self.off_t[i]
        if self.prev[i] is not None:
            steps = np.array([np.hypot(*self._dist(A, self.prev[i][0])), np.hypot(*self._dist(B_raw, self.prev[i][1]))])
            self.jit[i] = 0.7 * self.jit[i] + 0.3 * steps
        self.prev[i] = (A, B_raw)
        e = self.jit[i]
        w = 1.0 / (self.sigma ** 2 + e ** 2)
        w /= w.sum()
        dp, da = self._dist(A, B)
        lost = None
        if dp > self.lost_mm or da > self.lost_deg:     # one has lost the object, or both are wrong
            self.bad[i] += 1
            self.bad_e[i] += e
            if self.bad[i] >= self.lost_frames:
                lost = int(np.argmax(self.bad_e[i]))
                self.stats["lost"][lost] += 1
                w = np.array([0.0, 1.0]) if lost == 0 else np.array([1.0, 0.0])
                self.bad[i], self.bad_e[i] = 0, np.zeros(2)
        else:
            self.bad[i], self.bad_e[i] = 0, np.zeros(2)
            if dp < 10.0 and da < 5.0 and e.max() < 3.0:   # agree and still: refine the offset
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
        return F, lost

    def restart_pose(self, i: int, cam: int) -> np.ndarray:
        """The fused pose as camera cam's own T_base_obj (the second camera's: with the offset put back)."""
        F = self.F[i]
        if cam == 0:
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
               f"restarts first {s['lost'][0]}, second {s['lost'][1]}")
        self.stats = {"n": 0, "w2": [], "d": [], "lost": s["lost"]}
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
