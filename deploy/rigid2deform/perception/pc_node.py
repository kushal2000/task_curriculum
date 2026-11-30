"""The point-cloud policies' perception node: the D415s -> the live cloud the policy sees -> point_cloud.

Usually started by perception/main.py (mode pc_label | pc_goal); on its own:

    ~/miniconda3/envs/foundationstereo/bin/python deploy/rigid2deform/perception/pc_node.py \
        [mode=pc_label|pc_goal] [perception.pointcloud.depth=raw|foundationstereo]

Runs in the foundationstereo environment (pyrealsense2, TensorRT, torch, cv2 with a window; + pyzmq);
.venv_deploy's cv2 cannot open the window. Every setting: config.yaml perception.pointcloud.

The cameras: perception.pointcloud.cameras, left | right (pc_obs.CAMERAS), each with its file in
perception.pointcloud.extrinsics. [left, right] for the two-camera networks, [left] for the one-camera
ones (their checkpoint's obs.pointcloud.cameras: training's a = left); only those are opened, for the
reference / goal too (clicked in the first one's window), and every message says which (cameras):
policy.py refuses a cloud from other cameras than its network's.

First the non-live group of points, which config.yaml's mode says (pc_label | pc_goal; pc_ref_goal.py), in a
window with the first camera's image; nothing is sent before it is accepted, then every point_cloud
message carries the same one. To take it again, restart. Either mode: put the cloth flat, SPACE
freezes, click once on the half that folds over, SPACE accepts.
  label  the reference: the cloth's points -> ref_xyz (R <= 192, 3) base frame, ref_moving (R,) (True = the
         half that folds over), ref_corners (4, 3)
  goal   the goal, synthesised from the flat cloth as training does (the stationary half's rectangle, both
         layers in one) -> goal_xyz (192, 3), goal_corners (4, 3)

Then each step (at most perception.pointcloud.rate_hz, waiting for a new frame of the first camera), for each
camera's newest frameset:
  1. depth: raw = the camera's own (through raw_filters) | foundationstereo = FoundationStereo on its IR
     pair, at the engine's size
  2. drop invalid pixels and flying ones (a neighbour more than edge_jump_m nearer / further)
  3. pixels -> points in the depth sensor's frame -> the robot base frame (T_base_cam of the extrinsics
     file, which calibrates the colour camera, x the device's depth -> colour transform)
  4. keep the points in training's box (in_box: the table top, 2 cm below it, no ceiling), but only down to
     below_table_m under the table top (training's cloud has nothing there; the real one: depth noise)
  5. the table: a point within table_band_m of the table top (or below it) whose colour (the colour
     image's pixel under it) is black is dropped. Black: chroma (brightest - darkest RGB channel) <=
     table_chroma_max, and either dark (brightest channel <= table_dark_max) or a cool grey up to
     table_grey_max (red - blue <= table_warm_max: the glossy tape's highlights; the brown wood is warm,
     R - B ~ +24). Chroma, not HSV saturation: the darkest pixels' S jumps to 130-250. Measured Nov 18
     on both cameras: 0.3-0.6 % of the black tape kept; wood 0-5 %, the purple / cyan cloth 0 % removed
  6. the table's rim: a point at most table_rim_band_m above the table top and within table_rim_m of the
     box's side walls is dropped whatever its colour (the board's edge, its tape, the robot light's glow:
     Nov 19, 7 of the 1024 sent points; with 3 cm, 0.6). The arm and the hand, higher, stay
then the cameras' points together -> one per voxel_m voxel -> at most pc_obs.N_POINTS (1024) of them at
random that are not lone (a voxel with fewer than outlier_min_neighbours others within outlier_radius_m:
raw depth's noise over the black board and its flying pixels around the hand; a surface has ~25) and,
with manipuland_only, not the robot's (below): sample_cloud tests the voxels in a random order only until
N_POINTS pass, the same draw as testing them all -> point_cloud (deploy/utils/link.py send_cloud; t = the older camera
frame's time, so the policy sees how old it is; a network with fewer live points, 512, takes a random
n_points of them itself).

The hand and the arm stay in the cloud (training's cloud has them), unless perception.pointcloud.manipuland_only
(networks trained on the cloth alone): then every point within robot_margin_m of the robot's surface is
dropped (deploy/utils/robot_points.py), the robot posed at the joint angles nearest each camera frame's
time (robot.py's joint_state, 200 Hz, read without waiting). No joint_state within MAX_JOINT_GAP_S of a
frame: that cloud is not sent (the policy then stops on a stale cloud) and the report says so.

For the viewer: camera_image at perception.image_hz = the first camera's image with the sent points drawn
on it (green) and the reference (its outline, fold line, points: orange moving, blue stationary); with perception.frame_stream every frame of the first camera goes out as camera_frame too
(recorder.py record.camera). The terminal prints the rate, the time of each stage and the point counts
every 5 s. Ctrl-C stops.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))    # repo root, for deploy.*
from deploy.rigid2deform.perception import pc_ref_goal                                       # noqa: E402
from deploy.rigid2deform.pc_obs import (BOX_HI_BASE, BOX_LO_BASE, N_POINTS, ROOT_ENV, TABLE_Z_ENV,  # noqa: E402
                                        config_cameras)
from deploy.rigid2deform.mode import cloud_mode, resolve                               # noqa: E402
from deploy.utils.config import load_config, repo_path                                  # noqa: E402
from deploy.utils.robot_points import RobotSurface                                      # noqa: E402
from deploy.utils.spec import load_spec                                                 # noqa: E402
from deploy.utils.depth_camera import (DepthCamera, FoundationStereo, color_at, depth_edges,  # noqa: E402
                                       pixel_rays, transform, valid_depth, voxel_downsample)
from deploy.utils.link import (CLOUD_PORT, FRAME_PORT, encode_jpeg, open_publisher, open_subscriber,  # noqa: E402
                               recv_latest, send, send_cloud, send_frame)

CONFIG = HERE.parent / "config.yaml"
TABLE_Z_BASE = TABLE_Z_ENV - ROOT_ENV[2]   # 0.33: training's table top above the base
REPORT_EVERY_S = 5.0
STAGES = ("depth", "points", "table", "merge", "lone", "robot")
MAX_JOINT_GAP_S = 0.05     # manipuland_only: the joint_state used for a frame is at most this far from its time
FS_LOCK = threading.Lock()  # FoundationStereo: one camera at a time (merged_voxels runs them in threads)
CAMERA_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pc_camera")   # numpy / cv2 free the GIL
SAME_POSE_RAD = 2e-3       # two frames' joint states closer than this (<= ~2 mm at the fingertips): one pose
JOINT_HISTORY = 400        # joint_states kept (2 s at robot.py's 200 Hz): the frames are ~50-100 ms old


class CloudCamera:
    """One camera of the cloud: the device, where it is, and its frame -> base-frame points."""

    def __init__(self, extrinsics: Path, depth: str, cfg) -> None:
        p, pc = cfg.perception, cfg.perception.pointcloud
        calib = json.loads(extrinsics.read_text())
        if calib.get("camera_serial") is None:
            raise SystemExit(f"[pc_node] {extrinsics.name} has no camera_serial: which camera is it?")
        self.T_base_cam = np.asarray(calib["T_base_cam"], dtype=float)
        self.name = extrinsics.name
        self.dev = DepthCamera(str(calib["camera_serial"]), depth, int(p.camera_width), int(p.camera_height),
                               int(p.camera_fps), list(pc.raw_filters))
        self.dev.start()
        self.T_base_depth = self.T_base_cam @ self.dev.T_color_depth
        self.T_color_base = self.dev.T_color_depth @ np.linalg.inv(self.T_base_depth)
        self.edge_jump = float(pc.edge_jump_m)
        self.table_top = TABLE_Z_BASE + float(pc.table_band_m)
        self.floor = TABLE_Z_BASE - float(pc.below_table_m)
        self.rim, self.rim_top = float(pc.table_rim_m), TABLE_Z_BASE + float(pc.table_rim_band_m)
        self.dark_max, self.grey_max = int(pc.table_dark_max), int(pc.table_grey_max)
        self.chroma_max, self.warm_max = int(pc.table_chroma_max), int(pc.table_warm_max)
        self._rays = {}                                # depth image size -> (H, W, 3) base-frame rays

    def points(self, frame, fs: FoundationStereo | None, times: dict) -> tuple[np.ndarray, dict]:
        """(N, 3) float32 base-frame points of this frameset, after steps 1-6; counts of each step."""
        t0 = time.perf_counter()
        if fs is None:
            depth, K = frame.depth, self.dev.K_depth
        else:
            with FS_LOCK:                              # one TensorRT engine for both cameras' threads
                depth, K = fs(frame.ir1, frame.ir2, self.dev.K_depth, self.dev.baseline)
        t1 = time.perf_counter()
        if depth.shape not in self._rays:              # K is fixed for a size: rays once
            self._rays[depth.shape] = pixel_rays(K, depth.shape, self.T_base_depth[:3, :3])
        valid = valid_depth(depth)
        keep = valid & ~depth_edges(depth, self.edge_jump)
        p_all = self.T_base_depth[:3, 3].astype(np.float32) + self._rays[depth.shape] * depth[..., None]
        inside = keep & in_box(p_all) & (p_all[..., 2] >= self.floor)
        p_base = p_all[inside]
        t2 = time.perf_counter()
        low = np.flatnonzero(p_base[:, 2] < self.table_top)
        rgb, seen = color_at(frame.color, self.dev.K_color, transform(self.T_color_base, p_base[low]))
        rgb = rgb.astype(np.int16)
        hi = rgb.max(axis=1)
        grey = (hi - rgb.min(axis=1)) <= self.chroma_max
        cool = (rgb[:, 0] - rgb[:, 2]) <= self.warm_max
        black = ~seen | (grey & ((hi <= self.dark_max) | ((hi <= self.grey_max) & cool)))
        drop = np.zeros(len(p_base), bool)
        drop[low[black]] = True
        xy = p_base[:, :2]
        rim = ((p_base[:, 2] < self.rim_top) & ~drop
               & ((xy < BOX_LO_BASE[:2] + self.rim) | (xy > BOX_HI_BASE[:2] - self.rim)).any(axis=1))
        t3 = time.perf_counter()
        for k, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2)):
            times[k] = times.get(k, 0.0) + dt
        counts = {"valid": int(valid.sum()), "edges": int(valid.sum() - keep.sum()), "box": len(p_base),
                  "table": int(drop.sum()), "rim": int(rim.sum())}
        return p_base[~(drop | rim)], counts

    def overlay(self, image: np.ndarray, xyz: np.ndarray, ref=None) -> np.ndarray:
        """The colour image with base-frame points drawn on it (green, 3 x 3 px), then the reference."""
        out = image.copy()
        p_cam = transform(np.linalg.inv(self.T_base_cam), xyz)
        _, seen = color_at(image, self.dev.K_color, p_cam)
        K, z = self.dev.K_color, p_cam[seen, 2]
        u = np.round(K[0, 0] * p_cam[seen, 0] / z + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * p_cam[seen, 1] / z + K[1, 2]).astype(int)
        H, W = out.shape[:2]
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                out[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)] = (40, 230, 60)
        if ref is not None:
            pc_ref_goal.draw_reference(out, self, ref)
        return out


def merged_voxels(cams: list, frames: list, fs, voxel_m: float, times: dict, counts: dict) -> np.ndarray:
    """Every camera's points of these framesets (steps 1-6, the cameras in parallel threads), together, one
    per voxel: (N, 3) float32. times: each stage's time summed over the cameras (so more than the wall time)."""
    cam_times = [{} for _ in cams]                     # one dict per thread, added up after
    results = list(CAMERA_POOL.map(lambda i: cams[i].points(frames[i], fs, cam_times[i]), range(len(cams))))
    parts = []
    for cam, (pts, c), t in zip(cams, results, cam_times):
        parts.append(pts)
        for k, v in c.items():
            counts[f"{cam.name}:{k}"] = counts.get(f"{cam.name}:{k}", 0) + v
        for k, v in t.items():
            times[k] = times.get(k, 0.0) + v
    t0 = time.perf_counter()
    vox = voxel_downsample(np.concatenate(parts), voxel_m)
    times["merge"] = times.get("merge", 0.0) + time.perf_counter() - t0
    return vox


class LoneTest:
    """A test for sample_cloud: True for the points of `vox` with at least `least` others of vox within
    `radius` (outlier = (radius m, least neighbours); 0 = every point passes). Its tree of vox is built at
    the first call, so its time counts as the test's."""

    def __init__(self, vox: np.ndarray, outlier: tuple[float, int]) -> None:
        self.vox, (self.radius, self.least) = vox, outlier
        self.tree = None

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        if self.radius <= 0 or self.least <= 0:
            return np.ones(len(pts), bool)
        if self.tree is None:
            self.tree = cKDTree(self.vox)
        # at least `least` others within radius <=> the (least + 1)-th nearest (the first is the point
        # itself) is within it: faster than counting them all
        dist, _ = self.tree.query(pts, k=self.least + 1, distance_upper_bound=self.radius)
        return np.isfinite(dist[:, -1])


def merged_cloud(cams: list, frames: list, fs, voxel_m: float, times: dict, counts: dict,
                 outlier: tuple[float, int] = (0.0, 0)) -> np.ndarray:
    """merged_voxels without the lone ones, all of them (the reference / goal pick): (N, 3) float32."""
    vox = merged_voxels(cams, frames, fs, voxel_m, times, counts)
    return vox[LoneTest(vox, outlier)(vox)]


def sample_cloud(vox: np.ndarray, n: int, rng: np.random.Generator, tests: list, times: dict,
                 counts: dict) -> np.ndarray:
    """At most n points of vox at random, each passing every test ((name, (M, 3) -> (M,) bool keep)).

    The same draw as testing all of vox and then taking n of what passed at random, but only as many are
    tested as it takes: in a random order, 2n at a time, until n have passed (raw depth: ~2000 of ~15000
    voxels, a seventh of the tests' time). times / counts get each test's time and the points it dropped."""
    order = rng.permutation(len(vox))
    kept, n_kept = [], 0
    for lo in range(0, len(order), 2 * n):
        cand = vox[order[lo:lo + 2 * n]]
        counts["tested"] = counts.get("tested", 0) + len(cand)
        for name, test in tests:
            t0 = time.perf_counter()
            keep = test(cand)
            times[name] = times.get(name, 0.0) + time.perf_counter() - t0
            counts[name] = counts.get(name, 0) + int((~keep).sum())
            cand = cand[keep]
        kept.append(cand)
        n_kept += len(cand)
        if n_kept >= n:
            break
    return np.concatenate(kept)[:n] if kept else vox[:0]


def in_box(p: np.ndarray) -> np.ndarray:
    """(...,) inside training's box (pc_obs.BOX_LO_BASE .. BOX_HI_BASE, no top) for (..., 3) points known
    to be finite, a component at a time (an (H, W, 3) image of points: ~1 ms instead of ~10)."""
    out = np.ones(p.shape[:-1], bool)
    for i in range(3):
        c = p[..., i]
        if np.isfinite(BOX_LO_BASE[i]):
            out &= c >= BOX_LO_BASE[i]
        if np.isfinite(BOX_HI_BASE[i]):
            out &= c <= BOX_HI_BASE[i]
    return out


class RobotRemoval:
    """manipuland_only: the robot's own points out of the cloud. The robot is posed at the joint angles
    nearest each camera frame's time (the two cameras' frames can be ~30 ms apart while the hand moves)."""

    def __init__(self, cfg) -> None:
        pc = cfg.perception.pointcloud
        self.surface = RobotSurface(load_spec(repo_path(cfg.spec_path)), pc.robot_surface_urdf)
        self.margin = float(pc.robot_margin_m)
        self.sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "joint_state", latest_only=False)
        self.times: deque = deque(maxlen=JOINT_HISTORY)
        self.qs: deque = deque(maxlen=JOINT_HISTORY)

    def _read_joint_states(self) -> None:
        """Everything robot.py sent since the last call, without waiting."""
        while (msg := recv_latest(self.sub)) is not None:
            self.times.append(float(msg["t"]))
            self.qs.append(np.asarray(msg["q"], dtype=np.float64))

    def _nearest(self, t: float) -> int | None:
        """Index of the joint_state nearest time t; None if none is within MAX_JOINT_GAP_S."""
        if not self.times:
            return None
        i = int(np.argmin(np.abs(np.asarray(self.times) - t)))
        return i if abs(self.times[i] - t) <= MAX_JOINT_GAP_S else None

    def test_at(self, t_frames: list[float]):
        """A test for sample_cloud: (M, 3) points -> (M,) True where farther than the margin from the robot
        posed at each frame's time; None if a frame has no joint_state near its time."""
        self._read_joint_states()
        idx = [self._nearest(t) for t in t_frames]
        if any(i is None for i in idx):
            return None
        qs = []                                            # one pose per distinct joint_state
        for i in sorted(set(idx)):
            if not any(np.abs(self.qs[i] - q).max() < SAME_POSE_RAD for q in qs):
                qs.append(self.qs[i])
        return self.surface.away_test(qs, self.margin)    # posed once for all of sample_cloud's batches


class FrameStream(threading.Thread):
    """Every new frame of one camera out as camera_frame (recorder.py record.camera), on its own socket."""

    def __init__(self, dev: DepthCamera, port: int) -> None:
        super().__init__(daemon=True)
        self.dev, self.port, self.running = dev, port, True

    def run(self) -> None:
        pub = open_publisher(self.port)
        last_t, seq = None, 0
        try:
            while self.running:
                f = self.dev.latest()
                if f.t == last_t:
                    time.sleep(0.002)
                    continue
                last_t = f.t
                send_frame(pub, seq, f.t, f.color)
                seq += 1
        finally:
            pub.close(linger=0)


def main() -> None:
    cfg = load_config(path=CONFIG)
    p, pc = cfg.perception, cfg.perception.pointcloud
    mode = cloud_mode(resolve(cfg))
    if mode is None:
        raise SystemExit(f"[pc_node] mode={cfg.mode} is not a point-cloud mode (pc_label | pc_goal)")
    depth = str(pc.depth)
    fs = None
    if depth == "foundationstereo":
        print(f"[pc_node] loading FoundationStereo ({pc.fs_engine}) ...", flush=True)
        fs = FoundationStereo(pc.foundationstereo_dir, pc.fs_engine)
    names = config_cameras(cfg)
    cams = [CloudCamera(repo_path(pc.extrinsics[n]), depth, cfg) for n in names]
    for n, c in zip(names, cams):
        print(f"[pc_node] {n} camera: {c.dev.name} {c.dev.serial} ({c.name}): {p.camera_width}x{p.camera_height} at "
              f"{p.camera_fps} fps, depth {depth}"
              + (f" (filters {list(pc.raw_filters) or 'none'})" if fs is None else
                 f" (FoundationStereo {fs.width}x{fs.height}, baseline {1000 * c.dev.baseline:.1f} mm)"),
              flush=True)

    pub = open_publisher(cfg.bus[CLOUD_PORT])
    image_pub = open_publisher(cfg.bus.object_pose_port) if p.image_hz > 0 else None
    stream = FrameStream(cams[0].dev, cfg.bus[FRAME_PORT]) if p.frame_stream else None
    if stream is not None:
        stream.start()
    remove_robot = RobotRemoval(cfg) if pc.manipuland_only else None
    rng = np.random.default_rng()
    period = 1.0 / float(pc.rate_hz)
    voxel_m = float(pc.voxel_m)
    outlier = (float(pc.outlier_radius_m), int(pc.outlier_min_neighbours))

    try:
        ref = pc_ref_goal.pick(cams[0], cams, lambda frames: merged_cloud(cams, frames, fs, voxel_m, {}, {}, outlier),
                                   cfg, mode, rng)
    except KeyboardInterrupt:
        if stream is not None:
            stream.running = False
        for c in cams:
            c.dev.stop()
        return
    ref_fields = ref.fields()
    print(f"[pc_node] {ref.summary()}", flush=True)

    seq, last_t, t_image = 0, None, 0.0
    report = new_report()
    print(f"[pc_node] point_cloud on port {cfg.bus[CLOUD_PORT]}, at most {pc.rate_hz:g} Hz, "
          f"{N_POINTS} points from camera(s) {', '.join(names)}, voxel {1000 * pc.voxel_m:g} mm"
          + (f", the cloth alone (robot points within {1000 * remove_robot.margin:g} mm dropped)"
             if remove_robot else ", robot points kept") + ". Ctrl-C stops.", flush=True)
    try:
        while True:
            t_start = time.perf_counter()
            while (first := cams[0].dev.latest()).t == last_t:          # a new frame of the first camera
                time.sleep(0.001)
            last_t = first.t
            frames = [first] + [c.dev.latest() for c in cams[1:]]
            t_busy = time.perf_counter()

            vox = merged_voxels(cams, frames, fs, voxel_m, report["times"], report["counts"])
            t_frames = [f.t for f in frames]
            tests = [("lone", LoneTest(vox, outlier))]
            if remove_robot is not None:
                robot_test = remove_robot.test_at(t_frames)
                if robot_test is None:                 # no joint_state near the frames: send nothing
                    report["counts"]["no_joints"] = report["counts"].get("no_joints", 0) + 1
                    time.sleep(max(0.0, period - (time.perf_counter() - t_start)))
                    continue
                tests.append(("robot", robot_test))
            xyz = sample_cloud(vox, N_POINTS, rng, tests, report["times"], report["counts"])

            send_cloud(pub, seq, min(t_frames), xyz, depth=depth, t_cams=t_frames, cameras=list(names),
                       manipuland_only=remove_robot is not None, **ref_fields)
            seq += 1
            report["steps"] += 1
            report["voxels"] += len(vox)
            report["sent"] += len(xyz)
            report["age"] += time.time() - min(t_frames)
            report["busy"] += time.perf_counter() - t_busy

            if image_pub is not None and first.t - t_image >= 1.0 / p.image_hz:
                t_image = first.t
                send(image_pub, "camera_image", {"seq": seq, "t": first.t, "image_hz": p.image_hz,
                                                 "jpeg": encode_jpeg(cams[0].overlay(first.color, xyz, ref),
                                                                     p.image_jpeg_quality)})

            now = time.time()
            if now - report["t"] >= REPORT_EVERY_S:
                print_report(report, cams, now)
                report = new_report()
            time.sleep(max(0.0, period - (time.perf_counter() - t_start)))
    except KeyboardInterrupt:
        pass
    finally:
        if stream is not None:
            stream.running = False
        for c in cams:
            c.dev.stop()


def new_report() -> dict:
    return {"t": time.time(), "steps": 0, "times": {}, "counts": {}, "voxels": 0, "sent": 0, "age": 0.0, "busy": 0.0}


def print_report(report: dict, cams: list, now: float) -> None:
    n = max(report["steps"], 1)
    times = " ".join(f"{k} {1000 * report['times'].get(k, 0.0) / n:.1f}" for k in STAGES)
    per_cam = "; ".join(
        f"{c.name.split('_')[0]} " + " ".join(f"{k} {report['counts'].get(f'{c.name}:{k}', 0) // n}"
                                               for k in ("valid", "edges", "box", "table", "rim"))
        for c in cams)
    stale = [f"{c.name} {now - c.dev.latest().t:.1f} s" for c in cams if now - c.dev.latest().t > 0.5]
    print(f"[pc_node] {report['steps'] / (now - report['t']):.1f} Hz, ms/step: {times}; "
          f"frames to send {1000 * report['busy'] / n:.0f} ms, age at send {1000 * report['age'] / n:.0f} ms; per camera (px / points): {per_cam}; "
          f"voxels {report['voxels'] // n}, tested {report['counts'].get('tested', 0) // n} (lone "
          f"{report['counts'].get('lone', 0) // n}, robot {report['counts'].get('robot', 0) // n}), sent {report['sent'] // n}"
          + (f"; NO NEW FRAMES: {', '.join(stale)}" if stale else "")
          + (f"; {report['counts']['no_joints']} clouds NOT SENT: no joint_state (is robot.py running?)"
             if report["counts"].get("no_joints") else ""), flush=True)


if __name__ == "__main__":
    main()
