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

Then each step (at most perception.pointcloud.rate_hz: on a new frame of whichever camera brings the cameras'
newest frames within half a frame period of each other; main()'s gpu_stage), for each camera's newest frameset,
step 1 on the GPU for both cameras at once in one thread, steps 2-8 and the send in another (the next step's
step 1 runs meanwhile):
  1. depth: raw = the camera's own (through raw_filters) | foundationstereo = FoundationStereo on its IR
     pair, at the engine's size
  2. drop invalid pixels and flying ones (a neighbour more than edge_jump_m nearer / further)
  3. pixels -> points in the depth sensor's frame -> the robot base frame (T_base_cam of the extrinsics
     file, which calibrates the colour camera, x the device's depth -> colour transform)
  4. keep the points in training's box (in_box: the table top, 2 cm below it, no ceiling), but only down to
     below_table_m under the table top (training's cloud has nothing there; the real one: depth noise),
     and with manipuland_only only up to ceiling_m above it (the cloth never gets higher: a fold's flap
     stands as high as it is wide)
  5. black: a point whose colour (the colour image's pixel under it) is black is dropped: with manipuland_only
     at any height (the board, the tape, the black glove and cables, the flying pixels at their edges;
     the cloth is never black), else only within table_band_m of the table top (the glove stays: training's
     cloud has the hand). Black: chroma (brightest - darkest RGB channel) <= table_chroma_max, and either
     dark (brightest channel <= table_dark_max) or a cool grey up to table_grey_max (red - blue <=
     table_warm_max: the glossy tape's highlights; the brown wood is warm, R - B ~ +24). A point the colour
     camera does not see counts as black
  6. the table's rim: a point at most table_rim_band_m above the table top and within table_rim_m of the
     box's side walls is dropped whatever its colour (the board's edge, its tape, the robot light's glow)
then the cameras' points together -> one per voxel_m voxel (each remembers which camera(s) had a point in it:
cams, bit i = cameras[i], for the recorder and the viewer; the policy does not read it), and of those
(manipuland_only):
  7. robot: a voxel within robot_margin_m of the hand's surface or arm_margin_m of the arm's (link1-7 and the
     hand's mount; deploy/utils/robot_points.py) is dropped, the robot posed at the joint angles nearest each
     camera frame's time less camera_latency_s (robot.py's joint_state, 200 Hz, read without waiting). No
     joint_state within MAX_JOINT_GAP_S of that: that cloud is not sent (the policy then stops on a stale
     cloud) and the report says so
  8. stray pieces: the voxels left -> clusters (linked within cluster_link_m); the largest is the cloth, and
     another cluster stays only if it has a voxel within cluster_margin_m of it and at least cluster_min_frac
     of its voxels (0 margin = off): the board's edge and tape that the right camera's colour test keeps, the
     specks at the table top a few cm off the cloth. A piece of the cloth cut off by the hand stays
-> at most pc_obs.N_POINTS (1024) of them at random -> point_cloud (deploy/utils/link.py send_cloud; t = the older camera frame's time, so the policy sees how
old it is; a network with fewer live points, 512, takes a random n_points of them itself).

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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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
FS_CROP_DIR = HERE.parents[1] / "calibration" / "fs_crop"   # fs_crop.py's files: <camera>.json
TABLE_Z_BASE = TABLE_Z_ENV - ROOT_ENV[2]   # 0.33: training's table top above the base
REPORT_EVERY_S = 5.0
STAGES = ("depth", "points", "colour", "merge", "robot", "cluster")
MAX_JOINT_GAP_S = 0.05     # manipuland_only: the joint_state used for a frame is at most this far from its time
CAMERA_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pc_camera")   # steps 2-6: numpy / cv2 free the GIL
# step 1, the cameras at once: each crop engine has its own context and stream; on the 5090 both crops together
# take 13.1 ms, one after the other 16.4 (Dec 3). Its own threads: the CPU stage's never wait for them
GPU_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pc_gpu")
SAME_POSE_RAD = 2e-3       # two frames' joint states closer than this (<= ~2 mm at the fingertips): one pose
JOINT_HISTORY = 400        # joint_states kept (2 s at robot.py's 200 Hz): the frames are ~50-100 ms old


def fs_crop(cfg, name: str) -> dict | None:
    """perception.pointcloud.fs_crop: camera name's crop file (deploy/calibration/fs_crop.py), checked against
    its extrinsics file's camera; None when fs_crop is off."""
    pc = cfg.perception.pointcloud
    if not pc.fs_crop:
        return None
    path = FS_CROP_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"[pc_node] perception.pointcloud.fs_crop: no {path.relative_to(HERE.parents[2])} "
                         f"(deploy/calibration/fs_crop.py --cameras {name}, s saves it)")
    crop = json.loads(path.read_text())
    serial = str(json.loads(repo_path(pc.extrinsics[name]).read_text())["camera_serial"])
    if str(crop["camera_serial"]) != serial:
        raise SystemExit(f"[pc_node] {path.name} is camera {crop['camera_serial']}'s, {name} is {serial}")
    return crop


def camera_fs(cfg, name: str, cache: dict) -> FoundationStereo | None:
    """The FoundationStereo of camera name: None with raw depth; the whole image through fs_engine (one,
    shared by the cameras: cache), or with fs_crop its crop through fs_crop_engine at the crop file's size."""
    pc = cfg.perception.pointcloud
    if str(pc.depth) != "foundationstereo":
        return None
    crop = fs_crop(cfg, name)
    engine = str(pc.fs_engine) if crop is None else str(pc.fs_crop_engine).format(H=crop["engine"][0],
                                                                                    W=crop["engine"][1])
    key = (engine, None if crop is None else tuple(crop["crop"]))
    if key not in cache:
        print(f"[pc_node] loading FoundationStereo ({engine}"
              + (f", crop {crop['crop']}" if crop else "") + ") ...", flush=True)
        cache[key] = FoundationStereo(pc.foundationstereo_dir, engine, crop=None if crop is None else crop["crop"])
    return cache[key]


class CloudCamera:
    """One camera of the cloud: the device, where it is, its FoundationStereo (camera_fs; None: raw depth), and
    its frame -> base-frame points."""

    def __init__(self, extrinsics: Path, depth: str, cfg, fs: FoundationStereo | None = None) -> None:
        p, pc = cfg.perception, cfg.perception.pointcloud
        calib = json.loads(extrinsics.read_text())
        if calib.get("camera_serial") is None:
            raise SystemExit(f"[pc_node] {extrinsics.name} has no camera_serial: which camera is it?")
        if (depth == "foundationstereo") != (fs is not None):
            raise ValueError(f"depth {depth} with fs {fs}")
        self.fs = fs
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
        # the cloth alone: nothing above the ceiling (0 = none). With the robot in the cloud: no ceiling
        self.ceiling = (TABLE_Z_BASE + float(pc.ceiling_m) if pc.manipuland_only and float(pc.ceiling_m) > 0
                        else np.inf)
        self.rim, self.rim_top = float(pc.table_rim_m), TABLE_Z_BASE + float(pc.table_rim_band_m)
        self.dark_max, self.grey_max = int(pc.table_dark_max), int(pc.table_grey_max)
        self.chroma_max, self.warm_max = int(pc.table_chroma_max), int(pc.table_warm_max)
        self.black_all = bool(pc.manipuland_only)      # black dropped at any height, not only near the table
        self._rays = {}                                # depth image size -> (H, W, 3) base-frame rays

    def points(self, frame, times: dict) -> tuple[np.ndarray, dict]:
        """(N, 3) float32 base-frame points of this frameset, after steps 1-6; counts of each step."""
        depth, K = self.depth(frame, times)
        return self.points_of(frame, depth, K, times)

    def depth(self, frame, times: dict) -> tuple[np.ndarray, np.ndarray]:
        """Step 1 (the GPU's part with FoundationStereo): (depth (h, w) m, its K)."""
        t0 = time.perf_counter()
        if self.fs is None:
            depth, K = frame.depth, self.dev.K_depth
        else:
            with self.fs.lock:                         # cameras sharing one engine (no crop) take turns
                depth, K = self.fs(frame.ir1, frame.ir2, self.dev.K_depth, self.dev.baseline)
        times["depth"] = times.get("depth", 0.0) + time.perf_counter() - t0
        return depth, K

    def points_of(self, frame, depth: np.ndarray, K: np.ndarray, times: dict) -> tuple[np.ndarray, dict]:
        """Steps 2-6 (the CPU's part) on step 1's depth: as points()."""
        t1 = time.perf_counter()
        if depth.shape not in self._rays:              # K is fixed for a size: rays once
            self._rays[depth.shape] = pixel_rays(K, depth.shape, self.T_base_depth[:3, :3])
        valid = valid_depth(depth)
        keep = valid & ~depth_edges(depth, self.edge_jump)
        p_all = self.T_base_depth[:3, 3].astype(np.float32) + self._rays[depth.shape] * depth[..., None]
        inside = keep & in_box(p_all) & (p_all[..., 2] >= self.floor) & (p_all[..., 2] <= self.ceiling)
        p_base = p_all[inside]
        t2 = time.perf_counter()
        low = p_base[:, 2] < self.table_top
        tested = slice(None) if self.black_all else np.flatnonzero(low)
        rgb, seen = color_at(frame.color, self.dev.K_color, transform(self.T_color_base, p_base[tested]))
        rgb = rgb.astype(np.int16)
        hi = rgb.max(axis=1)
        grey = (hi - rgb.min(axis=1)) <= self.chroma_max
        cool = (rgb[:, 0] - rgb[:, 2]) <= self.warm_max
        drop = np.zeros(len(p_base), bool)
        drop[tested] = ~seen | (grey & ((hi <= self.dark_max) | ((hi <= self.grey_max) & cool)))
        xy = p_base[:, :2]
        rim = ((p_base[:, 2] < self.rim_top) & ~drop
               & ((xy < BOX_LO_BASE[:2] + self.rim) | (xy > BOX_HI_BASE[:2] - self.rim)).any(axis=1))
        t3 = time.perf_counter()
        for k, dt in zip(STAGES[1:3], (t2 - t1, t3 - t2)):
            times[k] = times.get(k, 0.0) + dt
        counts = {"valid": int(valid.sum()), "edges": int(valid.sum() - keep.sum()), "box": len(p_base),
                  "black": int(drop.sum()), "rim": int(rim.sum())}
        keep = ~(drop | rim)
        return p_base[keep], counts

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


def merged_voxels(cams: list, frames: list, voxel_m: float, times: dict,
                  counts: dict, depths: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Every camera's points of these framesets (steps 1-6, the cameras in parallel threads), together, one
    per voxel: (N, 3) float32, and (N,) uint8 which cameras have a point in the voxel (bit i = cams[i]: 1 the
    first only, 2 the second only, 3 both). times: each stage's time summed over the cameras (so more than
    the wall time). depths: each camera's step 1 already done ((depth, K), cam.depth): steps 2-6 only."""
    cam_times = [{} for _ in cams]                     # one dict per thread, added up after

    def one(i: int):
        if depths is None:
            return cams[i].points(frames[i], cam_times[i])
        return cams[i].points_of(frames[i], *depths[i], cam_times[i])

    results = list(CAMERA_POOL.map(one, range(len(cams))))
    parts = []
    for cam, (pts, c), t in zip(cams, results, cam_times):
        parts.append(pts)
        for k, v in c.items():
            counts[f"{cam.name}:{k}"] = counts.get(f"{cam.name}:{k}", 0) + v
        for k, v in t.items():
            times[k] = times.get(k, 0.0) + v
    t0 = time.perf_counter()
    vox, voxel_of = voxel_downsample(np.concatenate(parts), voxel_m, return_inverse=True)
    src, start = np.zeros(len(vox), np.uint8), 0
    for i, part in enumerate(parts):                   # each camera's bit on the voxels its points fall in
        src[voxel_of[start:start + len(part)]] |= np.uint8(1 << i)
        start += len(part)
    times["merge"] = times.get("merge", 0.0) + time.perf_counter() - t0
    return vox, src


class LatestSlot:
    """One item between two threads: put() never waits and replaces an item not yet taken (counted in
    dropped); take() waits up to timeout for one (None if none came)."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._item = None
        self.dropped = 0

    def put(self, item) -> None:
        with self._cv:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cv.notify()

    def take(self, timeout: float):
        with self._cv:
            if self._item is None:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item


def near_largest(p: np.ndarray, link_m: float, margin_m: float, min_frac: float) -> np.ndarray:
    """Step 8: (N,) bool, the largest cluster of p (points linked within link_m) and every other cluster with at
    least min_frac of its points whose nearest point is within margin_m of it (whole: a piece of the cloth
    stays entire)."""
    n = len(p)
    if n == 0:
        return np.ones(0, bool)
    pairs = cKDTree(p).query_pairs(link_m, output_type="ndarray")
    _, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                    directed=False)
    size = np.bincount(label)
    main = label == size.argmax()
    if main.all():
        return main
    d = cKDTree(p[main]).query(p[~main], distance_upper_bound=margin_m)[0]
    near = np.unique(label[~main][d <= margin_m])          # the clusters with a point within the margin
    near = near[size[near] >= min_frac * size.max()]       # and not a speck: a piece of the cloth is large
    return main | np.isin(label, near)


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
    nearest each camera frame's time less camera_latency_s (the two cameras' frames can be ~30 ms apart while
    the hand moves; a frame's time is when it arrived, after its exposure)."""

    def __init__(self, cfg) -> None:
        pc = cfg.perception.pointcloud
        self.surface = RobotSurface(load_spec(repo_path(cfg.spec_path)), pc.robot_surface_urdf)
        self.margin, self.arm_margin = float(pc.robot_margin_m), float(pc.arm_margin_m)
        self.latency = float(pc.camera_latency_s)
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

    def away(self, t_frames: list[float], vox: np.ndarray) -> np.ndarray | None:
        """(N,) True where vox is farther than the margin from the robot posed at each frame's time; None if a
        frame has no joint_state near its time."""
        self._read_joint_states()
        idx = [self._nearest(t - self.latency) for t in t_frames]
        if any(i is None for i in idx):
            return None
        qs = []                                            # one pose per distinct joint_state
        for i in sorted(set(idx)):
            if not any(np.abs(self.qs[i] - q).max() < SAME_POSE_RAD for q in qs):
                qs.append(self.qs[i])
        return self.surface.away(vox, qs, self.margin, self.arm_margin)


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
    names = config_cameras(cfg)
    fs_cache: dict = {}
    cams = [CloudCamera(repo_path(pc.extrinsics[n]), depth, cfg, camera_fs(cfg, n, fs_cache)) for n in names]
    for n, c in zip(names, cams):
        print(f"[pc_node] {n} camera: {c.dev.name} {c.dev.serial} ({c.name}): {p.camera_width}x{p.camera_height} at "
              f"{p.camera_fps} fps, depth {depth}"
              + (f" (filters {list(pc.raw_filters) or 'none'})" if c.fs is None else
                 f" (FoundationStereo {c.fs.width}x{c.fs.height}" + (f" from crop {c.fs.crop}" if c.fs.crop else "")
                 + f", baseline {1000 * c.dev.baseline:.1f} mm)"),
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
    # the cloth alone: stray pieces off it dropped (step 8; 0 = off). With the robot in the cloud: none
    cluster_margin = float(pc.get("cluster_margin_m", 0.0)) if pc.manipuland_only else 0.0
    cluster_link = float(pc.get("cluster_link_m", 0.02))
    cluster_min_frac = float(pc.get("cluster_min_frac", 0.1))

    try:
        ref = pc_ref_goal.pick(cams[0], cams, lambda frames: merged_voxels(cams, frames, voxel_m, {}, {})[0],
                                   cfg, mode, rng)
    except KeyboardInterrupt:
        if stream is not None:
            stream.running = False
        for c in cams:
            c.dev.stop()
        return
    ref_fields = ref.fields()
    print(f"[pc_node] {ref.summary()}", flush=True)

    seq, t_image = 0, 0.0
    report = new_report()
    print(f"[pc_node] point_cloud on port {cfg.bus[CLOUD_PORT]}, at most {pc.rate_hz:g} Hz, "
          f"{N_POINTS} points from camera(s) {', '.join(names)}, voxel {1000 * pc.voxel_m:g} mm"
          + (f", the cloth alone (black points and those within {1000 * remove_robot.margin:g} mm of the hand / "
             f"{1000 * remove_robot.arm_margin:g} mm of the arm dropped)" if remove_robot else ", robot points kept") + ". Ctrl-C stops.", flush=True)

    # two stages, each at its own pace: a thread takes every camera's newest frameset through step 1
    # (FoundationStereo, the GPU: both cameras' crops at once, ~13 ms on the 5090), this one takes the newest of
    # those through steps 2-8 and the send (the CPU). Between them one slot: the newest depths replace ones not
    # yet taken (dropped, counted in the report).
    # When: the cameras are not synchronised (each frame arrives at its own phase of the 1 / camera_fps
    # cycle). A cloud starts on a new frame of any camera whose newest frames are then within half a cycle
    # of each other: once a cycle, on the camera that makes the other's frame the freshest (the older frame
    # <= 8.3 ms older at 60 fps, ~4 on average; always the first camera: 0-16.7, ~8). Waited a whole cycle
    # with something new (the phases right at half a cycle, a camera stalled): it starts anyway
    slot, stop = LatestSlot(), threading.Event()
    frame_dt = 1.0 / float(p.camera_fps)

    def gpu_stage() -> None:
        used, t_next = None, 0.0
        try:
            while not stop.is_set():
                time.sleep(max(0.0, t_next - time.perf_counter()))     # at most rate_hz
                t_new = None
                while not stop.is_set():
                    frames = [c.dev.latest() for c in cams]
                    ts = [f.t for f in frames]
                    if ts != used:                                      # a new frame of some camera
                        t_new = t_new or time.perf_counter()
                        if (max(ts) - min(ts) <= 0.5 * frame_dt
                                or time.perf_counter() - t_new >= frame_dt):
                            break
                    time.sleep(0.0005)
                used, t_next = ts, time.perf_counter() + period
                t_busy = time.perf_counter()
                cam_times = [{} for _ in cams]
                depths = list(GPU_POOL.map(lambda i: cams[i].depth(frames[i], cam_times[i]), range(len(cams))))
                times = {"depth": sum(t.get("depth", 0.0) for t in cam_times)}
                slot.put((frames, depths, times, t_busy))
        except Exception as e:                                          # to the main thread, which raises it
            slot.put(e)

    def report_if_due(report: dict) -> dict:
        if (now := time.time()) - report["t"] < REPORT_EVERY_S:
            return report
        report["counts"]["dropped"], slot.dropped = slot.dropped, 0
        print_report(report, cams, now)
        return new_report()

    gpu = threading.Thread(target=gpu_stage, daemon=True, name="pc_gpu")
    gpu.start()
    try:
        while True:
            item = slot.take(timeout=0.5)
            if item is None:
                continue
            if isinstance(item, BaseException):
                raise item
            frames, depths, gpu_times, t_busy = item
            first = frames[0]
            for k, v in gpu_times.items():
                report["times"][k] = report["times"].get(k, 0.0) + v

            vox, src = merged_voxels(cams, frames, voxel_m, report["times"], report["counts"], depths)
            t_frames = [f.t for f in frames]
            keep = np.ones(len(vox), bool)
            if remove_robot is not None:
                t0 = time.perf_counter()
                away = remove_robot.away(t_frames, vox)
                if away is None:                       # no joint_state near the frames: send nothing
                    report["counts"]["no_joints"] = report["counts"].get("no_joints", 0) + 1
                    report = report_if_due(report)     # still say so
                    continue
                keep &= away
                report["times"]["robot"] = report["times"].get("robot", 0.0) + time.perf_counter() - t0
                report["counts"]["robot"] = report["counts"].get("robot", 0) + int((~away).sum())
            if cluster_margin > 0:
                t0 = time.perf_counter()
                kept = np.flatnonzero(keep)
                near = near_largest(vox[kept], cluster_link, cluster_margin, cluster_min_frac)
                keep[kept[~near]] = False
                report["times"]["cluster"] = report["times"].get("cluster", 0.0) + time.perf_counter() - t0
                report["counts"]["cluster"] = report["counts"].get("cluster", 0) + int((~near).sum())
            idx = np.flatnonzero(keep)
            if len(idx) > N_POINTS:
                idx = rng.choice(idx, N_POINTS, replace=False)
            xyz, xyz_src = vox[idx], src[idx]
            for bits in (1, 2, 3):
                report["counts"][f"src{bits}"] = report["counts"].get(f"src{bits}", 0) + int((xyz_src == bits).sum())

            send_cloud(pub, seq, min(t_frames), xyz, cams=xyz_src, depth=depth, t_cams=t_frames, cameras=list(names),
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

            report = report_if_due(report)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        gpu.join(timeout=2.0)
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
                                               for k in ("valid", "edges", "box", "black", "rim"))
        for c in cams)
    stale = [f"{c.name} {now - c.dev.latest().t:.1f} s" for c in cams if now - c.dev.latest().t > 0.5]
    print(f"[pc_node] {report['steps'] / (now - report['t']):.1f} Hz, ms/step: {times}; "
          f"frames to send {1000 * report['busy'] / n:.0f} ms, age at send {1000 * report['age'] / n:.0f} ms; per camera (px / points): {per_cam}; "
          f"voxels {report['voxels'] // n} (robot dropped "
          f"{report['counts'].get('robot', 0) // n}, strays {report['counts'].get('cluster', 0) // n}), sent {report['sent'] // n}"
          + (f" ({' / '.join(c.name.split('_')[0] for c in cams)} / both: "
             f"{report['counts'].get('src1', 0) / n:.0f} / {report['counts'].get('src2', 0) / n:.0f} / "
             f"{report['counts'].get('src3', 0) / n:.0f})" if len(cams) == 2 else "")
          + (f"; {report['counts']['dropped']} depths dropped (the CPU stage behind)" if report["counts"].get("dropped") else "")
          + (f"; NO NEW FRAMES: {', '.join(stale)}" if stale else "")
          + (f"; {report['counts']['no_joints']} clouds NOT SENT: no joint_state (is robot.py running?)"
             if report["counts"].get("no_joints") else ""), flush=True)


if __name__ == "__main__":
    main()
