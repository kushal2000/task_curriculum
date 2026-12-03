"""A RealSense D415 as a depth source for point clouds, and the depth -> points steps every cloud needs.

Two ways to get the depth (`DepthCamera(depth=...)`):
    raw               the camera's own depth (z16), through librealsense's post-processing filters
                      (raw_filters: spatial, temporal, hole_filling; run in the disparity domain)
    foundationstereo  the camera's two IR images (the emitter's dots on) -> FoundationStereo (TensorRT
                      engine, `FoundationStereo` below) -> disparity -> depth
Either way the depth is in the depth sensor's frame (= IR camera 1: rectified, no distortion) and the
colour image comes from the same frameset. The extrinsics files calibrate the COLOUR camera, so
T_color_depth (from the device) carries the points over:

    cam = DepthCamera(serial, depth="raw", width=640, height=480, fps=60, raw_filters=["spatial"])
    cam.start()
    f = cam.latest()                  # DepthFrame: color (H, W, 3), depth (H, W) m or None, ir1, ir2, t
    depth, K = f.depth, cam.K_depth   # foundationstereo: depth, K = fs(f.ir1, f.ir2, cam.K_depth, cam.baseline)
    keep = valid_depth(depth) & ~depth_edges(depth, 0.01)
    p_depth = backproject(depth, K, keep)                   # (N, 3) in the depth sensor's frame
    p_base = transform(T_base_cam @ cam.T_color_depth, p_depth)
    rgb, seen = color_at(f.color, cam.K_color, transform(cam.T_color_depth, p_depth))
    # every pixel at once (rigid2deform/perception/pc_node.py): rays = pixel_rays(K, depth.shape, R_base_depth) once, then
    # p_all = t_base_depth + rays * depth[..., None]

Needs numpy + pyrealsense2 (+ cv2, torch and tensorrt for FoundationStereo, in its environment).
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

DEPTHS = ("raw", "foundationstereo")
RAW_FILTERS = ("spatial", "temporal", "hole_filling")


class DepthFrame:
    """color (H, W, 3) uint8 RGB; depth (H, W) float32 m, 0 = none (raw; converted from z16 when first
    read, not in the camera thread); ir1, ir2 (H, W) uint8 left / right IR (foundationstereo); t:
    time.time() when the frameset arrived."""

    def __init__(self, color, z16, depth_scale, ir1, ir2, t) -> None:
        self.color, self.ir1, self.ir2, self.t = color, ir1, ir2, t
        self._z16, self._scale, self._depth = z16, depth_scale, None

    @property
    def depth(self) -> np.ndarray | None:
        if self._depth is None and self._z16 is not None:
            self._depth = self._z16.astype(np.float32) * np.float32(self._scale)
        return self._depth


class DepthCamera:
    """One D415: colour + (depth | the IR pair), the newest frameset kept in shared memory.

    The camera runs in its own process (_capture): librealsense's raw filters hold Python's GIL (spatial +
    temporal ~3.7 ms a frame, 60 frames a second per camera), and in a thread of the perception node they
    slowed its cloud processing by half (Nov 30: 50 -> 29 ms per cloud without them). The process starts
    with spawn (the node may already hold CUDA for FoundationStereo: no fork)."""

    def __init__(self, serial: str, depth: str, width: int, height: int, fps: int, raw_filters=()) -> None:
        import pyrealsense2 as rs

        if depth not in DEPTHS:
            raise ValueError(f"depth={depth}: one of {DEPTHS}")
        bad = [f for f in raw_filters if f not in RAW_FILTERS]
        if bad:
            raise ValueError(f"raw_filters {bad}: each one of {RAW_FILTERS}")
        serials = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        if serial not in serials:
            raise RuntimeError(f"RealSense {serial} not found, connected: {serials}")
        self.serial, self.depth_kind = serial, depth
        self.width, self.height, self.fps = width, height, fps
        self.raw_filters = list(raw_filters) if depth == "raw" else []
        # the frameset's images, as the capture process writes them into shared memory
        image = (height, width)
        self.planes = {"color": ((*image, 3), np.uint8)}
        self.planes.update({"z16": (image, np.uint16)} if depth == "raw" else
                           {"ir1": (image, np.uint8), "ir2": (image, np.uint8)})
        self._proc = None
        self._cached = (-1, None)                     # (seq, DepthFrame): latest() copies a frameset once

    def start(self) -> None:
        ctx = mp.get_context("spawn")
        self._shm = {k: shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(dt).itemsize)
                     for k, (shape, dt) in self.planes.items()}
        self._views = {k: np.ndarray(shape, dt, buffer=self._shm[k].buf) for k, (shape, dt) in self.planes.items()}
        self._lock, self._stop = ctx.Lock(), ctx.Event()
        self._seq, self._t = ctx.Value("q", 0, lock=False), ctx.Value("d", 0.0, lock=False)   # under _lock
        info, child = ctx.Pipe()
        self._proc = ctx.Process(target=_capture, daemon=True, name=f"camera {self.serial}", args=(
            self.serial, self.depth_kind, self.width, self.height, self.fps, self.raw_filters,
            {k: m.name for k, m in self._shm.items()}, self.planes, self._lock, self._seq, self._t, self._stop, child))
        self._proc.start()
        if not info.poll(30.0):
            self.stop()
            raise RuntimeError(f"RealSense {self.serial}: its capture process did not start in 30 s")
        got = info.recv()
        if isinstance(got, str):                      # the capture process's error
            self.stop()
            raise RuntimeError(got)
        self.name, self.K_color, self.K_depth, self.T_color_depth = got["name"], got["K_color"], got["K_depth"], got["T_color_depth"]
        self.baseline, self._depth_scale = got["baseline"], got["depth_scale"]
        while self._seq.value == 0:                   # the first frameset
            time.sleep(0.01)

    def stop(self) -> None:
        if self._proc is not None:
            self._stop.set()
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
        for m in getattr(self, "_shm", {}).values():
            m.close()
            m.unlink()
        self._shm = {}

    def latest(self) -> DepthFrame:
        """The newest frameset (the same object until a new one arrives: compare .t)."""
        seq, frame = self._cached
        if self._seq.value == seq:                    # nothing new: no copy
            return frame
        with self._lock:
            seq, t = self._seq.value, self._t.value
            img = {k: v.copy() for k, v in self._views.items()}
        frame = DepthFrame(img["color"], img.get("z16"), self._depth_scale, img.get("ir1"), img.get("ir2"), t)
        self._cached = (seq, frame)
        return frame


def _capture(serial, depth_kind, width, height, fps, raw_filters, shm_names, planes, lock, seq, t_frame, stop,
             conn) -> None:
    """DepthCamera's process: start the camera, send its intrinsics / extrinsics (or an error string) on
    conn, then write every frameset (through the raw filters) into the shared memory until stop."""
    import signal

    import pyrealsense2 as rs

    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C reaches the whole process group: the parent's stop() ends this

    pipe = rs.pipeline()
    try:
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        if depth_kind == "raw":
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        else:
            cfg.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
            cfg.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)
        profile = pipe.start(cfg)
        sensor = profile.get_device().first_depth_sensor()
        sensor.set_option(rs.option.emitter_enabled, 1.0)        # the dots: texture for both kinds of depth

        def video(stream, index=0):
            return profile.get_stream(stream, index).as_video_stream_profile()

        color = video(rs.stream.color)
        dprof = video(rs.stream.depth) if depth_kind == "raw" else video(rs.stream.infrared, 1)
        for prof in (color, dprof):
            i = prof.get_intrinsics()
            if any(abs(c) > 1e-9 for c in i.coeffs):
                raise RuntimeError(f"{prof.stream_name()} reports distortion {list(i.coeffs)}; this code assumes none")
        baseline = None
        if depth_kind == "foundationstereo":
            baseline = abs(video(rs.stream.infrared, 1).get_extrinsics_to(video(rs.stream.infrared, 2)).translation[0])
        filters = []
        if raw_filters:
            filters = ([rs.disparity_transform(True)]
                       + [{"spatial": rs.spatial_filter, "temporal": rs.temporal_filter,
                           "hole_filling": rs.hole_filling_filter}[f]() for f in raw_filters]
                       + [rs.disparity_transform(False)])
        for _ in range(30):                                   # auto exposure settles
            pipe.wait_for_frames()
        conn.send({"name": profile.get_device().get_info(rs.camera_info.name), "K_color": _K(color.get_intrinsics()),
                   "K_depth": _K(dprof.get_intrinsics()), "T_color_depth": _T(dprof.get_extrinsics_to(color)),
                   "baseline": baseline, "depth_scale": sensor.get_depth_scale()})
    except Exception as e:                                    # noqa: BLE001  (the parent raises it)
        conn.send(f"RealSense {serial}: {e}")
        return

    shms = {k: shared_memory.SharedMemory(name=n) for k, n in shm_names.items()}
    views = {k: np.ndarray(shape, dt, buffer=shms[k].buf) for k, (shape, dt) in planes.items()}
    try:
        while not stop.is_set():
            try:
                fs = pipe.wait_for_frames(1000)
            except RuntimeError:
                continue
            t = time.time()                                   # when the frameset arrived
            c = fs.get_color_frame()
            if not c:
                continue
            images = {"color": c}
            if depth_kind == "raw":
                d = fs.get_depth_frame()
                if not d:
                    continue
                for f in filters:                             # every frame: temporal keeps state between them
                    d = f.process(d)
                images["z16"] = d
            else:
                images["ir1"], images["ir2"] = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
                if not images["ir1"] or not images["ir2"]:
                    continue
            with lock:
                for k, frame in images.items():
                    views[k][:] = np.asanyarray(frame.get_data())
                t_frame.value = t
                seq.value += 1
    finally:
        pipe.stop()
        for m in shms.values():
            m.close()


class FoundationStereo:
    """FoundationStereo's TensorRT engine (the checkout's trt/fs_trt.py) on a rectified IR pair.

    The pair is resized to the engine's size (INTER_AREA) and the depth comes out at that size, with K
    scaled to match; a pixel whose match would lie left of the right image (u - disparity < 0) or with
    disparity <= 0 gets depth 0. crop [u0, v0, u1, v1] (pixels of the pair, u1 / v1 exclusive): both images
    cut to it first (the same rows and columns: disparities unchanged), K's centre moved by (u0, v0), and the
    match test is then against the crop's left edge (deploy/calibration/fs_crop.py chooses it)."""

    def __init__(self, fs_dir: str | Path, engine: str | Path, crop=None) -> None:
        fs_dir = Path(fs_dir).expanduser()
        engine = Path(engine).expanduser()
        engine = engine if engine.is_absolute() else fs_dir / engine
        sys.path.insert(0, str(fs_dir / "trt"))
        import torch
        from fs_trt import FoundationStereoTRT

        self.torch = torch
        self.model = FoundationStereoTRT(str(engine))
        self.height, self.width = int(self.model.height), int(self.model.width)
        self.engine = engine
        self.crop = None if crop is None else [int(c) for c in crop]
        self.lock = threading.Lock()                   # one call at a time: one context, one output buffer

    def __call__(self, ir1: np.ndarray, ir2: np.ndarray, K: np.ndarray, baseline: float) -> tuple[np.ndarray, np.ndarray]:
        """(depth (h, w) float32 m at the engine's size, its 3 x 3 K)."""
        import cv2

        torch = self.torch
        if self.crop is not None:
            u0, v0, u1, v1 = self.crop
            if u1 > ir1.shape[1] or v1 > ir1.shape[0]:
                raise ValueError(f"FoundationStereo crop {self.crop} outside the {ir1.shape[1]} x {ir1.shape[0]} image")
            ir1, ir2 = ir1[v0:v1, u0:u1], ir2[v0:v1, u0:u1]
            K = K.copy()
            K[0, 2], K[1, 2] = K[0, 2] - u0, K[1, 2] - v0
        H, W = ir1.shape
        sx, sy = self.width / W, self.height / H
        imgs = [ir if (W, H) == (self.width, self.height) else
                cv2.resize(ir, (self.width, self.height), interpolation=cv2.INTER_AREA) for ir in (ir1, ir2)]
        left, right = (torch.from_numpy(i).cuda().float()[None, None].expand(1, 3, -1, -1) for i in imgs)
        disp = self.model(left, right)                                     # (h, w) px, cuda
        Ks = K.copy()
        Ks[0, 0], Ks[1, 1] = K[0, 0] * sx, K[1, 1] * sy
        Ks[0, 2], Ks[1, 2] = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
        u = torch.arange(self.width, device=disp.device, dtype=disp.dtype)[None]
        ok = (disp > 0) & (u - disp >= 0)
        depth = torch.where(ok, Ks[0, 0] * baseline / disp.clamp(min=1e-3), torch.zeros_like(disp))
        return depth.cpu().numpy().astype(np.float32), Ks


# ---------------------------------------------------------------------------------------------------
# depth -> points
# ---------------------------------------------------------------------------------------------------
def valid_depth(depth: np.ndarray, min_m: float = 0.2, max_m: float = 3.0) -> np.ndarray:
    return np.isfinite(depth) & (depth > min_m) & (depth < max_m)


def depth_edges(depth: np.ndarray, jump_m: float) -> np.ndarray:
    """(H, W) bool: pixels with an 8-neighbour more than jump_m nearer or further (flying pixels sit
    between a near and a far surface, so both sides flag them). Missing neighbours (0) do not count."""
    import cv2

    kernel = np.ones((3, 3), np.uint8)
    far = cv2.dilate(depth, kernel)                                    # 0 = missing: never the max
    near = cv2.erode(np.where(depth > 0, depth, np.inf).astype(np.float32), kernel)
    return (far - depth > jump_m) | (depth - near > jump_m)


def pixel_rays(K: np.ndarray, shape: tuple[int, int], R: np.ndarray | None = None) -> np.ndarray:
    """(H, W, 3) float32: each pixel's point at depth 1 (z along the optical axis), rotated by R (e.g. the
    camera's rotation in the base frame). point = t + rays * depth[..., None]: every pixel at once."""
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(shape)], axis=-1)
    return (rays @ (np.eye(3) if R is None else R).T).astype(np.float32)


def backproject(depth: np.ndarray, K: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(N, 3) float32 points in the camera's frame (x right, y down, z forward) of the pixels in keep."""
    v, u = np.nonzero(keep)
    z = depth[v, u]
    return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=1).astype(np.float32)


def transform(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (p @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def color_at(color: np.ndarray, K_color: np.ndarray, p_color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colour image's pixel under each point (colour-camera frame): ((N, 3) uint8 RGB, (N,) bool
    inside the image and in front of the camera; RGB 0 where not)."""
    H, W = color.shape[:2]
    z = p_color[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(K_color[0, 0] * p_color[:, 0] / z + K_color[0, 2])
        v = np.round(K_color[1, 1] * p_color[:, 1] / z + K_color[1, 2])
    ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    rgb = np.zeros((len(p_color), 3), np.uint8)
    rgb[ok] = color[v[ok].astype(int), u[ok].astype(int)]
    return rgb, ok


def voxel_downsample(p: np.ndarray, voxel_m: float, return_inverse: bool = False):
    """One point per occupied voxel: the mean of the points in it. return_inverse: also (N,) each point's
    voxel -> (points, inverse)."""
    if len(p) == 0 or voxel_m <= 0:
        return (p, np.arange(len(p))) if return_inverse else p
    keys = np.floor(p / voxel_m).astype(np.int64)
    keys -= keys.min(axis=0)
    span = keys.max(axis=0) + 1
    flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    if span.prod() <= 4 * len(p) + 1_000_000:          # a dense count over the voxels: no sort
        counts = np.bincount(flat, minlength=int(span.prod()))
        occupied = np.flatnonzero(counts)
        inverse = (np.cumsum(counts > 0) - 1)[flat]
        counts = counts[occupied]
    else:
        _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
    out = np.stack([np.bincount(inverse, weights=p[:, i], minlength=len(counts)) for i in range(3)], axis=1)
    out = (out / counts[:, None]).astype(np.float32)
    return (out, inverse) if return_inverse else out


def _K(i) -> np.ndarray:
    return np.array([[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]])


def _T(e) -> np.ndarray:
    """librealsense extrinsics (rotation column-major) -> 4 x 4: a point in the source frame -> target."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(e.rotation).reshape(3, 3).T
    T[:3, 3] = e.translation
    return T
