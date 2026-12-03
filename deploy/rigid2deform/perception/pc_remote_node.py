"""A camera of the live cloud on another computer: it runs steps 1-6 of pc_node.py there, pc_node.py merges.

config.yaml perception.pointcloud.remote: name -> host:port, e.g. left: 192.168.50.1:5565 (computer B, the left
D415 on its own GPU). On that computer, from the repo root:

    ~/.local/share/micromamba/envs/foundation_stereo/bin/python deploy/rigid2deform/perception/pc_remote_node.py

It opens the camera named in remote (one per node), and for each new frameset: FoundationStereo (or the raw
depth) and pc_node.py's steps 1-6 (CloudCamera.points), one point per voxel_m voxel (the same grid as
pc_node.py's merge), then publishes on tcp://*:port [b"remote_points ", json header, xyz (n, 3) float32,
the colour image as JPEG]. The header: seq, t (time.time() on this computer when the frameset arrived),
the device's name / serial / K_color / baseline, the step counts and times, and the settings it ran with.
tcp://*:port+1 answers clock pings (its time.time()), so the receiver puts t on its own clock.
Two threads, each at its own pace: one runs step 1 (FoundationStereo, the GPU) on the newest frameset again
and again, the main one takes the newest depth through steps 2-6, the voxels, the JPEG and the send (the CPU,
~10 ms); between them one slot, the newest depth replacing one not yet taken. A message goes out every
max(GPU, CPU) time (Dec 3, 3090 Ti, the crop: ~21 ms), not every GPU + CPU time (~32 ms); its age is unchanged.

On the robot computer pc_node.py makes a RemoteCamera of each camera in remote: it acts as a CloudCamera
(points, overlay, dev.latest()) whose frames are the remote node's messages, their t on this computer's clock
(clock offset: the ping with the shortest round trip of PINGS, every SYNC_EVERY_S). It refuses a remote
node whose settings (camera_settings: the depth, steps 1-6's parameters, the camera mode, the extrinsics)
are not its own: run both from the same commit, with the same overrides, the same extrinsics file.
"""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import zmq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))    # repo root, for deploy.*
from deploy.rigid2deform.perception.pc_node import CONFIG, STAGES, CloudCamera, camera_fs, fs_crop  # noqa: E402
from deploy.utils.config import load_config, repo_path                         # noqa: E402
from deploy.utils.depth_camera import voxel_downsample                          # noqa: E402

TOPIC = b"remote_points "
JPEG_QUALITY = 90          # the colour image: the reference window, the viewer's overlay, the recorder's frames
PINGS = 10                 # clock pings per sync; the one with the shortest round trip gives the offset
SYNC_EVERY_S = 2.0
START_TIMEOUT_S = 30.0     # the remote node's first message
SILENT_WARN_S = 2.0        # say so when the remote node has sent nothing for this long
REPORT_EVERY_S = 5.0
SETTINGS_KEYS = ("depth", "fs_engine", "raw_filters", "edge_jump_m", "table_band_m", "below_table_m", "ceiling_m",
                 "manipuland_only", "table_rim_m", "table_rim_band_m", "table_dark_max", "table_grey_max",
                 "table_chroma_max", "table_warm_max", "voxel_m", "fs_crop", "fs_crop_engine")


def remote_cameras(cfg) -> dict[str, tuple[str, int]]:
    """perception.pointcloud.remote: name -> (host, port); a null entry = that camera is on this computer."""
    out = {}
    for name, addr in (cfg.perception.pointcloud.get("remote") or {}).items():
        if not addr:
            continue
        host, _, port = str(addr).rpartition(":")
        if not host or not port.isdigit():
            raise SystemExit(f"[pc_remote] perception.pointcloud.remote.{name}={addr}: host:port, e.g. 192.168.50.1:5565")
        out[str(name)] = (host, int(port))
    return out


def camera_settings(cfg, name: str) -> dict:
    """What a camera's points depend on, besides the code: must be the same on both computers."""
    from omegaconf import OmegaConf
    p, pc = cfg.perception, OmegaConf.to_container(cfg.perception.pointcloud, resolve=True)
    out = {k: pc[k] for k in SETTINGS_KEYS}
    out.update(camera_width=int(p.camera_width), camera_height=int(p.camera_height), camera_fps=int(p.camera_fps))
    calib = json.loads(repo_path(pc["extrinsics"][name]).read_text())
    out.update(extrinsics=Path(pc["extrinsics"][name]).name, camera_serial=str(calib["camera_serial"]),
               T_base_cam=np.round(np.asarray(calib["T_base_cam"], float), 9).tolist())
    crop = fs_crop(cfg, name) if pc["depth"] == "foundationstereo" else None
    out["crop"] = None if crop is None else {"crop": crop["crop"], "engine": crop["engine"]}
    return out


# ---------------------------------------------------------------------------------------- the robot computer

class RemoteFrame:
    """A remote node's message as a DepthFrame: t (this computer's clock), color (decoded when first read),
    and the camera's points (xyz) with their step counts and times."""

    def __init__(self, header: dict, xyz: np.ndarray, jpeg: bytes, t: float, arrived: float) -> None:
        self.t, self.arrived, self.seq = t, arrived, int(header["seq"])
        self.xyz, self.counts, self.times = xyz, header["counts"], header["times"]
        self._jpeg, self._color = jpeg, None

    @property
    def color(self) -> np.ndarray:
        if self._color is None:
            import cv2
            bgr = cv2.imdecode(np.frombuffer(self._jpeg, np.uint8), cv2.IMREAD_COLOR)
            self._color = np.ascontiguousarray(bgr[:, :, ::-1])
        return self._color


class RemoteDevice:
    """The remote node as a DepthCamera: latest() its newest message (RemoteFrame), name / serial / K_color /
    baseline from its header; a thread receives, another keeps the clock offset (remote - this computer)."""

    def __init__(self, label: str, host: str, port: int) -> None:
        self.label, self.host, self.port = label, host, port
        self.offset, self.rtt = None, None
        self._frame, self._header = None, None
        self._age_sum, self._age_n = 0.0, 0
        self._running = True
        ctx = zmq.Context.instance()
        self._sub = ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.RCVHWM, 4)
        self._sub.setsockopt(zmq.RECONNECT_IVL, 10)
        self._sub.setsockopt(zmq.SUBSCRIBE, TOPIC)
        self._sub.connect(f"tcp://{host}:{port}")
        self._threads = [threading.Thread(target=self._receive, daemon=True, name=f"remote {label}"),
                         threading.Thread(target=self._sync, daemon=True, name=f"remote {label} clock")]

    def start(self) -> None:
        for th in self._threads:
            th.start()
        t_end = time.time() + START_TIMEOUT_S
        while self._frame is None or self.offset is None:
            if time.time() > t_end:
                self.stop()
                raise SystemExit(f"[pc_remote] {self.label}: nothing from {self.host}:{self.port} in {START_TIMEOUT_S:g} s "
                                 f"({'no clock reply' if self.offset is None else 'no points'}): is "
                                 "perception/pc_remote_node.py running there?")
            time.sleep(0.01)
        h = self._header
        self.name, self.serial, self.baseline = h["device"], h["serial"], h["baseline"]
        self.K_color = np.asarray(h["K_color"], float)
        self.settings = h["settings"]

    def stop(self) -> None:
        self._running = False
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=1.0)
        self._sub.close(linger=0)

    def latest(self) -> RemoteFrame:
        """The newest message (the same object until a new one arrives: compare .t)."""
        return self._frame

    def take_age(self) -> float | None:
        """Mean seconds from the frameset's arrival (remote) to its points' arrival here, since the last call."""
        n, s = self._age_n, self._age_sum
        self._age_sum, self._age_n = 0.0, 0
        return s / n if n else None

    def _receive(self) -> None:
        last, warned = time.time(), False
        while self._running:
            if not self._sub.poll(100):
                if time.time() - last > SILENT_WARN_S and not warned:
                    print(f"[pc_remote] {self.label}: nothing from {self.host}:{self.port} for {SILENT_WARN_S:g} s",
                          flush=True)
                    warned = True
                continue
            parts = None
            while True:                                # the newest queued one
                try:
                    parts = self._sub.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
            arrived = time.time()
            if parts is None or self.offset is None:   # its t means nothing here before the first sync
                continue
            if warned:
                print(f"[pc_remote] {self.label}: {self.host}:{self.port} is sending again", flush=True)
            last, warned = arrived, False
            header = json.loads(parts[1])
            xyz = np.frombuffer(parts[2], np.float32).reshape(-1, 3)
            t = float(header["t"]) - self.offset
            self._header = header
            self._frame = RemoteFrame(header, xyz, parts[3], t, arrived)
            self._age_sum += arrived - t
            self._age_n += 1

    def _sync(self) -> None:
        req = zmq.Context.instance().socket(zmq.REQ)
        req.setsockopt(zmq.REQ_RELAXED, 1)             # a lost reply does not wedge the socket
        req.setsockopt(zmq.REQ_CORRELATE, 1)
        req.setsockopt(zmq.RCVTIMEO, 200)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(f"tcp://{self.host}:{self.port + 1}")
        try:
            while self._running:
                best = None
                for _ in range(PINGS):
                    t0 = time.time()
                    try:
                        req.send(b"t")
                        remote = struct.unpack("<d", req.recv())[0]
                    except zmq.Again:
                        continue
                    t1 = time.time()
                    if best is None or t1 - t0 < best[0]:
                        best = (t1 - t0, remote - 0.5 * (t0 + t1))
                if best is not None:
                    self.rtt, self.offset = best
                t_next = time.time() + SYNC_EVERY_S
                while self._running and time.time() < t_next:
                    time.sleep(0.05)
        finally:
            req.close()


class RemoteCamera:
    """pc_node.py's camera on another computer (see the docstring): points() are its node's, already through
    steps 1-6 and one per voxel there; overlay() as CloudCamera's, with this computer's extrinsics file."""

    overlay = CloudCamera.overlay

    def __init__(self, label: str, extrinsics: Path, cfg, host: str, port: int) -> None:
        calib = json.loads(extrinsics.read_text())
        self.T_base_cam = np.asarray(calib["T_base_cam"], dtype=float)
        self.name = extrinsics.name
        self.dev = RemoteDevice(label, host, port)
        self.dev.start()
        mine = camera_settings(cfg, label)
        if self.dev.settings != mine:
            diff = {k: (mine.get(k), self.dev.settings.get(k)) for k in sorted(set(mine) | set(self.dev.settings))
                    if mine.get(k) != self.dev.settings.get(k)}
            self.dev.stop()
            raise SystemExit(f"[pc_remote] {label} on {host}: its settings are not this computer's "
                             f"(key: here, there): {diff}. Same commit, overrides and extrinsics file on both "
                             f"(deploy/calibration/extrinsics is not in git: copy it over)")

    fs = None                                          # its FoundationStereo is on the other computer

    def points(self, frame: RemoteFrame, times: dict) -> tuple[np.ndarray, dict]:
        for k, v in frame.times.items():
            times[k] = times.get(k, 0.0) + v
        return frame.xyz, frame.counts


# ---------------------------------------------------------------------------------------- the camera's computer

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


def clock_server(port: int) -> None:
    """Answer every ping on tcp://*:port with this computer's time.time() (8 bytes, little-endian double)."""
    rep = zmq.Context.instance().socket(zmq.REP)
    rep.bind(f"tcp://*:{port}")
    while True:
        rep.recv()
        rep.send(struct.pack("<d", time.time()))


def _interrupt(*_) -> None:
    raise KeyboardInterrupt


def main() -> None:
    import cv2
    import signal

    for sig in (signal.SIGTERM, signal.SIGHUP):        # kill / the ssh session closing: stop as Ctrl-C does
        signal.signal(sig, _interrupt)                 # (the camera's process and shared memory cleaned up)
    cfg = load_config(path=CONFIG)
    p, pc = cfg.perception, cfg.perception.pointcloud
    remote = remote_cameras(cfg)
    if len(remote) != 1:
        raise SystemExit(f"[pc_remote] perception.pointcloud.remote={dict(pc.get('remote') or {})}: one camera "
                         "per node (the one on this computer)")
    (name, (_, port)), = remote.items()
    depth = str(pc.depth)
    fs = camera_fs(cfg, name, {})
    cam = CloudCamera(repo_path(pc.extrinsics[name]), depth, cfg, fs)
    settings = camera_settings(cfg, name)
    voxel_m, period = float(pc.voxel_m), 1.0 / float(pc.rate_hz)

    threading.Thread(target=clock_server, args=(port + 1,), daemon=True, name="clock").start()
    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 4)
    pub.bind(f"tcp://*:{port}")
    print(f"[pc_remote] {name} camera: {cam.dev.name} {cam.dev.serial} ({cam.name}), depth {depth}"
          + (f" (FoundationStereo {fs.width}x{fs.height}" + (f" from crop {fs.crop}" if fs.crop else "") + ")" if fs is not None else "")
          + f"; its points on tcp://*:{port}, clock on {port + 1}. Ctrl-C stops.", flush=True)

    # two stages, each at its own pace: a thread takes the newest frameset through step 1 (FoundationStereo, the
    # GPU) again and again, this one takes the newest depth through steps 2-6, the voxels, the JPEG and the send
    # (the CPU, ~10 ms). The depth between them: one slot, the GPU's newest overwrites an unsent one (dropped)
    slot = LatestSlot()
    stop = threading.Event()

    def gpu_stage() -> None:
        last_t, t_next = None, 0.0
        try:
            while not stop.is_set():
                time.sleep(max(0.0, t_next - time.perf_counter()))     # at most rate_hz
                while (frame := cam.dev.latest()).t == last_t and not stop.is_set():
                    time.sleep(0.001)
                last_t, t_next = frame.t, time.perf_counter() + period
                times: dict = {}
                depth, K = cam.depth(frame, times)
                slot.put((frame, depth, K, times))
        except Exception as e:                                          # to the main thread, which raises it
            slot.put(e)

    gpu = threading.Thread(target=gpu_stage, daemon=True, name="gpu")
    gpu.start()
    seq = 0
    rep = {"t": time.time(), "n": 0, "times": {}, "pts": 0, "bytes": 0}
    try:
        while True:
            item = slot.take(timeout=0.5)
            if item is None:
                continue
            if isinstance(item, BaseException):
                raise item
            frame, depth, K, times = item
            pts, counts = cam.points_of(frame, depth, K, times)
            t0 = time.perf_counter()
            vox = voxel_downsample(pts, voxel_m)
            times["merge"] = time.perf_counter() - t0
            ok, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(frame.color[:, :, ::-1]),
                                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            header = {"seq": seq, "t": frame.t, "camera": name, "device": cam.dev.name, "serial": cam.dev.serial,
                      "K_color": np.asarray(cam.dev.K_color).tolist(), "baseline": cam.dev.baseline,
                      "counts": counts, "times": times, "settings": settings}
            xyz = np.ascontiguousarray(vox, np.float32)
            pub.send_multipart([TOPIC, json.dumps(header).encode(), xyz, jpeg.tobytes()], copy=False)
            seq += 1
            rep["n"] += 1
            rep["pts"] += len(xyz)
            rep["bytes"] += xyz.nbytes + len(jpeg)
            for k, v in times.items():
                rep["times"][k] = rep["times"].get(k, 0.0) + v
            if (now := time.time()) - rep["t"] >= REPORT_EVERY_S:
                n = max(rep["n"], 1)
                print(f"[pc_remote] {rep['n'] / (now - rep['t']):.1f} Hz, ms/frame: "
                      + " ".join(f"{k} {1000 * rep['times'].get(k, 0.0) / n:.1f}" for k in (*STAGES[:3], "merge"))
                      + f"; points {rep['pts'] // n}, {rep['bytes'] / n / 1000:.0f} kB a message"
                      + (f"; {slot.dropped} depths dropped (the CPU stage behind)" if slot.dropped else ""),
                      flush=True)
                slot.dropped = 0
                rep = {"t": now, "n": 0, "times": {}, "pts": 0, "bytes": 0}
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        gpu.join(timeout=2.0)
        cam.dev.stop()
        pub.close(linger=0)


if __name__ == "__main__":
    main()
