"""The recorder node: every message on the bus, appended to a .jsonl file as it arrives.

A task's run.py starts it when record.name is set and stops it when the run ends (SIGTERM):
    .venv_deploy/bin/python deploy/simtoolreal/run.py record.name=eraser_try1 [record.camera=true]
It can also run alone (Ctrl-C stops):
    .venv_deploy/bin/python deploy/nodes/recorder.py config=deploy/simtoolreal/config.yaml record.name=free_drive_test

File: <record.dir>/<date>/<date>_<time>_<name>.jsonl, one JSON object per line:
    line 1:  {"topic": "meta", "msg": {"t": <start time>, "config": <the full config of this run>}}
    then:    {"topic": "<topic>", "msg": <the message exactly as sent on the bus>}
Recorded: joint_state, joint_target, goal_pose, sim_object_pose, object_pose, object_poses. Not camera_image (the
viewer's 10 Hz JPEGs).

record.camera=true: every camera frame (camera_frame from perception.py, at the camera's fps) goes to
<same name>.camera.mp4 (H.264, deploy/utils/video.py; record.camera_codec, record.camera_quality), and each
frame's time to the .jsonl:
    {"topic": "camera_frame", "msg": {"seq": <perception's>, "t": <camera frame time>, "frame": <index in the mp4>}}
With perception.frame_depth=true (perception.py's setting) the frames carry depth too: it goes to
<same name>.depth.mkv (FFV1, lossless uint16 mm aligned to the color image, 0 = no depth; frame k = the
mp4's frame k; read it with deploy.utils.video.read_depth), and a camera_info line holds K:
    {"topic": "camera_info", "msg": {"t": <first frame time>, "width", "height", "K": 3x3, "depth_unit_m": 0.001,
                                      "video", "depth", "extrinsics": <file>, "T_base_cam": 4x4}}
record.extra_cameras=[right, ...]: the same for each of those cameras (`cameras` in the config, streamed by
camera_stream.py stream.camera=<name>): <same name>.<name>.camera.mp4 and .<name>.depth.mkv, and the
topics camera_frame_<name> / camera_info_<name> in the .jsonl. All frame times are time.time() on this PC,
so the cameras line up by t.
About 15 MB/min without the camera (joint_state at 200 Hz is most of it).
"""

import json
import os
import signal
import sys
import time
from pathlib import Path

import zmq
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import load_config, repo_path              # noqa: E402
from deploy.utils.link import FRAME_PORT, FRAME_TOPIC, TOPIC_PORTS, open_subscriber, recv_frame   # noqa: E402
from deploy.utils.video import DepthWriter, VideoWriter                                        # noqa: E402


def main() -> None:
    cfg = load_config()
    rc = cfg.record
    if not rc.name:
        raise SystemExit("[recorder] set record.name")
    topics = [t for t in TOPIC_PORTS if t != "camera_image"]

    stamp = time.strftime('%Y-%m-%d_%H-%M-%S')
    out_dir = repo_path(rc.dir) / stamp[:10]                       # one folder per day
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stamp}_{rc.name}.jsonl"

    # every message, not only the newest (latest_only=False)
    subs = [open_subscriber(cfg.bus.host, cfg.bus[TOPIC_PORTS[t]], t, latest_only=False) for t in topics]
    poller = zmq.Poller()
    for s in subs:
        poller.register(s, zmq.POLLIN)
    cams = []
    if rc.camera:
        cams.append(Camera(open_subscriber(cfg.bus.host, cfg.bus[FRAME_PORT], FRAME_TOPIC, latest_only=False),
                           path.with_suffix(".camera.mp4"), cfg, None, cfg.perception.extrinsics))
    for name in rc.get("extra_cameras") or []:
        if name not in cfg.get("cameras", {}):
            raise SystemExit(f"[recorder] record.extra_cameras: {name} not in cameras {list(cfg.get('cameras', {}))}")
        c = cfg.cameras[name]
        cams.append(Camera(open_subscriber(cfg.bus.host, c.port, FRAME_TOPIC, latest_only=False),
                           path.with_name(f"{path.stem}.{name}.camera.mp4"), cfg, name, c.extrinsics))
    for cam in cams:
        poller.register(cam.sub, zmq.POLLIN)

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    parent = os.getppid()

    counts = dict.fromkeys(topics, 0)
    print(f"[recorder] {', '.join(topics + [cam.frame_topic for cam in cams])} -> {path}", flush=True)
    with open(path, "w") as f:
        meta = {"t": time.time(), "config": OmegaConf.to_container(cfg, resolve=True)}
        f.write(json.dumps({"topic": "meta", "msg": meta}) + "\n")
        t_flush = time.time()
        while not stop:
            ready = dict(poller.poll(100))
            for s in subs:
                if s in ready:
                    _drain(s, f, counts)
            for cam in cams:
                if cam.sub in ready:
                    cam.drain(f)
            if time.time() - t_flush > 1.0:
                f.flush()
                t_flush = time.time()
                if os.getppid() != parent:   # run.py died without stopping us
                    break
        for s in subs:                       # whatever arrived during the last poll
            _drain(s, f, counts)
        for cam in cams:
            cam.drain(f)

    size = path.stat().st_size / 1e6
    print(f"[recorder] saved {path} ({size:.1f} MB): " + ", ".join(f"{t} {n}" for t, n in counts.items()), flush=True)
    for cam in cams:
        cam.close()


class Camera:
    """One camera's camera_frame stream -> the mp4 (opened at the first frame, its size) + one line per frame
    in the .jsonl. Frames with depth also go to <...>.depth.mkv, and the first one's intrinsics (with the
    camera's extrinsics) to a camera_info line. label: None = perception's camera (topics camera_frame,
    camera_info), else an extra camera's name (camera_frame_<label>, camera_info_<label>)."""

    def __init__(self, sub, path: Path, cfg, label: str | None, extrinsics: str | None) -> None:
        self.sub, self.path, self.cfg, self.label, self.extrinsics = sub, path, cfg, label, extrinsics
        self.depth_path = path.with_name(path.name.replace(".camera.mp4", ".depth.mkv"))
        self.frame_topic = FRAME_TOPIC if label is None else f"{FRAME_TOPIC}_{label}"
        self.info_topic = "camera_info" if label is None else f"camera_info_{label}"
        self.video, self.depth, self.failed = None, None, False

    def _info(self, header: dict) -> dict:
        info = {"t": header["t"], "width": header["width"], "height": header["height"], "K": header.get("K"),
                "depth_unit_m": 0.001, "video": self.path.name, "depth": self.depth_path.name,
                "extrinsics": self.extrinsics, "T_base_cam": None}
        if self.extrinsics and repo_path(self.extrinsics).is_file():
            info["T_base_cam"] = json.loads(repo_path(self.extrinsics).read_text())["T_base_cam"]
        return info

    def drain(self, f) -> None:
        while (got := recv_frame(self.sub)) is not None:
            header, rgb, depth = got
            if self.failed:
                continue
            try:
                if self.video is None:
                    rc = self.cfg.record
                    self.video = VideoWriter(self.path, header["width"], header["height"],
                                             self.cfg.perception.camera_fps, rc.camera_codec, rc.camera_quality)
                    if depth is not None:
                        self.depth = DepthWriter(self.depth_path, header["width"], header["height"],
                                                 self.cfg.perception.camera_fps)
                        f.write(json.dumps({"topic": self.info_topic, "msg": self._info(header)}) + "\n")
                k = self.video.n
                self.video.write(rgb)
                if self.depth is not None:
                    if depth is None:
                        raise ValueError("a frame without depth after frames with it")
                    self.depth.write(depth)
            except (BrokenPipeError, ValueError) as e:
                print(f"[recorder] {self.frame_topic} video stopped: {e!r} (ffmpeg's error above)", flush=True)
                self.failed = True
                continue
            f.write(json.dumps({"topic": self.frame_topic, "msg": {"seq": header["seq"], "t": header["t"], "frame": k}})
                    + "\n")

    def close(self) -> None:
        if self.video is None:
            where = ("perception.py running, with perception.frame_stream=true?" if self.label is None
                     else f"camera_stream.py stream.camera={self.label} running?")
            print(f"[recorder] {self.frame_topic}: no frame arrived ({where}); no video", flush=True)
            return
        for w in (self.video, self.depth):
            if w is None:
                continue
            code = w.close()
            size = w.path.stat().st_size / 1e6 if w.path.exists() else 0.0
            print(f"[recorder] saved {w.path} ({size:.1f} MB, {w.n} frames"
                  f"{'' if code == 0 else f', ffmpeg exit code {code}'})", flush=True)


def _drain(sock, f, counts: dict) -> None:
    """Write every queued message of one socket, without parsing it."""
    while True:
        try:
            s = sock.recv_string(zmq.NOBLOCK)
        except zmq.Again:
            return
        topic, body = s.split(" ", 1)
        f.write(f'{{"topic": "{topic}", "msg": {body}}}\n')
        counts[topic] += 1


if __name__ == "__main__":
    main()
