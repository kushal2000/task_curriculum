"""FoundationStereo clouds for calibrate_compare.py, from a worker process in the foundationstereo environment.

The calibration script runs in .venv_deploy (aioflexiv, viser), which has no TensorRT; FoundationStereo runs
in ~/miniconda3/envs/foundationstereo, which has no aioflexiv or viser. So the script starts this file as a
worker in that environment: it opens every camera (deploy/utils/depth_camera.py, the IR pair with the
emitter on), runs FoundationStereo's TensorRT engine on each new pair, and publishes each camera's cloud in
its COLOUR optical frame (the frame the extrinsics calibrate), coloured from the colour image, over ZMQ on
localhost. The client side (FSStream, in the calibration script's process) keeps the newest cloud per camera
and hands out RealSense-like cameras:

    stream = FSStream(["821312062243", "143122065292"], python=..., fs_dir=..., engine=...)
    cam = stream.camera("821312062243")
    cam.start()                     # waits for its first cloud
    frame = cam.latest()            # realsense.Frame(points (N,3) colour frame, colors (N,3), image, t)
    stream.stop()

Worker (started by FSStream; by hand only to debug):
    ~/miniconda3/envs/foundationstereo/bin/python deploy/calibration/fs_stream.py --serials <S1> <S2> \
        --fs_dir ~/FoundationStereo --engine pretrained_models/trt/fs_23-51-11_384x512_it4.plan
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------- client


class FSStream:
    """Starts the worker and keeps the newest (header, Frame) per camera serial."""

    def __init__(self, serials: list[str], python: str, fs_dir: str, engine: str, port: int = 5599,
                 width: int = 640, height: int = 480, fps: int = 30, hz: float = 10.0,
                 edge_jump_m: float = 0.01, max_depth: float = 3.0) -> None:
        import zmq

        self.serials = list(serials)
        cmd = [str(Path(python).expanduser()), "-u", str(Path(__file__).resolve()), "--serials", *self.serials,
               "--fs_dir", fs_dir, "--engine", engine, "--port", str(port), "--width", str(width),
               "--height", str(height), "--fps", str(fps), "--hz", str(hz), "--edge_jump_m", str(edge_jump_m),
               "--max_depth", str(max_depth)]
        print(f"[fs] starting the FoundationStereo worker: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, cwd=str(REPO))
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.RCVHWM, 4)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVTIMEO, 200)
        self._sock.connect(f"tcp://127.0.0.1:{port}")
        self._latest: dict[str, tuple[dict, object]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._recv, daemon=True).start()

    def _recv(self) -> None:
        import zmq

        from deploy.calibration.realsense import Frame

        while not self._stop.is_set():
            try:
                head, pts, col, img = self._sock.recv_multipart()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                return
            h = json.loads(head)
            n = h["n"]
            frame = Frame(np.frombuffer(pts, np.float32).reshape(n, 3), np.frombuffer(col, np.uint8).reshape(n, 3),
                          np.frombuffer(img, np.uint8).reshape(h["height"], h["width"], 3), h["t"])
            with self._lock:
                self._latest[h["serial"]] = (h, frame)

    def get(self, serial: str) -> tuple[dict, object] | None:
        with self._lock:
            return self._latest.get(serial)

    def camera(self, serial: str) -> "FSCamera":
        if serial not in self.serials:
            raise ValueError(f"camera {serial} is not in this stream {self.serials}")
        return FSCamera(self, serial)

    def stop(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._sock.close(0)
        self._ctx.term()


class FSCamera:
    """One camera of an FSStream, with RealSense's interface (deploy/calibration/realsense.py)."""

    def __init__(self, stream: FSStream, serial: str) -> None:
        self.stream, self.serial = stream, serial
        self.name, self.intrinsics = "RealSense", None

    def start(self, timeout: float = 180.0) -> None:
        """Wait for the first cloud (the worker loads the engine and starts the cameras first)."""
        from deploy.calibration.realsense import Intrinsics

        t0 = time.time()
        while (got := self.stream.get(self.serial)) is None:
            if self.stream.proc.poll() is not None:
                raise RuntimeError(f"the FoundationStereo worker exited ({self.stream.proc.returncode}), see above")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"no FoundationStereo cloud from camera {self.serial} in {timeout:.0f} s")
            time.sleep(0.05)
        h = got[0]
        self.name = h["name"]
        self.intrinsics = Intrinsics(h["width"], h["height"], h["fx"], h["fy"], h["cx"], h["cy"], "none", [0.0] * 5)

    def latest(self):
        return self.stream.get(self.serial)[1]

    def stop(self) -> None:
        pass  # the stream stops every camera


def connected_serials() -> list[str]:
    import pyrealsense2 as rs

    return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]


# ------------------------------------------------------------------------------------------- worker


def serve(args: argparse.Namespace) -> None:
    import zmq

    sys.path.insert(0, str(REPO))
    from deploy.utils.depth_camera import (DepthCamera, FoundationStereo, backproject, color_at, depth_edges,
                                           transform, valid_depth)

    cams = []
    try:
        for s in args.serials:
            cam = DepthCamera(s, "foundationstereo", args.width, args.height, args.fps)
            cam.start()
            cams.append(cam)
            print(f"[fs worker] {cam.name} {s}: IR pair {args.width}x{args.height} @ {args.fps}", flush=True)
        fs = FoundationStereo(args.fs_dir, args.engine)
        print(f"[fs worker] engine {fs.engine.name} ({fs.width}x{fs.height})", flush=True)
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUB)
        sock.setsockopt(zmq.SNDHWM, 4)
        sock.bind(f"tcp://127.0.0.1:{args.port}")
        parent, last, t_report, ms = os.getppid(), {}, time.time(), []
        while os.getppid() == parent:  # the calibration script is gone: stop
            t0 = time.time()
            for cam in cams:
                f = cam.latest()
                if last.get(cam.serial) == f.t:
                    continue
                last[cam.serial] = f.t
                t = time.time()
                depth, K = fs(f.ir1, f.ir2, cam.K_depth, cam.baseline)
                ms.append(1000 * (time.time() - t))
                keep = valid_depth(depth, 0.2, args.max_depth) & ~depth_edges(depth, args.edge_jump_m)
                p = transform(cam.T_color_depth, backproject(depth, K, keep))  # colour optical frame
                rgb, seen = color_at(f.color, cam.K_color, p)
                p, rgb = np.ascontiguousarray(p[seen]), np.ascontiguousarray(rgb[seen])
                Kc = cam.K_color
                head = {"serial": cam.serial, "name": cam.name, "t": f.t, "n": len(p),
                        "width": int(f.color.shape[1]), "height": int(f.color.shape[0]),
                        "fx": float(Kc[0, 0]), "fy": float(Kc[1, 1]), "cx": float(Kc[0, 2]), "cy": float(Kc[1, 2])}
                sock.send_multipart([json.dumps(head).encode(), p.tobytes(), rgb.tobytes(),
                                     np.ascontiguousarray(f.color).tobytes()])
            if time.time() - t_report > 10 and ms:
                print(f"[fs worker] FoundationStereo {np.mean(ms):.0f} ms per camera", flush=True)
                t_report, ms = time.time(), []
            time.sleep(max(0.0, 1 / args.hz - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        for cam in cams:
            cam.stop()


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--serials", nargs="+", required=True)
    p.add_argument("--fs_dir", required=True, help="the FoundationStereo checkout (trt/fs_trt.py)")
    p.add_argument("--engine", required=True, help="TensorRT plan, relative to --fs_dir or absolute")
    p.add_argument("--port", type=int, default=5599)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--hz", type=float, default=10.0, help="clouds per second per camera at most")
    p.add_argument("--edge_jump_m", type=float, default=0.01, help="flying pixel filter (depth_camera.depth_edges)")
    p.add_argument("--max_depth", type=float, default=3.0)
    return p.parse_args()


if __name__ == "__main__":
    serve(_parse())
