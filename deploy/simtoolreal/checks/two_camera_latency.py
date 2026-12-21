"""Per-frame latency of FoundationPose tracking with both cameras: one camera, both in turn, both in parallel.

    ~/miniconda3/envs/foundationpose/bin/python deploy/simtoolreal/checks/two_camera_latency.py \
        [--seconds 20] [--box] [--out <csv>]

Put the eraser where both cameras see it. Each camera opens an OpenCV window: click 4 corners of a box
around the eraser (SAM makes the mask, FoundationPose registers). --box skips the clicks and uses a fixed
box in the middle of each image: the timing is still right, the poses are not.

Then three phases of --warmup_s + --seconds each (the summary leaves the warm-up out), on the same registration:
  single      left camera only (what perception.py does today)
  sequential  left, then right, one after the other
  parallel    both at once: one thread and one CUDA stream per camera (perception.py's ParallelTracker)
Each step waits for the left camera's next frame and takes the right camera's newest. Per camera it runs
track_one (perception.track_iters) and the visible fraction (the mesh rendered at the pose vs the
measured depth: how much of the object the camera really sees; the occlusion signal for fusing).

Times: the cameras' frame timestamps are on the computer's clock (global_time_enabled), so
  latency     = when the step finished - when the camera captured the frame
  cam_offset  = left capture - right capture (how far apart the paired frames are; free-running cameras)
One row per step -> --out (default deploy/simtoolreal/recordings/latency/<time>.csv), and a summary.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))    # repo root, for deploy.*
from deploy.utils.config import REPO, load_config, object_meshes, repo_path   # noqa: E402

CONFIG = HERE.parent / "config.yaml"
EXTRINSICS = {"left": "deploy/calibration/extrinsics/left_camera_nov7.json",
              "right": "deploy/calibration/extrinsics/right_camera_nov30_4pm.json"}


class Camera:
    """A RealSense, color + depth aligned to color, keeping the newest frame with its capture time on the
    computer's clock (s)."""

    def __init__(self, serial: str, width: int, height: int, fps: int) -> None:
        import pyrealsense2 as rs

        self.serial = serial
        self._pipe, self._align = rs.pipeline(), rs.align(rs.stream.color)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        profile = self._pipe.start(cfg)
        for sensor in profile.get_device().query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        self._rs, self._lock, self._latest, self._stop = rs, threading.Lock(), None, threading.Event()
        for _ in range(30):     # auto exposure settles
            self._pipe.wait_for_frames()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        while self._latest is None:
            time.sleep(0.01)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                fs = self._align.process(self._pipe.wait_for_frames(1000))
            except RuntimeError:
                continue
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            if not d or not c:
                continue
            if c.get_frame_timestamp_domain() != self._rs.timestamp_domain.global_time:
                raise RuntimeError(f"camera {self.serial}: timestamps not on the computer's clock")
            depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale
            depth[(depth < 0.15) | (depth > 2.5)] = 0.0
            with self._lock:
                self._latest = (np.asanyarray(c.get_data()).copy(), depth, c.get_timestamp() / 1000.0)

    def latest(self):
        """(rgb, depth m, capture time s)"""
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._pipe.stop()


def box_mask(shape) -> np.ndarray:
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    m[h // 2 - 40:h // 2 + 40, w // 2 - 40:w // 2 + 40] = True
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=20.0, help="per phase")
    ap.add_argument("--box", action="store_true", help="fixed box masks instead of clicking (timing only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--warmup_s", type=float, default=2.0,
                    help="leave each phase's first seconds out of the summary (still in the CSV, warmup=1)")
    args = ap.parse_args()

    cfg = load_config([], CONFIG)
    p = cfg.perception
    import torch
    from deploy.nodes.perception import load_foundationpose, select_mask

    names = list(EXTRINSICS)
    serials = {n: json.loads(repo_path(f).read_text())["camera_serial"] for n, f in EXTRINSICS.items()}
    cams = {n: Camera(serials[n], p.camera_width, p.camera_height, p.camera_fps) for n in names}
    print(f"[latency] cameras {serials}, {p.camera_width}x{p.camera_height} at {p.camera_fps} fps", flush=True)

    mesh = object_meshes(cfg)[0]
    ests = dict(zip(names, load_foundationpose(Path(p.foundationpose_dir).expanduser(), [mesh, mesh],
                                               own_rasterizer=True)))
    from Utils import nvdiffrast_render   # FoundationPose's (on sys.path after load_foundationpose)

    for n in names:
        rgb, depth, _ = cams[n].latest()
        if args.box:
            mask = box_mask(depth.shape)
        else:
            print(f"[latency] {n} camera: click 4 corners of a box around the object.", flush=True)
            mask = select_mask(rgb)
        t0 = time.time()
        ests[n].register(K=cams[n].K, rgb=rgb, depth=depth, ob_mask=mask, iteration=p.register_iters)
        print(f"[latency] {n} registered in {time.time() - t0:.2f} s", flush=True)

    streams = {n: torch.cuda.Stream() for n in names}

    def step_one(n: str, frame, use_stream: bool):
        """track_one + visible fraction for one camera -> (ms, visible fraction)"""
        rgb, depth, _ = frame
        est, K = ests[n], cams[n].K
        t0 = time.perf_counter()
        with torch.cuda.stream(streams[n] if use_stream else torch.cuda.current_stream()):
            est.track_one(rgb=rgb, depth=depth, K=K, iteration=p.track_iters)
            _, d, _ = nvdiffrast_render(K=K, H=depth.shape[0], W=depth.shape[1],
                                        ob_in_cams=est.pose_last.reshape(1, 4, 4), glctx=est.glctx,
                                        mesh_tensors=est.mesh_tensors)
            d = d[0]
            meas = torch.as_tensor(depth, device="cuda")
            obj = d > 0
            seen = obj & (meas > 0) & ((meas - d).abs() < 0.01)
            vis = (seen.sum() / obj.sum().clamp(min=1)).item()   # .item() syncs this stream
        return 1000 * (time.perf_counter() - t0), vis

    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="track")
    rows = []
    for mode in ("single", "sequential", "parallel"):
        print(f"[latency] {mode} for {args.warmup_s:g} + {args.seconds:g} s ...", flush=True)
        last_t, k = cams["left"].latest()[2], 0
        t_steady, t_end = time.time() + args.warmup_s, time.time() + args.warmup_s + args.seconds
        while time.time() < t_end:
            frames = {"left": cams["left"].latest()}
            if frames["left"][2] == last_t:
                time.sleep(0.001)
                continue
            last_t = frames["left"][2]
            frames["right"] = cams["right"].latest()
            t_start = time.time()
            res = {}
            if mode == "single":
                res["left"] = step_one("left", frames["left"], False)
            elif mode == "sequential":
                for n in names:
                    res[n] = step_one(n, frames[n], False)
            else:
                futs = {n: pool.submit(step_one, n, frames[n], True) for n in names}
                res = {n: f.result() for n, f in futs.items()}
            t_done = time.time()
            rows.append({
                "mode": mode, "step": k, "warmup": int(t_start < t_steady),
                "t_capture_left": frames["left"][2], "t_capture_right": frames["right"][2],
                "cam_offset_ms": 1000 * (frames["left"][2] - frames["right"][2]),
                "wait_ms": 1000 * (t_start - frames["left"][2]),          # capture -> tracking starts
                "step_ms": 1000 * (t_done - t_start),
                "latency_left_ms": 1000 * (t_done - frames["left"][2]),
                "latency_right_ms": 1000 * (t_done - frames["right"][2]) if "right" in res else "",
                "track_left_ms": res["left"][0], "track_right_ms": res["right"][0] if "right" in res else "",
                "visible_left": res["left"][1], "visible_right": res["right"][1] if "right" in res else "",
            })
            k += 1
    pool.shutdown()
    for c in cams.values():
        c.stop()

    out = Path(args.out) if args.out else (REPO / "deploy/simtoolreal/recordings/latency" /
                                          f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stat(v):
        v = np.asarray([x for x in v if x != ""], float)
        return f"{np.median(v):6.1f} / {np.percentile(v, 90):6.1f}" if len(v) else "     -"

    # oldest pose the policy acts on: a pose's latency + how long until the next one replaces it.
    # Training's object_state_delay_max = 10 -> at most 9 policy steps (150 ms at 60 Hz).
    limit_ms = 9 * 1000 / 60
    print(f"\nsteady state (first {args.warmup_s:g} s of each phase left out)")
    print(f"{'median / p90 (ms)':20s}{'rate Hz':>9s}{'step':>16s}{'latency L':>16s}{'latency R':>16s}"
          f"{'track L':>16s}{'track R':>16s}{'|cam offset|':>16s}{'oldest p99/max':>17s}{'>150':>6s}")
    for mode in ("single", "sequential", "parallel"):
        r = [x for x in rows if x["mode"] == mode and not x["warmup"]]
        if len(r) < 2:
            print(f"{mode:20s} too few steady steps")
            continue
        t = np.array([x["t_capture_left"] for x in r])
        rate = (len(r) - 1) / (t[-1] - t[0])
        lat = np.array([x["latency_left_ms"] for x in r])
        oldest = lat[:-1] + 1000 * np.diff(t)
        print(f"{mode:20s}{rate:9.1f}" + "".join(f"{stat([x[c] for x in r]):>16s}" for c in (
            "step_ms", "latency_left_ms", "latency_right_ms", "track_left_ms", "track_right_ms"))
            + f"{stat([abs(x['cam_offset_ms']) for x in r]):>16s}"
            + f"{np.percentile(oldest, 99):8.0f} / {oldest.max():4.0f}{int((oldest > limit_ms).sum()):6d}")
    print(f"\n[latency] {len(rows)} steps -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")


if __name__ == "__main__":
    main()
