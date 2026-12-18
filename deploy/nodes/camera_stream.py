"""The camera stream node: one more RealSense's RGB-D frames on the bus, for the recorder (no tracking).

perception.py streams its own camera (camera_frame on bus.camera_frame_port); this streams another one,
`cameras.<name>` in the config (its serial, extrinsics and port), the same way: every frame as
camera_frame with its depth (aligned to color, uint16 mm, 0 = no depth) and K, on cameras.<name>.port.
recorder.py with record.extra_cameras=[<name>] writes it next to the main camera's.
Only for a camera perception.py does not use: with perception.extrinsics_second, perception.py holds that
camera and streams its frames itself (on the same port).

    .venv_deploy/bin/python deploy/nodes/camera_stream.py config=deploy/simtoolreal/config.yaml stream.camera=right

Size and rate: perception.camera_width / camera_height / camera_fps, as the main camera. Ctrl-C stops.
"""

import signal
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.calibration.realsense import RealSense             # noqa: E402
from deploy.nodes.perception import stream_frames              # noqa: E402
from deploy.utils.config import load_config                    # noqa: E402


def main() -> None:
    cfg = load_config()
    name = cfg.stream.camera
    if name not in cfg.cameras:
        raise SystemExit(f"[camera_stream] stream.camera={name}: not in cameras {list(cfg.cameras)}")
    c, p = cfg.cameras[name], cfg.perception
    cam = RealSense(serial=str(c.serial), width=p.camera_width, height=p.camera_height, fps=p.camera_fps)
    cam.start()
    print(f"[camera_stream] {name}: {cam.name} {cam.serial}, {p.camera_width}x{p.camera_height} at "
          f"{p.camera_fps} fps -> camera_frame (RGB-D) on port {c.port}. Ctrl-C stops.", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        stream_frames(cam, c.port, stop, cam.K())
    finally:
        cam.stop()
        print(f"[camera_stream] {name} stopped", flush=True)


if __name__ == "__main__":
    main()
