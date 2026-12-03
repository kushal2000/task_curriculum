"""Choose each camera's FoundationStereo crop by hand: a live window of its left IR image (what the engine sees).

    ~/miniconda3/envs/foundationstereo/bin/python deploy/calibration/fs_crop.py [--cameras left right]

Run it on the computer the camera is plugged into (opens only the cameras of --cameras that are connected
here). For computer B's camera, from A:  ssh -X compb, then from ~/task_curriculum
    ~/.local/share/micromamba/envs/foundation_stereo/bin/python deploy/calibration/fs_crop.py --cameras left

Drawn on the image:
  green   the workspace box (pc_obs: the table top, from below_table_m under it to ceiling_m above it): the
          cloud keeps nothing outside it, so the pixels outside it are FoundationStereo's time for nothing
  yellow  the crop (drag with the left mouse button to draw a new one)
  red     the crop's left max-disparity columns: a pixel there may have its match left of the crop in the
          right image (the box's nearest point: d = fx * baseline / z), so its depth is unreliable; the box
          should start right of this band
The bar below: the crop, the scale, the engine size it makes (crop x scale rounded up to multiples of 32),
the pixels relative to the current engine (the whole image at 512 x 384), the time that predicts on each
GPU (measured Dec 3 at 384 x 512: 5090 12.8 ms, 3090 Ti 30.2 ms; time ~ pixels), and the depth noise relative
to now (~ 1 / the horizontal scale: now 0.8).

Keys: drag = new crop | b = the box + its disparity band (the default) | f = the whole image |
      [ / ] = scale -/+ 0.05 | s = save | n = next camera | q / Esc = quit

s writes deploy/calibration/fs_crop/<camera>.json: camera_serial, image [W, H], crop [u0, v0, u1, v1] (pixels of
the left IR image, u1 / v1 exclusive), scale, engine [H, W], and the build_engine.py command for that size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))    # repo root, for deploy.*
from deploy.rigid2deform.pc_obs import BOX_HI_BASE, BOX_LO_BASE, CAMERAS, ROOT_ENV, TABLE_Z_ENV  # noqa: E402
from deploy.utils.config import load_config, repo_path                                          # noqa: E402
from deploy.utils.depth_camera import DepthCamera                                               # noqa: E402

CONFIG = HERE.parent / "rigid2deform" / "config.yaml"
OUT_DIR = HERE / "fs_crop"
NOW_PIXELS = 512 * 384                       # the current engine: the whole 640 x 480 image at 0.8
NOW_SCALE = 0.8
MS_NOW = {"5090": 12.8, "3090 Ti": 30.2}     # its forward pass, Dec 3 (TensorRT 11.4, ViT-S, 4 iters, max_disp 128)
WINDOW = "fs_crop"
BAR_H = 86


def box_corners(cfg) -> np.ndarray:
    """(8, 3) base-frame corners of the cloud's box, from below_table_m under the table top to ceiling_m above."""
    pc = cfg.perception.pointcloud
    table = TABLE_Z_ENV - ROOT_ENV[2]
    lo, hi = BOX_LO_BASE.copy(), BOX_HI_BASE.copy()
    lo[2] = table - float(pc.below_table_m)
    hi[2] = table + (float(pc.ceiling_m) if float(pc.ceiling_m) > 0 else 0.15)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class CropCamera:
    def __init__(self, name: str, cfg) -> None:
        p, pc = cfg.perception, cfg.perception.pointcloud
        calib = json.loads(repo_path(pc.extrinsics[name]).read_text())
        self.name, self.serial = name, str(calib["camera_serial"])
        self.dev = DepthCamera(self.serial, "foundationstereo", int(p.camera_width), int(p.camera_height),
                               int(p.camera_fps))
        self.dev.start()
        self.W, self.H = int(p.camera_width), int(p.camera_height)
        T_base_depth = np.asarray(calib["T_base_cam"], float) @ self.dev.T_color_depth
        corners = box_corners(cfg)
        p_d = (corners - T_base_depth[:3, 3]) @ T_base_depth[:3, :3]          # depth (left IR) frame
        K = self.dev.K_depth
        self.box_uv = (K[:2, :2] @ (p_d[:, :2] / p_d[:, 2:]).T).T + K[:2, 2]
        self.disp = int(np.ceil(K[0, 0] * self.dev.baseline / p_d[:, 2].min()))   # the box's largest disparity
        self.z_range = (p_d[:, 2].min(), p_d[:, 2].max())
        self.scale = NOW_SCALE
        saved = OUT_DIR / f"{name}.json"
        if saved.is_file() and json.loads(saved.read_text()).get("camera_serial") == self.serial:
            s = json.loads(saved.read_text())
            self.crop, self.scale = list(s["crop"]), float(s["scale"])
            print(f"[fs_crop] {name}: the saved crop {self.crop}, scale {self.scale:g}", flush=True)
        else:
            self.crop = self.box_crop()

    def box_crop(self) -> list[int]:
        u0, v0 = np.floor(self.box_uv.min(0)).astype(int)
        u1, v1 = np.ceil(self.box_uv.max(0)).astype(int)
        return [int(max(0, u0 - self.disp)), int(max(0, v0)), int(min(self.W, u1)), int(min(self.H, v1))]

    def engine(self) -> tuple[int, int]:
        """(H, W) of the engine for the crop at the scale: rounded up to multiples of 32."""
        u0, v0, u1, v1 = self.crop
        return (max(32, int(np.ceil((v1 - v0) * self.scale / 32)) * 32),
                max(32, int(np.ceil((u1 - u0) * self.scale / 32)) * 32))

    def draw(self) -> np.ndarray:
        ir = self.dev.latest().ir1
        img = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
        u0, v0, u1, v1 = self.crop
        dim = img.copy() // 3                                   # outside the crop: dimmed
        dim[v0:v1, u0:u1] = img[v0:v1, u0:u1]
        img = dim
        band = img[v0:v1, u0:min(u1, u0 + self.disp)]
        band[:] = (0.6 * band + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
        uv = np.round(self.box_uv).astype(int)
        for i in range(8):                                      # the box's 12 edges: corners differing in one axis
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, tuple(uv[i]), tuple(uv[j]), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.rectangle(img, (u0, v0), (u1 - 1, v1 - 1), (0, 230, 255), 2)
        H, W = self.engine()
        rel = H * W / NOW_PIXELS
        noise = NOW_SCALE / self.scale
        bar = np.zeros((BAR_H, img.shape[1], 3), np.uint8)
        lines = [f"{self.name}: crop u {u0}-{u1} v {v0}-{v1} ({u1 - u0} x {v1 - v0}), scale {self.scale:.2f}, "
                 f"depth noise x{noise:.2f}",
                 f"engine {W} x {H} = x{rel:.2f} of now: " + ", ".join(f"{g} ~{ms * rel:.1f} ms" for g, ms in MS_NOW.items()),
                 f"box {self.z_range[0]:.2f}-{self.z_range[1]:.2f} m away, max disparity {self.disp} px (red band)",
                 "drag | b box | f full | [ ] scale | s save | n next | q quit"]
        for k, t in enumerate(lines):
            cv2.putText(bar, t, (6, 18 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([img, bar])

    def save(self) -> None:
        H, W = self.engine()
        OUT_DIR.mkdir(exist_ok=True)
        cmd = (f"python trt/build_engine.py --ckpt pretrained_models/11-33-40/model_best_bp2.pth --height {H} "
               f"--width {W} --valid_iters 4 --max_disp 128")
        out = {"camera": self.name, "camera_serial": self.serial, "image": [self.W, self.H], "crop": self.crop,
               "scale": self.scale, "engine": [H, W], "max_disparity_px": self.disp, "build_engine": cmd}
        (OUT_DIR / f"{self.name}.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"[fs_crop] saved {OUT_DIR / (self.name + '.json')}: crop {self.crop}, scale {self.scale:g}, "
              f"engine {W} x {H}\n          in ~/FoundationStereo: {cmd}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=list(CAMERAS))
    a = ap.parse_args()
    cfg = load_config([], path=CONFIG)
    import pyrealsense2 as rs
    here = {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
    cams = []
    for n in a.cameras:
        serial = str(json.loads(repo_path(cfg.perception.pointcloud.extrinsics[n]).read_text())["camera_serial"])
        if serial in here:
            cams.append(CropCamera(n, cfg))
        else:
            print(f"[fs_crop] {n} camera ({serial}) is not connected to this computer: skipped", flush=True)
    if not cams:
        raise SystemExit(f"[fs_crop] none of {a.cameras} is connected here (connected: {sorted(here)})")

    state = {"i": 0, "drag": None}

    def on_mouse(event, x, y, flags, _):
        cam = cams[state["i"]]
        x, y = int(np.clip(x, 0, cam.W)), int(np.clip(y, 0, cam.H))
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag"] = (x, y)
        elif state["drag"] is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            (x0, y0) = state["drag"]
            if abs(x - x0) >= 8 and abs(y - y0) >= 8:
                cam.crop = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
            if event == cv2.EVENT_LBUTTONUP:
                state["drag"] = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cam = cams[state["i"]]
            cv2.imshow(WINDOW, cam.draw())
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("b"):
                cam.crop = cam.box_crop()
            elif k == ord("f"):
                cam.crop = [0, 0, cam.W, cam.H]
            elif k == ord("["):
                cam.scale = round(max(0.3, cam.scale - 0.05), 2)
            elif k == ord("]"):
                cam.scale = round(min(1.0, cam.scale + 0.05), 2)
            elif k == ord("s"):
                cam.save()
            elif k == ord("n"):
                state["i"] = (state["i"] + 1) % len(cams)
    finally:
        cv2.destroyAllWindows()
        for c in cams:
            c.dev.stop()


if __name__ == "__main__":
    main()
