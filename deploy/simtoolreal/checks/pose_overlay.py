"""FoundationPose's eraser estimate (and the robot's hand from its measured joints) drawn over the recorded
camera frames, to judge the estimate against the video.

    .venv_deploy/bin/python deploy/simtoolreal/checks/pose_overlay.py <recording.jsonl> --t 0.5 1.0 ... \
        --out sheet.jpg [--cols 4] [--extrinsics <camera json>]
    .venv_deploy/bin/python deploy/simtoolreal/checks/pose_overlay.py <recording.jsonl> --video -0.5 8 15 \
        --out overlay.mp4 [--extrinsics <camera json>]

Yellow box: the eraser where FoundationPose put it (its pose for that very camera frame: perception.py stamps
the pose with the frame's time). Magenta dots: the palm and fingertips from forward kinematics of the
measured joints, through the same extrinsics: if they sit on the real hand, the extrinsics and intrinsics are
right, and any offset of the green box is the estimate's own error. t: s from the policy's first step.
Intrinsics: the extrinsics file's, taken to 640 x 480 as the RealSense does (from 1280 x 720: the central
960 x 720, scaled by 2/3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from deploy.nodes.playback import CameraSource, load_recording            # noqa: E402
from deploy.utils.config import REPO, repo_path                            # noqa: E402
from deploy.utils.spec import load_spec                                   # noqa: E402

MESH = HERE.parent / "objects" / "flat_eraser" / "flat_eraser.obj"
BOX_RGB = (255, 238, 150)      # light yellow, 1 px at 640 x 480


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Overlay:
    def __init__(self, path: Path, extrinsics: Path | None = None):
        import trimesh
        import yourdfpy
        from omegaconf import OmegaConf
        self.cfg_raw, self.rec = load_recording(path)
        cfg = OmegaConf.create(self.cfg_raw)
        self.spec = load_spec(repo_path(cfg.spec_path))
        calib = json.loads((extrinsics or repo_path(cfg.perception.extrinsics)).read_text())
        self.T_cam_base = np.linalg.inv(np.asarray(calib["T_base_cam"]))
        i = calib["intrinsics"]
        w, h = cfg.perception.camera_width, cfg.perception.camera_height
        s = h / i["height"]                      # 720 -> 480
        crop = (i["width"] - w / s) / 2          # columns cut off each side
        self.K = np.array([[i["fx"] * s, 0, (i["cx"] - crop) * s], [0, i["fy"] * s, i["cy"] * s], [0, 0, 1]])
        m = trimesh.load(MESH, force="mesh")
        lo, hi = m.bounds
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.box = c
        self.edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        self.urdf = yourdfpy.URDF.load(self.spec["urdf_path"], mesh_dir=str(REPO / "assets" / "flexiv_wuji"),
                                       build_scene_graph=True, build_collision_scene_graph=False,
                                       load_meshes=False)
        self.t0 = self.rec["joint_target"][0][0] if "joint_target" in self.rec else self.rec["object_pose"][0][0]
        self.cam = CameraSource(path, self.rec)
        self.names = list(self.spec["joint_names"])

    def project(self, p_base):
        p = (self.T_cam_base[:3, :3] @ np.asarray(p_base).T).T + self.T_cam_base[:3, 3]
        uv = (self.K @ p.T).T
        return uv[:, :2] / uv[:, 2:3]

    def frame(self, t, hand: bool = True, label: bool = True):
        import cv2
        T = self.t0 + t
        key, img = self.cam.at(T)
        img = img.copy()
        ft, fm = self.rec["camera_frame"]
        k = int(np.searchsorted(ft, T, side="right") - 1)
        t_frame = ft[k]
        ot, om = self.rec["object_pose"]
        j = int(np.argmin(np.abs(ot - t_frame)))
        m = om[j]
        R, p = quat_to_R(m["quat_wxyz"]), np.asarray(m["pos"])
        uv = self.project(self.box @ R.T + p)
        for a, b in self.edges:
            cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), BOX_RGB, 1, cv2.LINE_AA)
        jt, jm = self.rec["joint_state"]
        q = jm[int(np.clip(np.searchsorted(jt, t_frame) - 1, 0, len(jm) - 1))]["q"]
        self.urdf.update_cfg(dict(zip(self.names, q)))
        pts = [self.urdf.get_transform(self.spec["palm_body"])[:3, :3] @ self.spec["palm_center_offset"]
               + self.urdf.get_transform(self.spec["palm_body"])[:3, 3]]
        for link, off in zip(self.spec["fingertip_links"], self.spec["fingertip_offsets"]):
            Tl = self.urdf.get_transform(link)
            pts.append(Tl[:3, :3] @ np.asarray(off) + Tl[:3, 3])
        if hand:
            for u in self.project(np.array(pts)):
                cv2.circle(img, tuple(np.int32(u)), 5, (255, 0, 255), -1, cv2.LINE_AA)
        if label:
            cv2.putText(img, f"{t:.2f}s  pose dt {1000 * (ot[j] - t_frame):+.0f}ms", (6, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        return img


def main():
    import cv2
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recording", type=Path)
    p.add_argument("--t", type=float, nargs="+", help="frames for a contact sheet (--out .jpg)")
    p.add_argument("--video", nargs=3, type=float, metavar=("START", "END", "FPS"),
                   help="instead: an mp4 (--out .mp4) of the box alone, frames at START + k / FPS up to END, "
                        "width 480 (the clock and size export_web.py uses for its camera clips)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--extrinsics", type=Path, default=None,
                   help="the camera that recorded the video, if not perception.extrinsics in the recording "
                        "(perception.py runs as its own process: its config is not in the recording)")
    a = p.parse_args()
    o = Overlay(a.recording, a.extrinsics)
    if a.video:
        from deploy.utils.video import VideoWriter
        start, end, fps = a.video
        ts = np.arange(start, end + 1e-9, 1 / fps)
        first = o.frame(ts[-1], hand=False, label=False)
        W = 480
        H = int(round(first.shape[0] * W / first.shape[1] / 2) * 2)
        vw = VideoWriter(a.out, W, H, fps, "libx264", 30)
        for t in ts:
            try:
                fr = o.frame(t, hand=False, label=False)
            except (TypeError, AttributeError):   # no camera frame yet
                fr = np.zeros((H, W, 3), np.uint8)
            vw.write(np.ascontiguousarray(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)))
        vw.close()
        print(a.out)
        return
    tiles = [o.frame(t) for t in a.t]
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
    cv2.imwrite(str(a.out), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(a.out)


if __name__ == "__main__":
    main()
