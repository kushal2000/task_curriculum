"""Run perception.py's tracking loop (track_camera) on a recording without a GPU, cameras or FoundationPose, to
check the two-camera filter and the colour flip check (deploy/perception) on real images.

    .venv_deploy/bin/python deploy/simtoolreal/checks/replay_logged_poses.py <recording.jsonl> [--logs <dir>] \
        [--out <npz>] [--debug <dir>] [key=value config overrides, e.g. perception.flip_check=false]

What is real and what is replayed.
  cameras          the recording's RGB and depth (both cameras of a two-camera run), frame by frame on cam1's clock
  FoundationPose   each camera's tracker returns that camera's own pose from the run's live debug log
                   (perception.debug_dir, debug_*/poses.jsonl, next to the recording or in --logs). When
                   perception.py restarts a tracker on a pose, the replayed tracker keeps the symmetry (shape group
                   element) between the logged pose and the restart pose, so it stays on the copy the node chose,
                   and drops any other difference (a real tracker re-converges onto the object it sees)
  depth-fit check  the logged result for that camera and frame (the check is depth only, so a symmetric copy
                   gets the same result)
  re-registration  turned off (it needs FoundationPose's registration)
  two cameras      perception.py's two tracking processes are replaced by ReplayWorker, which hands fuse_two_cameras
                   one cam1 frame and the nearest cam2 frame per step, without waiting: every step gets both poses,
                   where live they arrive one by one
  everything else  perception.py as it is: registration flow, TwoCamFilter, FlipCheck, publishing
So the output shows what the current node would publish given the recorded run's per-camera trackers. It is open
loop: a real restart changes later tracking, here it only changes the copy.

Writes <out>.npz (default <run>.<both|left>.replay.npz) with k and t per cam1 frame, T_pub (NaN when nothing was
published), valid and events, and with --debug the node's own debug log for view_perception.py --logs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from omegaconf import OmegaConf                                     # noqa: E402

import deploy.nodes.perception as P                                 # noqa: E402
from deploy.perception.symmetry import Symmetry                     # noqa: E402
from view_perception import load_debug, load_run, nearest           # noqa: E402


class EndOfRecording(Exception):
    pass


class Clock:
    t = None


class FakeCamera:
    """One recorded camera. cam1 moves one frame per latest_rgbd call, the other returns its frame nearest cam1's."""
    by_serial: dict = {}

    def __init__(self, serial=None, **_):
        self.c = FakeCamera.by_serial[serial]
        self.serial, self.name = serial, self.c["name"]
        self.k, self.cur = -1, None
        self._cap = self._dproc = None

    def start(self):
        import cv2
        c = self.c
        self._cap = cv2.VideoCapture(str(c["video"]))
        self._dproc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-loglevel", "error", "-i",
                                        str(c["depth"]), "-f", "rawvideo", "-pix_fmt", "gray16le", "-"],
                                       stdout=subprocess.PIPE)

    def stop(self):
        if self._cap is not None:
            self._cap.release()
            self._dproc.kill()

    def K(self):
        return self.c["K"]

    def _read_to(self, k):
        c = self.c
        while self.k < k:
            ok, bgr = self._cap.read()
            buf = self._dproc.stdout.read(c["W"] * c["H"] * 2)
            if not ok or len(buf) < c["W"] * c["H"] * 2:
                raise EndOfRecording
            self.k += 1
            d = np.frombuffer(buf, "<u2").reshape(c["H"], c["W"]).astype(np.float32) * 1e-3
            self.cur = (bgr[:, :, ::-1].copy(), d, float(c["times"][self.k]))

    def latest_rgbd(self):
        if self.c["name"] == "cam1":
            self._read_to(self.k + 1)
            Clock.t = self.cur[2]
        else:
            self._read_to(nearest(self.c["times"], Clock.t))
        return self.cur


class FakeEstimator:
    """A camera's FoundationPose: returns the logged pose of that camera at the current time, turned by the symmetry
    the node last restarted it on."""

    def __init__(self, cam, dbg, T_base_cam, sym):
        self.cam, self.dbg, self.T_base_cam, self.sym = cam, dbg, T_base_cam, sym
        self.S = np.eye(4)

    def logged(self):
        j = nearest(self.dbg["t"], Clock.t)
        T = self.dbg[self.cam][j]
        return np.linalg.inv(self.T_base_cam) @ T if T is not None else None

    def register(self, **_):
        self.S = np.eye(4)
        return self.logged()

    def track_one(self, **_):
        return self.logged() @ self.S

    def restart(self, T_cam):
        D = np.linalg.inv(self.logged()) @ T_cam              # object-frame difference to the logged pose
        self.S = max(self.sym.shape, key=lambda S: np.trace(S[:3, :3].T @ D[:3, :3]))


class ReplayWorker:
    """perception.CameraProcess's interface without a process: latest() tracks the next recorded frame there and then."""

    def __init__(self, name, cam, K, T_base_cam, ests, _track_iters, _register_iters, fit_checker, _detectors, _planes,
                 _parallel, wake, _mesh_paths, _fp_dir):
        self.name, self.cam, self.K, self.T_base_cam, self.ests = name, cam, K, T_base_cam, ests
        self.fit_checker, self.wake, self.steps, self.res = fit_checker, wake, 0, None

    def start(self):
        self.wake.set()

    def stop(self):
        pass

    check = stop

    def restart(self, i, T_cam_obj):
        self.ests[i].restart(T_cam_obj)

    def latest(self):
        """fuse_two_cameras asks the first camera, then the second: the first moves the clock on by a frame."""
        rgb, depth, t = self.cam.latest_rgbd()
        self.wake.set()                                               # the next step needs no waiting
        if self.res is None or t != self.res.t:
            T_cam = [est.track_one() for est in self.ests]
            T_base = [self.T_base_cam @ T for T in T_cam]
            fit = ([self.fit_checker.check(i, e, T_cam[i], T_base[i], depth, self.K) for i, e in enumerate(self.ests)]
                   if self.fit_checker is not None else None)
            self.steps += 1
            self.res = P.CamResult(self.steps, 0, t, rgb, depth, T_cam, T_base, fit)
        return self.res

    def fresh(self, _res):
        return True

    def take_regs(self):
        return []

    def report(self):
        return "replayed"


class FakeFit:
    def __init__(self, *_, **__):
        pass

    def check(self, i, est, T_cam_obj, T_base_obj, depth, K):
        j = nearest(est.dbg["t"], Clock.t)
        f = est.dbg["fit1" if est.cam == "cam1" else "fit2"][j] or {"ok": False, "inlier": 0.0, "bg": 1.0}
        in_norm = max(0.0, (f["inlier"] - 0.3) / 0.7)
        q = (in_norm ** 2) * max(0.0, 1.0 - f["bg"] / 0.3) if f["ok"] else 0.0
        return {"ok": bool(f["ok"]), "quality": q, "inlier": f["inlier"], "bg": f["bg"], "occ": f.get("occ", 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recording", type=Path)
    ap.add_argument("--logs", type=Path, default=None,
                    help="folder holding <date>/debug/debug_* with the run's live debug log, if it is not next to "
                         "the recording")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--debug", type=Path, default=None,
                    help="also write the node's own debug log (poses.jsonl, cam1.mp4, cam2.mp4) to this folder, the "
                         "same files the node writes live, e.g. <logs>/<date>/debug/debug_<run>")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    run = load_run(a.recording)
    dbg = load_debug(run, a.logs)
    if dbg is None:
        raise SystemExit("no live debug log for this run (next to the recording, or pass --logs <dir> holding "
                         "<date>/debug/debug_*)")
    cfg = OmegaConf.create(run["cfg"])
    p = cfg.perception
    p.auto_register, p.auto_reregister, p.frame_stream, p.image_hz, p.debug_dir = False, False, False, 0, None
    import tempfile
    fp_dir = Path(tempfile.mkdtemp(prefix="fake_fp_"))
    (fp_dir / "estimater.py").write_text("")                          # the node checks it exists, nothing loads it
    p.foundationpose_dir = str(fp_dir)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(a.overrides))
    two = "cam2" in run["cams"] and bool(cfg.perception.get("extrinsics_second"))
    if not two:                     # one-camera run, or perception.extrinsics_second=null to replay the left camera alone
        cfg.perception.extrinsics_second = None                       # (cfg was rebuilt by merge, so set it there)
        run["cams"].pop("cam2", None)
    # the cameras, matched to the calibration files' serials
    for key, cam in (("extrinsics", "cam1"), ("extrinsics_second", "cam2")):
        if cfg.perception.get(key) and cam in run["cams"]:
            calib = json.loads(P.repo_path(cfg.perception[key]).read_text())
            run["cams"][cam]["name"] = cam
            run["cams"][cam]["T_base_cam_calib"] = np.asarray(calib["T_base_cam"], float)
            FakeCamera.by_serial[calib.get("camera_serial")] = run["cams"][cam]
    sym = Symmetry(run["mesh"])
    ests = {c: FakeEstimator(c, dbg, run["cams"][c]["T_base_cam_calib"], sym) for c in run["cams"]}
    calls = {"n": 0}

    def load_fp(fp_dir, mesh_paths, own_rasterizer=False):
        calls["n"] += 1
        return [ests["cam1" if calls["n"] == 1 else "cam2"]]

    published, events = [], []
    sys.modules["deploy.calibration.realsense"] = types.SimpleNamespace(RealSense=FakeCamera)
    P.load_foundationpose = load_fp
    P.DepthFitChecker = FakeFit
    P.CameraProcess, P.start_mps = ReplayWorker, lambda: None
    P.restart_tracker = lambda est, T_cam: est.restart(T_cam)
    P.select_mask = lambda rgb: np.ones(rgb.shape[:2], bool)
    P.send_object_poses = lambda pub, seq, t, names, pos, quat: published.append(
        (Clock.t, pos[0].copy(), quat[0].copy()))                     # at cam1's frame, whichever camera is newest
    print_ = print

    def log_print(*args, **kw):
        msg = " ".join(str(x) for x in args)
        if "colour vote turned" in msg or "restarted" in msg:
            events.append({"t": Clock.t, "msg": msg})
        print_(*args, **kw)
    P.print = log_print
    if a.debug is not None:                                           # the node's DebugRecorder, unchanged, except that
        cfg.perception.debug_dir = str(a.debug.resolve())             # put() waits: the replay runs faster than live,
        P.DebugRecorder.put = lambda self, item: self.q.put(item)     # and a dropped row would be missing from the log
    try:
        P.track_camera(cfg, pub=None)
    except EndOfRecording:
        pass
    t_all = run["cams"]["cam1"]["times"]
    T_pub = np.full((len(t_all), 4, 4), np.nan)
    pub_t = np.array([x[0] for x in published])
    for k, t in enumerate(t_all):
        j = int(np.searchsorted(pub_t, t, side="right")) - 1
        if j >= 0 and abs(pub_t[j] - t) < 1e-6:
            T = np.eye(4)
            w, x, y, z = published[j][2]
            from scipy.spatial.transform import Rotation
            T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
            T[:3, 3] = published[j][1]
            T_pub[k] = T
    out = a.out or Path(f"{a.recording.stem}.{'both' if two else 'left'}.replay.npz")
    np.savez(out, k=np.arange(len(t_all)), t=t_all, T_pub=T_pub, valid=np.isfinite(T_pub[:, 0, 0]),
             events=json.dumps(events), ms=np.zeros((0, 4)))
    print_(f"[replay_logged_poses] {len(published)} poses published over {len(t_all)} frames, "
           f"{len(events)} events -> {out}")


if __name__ == "__main__":
    main()
