"""Check the perception input and output of a recorded run in viser: both cameras' RGB-D point clouds in the
robot base frame, each camera's own FoundationPose estimate, the fused (published) pose, and the robot.

    .venv_deploy/bin/python deploy/simtoolreal/checks/view_perception.py <recording.jsonl or dir> \
        [--logs <dir>] [--replay <dir of replay .npz>] [--pix 3] [--port 8094] [--view overview|cam1|cam2] \
        [--controls-width 360] [--cams-width 620]
    .venv_deploy/bin/python deploy/simtoolreal/checks/view_perception.py <recordings> --export [--out <dir>] \
        [--replay <dir> --variant <name>]      # no viewer: labels.mp4 / labels.jsonl / timeline.png per run

Inputs (all found next to the recording, nothing else is needed).
  <name>.jsonl                          the bus: object_pose (published), joint_state, camera frame times,
                                        camera_info (K, T_base_cam) per camera
  <name>.camera.mp4 / .depth.mkv        first camera ("cam1"), RGB and depth (FFV1, mm)
  <name>.right.camera.mp4 / .depth.mkv  second camera ("cam2"), two-camera runs only
  debug_<time>_*/poses.jsonl            perception's own log (perception.debug_dir): per camera raw pose, fused
                                        pose, fusion weight w2, depth-fit result. Matched to the run by time,
                                        next to the recording, or with --logs DIR in DIR/<date>/debug.
  --logs DIR                            optional: a folder of logs for these recordings. DIR/<date>/debug/debug_*
                                        replaces the log next to the recording. DIR/<date>/replay/<name>.<both|left>
                                        .replay.npz (replay_logged_poses.py), if there, replaces the published poses.
  --replay DIR                          optional: other replayed poses of the same run (<name>.<label>.npz with t
                                        and T_pub)
                                        of the same run, drawn as one more pose.

What is drawn (base frame, metres).
  points      each camera's depth back-projected with its K and T_base_cam (calibration). "tint" colours
              cam1 blue and cam2 orange, so a calibration offset between the cameras shows as two copies.
  frustums    each camera at T_base_cam with its current image.
  poses       cam1 raw (blue), cam2 raw (orange), fused from the debug log (white), published object_pose
              (textured), replay (green). Each has axes (x red, y green, z blue): a 180 degree symmetry flip
              keeps the box in place and turns two of its axes around.
  panels      left: the controls. right: both camera images with every pose's box outline and axes projected into them, the
              cam1-vs-cam2 disagreement (and which half-turn it is), fit results, and a timeline. The policy's
              running time is shaded grey on the timeline.

Going through a day (pass the day's folder):
  run         the dropdown lists every run with how the policy ended (time it ran, then "pose stale" = perception
              stopped publishing, "robot stopped" = robot.py exited first (E-stop / Ctrl-C / fault), "safety trip",
              or "normal end" = goal reached, goal timeout or duration). "< run" / "run >" step through them.
  view        "look through cam1 / cam2" puts the viewer at that camera with its field of view (its frustum is
              hidden meanwhile), "overview" goes back to a view of the whole table.
  time        "policy start" / "policy end" jump to the first and last policy step.

Never touches the robot or the live pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))   # repo root, for deploy.*
from deploy.nodes.viewer import add_table                     # noqa: E402
from deploy.utils.config import REPO, repo_path               # noqa: E402
from deploy.utils.spec import load_spec                       # noqa: E402

MESH_DIR = REPO / "assets" / "flexiv_wuji"
CAM_COLORS = {"cam1": (60, 130, 245), "cam2": (245, 140, 30)}         # RGB 0-255
POSE_STYLE = {   # name -> (colour 0-1, opacity)
    "cam1": ((0.24, 0.51, 0.96), 0.45),
    "cam2": ((0.96, 0.55, 0.12), 0.45),
    "fused": ((0.95, 0.95, 0.95), 0.35),
    "replay": ((0.20, 0.80, 0.35), 0.45),
}


# ------------------------------------------------------------------------------------------------ poses
def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_wxyz(R) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def T_from(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_wxyz_to_R(quat_wxyz), pos
    return T


def relative(Ta: np.ndarray, Tb: np.ndarray) -> tuple[float, float, str]:
    """(position gap mm, rotation gap deg, what the rotation is in a's object frame, e.g. 'half-turn about z')."""
    dp = 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    R = Ta[:3, :3].T @ Tb[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    if ang < 20:
        return dp, ang, "same orientation"
    w, v = np.linalg.eigh(R + R.T) if ang > 170 else (None, None)
    if ang > 170:                       # axis of a half-turn: the eigenvector of R + R^T with eigenvalue 2
        axis = v[:, np.argmax(w)]
    else:
        axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        axis /= np.linalg.norm(axis) + 1e-12
    i = int(np.argmax(np.abs(axis)))
    name = "xyz"[i] if abs(axis[i]) > np.cos(np.radians(20)) else f"({axis[0]:+.2f}, {axis[1]:+.2f}, {axis[2]:+.2f})"
    kind = "half-turn" if ang > 150 else ("quarter-turn" if 70 < ang < 110 else f"{ang:.0f} deg turn")
    return dp, ang, f"{kind} about object {name}"


# ------------------------------------------------------------------------------------------------ loading
def load_run(path: Path) -> dict:
    """The recording's config, cameras (K, T_base_cam, files, frame times), published poses and joint states."""
    cfg, infos, frames, poses, joints, policy_t = None, {}, {}, [], [], []
    for line in open(path):
        d = json.loads(line)
        tp, m = d["topic"], d["msg"]
        if tp == "joint_target":
            policy_t.append(m["t"])
        elif tp == "meta":
            cfg = m["config"]
        elif tp.startswith("camera_info"):
            infos["cam2" if tp.endswith("_right") else "cam1"] = m
        elif tp.startswith("camera_frame"):
            frames.setdefault("cam2" if tp.endswith("_right") else "cam1", []).append((m["frame"], m["t"]))
        elif tp == "object_pose":
            poses.append((m["t"], T_from(m["pos"], m["quat_wxyz"])))
        elif tp == "joint_state":
            joints.append((m["t"], m["q"]))
    p = cfg.get("perception", {})
    cams = {}
    for name, info in infos.items():
        if name not in frames or "video" not in info:
            continue
        T = info.get("T_base_cam")
        if T is None:   # older recordings: the extrinsics file from the config
            key = "extrinsics" if name == "cam1" else "extrinsics_second"
            T = json.loads(repo_path(p[key]).read_text())["T_base_cam"]
        fr = sorted(frames[name])
        cams[name] = {"video": path.parent / info["video"], "depth": path.parent / info["depth"],
                      "K": np.asarray(info["K"], float), "T_base_cam": np.asarray(T, float),
                      "W": int(info["width"]), "H": int(info["height"]),
                      "times": np.array([t for _, t in fr]), "unit": float(info.get("depth_unit_m", 1e-3))}
    poses.sort(key=lambda r: r[0])
    joints.sort(key=lambda r: r[0])
    obj = cfg["object"]["name"]
    obj = obj[0] if isinstance(obj, (list, tuple)) else obj
    return {"path": path, "cfg": cfg, "cams": cams, "object": obj,
            "mesh": repo_path(cfg["objects"][obj]["mesh"]),
            "pub_t": np.array([t for t, _ in poses]), "pub_T": np.array([T for _, T in poses]).reshape(-1, 4, 4),
            "q_t": np.array([t for t, _ in joints]), "q": np.array([q for _, q in joints]),
            "policy": (min(policy_t), max(policy_t)) if policy_t else None,
            "spec_path": repo_path(cfg["spec_path"])}


def run_summary(path: Path) -> str:
    """How the policy ended, from the bus alone (only the few topics it needs are parsed): '<s>s <why>'.
    The recorder writes messages in arrival order, so the last object_pose line before the last joint_target
    line is the newest pose the policy had when it stopped."""
    t_first = t_last = obj_at_last = last_obj = js_last = trip_t = None
    home = False
    for line in open(path):
        tp = line[11:line.find('"', 11)]       # lines start with {"topic": "<topic>"
        if tp == "object_pose":
            last_obj = json.loads(line)["msg"]["t"]
        elif tp == "joint_target":
            t_last = json.loads(line)["msg"]["t"]
            t_first = t_first or t_last
            obj_at_last = last_obj
        elif tp == "joint_state":
            m = json.loads(line)["msg"]
            js_last = m["t"]
            if m.get("tripped") and trip_t is None:
                trip_t = m["t"]
        elif tp == "home_plan":
            home = True
    if t_first is None:
        return "no policy"
    if trip_t is not None and trip_t <= t_last + 0.1:
        why = "safety trip"
    elif js_last is not None and js_last <= t_last + 0.1:
        why = "robot stopped"
    elif obj_at_last is None or t_last - obj_at_last > 0.15:
        why = "pose stale" + ("" if obj_at_last is None else f" {1000 * (t_last - obj_at_last):.0f} ms")
    elif home:
        why = "normal end"
    else:
        why = "Ctrl-C?"
    return f"{t_last - t_first:.1f}s {why}"


def load_debug(run: dict, logs: Path | None = None) -> dict | None:
    """Perception's own log for this run: the debug_* folder whose poses.jsonl covers the run's camera frames.
    Without logs: next to the recording. With logs: only logs/<date>/debug."""
    times = run["cams"]["cam1"]["times"]
    best, best_n = None, 0
    rec = run["path"].parent
    dirs = rec.glob("debug_*") if logs is None else (Path(logs) / rec.name / "debug").glob("debug_*")
    for d in sorted(dirs):
        f = d / "poses.jsonl"
        if not f.exists():
            continue
        with open(f) as fh:
            first = fh.readline()
        if not first:
            continue
        t0 = json.loads(first)["t"]
        if t0 > times[-1]:
            continue
        rows = [json.loads(line) for line in open(f)]
        t = np.array([r["t"] for r in rows])
        n = int(np.sum((t >= times[0]) & (t <= times[-1])))
        if n > best_n:
            best, best_n = (d, rows), n
    if best is None:
        return None
    d, rows = best
    out = {"dir": d, "t": [], "stamp": [], "cam1": [], "cam2": [], "fused": [], "w2": [], "valid": [], "why": [],
           "fit1": [], "fit2": []}
    for r in rows:
        o = r["objects"].get(run["object"]) or next(iter(r["objects"].values()))
        out["t"].append(r["t"])
        out["stamp"].append(max(r["t"], r.get("t2") or 0.0))
        for k in ("cam1", "cam2", "fused"):
            v = o.get(k)
            out[k].append(T_from(v[:3], v[3:7]) if v else None)
        out["w2"].append(o.get("w2"))
        out["valid"].append(o.get("valid"))
        out["why"].append(o.get("why"))
        out["fit1"].append(o.get("fit1"))
        out["fit2"].append(o.get("fit2"))
    out["t"] = np.array(out["t"])
    # stamp: the t each row's object_pose was published with. The newer of the two images' times, or cam1's in runs
    # from before the pair fusion (2026-12-26): whichever this run's published poses have.
    pub = run["pub_t"]
    if len(pub):
        found = [sum(abs(pub[nearest(pub, x)] - x) < 1e-3 for x in ts) for ts in (out["stamp"], out["t"])]
        if found[1] > found[0]:
            out["stamp"] = list(out["t"])
    return out


def use_logs(run: dict, logs: Path | None) -> None:
    """With logs: replace the recording's published poses (from the bus) with logs/<date>/replay/<stem>.<both|left>
    .replay.npz if it exists (written by replay_logged_poses.py, NaN rows = nothing published)."""
    if logs is None:
        return
    mode = "both" if "cam2" in run["cams"] else "left"
    f = Path(logs) / run["path"].parent.name / "replay" / f"{run['path'].stem}.{mode}.replay.npz"
    if not f.exists():
        return
    z = np.load(f, allow_pickle=True)
    ok = np.isfinite(z["T_pub"]).all(axis=(1, 2))
    run["pub_t"], run["pub_T"] = np.asarray(z["t"], float)[ok], np.asarray(z["T_pub"], float)[ok]


def load_replays(run: dict, dirs: list[Path]) -> dict:
    """{label: (t, T_pub)} for other replayed poses of this run (<stem>.<label>.npz with t and T_pub)."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob(run["path"].stem + ".*.npz")):
            z = np.load(f, allow_pickle=True)
            if "T_pub" not in z.files or z["T_pub"].ndim != 3:
                continue
            out[f.name[len(run["path"].stem) + 1:-4]] = (np.asarray(z["t"], float), np.asarray(z["T_pub"], float))
    return out


def decode(cam: dict, pix: int) -> tuple[np.ndarray, np.ndarray]:
    """Every frame of one camera, every pix-th pixel: (rgb (N, h, w, 3) uint8, depth (N, h, w) uint16)."""
    import cv2
    cap = cv2.VideoCapture(str(cam["video"]))
    proc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-loglevel", "error", "-i", str(cam["depth"]),
                             "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], stdout=subprocess.PIPE)
    size, rgbs, deps = cam["W"] * cam["H"] * 2, [], []
    try:
        while True:
            ok, bgr = cap.read()
            buf = proc.stdout.read(size)
            if not ok or len(buf) < size:
                break
            rgbs.append(bgr[::pix, ::pix, ::-1].copy())
            deps.append(np.frombuffer(buf, "<u2").reshape(cam["H"], cam["W"])[::pix, ::pix].copy())
    finally:
        cap.release()
        proc.stdout.close()
        proc.kill()
    return np.array(rgbs), np.array(deps)


def full_frame(cam: dict, k: int):
    """Frame k of the camera's colour video at full size (RGB), for the panel image."""
    import cv2
    cap = cv2.VideoCapture(str(cam["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, bgr = cap.read()
    cap.release()
    return bgr[:, :, ::-1].copy() if ok else np.zeros((cam["H"], cam["W"], 3), np.uint8)


# ------------------------------------------------------------------------------------------------ drawing helpers
def box_edges(bounds: np.ndarray) -> np.ndarray:
    """(12, 2, 3) edges of the axis-aligned box bounds (2, 3)."""
    c = np.array([[bounds[i, 0], bounds[j, 1], bounds[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    e = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return np.array([[c[a], c[b]] for a, b in e])


def project(K, T_cam_base, p_base) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p_base).reshape(-1, 3) @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    uv = p @ K.T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6), p[:, 2] > 0.05


def heading(bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(box centre, a point 1.5 cm past the centre of its +x end), object frame. An arrow between them tells two
    poses apart that a symmetry flip puts on the same outline: after a half-turn the arrow points the other way."""
    c = bounds.mean(0)
    tip = c.copy()
    tip[0] = bounds[1, 0] + 0.015
    return c, tip


def draw_poses(img, K, T_cam_base, items, bounds, ss: int = 4) -> None:
    """Poses drawn into img (in place), items = [(T_base_obj, colour, label), ...]. Each in its own colour: the box
    outline (0.5 px) and an arrow from the box centre towards its +x end (1 px). Drawn on an ss-times larger copy
    and scaled back, for lines thinner than a pixel. The labels go in a legend in the top-left corner."""
    import cv2
    if not items:
        return
    H, W = img.shape[:2]
    big = cv2.resize(img, (W * ss, H * ss), interpolation=cv2.INTER_NEAREST)
    c, tip = heading(bounds)
    edges = box_edges(bounds).reshape(-1, 3)
    P = lambda u: tuple(np.int32(np.round(u * ss)))
    for T, color, _ in items:
        uv, ok = project(K, T_cam_base, edges @ T[:3, :3].T + T[:3, 3])
        for i in range(0, len(uv), 2):
            if ok[i] and ok[i + 1]:
                cv2.line(big, P(uv[i]), P(uv[i + 1]), color, max(1, ss // 2), cv2.LINE_AA)
    for T, color, _ in items:
        uv, ok = project(K, T_cam_base, np.vstack([c, tip]) @ T[:3, :3].T + T[:3, 3])
        if ok.all():
            cv2.arrowedLine(big, P(uv[0]), P(uv[1]), color, ss, cv2.LINE_AA, tipLength=0.3)
    img[:] = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    y = 6
    for _, color, label in items:   # legend: a colour swatch and the name
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (4, y - 2), (28 + w, y + h + 4), (0, 0, 0), -1)
        cv2.rectangle(img, (7, y + 1), (19, y + h + 1), color, -1)
        cv2.putText(img, label, (24, y + h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += h + 8


def nearest(times: np.ndarray, t: float) -> int:
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if times[i] - t < t - times[i - 1] else i - 1


def latest(times: np.ndarray, t: float) -> int:
    return int(np.searchsorted(times, t, side="right")) - 1


#: fusion.WHY in words
WHY_TEXT = {"blend": "blend", "better": "cameras disagree, the clearly better fit", "nearest": "cameras disagree, no clearly "
            "better fit: nearest the last pose", "alone": "one camera, the other failed its fit check",
            "alone_late": "one camera, the other's frame is late", "late_hold": "last pose held, one camera is late and "
            "the other's fit is poor", "hold": "last pose held, neither camera passes"}


def why_text(row: dict) -> str:
    """How the fusion chose this frame's pose, with the weights."""
    why, w2 = row.get("why"), row["w2"]
    share = "" if w2 is None else f" (cam1 {100 * (1 - w2):.0f}%, cam2 {100 * w2:.0f}%)"
    return ("not in this log" if why is None else WHY_TEXT.get(why, why)) + share


def poses_at_t(run: dict, t: float, replay: str = "none") -> tuple[dict, dict]:
    """{name: T_base_obj or None} at time t (published, cam1, cam2, fused, replay), and the debug row (or {}).
    published: the pose published from the debug row's own pair of images. It carries the newer image's time, often a
    few ms after cam1's, so the last one up to t would be the frame before. That one is taken without a debug row, or
    when nothing was published for it; row["pub_age"] is then how old it is (s), else 0."""
    out = {k: None for k in ("published", "cam1", "cam2", "fused", "replay")}
    i = latest(run["pub_t"], t)
    row = {}
    dbg = run["dbg"]
    if dbg is not None:
        j = nearest(dbg["t"], t)
        if abs(dbg["t"][j] - t) < 0.2:
            row = {k: dbg[k][j] for k in ("cam1", "cam2", "fused", "w2", "valid", "why", "fit1", "fit2")}
            for k in ("cam1", "cam2", "fused"):
                out[k] = row[k]
            if len(run["pub_t"]):
                n = nearest(run["pub_t"], dbg["stamp"][j])
                own = abs(run["pub_t"][n] - dbg["stamp"][j]) < 1e-3
                i = n if own else i
                row["pub_age"] = 0.0 if own or i < 0 else float(t - run["pub_t"][i])
    if i >= 0:
        out["published"] = run["pub_T"][i]
    if replay != "none" and replay in run["replays"]:
        rt, rT = run["replays"][replay]
        j = latest(rt, t)
        if j >= 0 and np.isfinite(rT[j]).all():     # NaN = the replay published nothing on that frame
            out["replay"] = rT[j]
    return out, row


POSE_DRAW = (("published", (255, 255, 255), "published (fused)"), ("cam1", CAM_COLORS["cam1"], "cam1 estimate"),
             ("cam2", CAM_COLORS["cam2"], "cam2 estimate"), ("replay", (50, 205, 90), "replay"))


def panel_images(run: dict, cam: str, img: np.ndarray, poses: dict, replay: str = "none",
                 show: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The camera image with every pose drawn on it, and with only that camera's own estimate."""
    c = run["cams"][cam]
    Tcb = np.linalg.inv(c["T_base_cam"])
    items = [(poses[n], col, lbl if n != "replay" else f"replay {replay}") for n, col, lbl in POSE_DRAW
             if poses[n] is not None and (show is None or show[n])]
    allp = img.copy()
    draw_poses(allp, c["K"], Tcb, items, run["bounds"])
    own = img.copy()
    if poses[cam] is not None:
        draw_poses(own, c["K"], Tcb, [(poses[cam], CAM_COLORS[cam], f"{cam} estimate")], run["bounds"])
    return allp, own


def pose_json(T) -> list | None:
    return None if T is None else [round(float(v), 5) for v in (*T[:3, 3], *R_to_wxyz(T[:3, :3]))]


def pick_replay(run: dict, want: str | None) -> str:
    """The replay label for --variant: an exact label, or the first (lowest start frame) containing it."""
    if not want:
        return "none"
    if want in run["replays"]:
        return want
    hits = sorted((k for k in run["replays"] if want in k), key=lambda k: (int(k.rsplit("@", 1)[-1]) if "@" in k else 0, k))
    return hits[0] if hits else "none"


def export(run: dict, replay: str, out_stem: str) -> None:
    """Every cam1 frame of the run with its labels, for playing back and comparing later.
    <out_stem>.mp4    per frame: each camera's image with all poses, and with only its own estimate (two rows),
                      a status line and the timeline with a cursor (H.264, at the camera's frame rate)
    <out_stem>.jsonl  per frame: times, frame indices, every pose [x y z qw qx qy qz] (base frame), the
                      cam1-vs-cam2 and replay-vs-published gaps, w2, valid, the depth-fit results"""
    import cv2
    cams = run["cams"]
    names = [c for c in ("cam1", "cam2") if c in cams]
    caps = {c: cv2.VideoCapture(str(cams[c]["video"])) for c in names}
    pos = {c: -1 for c in names}
    cur = {c: None for c in names}
    W, H = cams["cam1"]["W"], cams["cam1"]["H"]
    out_w = W * len(names)
    pl = timeline(run, run["dbg"], None, width=out_w)
    strip_h = pl["img"].shape[0]
    out_h = 2 * H + 28 + strip_h
    out_h += out_h % 2
    t_all = cams["cam1"]["times"]
    fps = float(np.clip(1 / np.median(np.diff(t_all)), 1, 60)) if len(t_all) > 1 else 30.0
    proc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-loglevel", "error", "-y",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.3f}",
                             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                             out_stem + ".mp4"], stdin=subprocess.PIPE)
    log = open(out_stem + ".jsonl", "w")
    try:
        for k1, t in enumerate(t_all):
            ks = {"cam1": k1}
            if "cam2" in cams:
                ks["cam2"] = nearest(cams["cam2"]["times"], t)
            for c in names:   # read forward to frame ks[c] (both videos only move forward)
                while pos[c] < ks[c]:
                    ok, bgr = caps[c].read()
                    pos[c] += 1
                    if ok:
                        cur[c] = bgr[:, :, ::-1]
                if cur[c] is None:
                    cur[c] = np.zeros((H, W, 3), np.uint8)
            poses, row = poses_at_t(run, t, replay)
            frame = np.zeros((out_h, out_w, 3), np.uint8)
            for i, c in enumerate(names):
                allp, own = panel_images(run, c, np.ascontiguousarray(cur[c]), poses, replay)
                frame[:H, i * W:(i + 1) * W] = allp
                frame[H:2 * H, i * W:(i + 1) * W] = own
            rec = {"t": round(float(t), 4), "t_rel": round(float(t - t_all[0]), 3), "frame": ks,
                   "poses": {n: pose_json(T) for n, T in poses.items() if T is not None}}
            status = f"t {t - t_all[0]:6.2f} s  frame {k1}"
            if row:
                rec.update({"w2": row["w2"], "valid": row["valid"], "why": row["why"], "fit1": row["fit1"], "fit2": row["fit2"]})
                if "cam2" in cams:
                    status += f"  w2 {row['w2']}"
                else:
                    f1 = row["fit1"] or {}
                    status += f"  valid {row['valid']}  cam1 fit {'ok' if f1.get('ok') else 'FAIL'} (inlier {f1.get('inlier', 0):.2f}, bg {f1.get('bg', 0):.2f})"
                if row["cam1"] is not None and row["cam2"] is not None:
                    dp, da, what = relative(row["cam1"], row["cam2"])
                    rec["cam1_vs_cam2"] = {"mm": round(dp, 1), "deg": round(da, 1), "what": what}
                    status += f"  cam2 vs cam1: {dp:.0f} mm, {da:.0f} deg, {what}"
            if poses["published"] is not None and poses["replay"] is not None:
                dp, da, what = relative(poses["published"], poses["replay"])
                rec["replay_vs_published"] = {"mm": round(dp, 1), "deg": round(da, 1), "what": what}
                status += f"  |  replay vs published: {dp:.0f} mm, {da:.0f} deg"
            log.write(json.dumps(rec) + "\n")
            cv2.putText(frame, status, (8, 2 * H + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            strip = pl["img"].copy()
            x = int(pl["x0"] + (t - t_all[0]) / max(pl["span"], 1e-6) * (pl["x1"] - pl["x0"]))
            strip[pl["y0"]:pl["y1"], max(x - 1, 0):x + 1] = (220, 40, 40)
            frame[2 * H + 28:2 * H + 28 + strip_h] = strip
            proc.stdin.write(frame.tobytes())
    finally:
        log.close()
        proc.stdin.close()
        proc.wait()
        for cap in caps.values():
            cap.release()


def timeline(run: dict, dbg: dict | None, path: Path | None, width: int = 640) -> dict:
    """The cam1-vs-cam2 disagreement (angle, gap) and the fusion weight w2 over the run, drawn with cv2 (an RGB
    image, also saved to path). Returns the image and its time-to-x mapping."""
    import cv2
    W, PH, L, R, T = width, 80, 90, 10, 8          # width, panel height, left / right / top margins (px)
    t0, t1 = run["cams"]["cam1"]["times"][0], run["cams"]["cam1"]["times"][-1]
    span = max(t1 - t0, 1e-6)
    pc = run["cfg"].get("perception", {})   # the fuser's agreement gates
    panels = [("angle deg", 0, 180, float(pc.get("fuse_agree_deg", 15.0))),
              ("gap mm", 0, 120, float(pc.get("fuse_agree_mm", 20.0))), ("w2", 0, 1, None)]
    xs = lambda t: L + (t - t0) / span * (W - L - R)
    two = dbg is not None and "cam2" in run["cams"] and any(v is not None for v in dbg["cam2"])
    have = dbg is not None
    series = []
    if have and not two:   # one camera: its depth-fit result over time (the live node's lost / re-register test)
        panels = [("cam1 inlier", 0, 1, 0.3), ("cam1 bg", 0, 1, 0.3), ("valid", 0, 1, None)]
        m = (dbg["t"] >= t0) & (dbg["t"] <= t1)
        fit = lambda key: np.array([np.nan if not f else f[key] for f in dbg["fit1"]], float)[m]
        series = [fit("inlier"), fit("bg"), np.array([np.nan if v is None else float(v) for v in dbg["valid"]])[m]]
        tt = dbg["t"][m]
    if two:
        m = (dbg["t"] >= t0) & (dbg["t"] <= t1)
        rel = [relative(a, b) if (a is not None and b is not None) else (np.nan, np.nan, "")
               for a, b in zip(dbg["cam1"], dbg["cam2"])]
        series = [np.array([r[1] for r in rel])[m], np.array([r[0] for r in rel])[m],
                  np.array([np.nan if w is None else w for w in dbg["w2"]], float)[m]]
        tt = dbg["t"][m]
    H = T + len(panels) * (PH + 12) + 22
    img = np.full((H, W, 3), 255, np.uint8)
    if run.get("policy") is not None:      # the policy's running time, shaded
        xa, xb = (int(np.clip(xs(v), L, W - R)) for v in run["policy"])
        img[T:H - 20, xa:max(xb, xa + 1)] = (228, 228, 228)
    for i, (name, lo, hi, gate) in enumerate(panels):
        y0 = T + i * (PH + 12)
        ys = lambda v: y0 + PH - (np.clip(v, lo, hi) - lo) / (hi - lo) * PH
        cv2.line(img, (L, y0 + PH), (W - R, y0 + PH), (190, 190, 190), 1)
        cv2.putText(img, name, (4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(img, f"{hi:g}", (L - 22, y0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
        if gate is not None:
            y = int(ys(gate))
            for x in range(L, W - R, 8):
                cv2.line(img, (x, y), (min(x + 4, W - R), y), (170, 170, 170), 1)
            cv2.putText(img, f"gate {gate}", (W - R - 48, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (140, 140, 140), 1)
        if have:
            v = series[i]
            ok = np.isfinite(v)
            pts = np.stack([xs(tt), ys(np.where(ok, v, lo))], 1).astype(np.int32)
            for j in range(1, len(pts)):          # break the line where a value is missing
                if ok[j] and ok[j - 1]:
                    cv2.line(img, tuple(pts[j - 1]), tuple(pts[j]), (58, 58, 58), 1, cv2.LINE_AA)
    if not have:
        cv2.putText(img, "no perception debug log for this run", (L + 10, T + 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (90, 90, 90), 1, cv2.LINE_AA)
    for s in range(0, int(span) + 1, 5):
        x = int(xs(t0 + s))
        cv2.putText(img, str(s), (x - 4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
    cv2.putText(img, "s", (W - R - 6, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
    if path is not None:
        cv2.imwrite(str(path), img[:, :, ::-1])
    return {"img": img, "x0": L, "x1": W - R, "y0": T, "y1": H - 20, "span": span}


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    import trimesh
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", type=Path, help="recordings (.jsonl) or directories of them")
    ap.add_argument("--replay", nargs="*", type=Path, default=[], help="directories of replayed poses (<run>.<label>.npz)")
    ap.add_argument("--pix", type=int, default=3, help="keep every pix-th pixel of each camera (memory)")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--view", choices=("overview", "cam1", "cam2"), default="overview",
                    help="the starting view: the whole table, or looking through one camera")
    ap.add_argument("--controls-width", type=int, default=360, help="left (controls) panel width, px")
    ap.add_argument("--cams-width", type=int, default=620, help="right (camera images) panel width, px")
    ap.add_argument("--logs", type=Path, default=None,
                    help="folder holding <date>/debug/debug_* and optionally <date>/replay/<run>.<both|left>.replay.npz "
                         "to show instead of the log next to the recording and the published poses")
    ap.add_argument("--export", action="store_true",
                    help="no viewer: write <run>.perception[.<variant>].mp4 and .jsonl for every run, then exit")
    ap.add_argument("--out", type=Path, default=None,
                    help="with --export: write to <out>/<date>/<run>/labels[.<variant>].mp4/.jsonl and timeline.png "
                         "(default: next to the recording)")
    ap.add_argument("--variant", default=None,
                    help="with --export: also draw this replay from --replay (an exact label, or the first containing it)")
    args = ap.parse_args()

    files = sorted({f for q in args.paths for f in (sorted(q.glob("*.jsonl")) if q.is_dir() else [q])})
    files = [f for f in files if not f.name.startswith("poses")]
    if not files:
        raise SystemExit("[view_perception] no recording")
    if args.export:
        import trimesh
        for f in files:
            if ".perception" in f.name:
                continue
            run = load_run(f)
            if "cam1" not in run["cams"]:
                print(f"[view_perception] {f.name}: no camera video, skipped", flush=True)
                continue
            use_logs(run, args.logs)
            run["dbg"] = load_debug(run, args.logs)
            run["replays"] = load_replays(run, args.replay)
            run["bounds"] = np.asarray(trimesh.load(run["mesh"], force="mesh").bounds, float)
            replay = pick_replay(run, args.variant)
            if args.variant and replay == "none":
                print(f"[view_perception] {f.name}: no replay matching {args.variant!r}", flush=True)
            tag = "" if replay == "none" else "." + replay
            if args.out is not None:
                d = args.out / f.parent.name / f.stem
                d.mkdir(parents=True, exist_ok=True)
                run["plot"] = timeline(run, run["dbg"], d / "timeline.png")
                out = str(d / "labels") + tag
            else:
                run["plot"] = timeline(run, run["dbg"], f.with_suffix(".perception.png"))
                out = str(f.parent / f.stem) + ".perception" + tag
            t0 = time.time()
            export(run, replay, out)
            print(f"[view_perception] {f.stem}: wrote {Path(out).name}.mp4 / .jsonl ({time.time() - t0:.0f} s)", flush=True)
        return
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(control_width="large")

    spec = load_spec(load_run(files[-1])["spec_path"])
    add_table(server, spec)
    root = server.scene.add_frame("/robot_root", position=spec["robot_root_pos_env"],
                                  wxyz=spec["robot_root_quat_wxyz"], show_axes=False)   # = the robot base frame
    robot = ViserUrdf(server, yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR),
                                                 build_collision_scene_graph=False),
                      root_node_name=root.name + "/robot", mesh_color_override=(0.7, 0.7, 0.75, 0.5))
    order = [list(spec["joint_names"]).index(j) for j in robot.get_actuated_joint_names()]

    # robot base frame (where every pose and point lives) in the viewer's world frame
    T_world_base = T_from(spec["robot_root_pos_env"], spec["robot_root_quat_wxyz"])

    # ---- GUI
    print(f"[view_perception] reading how {len(files)} runs ended ...", flush=True)
    labels = {}
    for f in files:   # "<time> <rest of the name> | <how it ended>", e.g. "19-24-09 left_dr_..._top7 | 2.8s pose stale"
        stem = f.stem
        short = stem[11:] if stem[:4].isdigit() and len(stem) > 11 else stem
        labels[f"{short} | {run_summary(f)}"] = f
    label_of = {f: lbl for lbl, f in labels.items()}
    run_dd = server.gui.add_dropdown("run", tuple(labels), initial_value=label_of[files[-1]])
    prev_run, next_run = server.gui.add_button("< run"), server.gui.add_button("run >")
    with server.gui.add_folder("view"):
        look = {c: server.gui.add_button(f"look through {c}") for c in ("cam1", "cam2")}
        overview_b = server.gui.add_button("overview")
        show_frustums = server.gui.add_checkbox("camera frustums", True)
    with server.gui.add_folder("time"):
        k_slider = server.gui.add_slider("cam1 frame", 0, 1, 1, 0)
        playing = server.gui.add_checkbox("play", False)
        speed = server.gui.add_slider("speed", 0.1, 2.0, 0.1, 1.0)
        prev_b, next_b = server.gui.add_button("< frame"), server.gui.add_button("frame >")
        pol_start_b, pol_end_b = server.gui.add_button("policy start"), server.gui.add_button("policy end")
        flip_b = server.gui.add_button("next cam1/cam2 disagreement (> 30 deg)")
    with server.gui.add_folder("points"):
        show_pts = {c: server.gui.add_checkbox(f"{c} points", True) for c in ("cam1", "cam2")}
        tint = server.gui.add_checkbox("tint by camera", False)
        crop = server.gui.add_slider("crop radius around object (m, 0 = off)", 0.0, 1.0, 0.05, 0.3)
        psize = server.gui.add_slider("point size (mm)", 1.0, 8.0, 0.5, 2.5)
    with server.gui.add_folder("poses"):
        show_pose = {k: server.gui.add_checkbox(lbl, True) for k, lbl in
                     (("published", "published (textured)"), ("cam1", "cam1 raw (blue)"),
                      ("cam2", "cam2 raw (orange)"), ("fused", "fused, debug log (white)"),
                      ("replay", "replay (green)"))}
        replay_dd = server.gui.add_dropdown("replay variant", ("none",))
        show_robot = server.gui.add_checkbox("robot", True)
    # Two docked panels, the 3D view between them: the controls above on the left, and on the right the camera
    # images, then the status text and timeline. Tab "all poses": each camera with every pose; tab "own estimate":
    # each camera with only its own FoundationPose estimate.
    server.gui.main_panel.dock_left()
    server.gui.main_panel.set_width(args.controls_width)
    cam_panel = server.gui.add_panel()
    imgs = {}
    with cam_panel.add_tab("all poses", viser.Icon.CAMERA):
        for c in ("cam1", "cam2"):
            imgs[(c, "all")] = server.gui.add_image(np.zeros((48, 64, 3), np.uint8), label=f"{c}: all poses")
        info = server.gui.add_markdown("")
        plot = server.gui.add_image(np.zeros((36, 64, 3), np.uint8), label="timeline")
    with cam_panel.add_tab("own estimate", viser.Icon.CAMERA):
        for c in ("cam1", "cam2"):
            imgs[(c, "own")] = server.gui.add_image(np.zeros((48, 64, 3), np.uint8), label=f"{c}: its own estimate")
    cam_panel.dock_right()
    cam_panel.set_width(args.cams_width)

    state: dict = {"run": None, "dirty": True, "through": None if args.view == "overview" else args.view}
    handles: dict = {}

    def select(_=None) -> None:
        f = labels[run_dd.value]
        print(f"[view_perception] loading {f.name} ...", flush=True)
        t_start = time.time()
        run = load_run(f)
        for c, cam in run["cams"].items():
            cam["rgb"], cam["dep"] = decode(cam, args.pix)
            n = min(len(cam["rgb"]), len(cam["times"]))
            cam["rgb"], cam["dep"], cam["times"] = cam["rgb"][:n], cam["dep"][:n], cam["times"][:n]
            h, w = cam["dep"].shape[1:]
            us, vs = np.meshgrid(np.arange(w) * args.pix, np.arange(h) * args.pix)
            K = cam["K"]
            cam["rays"] = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, float)], -1)
        use_logs(run, args.logs)
        run["dbg"] = load_debug(run, args.logs)
        run["replays"] = load_replays(run, args.replay)
        mesh = trimesh.load(run["mesh"], force="mesh")
        run["bounds"] = np.asarray(mesh.bounds, float)
        run["plot"] = timeline(run, run["dbg"], f.with_suffix(".perception.png"))
        state["run"] = run
        # scene objects for this run (replacing the last run's)
        for h in handles.values():
            h.remove()
        handles.clear()
        for c, cam in run["cams"].items():
            T = cam["T_base_cam"]
            handles[f"pts_{c}"] = server.scene.add_point_cloud(f"/robot_root/points/{c}", points=np.zeros((1, 3), np.float32),
                                                               colors=np.zeros((1, 3), np.uint8), point_size=0.0025)
            fov = 2 * np.arctan(cam["H"] / 2 / cam["K"][1, 1])
            handles[f"frustum_{c}"] = server.scene.add_camera_frustum(
                f"/robot_root/cams/{c}", fov=float(fov), aspect=cam["W"] / cam["H"], scale=0.08,
                color=tuple(v / 255 for v in CAM_COLORS[c]), wxyz=R_to_wxyz(T[:3, :3]), position=T[:3, 3])
            handles[f"label_{c}"] = server.scene.add_label(f"/robot_root/cams/{c}/label", c)
        set_frustums()
        handles["published"] = server.scene.add_mesh_trimesh("/robot_root/poses/published", mesh)
        server.scene.add_frame("/robot_root/poses/published/axes", axes_length=0.07, axes_radius=0.0025)
        for k, (col, op) in POSE_STYLE.items():
            handles[k] = server.scene.add_mesh_simple(f"/robot_root/poses/{k}", vertices=mesh.vertices, faces=mesh.faces,
                                                      color=col, opacity=op, visible=False)
            server.scene.add_frame(f"/robot_root/poses/{k}/axes", axes_length=0.06, axes_radius=0.0018)
        c, tip = heading(run["bounds"])
        for k, col, tag in (("published", (1.0, 1.0, 1.0), "P"), ("cam1", POSE_STYLE["cam1"][0], "1"),
                            ("cam2", POSE_STYLE["cam2"][0], "2"), ("replay", POSE_STYLE["replay"][0], "R")):
            server.scene.add_line_segments(f"/robot_root/poses/{k}/heading", points=np.array([[c, tip]], np.float32),
                                           colors=tuple(int(255 * v) for v in col), thickness=0.004)
            server.scene.add_label(f"/robot_root/poses/{k}/tag", tag, position=tuple(tip))
        replay_dd.options = ("none",) + tuple(run["replays"])
        replay_dd.value = "none"
        k_slider.max = len(run["cams"]["cam1"]["times"]) - 1
        k_slider.value = 0
        n = {c: len(cam["times"]) for c, cam in run["cams"].items()}
        dbg = run["dbg"]
        print(f"[view_perception] {f.name}: cameras {n}, published poses {len(run['pub_t'])}, "
              f"debug log {dbg['dir'].name if dbg else 'none'}, replays {len(run['replays'])} "
              f"({time.time() - t_start:.1f} s)", flush=True)
        if state["through"] is not None:   # this run's calibration may differ: look through its camera
            look_through(state["through"])
        state["dirty"] = True

    def poses_at(run: dict, t: float) -> tuple[dict, dict]:
        return poses_at_t(run, t, replay_dd.value)

    def fit_text(f) -> str:
        return "n/a" if not f else (f"{'ok' if f['ok'] else '**FAIL**'} (inlier {f['inlier']:.2f}, "
                                    f"occluded {f['occ']:.2f}, background {f['bg']:.2f})")

    def draw() -> None:
        run = state["run"]
        k1 = int(k_slider.value)
        cams = run["cams"]
        t = float(cams["cam1"]["times"][k1])
        poses, row = poses_at(run, t)
        centre = next((poses[k][:3, 3] for k in ("published", "cam1", "cam2") if poses[k] is not None), None)
        for c, cam in cams.items():
            k = k1 if c == "cam1" else nearest(cam["times"], t)
            d = cam["dep"][k].astype(np.float32) * cam["unit"]
            m = d > 0.05
            p = cam["rays"][m] * d[m][:, None]
            p = p @ cam["T_base_cam"][:3, :3].T + cam["T_base_cam"][:3, 3]
            col = np.broadcast_to(np.array(CAM_COLORS[c], np.uint8), p.shape).copy() if tint.value else cam["rgb"][k][m]
            if crop.value > 0 and centre is not None:
                keep = np.linalg.norm(p - centre, axis=1) < crop.value
                p, col = p[keep], col[keep]
            h = handles[f"pts_{c}"]
            h.points, h.colors = p.astype(np.float32), col
            h.point_size = psize.value / 1000
            h.visible = show_pts[c].value
            # panel images: every pose as this camera sees it, and this camera's own estimate alone
            img, own = panel_images(run, c, full_frame(cam, k), poses, replay_dd.value,
                                    {n: show_pose[n].value for n in show_pose})
            handles[f"frustum_{c}"].image = img[::4, ::4]
            imgs[(c, "all")].image = img
            imgs[(c, "own")].image = own
            state[f"t_{c}"] = cam["times"][k]
        for name in ("published", "cam1", "cam2", "fused", "replay"):
            h = handles[name]
            T = poses[name]
            h.visible = T is not None and show_pose[name].value
            if T is not None:
                h.position, h.wxyz = T[:3, 3], R_to_wxyz(T[:3, :3])
        i = max(latest(run["q_t"], t), 0)   # before the first joint_state (cameras start earlier): the first one
        if len(run["q"]):
            robot.update_cfg(np.asarray(run["q"][i])[order])
        robot.show_visual = show_robot.value
        # text
        lines = [f"**{run['path'].stem}**", f"t = {t - cams['cam1']['times'][0]:.2f} s, cam1 frame {k1}"]
        if "cam2" in cams:
            lines[-1] += f", cam2 frame {nearest(cams['cam2']['times'], t)} ({1000 * (state['t_cam2'] - t):+.0f} ms)"
        if run["policy"] is not None:
            p0, p1 = run["policy"]
            where = ("before the policy" if t < p0 else "after the policy" if t > p1 else
                     f"policy running, {t - p0:.2f} s in")
            lines.append(f"{where} (policy {p0 - cams['cam1']['times'][0]:.2f} - {p1 - cams['cam1']['times'][0]:.2f} s, "
                         f"{run_dd.value.split(' | ')[-1]})")
        if row:
            if "cam2" in cams:
                lines.append(f"fusion: {why_text(row)}")
            lines.append(f"fusion weight w2 = {row['w2']}, valid = {row['valid']}")
            if row.get("pub_age", 0.0) > 0.0:
                lines.append(f"**nothing published for this frame**: showing the last one, {1000 * row['pub_age']:.0f} ms old")
            lines.append(f"cam1 fit: {fit_text(row['fit1'])}")
            lines.append(f"cam2 fit: {fit_text(row['fit2'])}")
            if row["cam1"] is not None and row["cam2"] is not None:
                dp, da, what = relative(row["cam1"], row["cam2"])
                pc = run["cfg"].get("perception", {})
                gmm, gdeg = float(pc.get("fuse_agree_mm", 20.0)), float(pc.get("fuse_agree_deg", 15.0))
                flag = (f" **(beyond the fuser's {gmm:g} mm / {gdeg:g} deg agreement gate, before its learned "
                        f"camera offset: not blended)**" if (dp > gmm or da > gdeg) else "")
                lines.append(f"cam2 relative to cam1: {dp:.0f} mm, {da:.0f} deg, {what}{flag}")
        elif run["dbg"] is None:
            lines.append("no perception debug log found for this run (per-camera poses not shown)")
        if poses["published"] is not None and poses["replay"] is not None:
            dp, da, what = relative(poses["published"], poses["replay"])
            lines.append(f"replay relative to published: {dp:.0f} mm, {da:.0f} deg, {what}")
        info.content = "  \n".join(lines)
        pl = run["plot"]
        img = pl["img"].copy()
        x = int(pl["x0"] + (t - cams["cam1"]["times"][0]) / max(pl["span"], 1e-6) * (pl["x1"] - pl["x0"]))
        img[pl["y0"]:pl["y1"], max(x - 1, 0):x + 1] = (220, 40, 40)
        plot.image = img

    def mark(_=None):
        state["dirty"] = True

    for g in [k_slider, tint, crop, psize, replay_dd, show_robot, *show_pts.values(), *show_pose.values()]:
        g.on_update(mark)
    run_dd.on_update(select)
    prev_b.on_click(lambda _: setattr(k_slider, "value", max(0, int(k_slider.value) - 1)))
    next_b.on_click(lambda _: setattr(k_slider, "value", min(int(k_slider.max), int(k_slider.value) + 1)))

    def next_flip(_=None) -> None:
        run = state["run"]
        dbg = run["dbg"]
        if dbg is None:
            return
        times = run["cams"]["cam1"]["times"]
        t = times[int(k_slider.value)]
        for j in np.nonzero(dbg["t"] > t + 0.05)[0]:
            a, b = dbg["cam1"][j], dbg["cam2"][j]
            if a is not None and b is not None and relative(a, b)[1] > 30:
                k_slider.value = nearest(times, dbg["t"][j])
                return
        info.content += "  \n(no later disagreement)"

    flip_b.on_click(next_flip)

    # ---- runs, policy window, camera views
    def step_run(d: int) -> None:
        keys = list(labels)
        run_dd.value = keys[(keys.index(run_dd.value) + d) % len(keys)]   # on_update loads it

    prev_run.on_click(lambda _: step_run(-1))
    next_run.on_click(lambda _: step_run(+1))

    def jump_policy(end: bool) -> None:
        run = state["run"]
        if run is None or run["policy"] is None:
            info.content += "  \n(no policy in this run)"
            return
        k_slider.value = nearest(run["cams"]["cam1"]["times"], run["policy"][1 if end else 0])

    pol_start_b.on_click(lambda _: jump_policy(False))
    pol_end_b.on_click(lambda _: jump_policy(True))

    def set_frustums() -> None:
        for c in ("cam1", "cam2"):
            if f"frustum_{c}" in handles:   # the camera being looked through would cover the view
                handles[f"frustum_{c}"].visible = show_frustums.value and state["through"] != c

    def set_view(position, look_at, up, fov=None) -> None:
        for client in server.get_clients().values():
            with client.atomic():
                if fov is not None:
                    client.camera.fov = float(fov)
                client.camera.up_direction = tuple(float(v) for v in up)
                client.camera.position = tuple(float(v) for v in position)
                client.camera.look_at = tuple(float(v) for v in look_at)

    def look_through(c: str) -> None:
        run = state["run"]
        if run is None or c not in run["cams"]:
            info.content += f"  \n(no {c} in this run)"
            return
        cam = run["cams"][c]
        T = T_world_base @ cam["T_base_cam"]      # OpenCV camera: x right, y down, z forward
        p, R = T[:3, 3], T[:3, :3]
        state["through"] = c
        set_frustums()
        set_view(p, p + 0.6 * R[:, 2], -R[:, 1], fov=2 * np.arctan(cam["H"] / 2 / cam["K"][1, 1]))

    def overview(_=None) -> None:
        state["through"] = None
        set_frustums()
        to_world = lambda q: T_world_base[:3, :3] @ np.asarray(q, float) + T_world_base[:3, 3]
        # from in front of the table, between the two cameras and higher, looking at the pad (base frame)
        set_view(to_world([0.05, -1.45, 1.15]), to_world([0.0, -0.51, 0.33]), (0.0, 0.0, 1.0), fov=np.radians(55))

    for c, b in look.items():
        b.on_click(lambda _, c=c: look_through(c))
    overview_b.on_click(overview)
    show_frustums.on_update(lambda _: set_frustums())
    server.on_client_connect(lambda client: overview() if state["through"] is None else look_through(state["through"]))
    select()
    print(f"[view_perception] http://localhost:{args.port}", flush=True)
    last = time.time()
    while True:
        now = time.time()
        run = state["run"]
        if playing.value and run is not None:
            times = run["cams"]["cam1"]["times"]
            k = int(k_slider.value)
            target = times[k] + (now - last) * speed.value
            k2 = min(int(np.searchsorted(times, target)), len(times) - 1)
            k_slider.value = 0 if k2 == k == len(times) - 1 else max(k2, k + 1)
        last = now
        if state["dirty"] and run is not None:
            state["dirty"] = False
            draw()
        time.sleep(1 / 30)


if __name__ == "__main__":
    main()
