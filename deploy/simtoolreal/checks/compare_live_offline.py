"""Side-by-side video of FoundationPose as the live node ran it and as the offline study replay ran it, per camera.

    .venv_deploy/bin/python deploy/simtoolreal/checks/compare_live_offline.py <recording.jsonl> [...] \
        --fp deploy/simtoolreal/recordings/metric6d/2026-12-23/replay [--variant live1_flip] \
        [--out deploy/simtoolreal/recordings/fp_live_vs_offline] [--from -1 --to 3 --speed 0.25]

Layout. Rows are the two cameras, columns are live (left) and offline (right). Each panel is that camera's image
with that camera's own FoundationPose estimate drawn on it (box outline and an arrow towards the eraser's +x end),
green when the pose passes its depth-fit check on that frame and red when it fails. The orange box is the policy's
goal while the policy runs.
  live     each camera's raw pose from the run's perception debug log (debug_*/poses.jsonl). The live node tracked
           both cameras one after the other, so it took a new pose only every 50 to 67 ms (about 20 Hz). Between
           updates the panel keeps the last pose, and the status line says how old it is. Its trackers were also
           coupled: the fuser restarted a failing camera from the other one, and the colour flip check and
           re-registration reset both.
  offline  the study's replay of the same node logic on one camera (pipelines/replay_robot.py, variant live1_flip:
           the live depth-fit check, re-registration and colour flip check), run offline on every camera frame
           (60 Hz) with no time limit. T_raw is the tracker's own pose, fit_ok its depth-fit result.
The strip under the grid has one row per panel, coloured per camera frame (green pass, red fail, grey no pose),
with a tick at every live update, the policy's running time shaded and a red cursor at the current time.

Inputs: the recording's jsonl and camera files, its debug_* folder next to it, and <fp>/<run>.<left|right>.<variant>.npz.
Output: <out>/<date>/<run>.mp4 (whole recording, real time) and, with --from/--to, <run>.policy_<speed>x.mp4
(that window, in seconds from the policy's first step, slowed by --speed).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import view_perception as vp   # noqa: E402  (also puts the repo root on sys.path)

OK_C, BAD_C, GOAL_C = (40, 200, 60), (235, 45, 45), (255, 150, 30)    # RGB
CAM_FILE = {"cam1": "left", "cam2": "right"}


def load_offline(fp_dir: Path, stem: str, cam: str, variant: str) -> dict | None:
    f = fp_dir / f"{stem}.{CAM_FILE[cam]}.{variant}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return {"t": np.asarray(z["t"], float), "T": np.asarray(z["T_raw"][0], float), "ok": np.asarray(z["fit_ok"][0], bool),
            "file": f.name}


def live_series(dbg: dict, cam: str) -> dict:
    """The live node's pose for one camera: one row per perception step, at the time of the frame it used."""
    tkey = "t" if cam == "cam1" else "t2"
    rows = [(r[tkey] if tkey == "t" else r.get("t2"), T, f) for r, T, f in
            zip(dbg["raw_rows"], dbg[cam], dbg["fit1" if cam == "cam1" else "fit2"]) if T is not None]
    rows = [r for r in rows if r[0] is not None]
    return {"t": np.array([r[0] for r in rows]), "T": np.array([r[1] for r in rows]),
            "ok": np.array([bool(r[2] and r[2]["ok"]) for r in rows]), "fit": [r[2] for r in rows]}


def goals_of(path: Path) -> tuple[np.ndarray, list]:
    t, g = [], []
    for line in open(path):
        if line.startswith('{"topic": "goal_pose"'):
            m = json.loads(line)["msg"]
            t.append(m["t"])
            g.append(vp.T_from(m["pos"], m["quat_wxyz"]))
    return np.array(t), g


def strip_img(W: int, t0: float, t1: float, rows: list, policy) -> dict:
    """rows: [(label, times, ok, ticks)] -> RGB strip and the time-to-x mapping."""
    import cv2
    L, R, RH, top = 240, 10, 16, 6
    H = top + len(rows) * (RH + 4) + 22
    img = np.full((H, W, 3), 255, np.uint8)
    xs = lambda t: L + (np.asarray(t) - t0) / max(t1 - t0, 1e-6) * (W - L - R)
    if policy is not None:
        xa, xb = (int(np.clip(xs(v), L, W - R)) for v in policy)
        img[top - 4:H - 18, xa:max(xb, xa + 1)] = (225, 225, 225)
    for i, (label, tt, ok, ticks) in enumerate(rows):
        y0 = top + i * (RH + 4)
        cv2.putText(img, label, (4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 50, 50), 1, cv2.LINE_AA)
        img[y0:y0 + RH, L:W - R] = (200, 200, 200)
        if len(tt):
            x = xs(tt).astype(int)
            ends = np.append(x[1:], x[-1] + 1)
            for xa, xb, o in zip(x, ends, ok):
                img[y0:y0 + RH, max(xa, L):min(max(xb, xa + 1), W - R)] = OK_C if o else BAD_C
        if ticks is not None:
            for x in xs(ticks).astype(int):
                if L <= x < W - R:
                    img[y0:y0 + 3, x] = (0, 0, 0)
    for s in range(0, int(t1 - t0) + 1, 1):
        x = int(xs(t0 + s))
        cv2.putText(img, str(s), (x - 4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1)
    return {"img": img, "xs": xs, "y0": top - 4, "y1": H - 18}


def render(run: dict, live: dict, off: dict, goals, out: str, t_from: float, t_to: float, speed: float) -> None:
    import cv2
    cams = run["cams"]
    names = [c for c in ("cam1", "cam2") if c in cams]
    W, H = cams["cam1"]["W"], cams["cam1"]["H"]
    t_all = cams["cam1"]["times"]
    sel = np.nonzero((t_all >= t_from) & (t_all <= t_to))[0]
    rows = []
    for c in names:
        rows.append((f"{c} live", live[c]["t"], live[c]["ok"], live[c]["t"]))
        rows.append((f"{c} offline", off[c]["t"] if off[c] else [], off[c]["ok"] if off[c] else [], None))
    st = strip_img(2 * W, t_all[sel[0]], t_all[sel[-1]], rows, run["policy"])
    head = 24
    out_h = len(names) * (H + head) + st["img"].shape[0]
    out_h += out_h % 2
    fps = 59.5 * speed
    proc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{2 * W}x{out_h}", "-r", f"{fps:.3f}", "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", f"{max(fps, 24):.3f}", out],
                            stdin=subprocess.PIPE)
    caps = {c: cv2.VideoCapture(str(cams[c]["video"])) for c in names}
    pos, cur = {c: -1 for c in names}, {c: None for c in names}
    bounds = run["bounds"]
    p0 = run["policy"][0] if run["policy"] else t_all[0]
    gt, gT = goals
    try:
        for k1 in sel:
            t = t_all[k1]
            frame = np.zeros((out_h, 2 * W, 3), np.uint8)
            for r, c in enumerate(names):
                k = k1 if c == "cam1" else vp.nearest(cams[c]["times"], t)
                while pos[c] < k:
                    ok, bgr = caps[c].read()
                    pos[c] += 1
                    if ok:
                        cur[c] = bgr[:, :, ::-1]
                img0 = np.ascontiguousarray(cur[c]) if cur[c] is not None else np.zeros((H, W, 3), np.uint8)
                tc = cams[c]["times"][k]
                Tcb = np.linalg.inv(cams[c]["T_base_cam"])
                goal = []
                if run["policy"] and run["policy"][0] <= t <= run["policy"][1] and len(gt):
                    goal = [(gT[max(vp.latest(gt, t), 0)], GOAL_C, "goal")]
                y = r * (H + head)
                for col, (src, name) in enumerate(((live[c], "live"), (off[c], "offline"))):
                    img = img0.copy()
                    txt = f"{c} {name}: no pose"
                    if src is not None and len(src["t"]):
                        j = vp.latest(src["t"], tc + 1e-4) if name == "live" else vp.nearest(src["t"], tc)
                        if j >= 0:
                            okj = bool(src["ok"][j])
                            vp.draw_poses(img, cams[c]["K"], Tcb, goal + [(src["T"][j], OK_C if okj else BAD_C,
                                          f"{name} FoundationPose ({'fit ok' if okj else 'fit FAIL'})")], bounds)
                            age = 1000 * (tc - src["t"][j])
                            txt = f"{c} {name}: fit {'ok  ' if okj else 'FAIL'}"
                            if name == "live":
                                f = src["fit"][j] or {}
                                txt += (f"  pose from {age:3.0f} ms ago  ({1 / max(np.median(np.diff(src['t'])), 1e-6):.0f} Hz)"
                                        f"  inlier {f.get('inlier', 0):.2f} occ {f.get('occ', 0):.2f}")
                            else:
                                txt += "  every frame (60 Hz)"
                    frame[y + head:y + head + H, col * W:(col + 1) * W] = img
                    cv2.putText(frame, txt, (col * W + 6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 235, 235), 1,
                                cv2.LINE_AA)
            cv2.line(frame, (W, 0), (W, len(names) * (H + head)), (255, 255, 255), 2)
            s = st["img"].copy()
            x = int(st["xs"](t))
            s[st["y0"]:st["y1"], max(x - 1, 0):x + 1] = (220, 30, 30)
            cv2.putText(s, f"t {t - p0:+.2f} s from policy start ({speed:g}x)", (4, s.shape[0] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)
            yS = len(names) * (H + head)
            frame[yS:yS + s.shape[0]] = s
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        for cap in caps.values():
            cap.release()


def main() -> None:
    import trimesh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recordings", nargs="+", type=Path)
    ap.add_argument("--fp", type=Path, required=True, help="folder of <run>.<left|right>.<variant>.npz (offline replay)")
    ap.add_argument("--variant", default="live1_flip")
    ap.add_argument("--out", type=Path, default=vp.REPO / "deploy/simtoolreal/recordings/fp_live_vs_offline")
    ap.add_argument("--from", dest="t_from", type=float, default=None, help="window start, s from the policy start")
    ap.add_argument("--to", dest="t_to", type=float, default=None, help="window end, s from the policy start")
    ap.add_argument("--speed", type=float, default=0.25, help="playback speed of the window video")
    a = ap.parse_args()
    for f in a.recordings:
        run = vp.load_run(f)
        dbg = vp.load_debug(run)
        if dbg is None:
            print(f"[compare] {f.name}: no debug log, skipped", flush=True)
            continue
        dbg["raw_rows"] = [json.loads(line) for line in open(dbg["dir"] / "poses.jsonl")]
        run["bounds"] = np.asarray(trimesh.load(run["mesh"], force="mesh").bounds, float)
        live = {c: live_series(dbg, c) for c in run["cams"]}
        off = {c: load_offline(a.fp, f.stem, c, a.variant) for c in run["cams"]}
        goals = goals_of(f)
        d = a.out / f.parent.name
        d.mkdir(parents=True, exist_ok=True)
        t_all = run["cams"]["cam1"]["times"]
        out = d / f"{f.stem}.mp4"
        render(run, live, off, goals, str(out), t_all[0], t_all[-1], 1.0)
        print(f"[compare] wrote {out}", flush=True)
        if a.t_from is not None and run["policy"]:
            p0 = run["policy"][0]
            out = d / f"{f.stem}.policy_{a.speed:g}x.mp4"
            render(run, live, off, goals, str(out), p0 + a.t_from, p0 + (a.t_to if a.t_to is not None else 1e9), a.speed)
            print(f"[compare] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
