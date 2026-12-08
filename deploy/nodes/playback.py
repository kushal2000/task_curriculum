"""Play back a recording (recorder.py) in viser, and export it as an mp4. Never moves the robot.

    .venv_deploy/bin/python deploy/nodes/playback.py <recording.jsonl> [viewer.port=8092]

Open the page: the scene is the live viewer's (viewer.py), at the time on the slider. "play" runs it
at the chosen speed. "export mp4": set the 3D view in the browser first; every frame is rendered by
that browser tab (viser get_render) at record.video_fps, the camera image (if recorded) is put on
its right, and the video is written next to the recording (<recording>.mp4, H.264).

The camera image comes from <recording>.camera.mp4 (record.camera=true, every camera frame), or, in
recordings made before that, from the 10 Hz JPEGs (camera_image) in the .jsonl.

Point clouds come from <recording>.cloud.npz when the JSONL stores cloud indices.

The config comes from the recording (spec, object, success tolerance as they were); command-line
overrides apply on top (e.g. viewer.port, record.video_fps).
"""

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import object_meshes, repo_path                            # noqa: E402
from deploy.utils.link import CLOUD_TOPIC, FRAME_TOPIC, decode_jpeg, from_json  # noqa: E402
from deploy.utils.spec import load_spec                              # noqa: E402
from deploy.utils.video import VideoReader, VideoWriter              # noqa: E402
from deploy.nodes.viewer import build_scene, draw, goal_text, success_tolerance   # noqa: E402


def load_recording(path: Path) -> tuple[dict, dict]:
    """(the run's config, {topic: (times (N,), messages [N])})."""
    config, topics = None, {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d["topic"] == "meta":
                config = d["msg"]["config"]
            else:
                topics.setdefault(d["topic"], []).append(from_json(d["msg"]))
    indexed_clouds = [msg for msg in topics.get(CLOUD_TOPIC, []) if "xyz" not in msg and "index" in msg]
    if indexed_clouds:
        cloud_path = path.with_suffix(".cloud.npz")
        try:
            archive = np.load(cloud_path, allow_pickle=False)
        except FileNotFoundError:
            print(f"[playback] missing {cloud_path}; indexed point clouds will be skipped", file=sys.stderr)
            for msg in indexed_clouds:
                msg["xyz"] = np.empty((0, 3), dtype=np.float32)
        else:
            with archive:
                xyz = archive["xyz"]
                cams = archive["cams"] if "cams" in archive else None
                reference = {key: archive[key] for key in
                             ("ref_xyz", "ref_moving", "ref_corners", "goal_xyz", "goal_corners")
                             if key in archive}
                for msg in indexed_clouds:
                    msg["xyz"] = xyz[msg["index"], :msg["n"]]
                    if cams is not None:
                        msg["cams"] = cams[msg["index"], :msg["n"]]
                    msg.update(reference)
    # goal_pose's taken_idx (policy.py taken_points) names rows of the cloud of its cloud_seq: that cloud
    # rides along (viewer.draw remembers it), and the last taken reference / goal (sent once a second)
    # is carried forward, so a seek shows both.
    by_seq = {int(m["seq"]): m for m in topics.get(CLOUD_TOPIC, []) if "seq" in m and len(m.get("xyz", ()))}
    ref = None
    for msg in topics.get("goal_pose", []):
        if "taken_idx" not in msg:
            continue
        if int(msg.get("cloud_seq", -1)) in by_seq:
            msg["taken_cloud"] = by_seq[int(msg["cloud_seq"])]
        if "taken_ref_xyz" in msg:
            ref = {k: msg[k] for k in ("taken_ref_xyz", "taken_ref_moving") if k in msg}
        elif ref is not None:
            msg.update(ref)
    return config, {k: (np.array([m["t"] for m in msgs]), msgs) for k, msgs in topics.items()}


def at(rec: dict, t: float) -> dict:
    """The newest message of every topic sent at or before time t (None if none yet)."""
    out = {}
    for topic, (times, msgs) in rec.items():
        i = np.searchsorted(times, t, side="right") - 1
        out[topic] = msgs[i] if i >= 0 else None
    return out


class CameraSource:
    """The camera image at time t: from <recording>.camera.mp4 if the recording has camera_frame,
    else from its camera_image JPEGs (older recordings), else none (bool(self) is False)."""

    def __init__(self, path: Path, rec: dict) -> None:
        self.video, self.jpegs = None, None
        video_path = path.with_suffix(".camera.mp4")
        if FRAME_TOPIC in rec and video_path.exists():
            times, msgs = rec[FRAME_TOPIC]
            order = np.array([m["frame"] for m in msgs])
            self.video = VideoReader(video_path, times[np.argsort(order)])
        elif "camera_image" in rec:
            self.jpegs = rec["camera_image"]

    def __bool__(self) -> bool:
        return self.video is not None or self.jpegs is not None

    def at(self, t: float) -> tuple[int | None, np.ndarray | None]:
        """(a key that changes when the image does, the RGB image); (None, None) before the first."""
        if self.video is not None:
            k = self.video.index_at(t)
            return (k, self.video.frame(k)) if k >= 0 else (None, None)
        if self.jpegs is not None:
            times, msgs = self.jpegs
            i = np.searchsorted(times, t, side="right") - 1
            return (msgs[i]["seq"], decode_jpeg(msgs[i]["jpeg"])) if i >= 0 else (None, None)
        return None, None


def export_mp4(client, server, scene, spec, rec, camera: CameraSource, t0: float, duration: float, cfg, out: Path,
               progress) -> None:
    """Render every frame in the client's browser and write the mp4."""
    import cv2

    fps, h = cfg.record.video_fps, cfg.record.video_height
    w3d = int(round(h * 4 / 3))
    width = w3d + (w3d if camera else 0)
    writer = VideoWriter(out, width, h, fps, "libx264", 20)
    n = int(duration * fps) + 1
    image, image_key = np.zeros((h, w3d, 3), np.uint8), None
    try:
        for k in range(n):
            t = t0 + k / fps
            msgs = at(rec, t)
            draw(server, scene, spec, msgs)
            server.flush()
            frame = client.get_render(height=h, width=w3d)[:, :, :3]
            if camera:
                key, img = camera.at(t)
                if key is not None and key != image_key:
                    image = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))[:, :w3d]
                    image = np.pad(image, ((0, 0), (0, w3d - image.shape[1]), (0, 0)))
                    image_key = key
                frame = np.hstack([frame, image])
            writer.write(frame)
            if k % fps == 0:
                progress(f"exporting: {k / fps:.0f} / {duration:.0f} s")
    finally:
        writer.close()
    progress(f"saved **{out}** ({n} frames)")


def main() -> None:
    import viser

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1]).resolve()
    config, rec = load_recording(path)
    cfg = OmegaConf.merge(OmegaConf.create(config), OmegaConf.from_dotlist(sys.argv[2:]))
    spec = load_spec(repo_path(cfg.spec_path))
    tolerance = success_tolerance(cfg, spec)
    camera = CameraSource(path, rec)

    t0 = min(times[0] for times, _ in rec.values())
    duration = max(times[-1] for times, _ in rec.values()) - t0
    counts = ", ".join(f"{k} {len(v[1])}" for k, v in rec.items())
    print(f"[playback] {path.name}: {duration:.1f} s; {counts}", flush=True)

    server = viser.ViserServer(host="0.0.0.0", port=cfg.viewer.port)
    scene = build_scene(server, spec, object_meshes(cfg, allow_missing=True))
    slider = server.gui.add_slider("time (s)", min=0.0, max=max(duration, 0.01), step=1.0 / cfg.record.video_fps,
                                   initial_value=0.0)
    play = server.gui.add_checkbox("play", False)
    speed = server.gui.add_dropdown("speed", ("0.25", "0.5", "1", "2", "4"), initial_value="1")
    export = server.gui.add_button("export mp4 (uses this tab's 3D view)")
    note = server.gui.add_markdown("")
    busy = threading.Lock()   # the export and the playback loop both move the scene

    @export.on_click
    def _(event) -> None:
        if not busy.acquire(blocking=False):
            return
        play.value = False
        try:
            def progress(text: str) -> None:
                note.content = text
            export_mp4(event.client, server, scene, spec, rec, camera, t0, duration, cfg, path.with_suffix(".mp4"), progress)
        finally:
            busy.release()

    print(f"[playback] http://localhost:{cfg.viewer.port}", flush=True)
    shown, camera_seq, dt = None, None, 1.0 / cfg.viewer.hz
    while True:
        t_tick = time.perf_counter()
        if play.value:
            slider.value = min(slider.value + dt * float(speed.value), slider.max)
            if slider.value >= slider.max:
                play.value = False
        if slider.value != shown and busy.acquire(blocking=False):
            try:
                shown = slider.value
                msgs = at(rec, t0 + shown)
                draw(server, scene, spec, msgs)
                key, img = camera.at(t0 + shown)
                if key is not None and key != camera_seq:
                    scene["image"].image = img
                    camera_seq = key
                scene["status"].content = f"t = {shown:.2f} s / {duration:.1f} s\n\n" + goal_text(spec, msgs, tolerance)
            finally:
                busy.release()
        time.sleep(max(0.0, dt - (time.perf_counter() - t_tick)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
