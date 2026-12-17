"""Messages between the deploy processes, over ZMQ.

Each publishing process binds its own port (config.yaml `bus`); any number of processes subscribe.
A message is one string, "<topic> <json>", and arrives as a dict; lists come back as numpy arrays.
Every message has seq (counts up from 0, the sender counts) and t (time.time(), see below).

| topic        | sender                      | port               | fields                                        |
|--------------|-----------------------------|--------------------|-----------------------------------------------|
| object_pose  | perception.py               | object_pose_port   | pos (3), quat_wxyz (4); t = camera frame time  |
| object_poses | perception.py, with a list  | object_pose_port   | names (N), pos (N, 3), quat_wxyz (N, 4): every |
|              | in object.name              |                    | tracked object, [0] = object_pose's            |
| object_points| rigid2deform/cloth_        | object_pose_port   | mode, sigma, unit (N, 3) sheet units, pos (N,3)|
|              | tracker.py (cloth)          |                    | visible (N), uv (N, 2), size_measured; t =     |
|              |                             |                    | camera frame time (sheets/cloth_points.py)     |
| camera_image | perception.py (camera)      | object_pose_port   | jpeg (base64 text), image_hz; for the viewer   |
| camera_frame | perception.py (camera)      | camera_frame_port  | every camera frame, raw RGB (binary, see        |
|              |                             |                    | send_frame); width, height; for the recorder   |
| point_cloud  | rigid2deform/cloud_         | point_cloud_port   | the policy's live cloud, binary (send_cloud):  |
|              | camera.py                   |                    | n, depth (raw | foundationstereo), t_cams;     |
|              |                             |                    | xyz (n, 3) float32 base frame; t = the oldest  |
|              |                             |                    | camera frame in it; cams (n,) uint8: bit i =   |
|              |                             |                    | cameras[i] saw the point (pc_node.py)          |
| joint_state  | robot.py                    | joint_state_port   | q (27), dq (27), tripped (None or the safety   |
|              |                             |                    | trip's reason), ready (policy mode: hand home, |
|              |                             |                    | forwarding targets); t = when measured         |
| joint_target | policy.py; robot.py in      | policy_port        | targets (27); t = when sent                    |
|              | robot.mode=openloop         |                    |                                               |
| goal_pose    | policy.py; robot.py         | policy_port        | pos (3), quat_wxyz (4), goal_index; t = sent   |
|              | (openloop: the sim's goal)  |                    | status (optional): a markdown line the viewer  |
|              |                             |                    | shows in place of its keypoint distance        |
|              |                             |                    | object_kp, goal_kp (4, 3) (optional, rigid2-  |
|              |                             |                    | deform): the observed keypoints and their goals|
| sim_object_  | robot.py (openloop)         | policy_port        | pos (3), quat_wxyz (4): where the sim rollout  |
| pose         |                             |                    | had the object at this step; t = sent          |

Poses are in the robot base frame; joints in the spec's joint order (7 arm, then 20 hand), rad.

Publisher:
    pub = open_publisher(port)
    send(pub, "joint_target", {"seq": seq, "t": time.time(), "targets": targets})

Subscriber that only needs the newest message (policy, viewer):
    sub = open_subscriber(host, port, "object_pose", latest_only=True)
    new = recv_latest(sub)          # each tick; None = nothing new since the last call
    if new is not None:
        pose = new                  # keep the last one yourself
    if pose is None or age(pose) > max_age_s: ...   # lost

Subscriber that needs every message (recorder):
    sub = open_subscriber(host, port, "object_pose", latest_only=False)
    msg = recv_wait(sub, timeout_s=1.0)   # None on timeout

One subscriber socket per topic: latest_only keeps one message per socket, whatever its topic.
Needs only numpy + pyzmq, so it also runs in the FoundationPose environment.
"""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zmq

NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"   # deploy/nodes: the shared nodes

# every topic -> its publisher's port key in config.yaml `bus`
TOPIC_PORTS = {"joint_state": "joint_state_port", "joint_target": "policy_port", "goal_pose": "policy_port",
               "sim_object_pose": "policy_port", "object_pose": "object_pose_port",
               "object_poses": "object_pose_port", "object_points": "object_pose_port",
               "camera_image": "object_pose_port"}
# camera_frame and point_cloud are not in TOPIC_PORTS: they are binary (send_frame / recv_frame,
# send_cloud / recv_cloud), not "<topic> <json>". A config without point_cloud_port has no cloud.
FRAME_TOPIC, FRAME_PORT = "camera_frame", "camera_frame_port"
CLOUD_TOPIC, CLOUD_PORT = "point_cloud", "point_cloud_port"
DEPTH_TOPIC, DEPTH_PORT = "camera_depth", "camera_depth_port"


class _DropWhenGone:
    """sys.stdout / sys.stderr that drop what they cannot write. Once the terminal is closed, a print
    raises OSError (EIO); in a node stopping, that skipped the rest of its cleanup (the recorder's mp4
    and npz are written after its "saved" line). Every process that imports this module gets it."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        try:
            return self._stream.write(text)
        except OSError:
            return len(text)

    def flush(self):
        try:
            self._stream.flush()
        except OSError:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is not None and not isinstance(getattr(sys, _name), _DropWhenGone):
        setattr(sys, _name, _DropWhenGone(getattr(sys, _name)))


def open_publisher(port: int) -> zmq.Socket:
    """Start publishing on tcp://*:port."""
    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.bind(f"tcp://*:{port}")
    return sock


def send(sock: zmq.Socket, topic: str, msg: dict) -> None:
    """Send one message. Never waits: with no subscriber it is dropped."""
    sock.send_string(f"{topic} {json.dumps(msg, default=_to_json)}")


def send_object_poses(sock: zmq.Socket, seq: int, t: float, names: list[str], pos: np.ndarray,
                      quat: np.ndarray) -> None:
    """object_pose (the first object's), and with more than one object object_poses (all).
    pos (N, 3), quat (N, 4) wxyz, in names' order."""
    send(sock, "object_pose", {"seq": seq, "t": t, "pos": pos[0], "quat_wxyz": quat[0]})
    if len(names) > 1:
        send(sock, "object_poses", {"seq": seq, "t": t, "names": names, "pos": pos, "quat_wxyz": quat})


def send_frame(sock: zmq.Socket, seq: int, t: float, rgb: np.ndarray) -> None:
    """One camera frame, raw: [b"camera_frame ", json {seq, t, width, height}, the RGB bytes]. Never waits."""
    h, w = rgb.shape[:2]
    header = json.dumps({"seq": seq, "t": t, "width": w, "height": h}).encode()
    sock.send_multipart([f"{FRAME_TOPIC} ".encode(), header, np.ascontiguousarray(rgb, np.uint8)], copy=False)


def send_depth(sock: zmq.Socket, seq: int, t: float, depth_m: np.ndarray, K: np.ndarray) -> None:
    """One depth frame: [b"camera_depth ", json {seq, t, width, height, K (3x3, row-major)}, uint16 mm, 0 = no
    return]. Never waits."""
    h, w = depth_m.shape[:2]
    mm = np.clip(np.nan_to_num(depth_m, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
    header = json.dumps({"seq": seq, "t": t, "width": w, "height": h, "K": np.asarray(K, float).ravel().tolist()}).encode()
    sock.send_multipart([f"{DEPTH_TOPIC} ".encode(), header, np.ascontiguousarray(mm)], copy=False)


def recv_depth_latest(sock: zmq.Socket) -> tuple[dict, np.ndarray] | None:
    """The newest queued depth frame without waiting: (header, depth (H, W) float32 m, 0 = no return), or None.
    Subscribe with open_subscriber(host, port, DEPTH_TOPIC, latest_only=False) (CONFLATE drops multipart parts)."""
    out = None
    while True:
        try:
            _, header, data = sock.recv_multipart(zmq.NOBLOCK)
        except zmq.Again:
            return out
        header = json.loads(header)
        out = header, np.frombuffer(data, np.uint16).reshape(header["height"], header["width"]).astype(np.float32) / 1000.0


def recv_frame(sock: zmq.Socket) -> tuple[dict, np.ndarray] | None:
    """The next queued camera frame without waiting: (header, rgb (H, W, 3) uint8), or None.
    Subscribe with open_subscriber(host, port, FRAME_TOPIC, latest_only=False)."""
    try:
        _, header, data = sock.recv_multipart(zmq.NOBLOCK)
    except zmq.Again:
        return None
    header = json.loads(header)
    return header, np.frombuffer(data, np.uint8).reshape(header["height"], header["width"], 3)


def send_cloud(sock: zmq.Socket, seq: int, t: float, xyz: np.ndarray, cams: np.ndarray | None = None,
               **fields) -> None:
    """A point cloud: [b"point_cloud ", json {seq, t, n, **fields}, xyz (n, 3) float32 bytes(, cams (n,)
    uint8 bytes)]. cams: which cameras each point came from, bit i = the header's cameras[i] (1 the first
    only, 2 the second only, 3 both: their points fell in one voxel). Never waits."""
    xyz = np.ascontiguousarray(xyz, np.float32).reshape(-1, 3)
    header = json.dumps({"seq": seq, "t": t, "n": len(xyz), **fields}, default=_to_json).encode()
    parts = [f"{CLOUD_TOPIC} ".encode(), header, xyz]
    if cams is not None:
        cams = np.ascontiguousarray(cams, np.uint8).reshape(-1)
        assert len(cams) == len(xyz), (len(cams), len(xyz))
        parts.append(cams)
    sock.send_multipart(parts, copy=False)


def recv_cloud(sock: zmq.Socket, newest: bool = False) -> dict | None:
    """The next queued point cloud without waiting, as a dict (the header's fields + "xyz" (n, 3)
    float32, + "cams" (n,) uint8 if it was sent: send_cloud), or None. newest=True: drop all but the newest queued one (the policy, the viewer).
    Subscribe with open_subscriber(host, port, CLOUD_TOPIC, latest_only=False): ZMQ's CONFLATE cannot
    keep a multipart message, so latest_only does not work here."""
    got = None
    while True:
        try:
            got_now = sock.recv_multipart(zmq.NOBLOCK)
        except zmq.Again:
            break
        got = got_now[1:]
        if not newest:
            break
    if got is None:
        return None
    msg = json.loads(got[0])
    msg["xyz"] = np.frombuffer(got[1], np.float32).reshape(-1, 3)
    if len(got) > 2:
        msg["cams"] = np.frombuffer(got[2], np.uint8)
    return msg


def open_subscriber(host: str, port: int, topic: str, latest_only: bool = True) -> zmq.Socket:
    """Connect to tcp://host:port and receive `topic` only.
    latest_only=True keeps only the newest message (older ones are dropped); False queues them all."""
    sock = zmq.Context.instance().socket(zmq.SUB)
    if latest_only:
        sock.setsockopt(zmq.CONFLATE, 1)   # must be set before connect
    sock.setsockopt(zmq.RECONNECT_IVL, 10)  # ms; retry fast while the publisher is not up yet (default 100)
    sock.setsockopt_string(zmq.SUBSCRIBE, topic + " ")
    sock.connect(f"tcp://{host}:{port}")
    return sock


def recv_latest(sock: zmq.Socket) -> dict | None:
    """The newest message that arrived since the last call, without waiting. None if nothing new."""
    try:
        return _parse(sock.recv_string(zmq.NOBLOCK))
    except zmq.Again:
        return None


def recv_wait(sock: zmq.Socket, timeout_s: float = 1.0) -> dict | None:
    """The next message, waiting up to timeout_s. None on timeout."""
    if sock.poll(int(timeout_s * 1000)) == 0:
        return None
    return _parse(sock.recv_string())


def age(msg: dict) -> float:
    """Seconds since the message's t."""
    return time.time() - msg["t"]


def start_node(script: str | Path, *overrides: str) -> subprocess.Popen:
    """Start another node: a shared one by name ("viewer.py", in deploy/nodes/) or any script by path
    (a task's policy.py), with this process's command-line overrides (so both read the same config),
    then `overrides` (these win; a task's run.py adds config=<its config>). Its own session: a Ctrl-C
    in the terminal reaches only this process, which ends the child with stop_node. If this process
    dies without doing so (kill -9, a crash), the child gets SIGINT, as Ctrl-C: no node outlives it."""
    path = Path(script) if Path(script).is_absolute() else NODES_DIR / script
    return subprocess.Popen([sys.executable, str(path), *sys.argv[1:], *overrides], start_new_session=True,
                            preexec_fn=_sigint_when_parent_dies)


_PR_SET_PDEATHSIG = 1
_libc = None


def _sigint_when_parent_dies() -> None:
    """In the child, before exec: Linux sends it SIGINT when the process that started it ends. And SIGINT
    acts (KeyboardInterrupt) even if the parent ignores it, as a shell's background job does: stop_node
    and this both stop a node with it."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if _libc is not None:
        _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGINT)


if sys.platform == "linux":
    import ctypes
    _libc = ctypes.CDLL(None, use_errno=True)       # loaded here: the child only calls it


def stop_node(proc: subprocess.Popen | None, sig=signal.SIGINT, timeout_s: float = 10.0) -> None:
    """End a node started by start_node: sig (SIGINT = as Ctrl-C, so it cleans up), then kill."""
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(sig)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> str:
    """camera_image's "jpeg": RGB image -> JPEG as base64 text. 640 x 480 at quality 80: ~40 kB. Needs cv2."""
    import base64
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_jpeg(text: str) -> np.ndarray:
    """camera_image's "jpeg" -> RGB image. Needs cv2."""
    import base64
    import cv2
    bgr = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_COLOR)
    return bgr[:, :, ::-1]


def _to_json(v):
    """json.dumps fallback for numpy values."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(f"cannot send {type(v)}")


def _parse(s: str) -> dict:
    """"<topic> <json>" -> dict, lists as numpy arrays."""
    _, body = s.split(" ", 1)
    return from_json(json.loads(body))


def from_json(d: dict) -> dict:
    """A message as json.loads gives it -> lists as numpy arrays (as received over the bus)."""
    return {k: np.array(v) if isinstance(v, list) else v for k, v in d.items()}
