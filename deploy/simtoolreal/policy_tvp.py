"""The TinyVP eraser student (tvp_fold/src/distill_play.py --goals fixed) in the SimToolReal MuJoCo deploy sim:
policy.py's loop with the student in place of the keypoint LSTM (copied into deploy/simtoolreal/ of a khai/dev
worktree; started by run_tvp.py next to it).

Task, as training's playenv.place_goals(fixed=True): the eraser lies flat on the table's left half; goal 1 lifts it
PLACE_LIFT above FIXED_LIFT_XY, goal 2 sets it at FIXED_PLACE_XY, PLACE_H above the table, both at heading 0 (env
frame). Goal heights are taken from this sim's table top (the measured pad, base z 0.327), not training's 0.28: the
env frame here is the deploy one (base + (0, 0.8, 0)), where the eraser also sits 4.7 cm higher than in training.

Inputs per step, as in training:
  - 118 proprio (playenv.student_prop on deploy's build_keypoints_obs; the object fields cancel: goal keypoints
    relative to the palm, plus the eraser's object_scales), centred with the checkpoint's prop_mean / prop_std;
  - the 64 x 48 depth crop (the checkpoint's crop) of the eraser box alone, ray cast here from the real left D415
    pose (training placed its camera so that its pose relative to the table is this one), at the sim's eraser pose
    (TVP_POSE=sim, default: sim_state "object", no perception node) or perception's object_pose
    (TVP_POSE=object_pose: FoundationPose on the real robot, or perception.py perception.source=sim to test the
    same path in the sim; both give the mesh frame's pose in the robot base frame). The goal test uses the same pose.
Output: 27 actions -> action_to_targets (the deploy filter), 60 Hz. History and memory cleared at the start.

Frames. Training's eraser box: x long, y 5 cm, z thin (up when it lies flat), origin at its centre. The deploy mesh
(flat_eraser.obj): x long, y thin, z 5 cm, origin off centre. Training frame = mesh frame turned +90 deg about x, at
the mesh's bounding-box centre. Success: training's keypoint test (spec fixed_size keypoints, tolerance 1 cm x
keypoint_scale, 10 steps near in total), taking the smallest distance over the box's 4 symmetric poses (the image
cannot tell them apart).

After goal 2: scripted release (training has none): hand targets ramp to home (open) over RELEASE_S, the arm holds;
after SETTLE_S more the eraser counts as placed if it is within PLACED_XY_M of FIXED_PLACE_XY and resting on the
table. Then the node waits for Reset scene (sim_batch-style end).

Env: TVP_CKPT (student .pth, or "teacher": the nov8 LSTM of policy.checkpoint on the true pose in training's frame
and scales, with TVP_STUDENT_FOR_CAM a student .pth for the image dump), TVP_INT8=1 (fake-quant, calib.pt next to it), TVP_NOISE (m) / TVP_DROP (share) image
noise, TVP_SRC (tvp_fold/src), TVP_TINYVP (tinyvp src), TVP_PYLIB / TVP_PYLIB_RLG (gymnasium, and gym + tensorboard for
the teacher's rl_games, if the deploy venv lacks them), TVP_DUMP (npz of every 10th image), TVP_POSE (sim | object_pose),
TVP_TABLE_TOP (table top, base z [m]; default robot.sim.table.table_top_z, the measured pad), TVP_IMAGE (sim: the image is
rendered here, the eraser alone or, for a --scene_depth student, the whole scene from the sim's model | real: the D415's
depth from perception.py perception.depth_stream=true, resampled to the crop, table and floor removed).

Real robot (TVP_POSE=object_pose; perception.py with FoundationPose running on the robot PC):
    TVP_POSE=object_pose TVP_CKPT=<student.pth> python deploy/simtoolreal/run_tvp.py robot.arm=<arm sn> robot.hand=<hand sn>
    TVP_POSE=object_pose TVP_CKPT=teacher TVP_STUDENT_FOR_CAM=<student.pth> python deploy/simtoolreal/run_tvp.py ...
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, os.environ.get("TVP_SRC", "/data/pulkitag/users/khain/tvp_fold/src"))
sys.path.insert(0, os.environ.get("TVP_TINYVP", "/data/pulkitag/users/khain/tvp_fold/tinyvp_v2/src"))
sys.path.insert(0, os.environ.get("TVP_PYLIB", "/data/pulkitag/users/khain/tvp_fold/pylib"))   # gymnasium (tinyvp.envs imports it), not in .venv_deploy
import torch  # noqa: E402

from deploy.simtoolreal.goals import object_corners  # noqa: E402
from deploy.utils.config import load_config, object_names, repo_path  # noqa: E402
from deploy.utils.link import age, open_publisher, open_subscriber, recv_latest, send  # noqa: E402
from deploy.utils.observation import build_keypoints_obs, keypoint_distance  # noqa: E402
from deploy.utils.policy_net import OBJECT_LOST_BELOW_TABLE, action_to_targets, wait_step  # noqa: E402
from deploy.utils.quat import quat_apply, quat_conj, quat_mul  # noqa: E402
from deploy.utils.robot_model import load_robot_model  # noqa: E402
from deploy.utils.spec import base_to_env, env_to_base, load_spec  # noqa: E402

import student as S  # noqa: E402

# playenv.py's fixed-goal task and the real eraser (training: --eraser_size 0.125,0.05,0.028)
FIXED_LIFT_XY = np.array([float(v) for v in os.environ.get("FIXED_LIFT_XY", "0.12,0.29").split(",")])
FIXED_PLACE_XY = np.array([float(v) for v in os.environ.get("FIXED_PLACE_XY", "-0.12,0.29").split(",")])
PLACE_LIFT, PLACE_H = 0.10, float(os.environ.get("PLACE_H", "0.01"))
ERASER_SIZE = np.array([0.125, 0.05, 0.028])
# playenv.T_BASE_CAM: the left D415 (deploy/calibration/extrinsics/left_camera_nov7.json), OpenCV optical frame
T_BASE_CAM = np.array([[0.4514287621762112, 0.5615577418796537, -0.6934442841462327, 0.6446204195950712],
                       [0.8921574404875244, -0.2698153059847271, 0.362291046037738, -0.9630737024710286],
                       [0.01634546000589442, -0.7822100761249461, -0.6228003072781849, 0.8563988285459907]])
Q_MESH_TRAIN = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])   # +90 deg about the mesh's x
BOX_SYM = [np.array(q, float) for q in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])]
RELEASE_S, SETTLE_S, PLACED_XY_M = 0.5, 1.5, 0.03
# box faces from 8 corners in itertools.product((-1, 1), repeat=3) order (playenv._QUADS)
_QUADS = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
_TRI = np.array([t for a, b, c, d in _QUADS for t in ((a, b, c), (a, c, d))])


class Camera:
    """plate_depth.StudentCamera's pinhole crop and encoding in numpy (one env, CPU)."""

    def __init__(self, crop: dict, cam, rot, noise: float, drop: float, seed: int = 0):
        self.c = crop
        self.o, self.r = np.asarray(cam, float), np.asarray(rot, float)
        u, v = np.meshgrid(np.arange(crop["w"]) + 0.5, np.arange(crop["h"]) + 0.5)
        dc = np.stack([(u - crop["cx"]) / crop["f"], (v - crop["cy"]) / crop["f"], np.ones_like(u)], -1)
        self.d = dc.reshape(-1, 3) @ self.r.T              # rays, t = camera depth
        self.noise, self.drop = noise, drop
        self.rng = np.random.default_rng(seed)

    def depth(self, tris: np.ndarray) -> np.ndarray:
        best = np.full(len(self.d), np.inf)
        for a, b, c in tris:
            e1, e2 = b - a, c - a
            p = np.cross(self.d, e2)
            det = p @ e1
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = self.o - a
            bu = (p @ s) * inv
            q = np.cross(s, e1)
            bv = (self.d @ q) * inv
            t = (q @ e2) * inv
            hit = ok & (bu >= 0) & (bu <= 1) & (bv >= 0) & (bu + bv <= 1) & (t > 0.05)
            best = np.where(hit & (t < best), t, best)
        return best.reshape(self.c["h"], self.c["w"])

    def image(self, tris: np.ndarray) -> np.ndarray:
        z = self.depth(tris)
        hit = np.isfinite(z)
        if self.noise > 0:
            z = np.where(hit, z + self.rng.normal(0.0, self.noise, z.shape), z)
        if self.drop > 0:
            hit &= self.rng.random(z.shape) >= self.drop
        val = np.clip((self.c["z_far"] - np.where(hit, z, 0.0)) / (self.c["z_far"] - self.c["z_near"]), 0.0, 1.0)
        return np.round(np.where(hit, val, 0.0) * 255.0).astype(np.uint8)


ABOVE_TABLE_M = 0.008   # playenv.ABOVE_TABLE_M


def pixel_heights(z: np.ndarray, crop: dict, cam, rot) -> np.ndarray:
    """playenv.pixel_heights: (H, W) camera-z depth -> base-frame height of each pixel's point."""
    v, u = np.meshgrid(np.arange(crop["h"]) + 0.5, np.arange(crop["w"]) + 0.5, indexing="ij")
    ray_z = rot[2, 0] * (u - crop["cx"]) / crop["f"] + rot[2, 1] * (v - crop["cy"]) / crop["f"] + rot[2, 2]
    return cam[2] + z * ray_z


class SceneCamera:
    """The whole scene's depth (arm, hand, table, eraser: distill_play --scene_depth) from the deploy sim: the sim's own
    MjModel (robot_sim.build_world), posed from sim_state's qpos, rendered offscreen at the crop's pinhole (the D415
    pose; principal point off centre through the GL frustum), encoded as Camera.image."""

    def __init__(self, cfg, crop: dict, cam, rot):
        import mujoco
        from deploy.sim.robot_sim import build_world
        self.mj = mujoco
        self.m, _ = build_world(cfg.robot.sim, cfg.robot.sim.table)
        self.d = mujoco.MjData(self.m)
        self.c, self.o, self.r = crop, np.asarray(cam, float), np.asarray(rot, float)
        self.table_top = float(os.environ.get("TVP_TABLE_TOP", cfg.robot.sim.table.table_top_z))
        self.ren = mujoco.Renderer(self.m, int(crop["h"]), int(crop["w"]))
        self.ren.enable_depth_rendering()

    def depth(self, qpos) -> np.ndarray:
        mj, c = self.mj, self.c
        self.d.qpos[:] = np.asarray(qpos, float)[: self.m.nq]
        mj.mj_kinematics(self.m, self.d)
        mj.mj_camlight(self.m, self.d)
        self.ren.update_scene(self.d)
        for g in self.ren.scene.camera:           # both eyes (mono rendering uses the average)
            near = float(g.frustum_near)
            left, right = -c["cx"] / c["f"] * near, (c["w"] - c["cx"]) / c["f"] * near
            g.pos[:] = self.o
            g.forward[:] = self.r[:, 2]
            g.up[:] = -self.r[:, 1]
            g.frustum_center = 0.5 * (left + right)
            g.frustum_width = 0.5 * (right - left)
            g.frustum_top = c["cy"] / c["f"] * near
            g.frustum_bottom = -(c["h"] - c["cy"]) / c["f"] * near
            g.orthographic = 0
        return self.ren.render().astype(float)

    def image(self, qpos) -> np.ndarray:
        return encode_depth(self.depth(qpos), self.c, self.o, self.r, self.table_top)


def encode_depth(z: np.ndarray, crop: dict, cam, rot, table_top: float) -> np.ndarray:
    """(H, W) camera-z depth [m] (0 / nan / inf = no return) -> the student's uint8 image: the scene above the table
    (ABOVE_TABLE_M), value (z_far - z) / (z_far - z_near) clipped to [0, 1], 0 = nothing (playenv.scene_depth_image)."""
    hit = np.isfinite(z) & (z > 0) & (z < 5.0)
    zz = np.where(hit, z, 0.0)
    hit &= pixel_heights(zz, crop, cam, rot) > table_top + ABOVE_TABLE_M
    val = np.clip((crop["z_far"] - zz) / (crop["z_far"] - crop["z_near"]), 0.0, 1.0)
    return np.round(np.where(hit, val, 0.0) * 255.0).astype(np.uint8)


class CropResampler:
    """A full depth image (the D415's, aligned to color, intrinsics K) -> the crop's (H, W) depth: each crop pixel is
    the median of the valid camera pixels under it (a k x k block, k = the camera's pixels per crop pixel)."""

    def __init__(self, K: np.ndarray, size_wh, crop: dict):
        W, H = size_wh
        c = crop
        v, u = np.meshgrid(np.arange(c["h"]) + 0.5, np.arange(c["w"]) + 0.5, indexing="ij")
        px = K[0, 0] * (u - c["cx"]) / c["f"] + K[0, 2]
        py = K[1, 1] * (v - c["cy"]) / c["f"] + K[1, 2]
        k = max(1, int(round(K[0, 0] / c["f"])))
        off = np.arange(k) - (k - 1) / 2.0
        xs = np.clip(np.round(px[..., None, None] + off[None, None, None, :] - 0.5), 0, W - 1).astype(int)
        ys = np.clip(np.round(py[..., None, None] + off[None, None, :, None] - 0.5), 0, H - 1).astype(int)
        self.flat = (ys * W + xs).reshape(c["h"], c["w"], -1)
        self.k = k

    def __call__(self, depth: np.ndarray) -> np.ndarray:
        g = depth.reshape(-1)[self.flat].astype(float)
        g[~(np.isfinite(g) & (g > 0))] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nan_to_num(np.nanmedian(g, axis=-1), nan=0.0)


class RealDepth:
    """The D415's depth from perception.py (perception.depth_stream: camera_depth) as the student's image."""

    def __init__(self, cfg, crop: dict, cam, rot, table_top: float):
        from deploy.utils.link import DEPTH_TOPIC
        self.sub = open_subscriber(cfg.bus.host, int(cfg.bus.camera_depth_port), DEPTH_TOPIC, latest_only=False)
        self.crop, self.cam, self.rot, self.table_top = crop, np.asarray(cam, float), np.asarray(rot, float), table_top
        self.res, self.hdr, self.depth = None, None, None

    def poll(self) -> bool:
        from deploy.utils.link import recv_depth_latest
        got = recv_depth_latest(self.sub)
        if got is not None:
            self.hdr, self.depth = got
            if self.res is None:
                self.res = CropResampler(np.asarray(self.hdr["K"], float).reshape(3, 3),
                                         (self.hdr["width"], self.hdr["height"]), self.crop)
        return self.depth is not None

    def image(self) -> np.ndarray:
        return encode_depth(self.res(self.depth), self.crop, self.cam, self.rot, self.table_top)


def student_prop(obs: np.ndarray, obj_rot: bool = False) -> np.ndarray:
    """playenv.student_prop: (134,) -> (118,); obj_rot (distill_play --obj_rot): + the eraser's true quaternion (122)."""
    return np.concatenate([obs[0:88], obs[92:107], obs[107:119] - obs[119:131], obs[131:134]]
                          + ([obs[88:92]] if obj_rot else []))


def main() -> None:
    torch.set_num_threads(1)
    cfg = load_config(path=HERE / "config.yaml")
    if os.environ.get("TVP_REPLAY") and cfg.robot.arm != "sim":
        raise SystemExit("[policy_tvp] TVP_REPLAY is sim only (robot.arm=sim): it sends recorded targets with no feedback")
    pub = open_publisher(cfg.bus.policy_port)
    spec = load_spec(repo_path(cfg.spec_path))
    model = load_robot_model(spec)
    teacher = None
    if os.environ["TVP_CKPT"] == "teacher":   # the nov8 keypoint LSTM on the true pose (training frame and scales)
        from deploy.utils.policy_net import load_policy_net
        # the deploy venv has no rl_games: the repo's vendored copy, gym / tensorboard from a private target dir
        sys.path[:0] = [str(HERE.parents[1] / "rl_games"), os.environ.get("TVP_PYLIB_RLG", "/data/pulkitag/users/khain/tvp_fold/pylib_rlg")]
        teacher = load_policy_net(cfg, num_actions=len(spec["joint_names"]), kinds=("keypoints",))
        teacher.warm_up()
        os.environ["TVP_CKPT"] = os.environ["TVP_STUDENT_FOR_CAM"]   # the student's crop and camera, for the dump
    ck = torch.load(os.environ["TVP_CKPT"], map_location="cpu", weights_only=False)
    net = S.build(ck["cfg"]).eval()
    net.load_state_dict(ck["state_dict"])
    if os.environ.get("TVP_INT8") == "1":
        from eval_tvp import quantized
        net = quantized(net, str(Path(os.environ["TVP_CKPT"]).parent / "calib.pt"), "cpu")
    stepper = S.Stepper(net, 1, "cpu")
    if int(ck.get("hist", 1)) != 1:
        raise SystemExit("[policy_tvp] proprio history > 1 not wired here")
    mu = np.asarray(ck["prop_mean"], np.float32) if ck.get("center") else None
    sd = np.asarray(ck["prop_std"], np.float32) if ck.get("center") else None
    nz, dp = float(os.environ.get("TVP_NOISE", 0)), float(os.environ.get("TVP_DROP", 0))
    cam = Camera(ck["crop"], T_BASE_CAM[:, 3], T_BASE_CAM[:, :3], nz, dp)
    image_src = os.environ.get("TVP_IMAGE", "sim")   # sim: rendered here | real: the D415's depth (perception.depth_stream)
    if image_src == "real" and not ck.get("scene_depth"):
        raise SystemExit("[policy_tvp] TVP_IMAGE=real needs a --scene_depth student (the others see the eraser alone)")
    scene_cam = (SceneCamera(cfg, ck["crop"], T_BASE_CAM[:, 3], T_BASE_CAM[:, :3])
                 if ck.get("scene_depth") and image_src == "sim" else None)
    real_cam = (RealDepth(cfg, ck["crop"], T_BASE_CAM[:, 3], T_BASE_CAM[:, :3],
                          float(os.environ.get("TVP_TABLE_TOP", cfg.robot.sim.table.table_top_z)))
                if image_src == "real" else None)
    scene_check = [] if scene_cam is not None else None
    sub_full = (open_subscriber(cfg.bus.host, int(cfg.robot.sim.state_port), "sim_state")
                if scene_cam is not None else None)   # the sim's every joint, for the scene render
    sim_full = None

    # the eraser: the sim's box of the mesh's bounds (robot_sim._add_object), its centre and the training frame
    obj_cfg = cfg.objects[object_names(cfg)[0]]
    mc = object_corners(repo_path(obj_cfg.mesh))          # (8, 3) in product order, mesh frame
    centre_mesh = 0.5 * (mc.min(0) + mc.max(0))
    scales = ERASER_SIZE / spec["object_base_size"]       # training's object_scales for the real eraser

    table_top = float(os.environ.get("TVP_TABLE_TOP", cfg.robot.sim.table.table_top_z))   # base z = env z (no z offset)
    half_h = 0.5 * ERASER_SIZE[2]
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    goals = [(np.array([*FIXED_LIFT_XY, table_top + half_h + PLACE_LIFT]), ident),
             (np.array([*FIXED_PLACE_XY, table_top + half_h + PLACE_H]), ident)]
    tol = (cfg.goals.success_tolerance or spec["success_tolerance_final"]) * spec["keypoint_scale"]
    timeout_steps = cfg.goals.timeout_steps or spec["episode_length_steps"]
    dt = spec["policy_dt"]
    hand_home = np.asarray(spec["default_q"], float)[spec["num_arm_joints"]:]

    bus = cfg.bus
    sub_state = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
    pose_src = os.environ.get("TVP_POSE", "sim")
    if pose_src == "sim":
        sub_sim = open_subscriber(bus.host, int(cfg.robot.sim.state_port), "sim_state")
    elif pose_src == "object_pose":
        sub_sim = open_subscriber(bus.host, bus.object_pose_port, "object_pose")
    else:
        raise SystemExit(f"[policy_tvp] TVP_POSE={pose_src}: sim | object_pose")

    def object_of(msg):
        """[x, y, z, qw, qx, qy, qz] of the eraser mesh in the base frame from the pose message, or None."""
        if msg is None:
            return None
        if pose_src == "sim":
            return msg.get("object")
        return [*msg["pos"], *msg["quat_wxyz"]]
    print(f"[policy_tvp] student {os.environ['TVP_CKPT']} (int8 {os.environ.get('TVP_INT8') == '1'}, "
          f"memory {net.mem}{' GRU' if getattr(net, 'gru', None) is not None else ' fed back'}), image noise {nz} m, "
          f"drop {dp}; eraser pose from {pose_src}; table top {table_top:.3f} m; "
          f"goals (env) {[g[0].round(3).tolist() for g in goals]}", flush=True)

    state = sim = None
    t_end = time.time() + 60.0
    while state is None or object_of(sim) is None or (real_cam is not None and not real_cam.poll()):
        if time.time() > t_end:
            raise SystemExit(f"[policy_tvp] no ready joint_state / {pose_src} with the eraser"
                             + (" / camera_depth" if real_cam is not None else "") + " after 60 s")
        new = recv_latest(sub_state)
        if new is not None and new.get("ready"):
            state = new
        sim = recv_latest(sub_sim) or sim
        time.sleep(0.01)

    def eraser_env(sim_msg):
        """(centre pos, training-frame quat, 12 world triangles in the base frame) of the eraser."""
        o = np.asarray(object_of(sim_msg), float)
        p_b, q_b = o[:3], o[3:] / np.linalg.norm(o[3:])
        corners_b = p_b + quat_apply(np.broadcast_to(q_b, (8, 4)), mc)
        centre_b = p_b + quat_apply(q_b, centre_mesh)
        pos_e, q_e = base_to_env(spec, centre_b, quat_mul(q_b, Q_MESH_TRAIN))
        return pos_e, q_e, corners_b[_TRI]

    def dist(pos, quat, gp, gq):
        return min(keypoint_distance(spec, pos, quat_mul(quat, s), gp, gq) for s in BOX_SYM)

    # one episode
    pos0, q0, _ = eraser_env(sim)
    print(f"[policy_tvp] eraser start (env, centre) {pos0.round(3).tolist()}", flush=True)
    prev = state["q"].copy()
    goal_i = near = on_goal = 0
    result, step, t_inf, best = None, 0, [], [np.inf, np.inf]
    gap, gap_arm = [], []
    dump = [] if os.environ.get("TVP_DUMP") else None
    trace = {k: [] for k in ("pos", "quat", "palm", "tips", "q", "dq", "x", "a", "a_other", "d", "goal")} \
        if os.environ.get("TVP_TRACE") else None
    student_drives = os.environ.get("TVP_DRIVER") == "student"
    # DAgger collection (needs the teacher): the student's inputs, its memory before the step and the teacher's label;
    # TVP_BETA: per 16-step block the teacher drives with this probability (else the student)
    dag = {k: [] for k in ("img", "x", "mem", "label", "teacher_drove", "rot", "pos")} if os.environ.get("TVP_DAGGER") else None
    beta = float(os.environ.get("TVP_BETA", 0.0))
    rng_b = np.random.default_rng(int(os.environ.get("TVP_SEED", 0)))
    teacher_block = False
    # robot.py checks every target against the last one it sent (robot.max_target_step_*_deg) and, before the first,
    # against the pose it read when it became ready, which the hand may have drifted from since. First send the pose
    # measured now (that becomes robot.py's reference), then keep every step inside 0.9 x the limits; a clamped step is
    # counted (training's pipeline stays inside them: <= 0.1 x a hand joint's range from a matching reference).
    rc = cfg.robot
    step_lim = 0.9 * np.radians(np.r_[np.full(spec["num_arm_joints"], rc.max_target_step_arm_deg),
                                      np.full(len(prev) - spec["num_arm_joints"], rc.max_target_step_hand_deg)])
    n_clamped = 0
    replay = None
    if os.environ.get("TVP_REPLAY"):   # open loop: send the targets a recorded trace sent (its x's prev targets), in order
        _r = np.load(os.environ["TVP_REPLAY"])
        replay = (mu[54:81] + sd[54:81] * _r["x"][1:, 54:81]).astype(np.float64)
        print(f"[policy_tvp] replaying {len(replay)} recorded targets from {os.environ['TVP_REPLAY']}", flush=True)
    send(pub, "joint_target", {"seq": -1, "t": time.time(), "targets": prev})
    time.sleep(dt)
    t_next = time.perf_counter()
    try:
        while result is None:
            state = recv_latest(sub_state) or state
            sim = recv_latest(sub_sim) or sim
            if sub_full is not None:
                sim_full = recv_latest(sub_full) or sim_full
                while sim_full is None:
                    time.sleep(0.005)
                    sim_full = recv_latest(sub_full)
            if state.get("tripped"):
                result = f"robot safety trip: {state['tripped']}"
                break
            if age(state) > cfg.policy.joint_state_max_age_s:
                result = f"joint_state {1000 * age(state):.0f} ms old"
                break
            if real_cam is not None:
                real_cam.poll()
                if age(real_cam.hdr) > cfg.perception.max_age_s:
                    result = f"camera_depth {1000 * age(real_cam.hdr):.0f} ms old"
                    break
            if pose_src == "object_pose" and age(sim) > cfg.perception.max_age_s:
                result = f"object_pose {1000 * age(sim):.0f} ms old (tracking lost?)"
                break
            pos, quat, tris = eraser_env(sim)
            gp, gq = goals[goal_i]
            d = np.inf
            if step > 0:
                d = dist(pos, quat, gp, gq)
                best[goal_i] = min(best[goal_i], d)
                near += d <= tol
                on_goal += 1
                if near >= spec["success_steps"]:
                    print(f"[policy] t={step * dt:6.1f} s  goal {goal_i + 1} reached", flush=True)
                    goal_i += 1
                    near = on_goal = 0
                    if goal_i == len(goals):
                        result = "goals done"
                        break
                    gp, gq = goals[goal_i]
                elif pos[2] < table_top - OBJECT_LOST_BELOW_TABLE:
                    result = "object off the table"
                    break
                elif on_goal >= timeout_steps:
                    result = f"goal {goal_i + 1} timeout"
                    break
            t0 = time.perf_counter()
            img = cam.image(tris)
            if real_cam is not None:
                img = real_cam.image()
            if scene_cam is not None:   # the student's image is the whole scene (its eraser pixels checked against the ray cast)
                img_e = img
                img = scene_cam.image(sim_full["qpos"])
                both = (img > 0) & (img_e > 0)
                if both.any():
                    scene_check.append(float(np.median(np.abs(img.astype(int) - img_e.astype(int))[both])))
            obs = build_keypoints_obs(spec, model, state["q"], state["dq"], prev, pos, quat, gp, gq, scales)
            x = student_prop(obs, bool(ck.get("obj_rot", False)))
            if mu is not None:
                x = (x - mu) / sd
            mem_before = stepper.mem[0].clone()
            a, _y, _st = stepper.act(torch.from_numpy(img)[None], torch.from_numpy(x.astype(np.float32))[None],
                                     torch.tensor([step == 0]))
            a_other = None
            if teacher is not None:   # one drives (teacher by default, TVP_DRIVER=student), the other runs in shadow
                a_t = torch.from_numpy(teacher.act(obs).astype(np.float32))[None]
                gap.append(float((a - a_t).abs().mean()))
                gap_arm.append(float((a - a_t)[0, :7].abs().mean()))
                if dag is not None:
                    if step % 16 == 0:
                        teacher_block = bool(rng_b.random() < beta)
                    for k, v in (("img", img), ("x", x.astype(np.float32)), ("mem", mem_before.numpy()),
                                 ("label", a_t[0].numpy()), ("teacher_drove", teacher_block),
                                 ("rot", obs[88:92].astype(np.float32)), ("pos", np.asarray(pos, np.float32))):
                        dag[k].append(np.asarray(v))
                    a, a_other = (a_t, a) if teacher_block else (a, a_t)
                else:
                    a, a_other = (a, a_t) if student_drives else (a_t, a)
            if trace is not None:
                for k, v in (("pos", pos), ("quat", quat), ("palm", obs[81:84]), ("tips", obs[92:107]),
                             ("q", state["q"]), ("dq", state["dq"]), ("x", x), ("a", a[0].numpy()),
                             ("a_other", a_other[0].numpy() if a_other is not None else np.full(a.shape[1], np.nan)),
                             ("d", d), ("goal", goal_i)):
                    trace[k].append(np.asarray(v, np.float32))
            t_inf.append(time.perf_counter() - t0)
            if dump is not None and step % 10 == 0 and len(dump) < 400:
                dump.append(img)
            targets = action_to_targets(spec, prev, a[0].numpy().astype(np.float64))
            if replay is not None:
                if step >= len(replay):
                    result = "replay done"
                    break
                targets = replay[step].copy()
            d_t = targets - prev
            if (np.abs(d_t) > step_lim).any():
                n_clamped += 1
                targets = prev + np.clip(d_t, -step_lim, step_lim)
            prev = targets
            now = time.time()
            send(pub, "joint_target", {"seq": step, "t": now, "targets": targets})
            q_goal_mesh = quat_mul(gq, quat_conj(Q_MESH_TRAIN))   # display: the goal in the deploy mesh's frame
            gpb, gqb = env_to_base(spec, gp - quat_apply(q_goal_mesh, centre_mesh), q_goal_mesh)
            send(pub, "goal_pose", {"seq": step, "t": now, "pos": gpb, "quat_wxyz": gqb, "goal_index": goal_i})
            t_next = wait_step(t_next, dt, step)
            step += 1

        placed = None
        if result == "goals done":       # scripted release: open the hand, hold the arm, let it settle
            n = spec["num_arm_joints"]
            start_hand = prev[n:].copy()
            k_rel, k_all = int(round(RELEASE_S / dt)), int(round((RELEASE_S + SETTLE_S) / dt))
            for k in range(k_all):
                w = min(1.0, (k + 1) / k_rel)
                targets = prev.copy()
                targets[n:] = (1.0 - w) * start_hand + w * hand_home
                send(pub, "joint_target", {"seq": step, "t": time.time(), "targets": targets})
                t_next = wait_step(t_next, dt, step)
                step += 1
            sim = recv_latest(sub_sim) or sim
            pos, _q, _t = eraser_env(sim)
            err = float(np.linalg.norm(pos[:2] - FIXED_PLACE_XY))
            resting = abs(pos[2] - (table_top + half_h)) < 0.01
            placed = err <= PLACED_XY_M and resting
            print(f"[policy_tvp] released: eraser centre {100 * err:.1f} cm from the place spot, "
                  f"{100 * (pos[2] - table_top - half_h):.1f} cm above resting; placed {placed}", flush=True)
        ms = 1e3 * float(np.median(t_inf)) if t_inf else float("nan")
        print(f"[policy_tvp] RESULT {result}; goals {goal_i}; placed {placed}; t {step * dt:.1f} s; "
              f"best keypoint distance cm {[round(100 * b, 1) for b in best]}; image + student {ms:.2f} ms median; "
              f"{n_clamped} steps clamped to 0.9 x robot.max_target_step"
              + (f"; scene vs eraser-only on eraser pixels median {np.median(scene_check):.1f} / 255 ({len(scene_check)} steps)"
                 if scene_check else "")
              + (f"; shadow gap {np.mean(gap):.3f} (arm {np.mean(gap_arm):.3f}, first 2 s {np.mean(gap[:120]):.3f})"
                 if gap else ""),
              flush=True)
        normal_end = result in ("goals done", "object off the table") or result.endswith(" timeout")
        if normal_end and cfg.robot.arm != "sim":   # run.on_done=home: robot.py opens the hand, the arm goes home
            for _ in range(5):                       # as policy.py: 5 x, 50 ms apart; not after a trip / stale input
                send(pub, "policy_done", {"t": time.time(), "reason": result})
                time.sleep(0.05)
            time.sleep(0.2)
            print(f"[policy_tvp] policy_done sent ({result})", flush=True)
        print("[policy] episode 0 ended; waiting for Reset scene", flush=True)
        while True:   # hold: the robot node keeps the last target; sim_batch-style drivers stop us here
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("[policy] stopped (Ctrl-C)", flush=True)
    finally:
        pub.close(linger=0)
        if trace and trace["pos"]:
            np.savez_compressed(os.environ["TVP_TRACE"], dt=dt, table_top=table_top, half_h=half_h,
                                goals=np.stack([g[0] for g in goals]), result=str(result),
                                driver="student" if (teacher is None or student_drives) else "teacher",
                                **{k: np.stack(v) for k, v in trace.items()})
        if dag and dag["img"]:
            np.savez_compressed(os.environ["TVP_DAGGER"], result=str(result), goals=goal_i,
                                **{k: np.stack(v) for k, v in dag.items()})
        if dump:
            np.savez_compressed(os.environ["TVP_DUMP"], img=np.stack(dump))


if __name__ == "__main__":
    main()
