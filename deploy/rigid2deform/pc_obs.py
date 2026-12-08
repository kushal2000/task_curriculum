"""The point-cloud fold policies' cloud input: robot-base-frame points -> the network's (M, D) points + mask.

From pc_deploy_handoff (2026-11-17): pc_student_ref.py's featurisation, the training code's
scene_pointcloud.py (branch pc_round2). The network is deploy/utils/pointcloud_net.py (training's
StudentNet); the robot's own 103 numbers, deploy/utils/observation.py build_proprio.

    check_supported(net.cloud, net.point_dim)            # once, at load
    points, mask = featurize(live_base, net.cloud, ref_base, ref_moving)   # mode label
    points, mask = featurize(live_base, net.cloud, goal_base=goal_base)    # mode goal
    action = net.act((proprio, points, mask))

The mode says which non-live group the policy takes: label (rigidcloth_pc_label_*: the flat cloth, its
points labelled by half) or goal (rigidcloth_pc_goal_*: the folded sheet). net.cloud is the checkpoint's
env obs.pointcloud (training's names; pointcloud_net.py converts a checkpoint saved before 11-19): goal
label = mode label, goal_fixed = mode goal (goal_any, the shape at any yaw: not built here); mode_of
translates, and only it and labels_of (training's PointCloudSetup.labels as is) see training's names.
Supported so far, no fk points.

What the checkpoint's cloud also says, and who follows it:
  n_points  the live group's slots (1024, or 512 ...; at most N_POINTS). The perception node sends at
            most N_POINTS whatever the network; policy.py takes a random n_points of them (live_pick),
            as training draws n_points of what the cameras see: the node needs not know
  cameras   which cameras the live cloud comes from (training's names: a = the left camera,
            left_camera_nov7, b = the right one; no key: both). cameras_of translates them to ours, left |
            right; the perception node takes config.yaml perception.pointcloud.cameras and says which it
            used in every message; policy.py refuses a mismatch
  n_ref     the non-live group's slots (192, or 64 ...; at most N_REF). The node sends N_REF; policy.py
            takes a random n_ref of them once, at the start (non_live_points), as training samples n_ref
  labels    false: bare xyz, no one-hot label columns (a split network reads the groups as two clouds)
  manipuland_only  the live cloud is the cloth alone (training drops the robot's own points; it still
            hides the cloth). The perception node then drops every point near the robot
            (perception.pointcloud.manipuland_only, deploy/utils/robot_points.py) and says so in every
            message; policy.py refuses a mismatch

The cloud is the live group, then one of the other two:

| group     | slots | label                       | mode  | what                                              |
|-----------|-------|-----------------------------|-------|---------------------------------------------------|
| live      | n_pts | live                        | both  | what both cameras see in the box now: cloth, hand, |
|           |       |                             |       | arm (manipuland_only: the cloth alone)            |
| reference | n_ref | ref_moving / ref_stationary | label | the flat cloth alone, each point labelled by the  |
|           |       |                             |       | half it is on (moving = the half folded over)     |
| goal      | n_ref | goal                        | goal  | the sheet as it is to be when folded (training:   |
|           |       |                             |       | synthesised, both layers; real: the folded sheet, |
|           |       |                             |       | photographed before the run)                      |

The reference / goal group is all masked before the policy step it comes in (training: 12).

Per point: [(p_base - CENTRE_BASE) * 10, one-hot label (none with labels false)]; an empty slot is all
zero and masked. Point order does not matter (the PointNet max-pools); a split network (net_args n_live)
reads the first n_points slots as the live cloud and the rest as the other group.

The frame: the training env (PhysX fold pool) has the robot base at ROOT_ENV, identity rotation, the
table top at TABLE_Z_ENV. That is NOT the deploy spec's env frame (Play's, base at (0, 0.8, 0)); this
file works in the robot base frame only.
"""

from __future__ import annotations

import numpy as np

#: the robot base in the TRAINING env frame (identity rotation): env = base + ROOT_ENV
ROOT_ENV = np.array([0.0, 0.51, 0.20])
TABLE_Z_ENV = 0.53                    # the table top in that frame (= 0.33 above the base)
#: the box: the 22 x 15 inch table top, from its edge next to the robot, 2 cm below the top, no ceiling
BOX_HALF_X, BOX_Y_NEAR, BOX_DEPTH, BOX_BELOW = 0.2794, 0.20, 0.381, 0.02   # env frame
CENTRE_ENV = np.array([0.0, BOX_Y_NEAR - 0.5 * BOX_DEPTH, TABLE_Z_ENV])     # (0, 0.0095, 0.53)
CENTRE_BASE = CENTRE_ENV - ROOT_ENV                                          # (0, -0.5005, 0.33)
BOX_LO_BASE = np.array([-BOX_HALF_X, BOX_Y_NEAR - BOX_DEPTH, TABLE_Z_ENV - BOX_BELOW]) - ROOT_ENV
BOX_HI_BASE = np.array([BOX_HALF_X, BOX_Y_NEAR, np.inf]) - ROOT_ENV
SCALE = 10.0
N_POINTS, N_REF = 1024, 192   # the most live / non-live points the perception node sends
CAMERAS = ("left", "right")   # the cameras, in this order (the first one taken is the node's main camera)
#: obs.pointcloud.cameras (training's names) -> ours
CAMERA_OF_TRAINING = {"a": "left", "b": "right"}


def labels_of(pc: dict) -> tuple[str, ...]:
    """The one-hot label columns for this cloud (none when it has one group, or labels is false).
    Training's PointCloudSetup.labels as is, so training's goal names (none | label | goal_fixed | goal_any)."""
    if not pc.get("labels", True):
        return ()
    out = ["live"]
    if pc["goal"] == "label":
        out += ["ref_moving", "ref_stationary"]
    if pc["goal"] in ("goal_fixed", "goal_any"):
        out.append("goal")
    if int(pc.get("fk_points", 0)) > 0:
        out.append("fk")
    return tuple(out) if len(out) > 1 else ()


#: obs.pointcloud.goal (training's name, as the checkpoint stores it) -> the mode: which non-live group
MODE_OF_GOAL = {"label": "label", "goal_fixed": "goal"}
MODES = tuple(MODE_OF_GOAL.values())      # label: the reference group | goal: the goal group


def mode_of(pc: dict) -> str:
    """'label' | 'goal': the non-live group this cloud takes. SystemExit for a goal not built here."""
    mode = MODE_OF_GOAL.get(pc.get("goal"))
    if mode is None:
        raise SystemExit(f"[pc_obs] obs.pointcloud.goal={pc.get('goal')}: supported "
                         + ", ".join(f"{g} (mode {m})" for g, m in MODE_OF_GOAL.items()))
    return mode


def n_live(pc: dict) -> int:
    """The live group's slots."""
    return int(pc.get("n_points", N_POINTS))


def n_ref(pc: dict) -> int:
    """The non-live group's slots."""
    return int(pc.get("n_ref", N_REF))


def manipuland_only(pc: dict) -> bool:
    """The live cloud is the cloth alone, the robot's own points dropped."""
    return bool(pc.get("manipuland_only", False))


def cameras_of(pc: dict) -> tuple[str, ...]:
    """The cameras the live cloud came from in training, our names in CAMERAS' order: ('left', 'right')
    when the cloud does not say (every checkpoint before cameras was added). SystemExit for a name not in
    CAMERA_OF_TRAINING."""
    names = pc.get("cameras")
    if names is None:
        return CAMERAS
    names = tuple(names)                                  # "a", "ab", ["a", "b"]: letters / items
    if not names or any(n not in CAMERA_OF_TRAINING for n in names):
        raise SystemExit(f"[pc_obs] obs.pointcloud.cameras={pc.get('cameras')!r}: some of {list(CAMERA_OF_TRAINING)}")
    ours = {CAMERA_OF_TRAINING[n] for n in names}
    return tuple(c for c in CAMERAS if c in ours)


def config_cameras(cfg) -> tuple[str, ...]:
    """config.yaml perception.pointcloud.cameras, checked: some of CAMERAS (returned in that order), each
    with its file in perception.pointcloud.extrinsics."""
    pc = cfg.perception.pointcloud
    names = tuple(str(c) for c in pc.cameras)
    known = [c for c in CAMERAS if c in pc.extrinsics]
    if not names or len(set(names)) != len(names) or any(n not in known for n in names):
        raise SystemExit(f"[pc_obs] perception.pointcloud.cameras={list(names)}: some of {known} (the cameras "
                         "with a file in perception.pointcloud.extrinsics), e.g. [left, right] or [left]")
    return tuple(c for c in CAMERAS if c in names)


def live_pick(count: int, pc: dict, rng: np.random.Generator) -> np.ndarray:
    """The rows of the node's ``count`` live points the network takes: a random n_live(pc) of them when
    there are more (the node's order may follow the voxel grid: its first ones would be one part of the
    scene), else all."""
    n = n_live(pc)
    return np.arange(count) if count <= n else rng.choice(count, n, replace=False)


def non_live_points(group: dict, pc: dict, rng: np.random.Generator) -> dict:
    """The non-live group (featurize's ref_base + ref_moving | goal_base) as the network takes it: a random
    n_ref(pc) of the node's points when it sent more (training samples n_ref on the sheet), else as is."""
    xyz = group.get("ref_base", group.get("goal_base"))
    n = n_ref(pc)
    if xyz is None or len(xyz) <= n:
        return dict(group)
    pick = np.sort(rng.choice(len(xyz), n, replace=False))
    return {k: np.asarray(v)[pick] for k, v in group.items()}


def check_supported(pc: dict, point_dim: int) -> None:
    """SystemExit unless the checkpoint's cloud is one this file builds, the network's width agreeing."""
    mode_of(pc)
    cameras_of(pc)
    if int(pc.get("fk_points", 0)) > 0 or not 0 < n_live(pc) <= N_POINTS or not 0 < n_ref(pc) <= N_REF:
        raise SystemExit(f"[pc_obs] supported: no fk points, at most {N_POINTS} live and {N_REF} non-live points; "
                         f"the checkpoint has {pc}")
    if point_dim != 3 + len(labels_of(pc)):
        raise SystemExit(f"[pc_obs] the network takes {point_dim} numbers per point, {pc} gives {3 + len(labels_of(pc))}")


def featurize(live_base: np.ndarray, pc: dict, ref_base: np.ndarray | None = None,
              ref_moving: np.ndarray | None = None, goal_base: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """(M, D) float32 points and (M,) bool mask, groups in training's order and sizes (the table above).

    live_base (K, 3): the live cloud in the robot base frame, already cropped, table-free and
        downsampled; K <= n_live(pc) (more are cut off: live_pick first; missing slots masked;
        non-finite rows masked).
    mode label: ref_base (R, 3) + ref_moving (R,) bool: the reference cloth cloud and which half each
        point is on. mode goal: goal_base (R, 3): the goal cloud. R <= n_ref(pc) (more are cut off:
        non_live_points first). None = the whole group
        masked (training: the policy steps before ref_step).
    """
    groups = []                                        # (xyz (n, 3), valid (n,), label index (n,))

    def put(xyz, lab, size):
        xyz = np.zeros((0, 3)) if xyz is None else np.asarray(xyz, np.float64)[:size]
        lab = np.broadcast_to(np.asarray(lab), (len(xyz),))
        pad = size - len(xyz)
        groups.append((np.concatenate([xyz, np.zeros((pad, 3))]),
                       np.concatenate([np.isfinite(xyz).all(-1), np.zeros(pad, bool)]),
                       np.concatenate([lab, np.zeros(pad, int)])))

    put(live_base, 0, n_live(pc))
    if mode_of(pc) == "label":
        lab = None if ref_base is None else np.where(np.asarray(ref_moving, bool)[:len(ref_base)], 1, 2)
        put(ref_base, 0 if lab is None else lab, n_ref(pc))
    else:
        put(goal_base, 1, n_ref(pc))

    xyz = np.concatenate([g[0] for g in groups])
    ok = np.concatenate([g[1] for g in groups])
    lab = np.concatenate([g[2] for g in groups])
    feat = (xyz - CENTRE_BASE) * SCALE                 # == (xyz_env - CENTRE_ENV) * SCALE
    if labels_of(pc):
        feat = np.concatenate([feat, np.eye(len(labels_of(pc)))[lab]], axis=-1)
    feat = np.where(ok[:, None], feat, 0.0)
    return feat.astype(np.float32), ok
