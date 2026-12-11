"""The viewer node: a live viser page of everything on the bus. Only listens, never publishes, so it
can be started and stopped at any time without touching the run.

    .venv_deploy/bin/python deploy/nodes/viewer.py config=deploy/<task>/config.yaml   # then open http://<robot PC>:8091

Subscribes  joint_state  -> the robot, at its measured joint angles
            joint_target -> a green see-through robot at the policy's targets
            object_pose  -> the object mesh
            object_poses -> the other objects' meshes, each in its own colour (object.name a list)
            object_points -> tracked points (a cloth): green seen, red not (an object without a mesh
                            gets a small flat box for its object / goal poses)
            goal_pose    -> an orange see-through object mesh; its status line, if it has one; its
                            object_kp / goal_kp, if it has them (rigid2deform): the 4 keypoints the policy
                            observed (cyan) and their goals (orange), a line between each pair
            sim_object_pose -> a blue see-through object mesh: where the sim rollout had the object
                            (robot.mode=openloop)
            camera_image -> the camera image in the side panel (if perception sends it)
            point_cloud  -> the policy's live cloud (a point-cloud policy; rigid2deform/perception/pc_node.py), light blue;
                            by which camera saw each point: light blue the left, red the right, white
                            both (side panel: a checkbox for each camera, a point of both shown if either
                            is checked; one for the reference / goal);
                            its reference, if it has one: orange the moving half, dark blue the
                            stationary one; or its goal (the folded cloth) green; the outline yellow (only with
                            bus.point_cloud_port in the config);
                            "only the points the policy takes": instead, the live points and the reference / goal
                            the network was fed (goal_pose's taken_idx into the cloud of its cloud_seq, and its
                            taken_ref_xyz; policy.py taken_points)

The scene is in the env frame (the training env's): table and robot base where training had them.
The status panel lists each topic's age and rate, then goal_pose's status line (the task's policy
writes it), or, without one, the object -> goal keypoint distance against Play's success threshold. playback.py draws recordings with the same build_scene / draw.
"""

import sys
import threading
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for deploy.*
from deploy.utils.config import REPO, load_config, object_meshes, repo_path                                 # noqa: E402
from deploy.utils.observation import keypoint_distance                                       # noqa: E402
from deploy.utils.link import (CLOUD_PORT, CLOUD_TOPIC, TOPIC_PORTS, age, decode_jpeg,      # noqa: E402
                               open_publisher, open_subscriber, recv_cloud, recv_latest, send)
from deploy.utils.quat import quat_apply, quat_mul                                          # noqa: E402
from deploy.utils.spec import base_to_env, env_to_base, load_spec                            # noqa: E402

MESH_DIR = REPO / "assets" / "flexiv_wuji"   # the URDF's mesh paths are relative to it (fetch_assets.sh)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
KP_COLOR, GOAL_KP_COLOR = (0, 200, 230), (255, 140, 0)   # goal_pose's object_kp (cyan), goal_kp (orange)
CLOUD_COLOR = (120, 170, 255)                            # point_cloud: the left camera's
CLOUD_CAM_COLORS = np.array([CLOUD_COLOR, CLOUD_COLOR, (240, 40, 40), (240, 240, 240)], np.uint8)   # left, right, both
GOAL_COLOR = (60, 230, 120)                              # point_cloud's goal_xyz (a mode goal policy)
EXTRA_COLORS = [(0.9, 0.25, 0.6), (0.2, 0.75, 0.85), (0.6, 0.4, 0.9), (0.85, 0.85, 0.2)]


def build_scene(server, spec, mesh_paths: list[Path]) -> dict:
    """Table, robot, target ghost, the objects (object_meshes: the first is the policy's, its mesh also
    draws the goal and the sim object), and the side panel. Returns the handles."""
    mesh_path, extra_meshes = mesh_paths[0], mesh_paths[1:]
    import trimesh

    def load_mesh(path):
        """The mesh, or for an object without one (a cloth) a 4 x 4 x 0.2 cm box as a marker."""
        return trimesh.creation.box((0.04, 0.04, 0.002)) if path is None else trimesh.load(path, force="mesh")
    import yourdfpy
    from viser.extras import ViserUrdf

    server.scene.set_up_direction("+z")
    server.scene.add_grid("/floor", width=2.0, height=2.0, cell_size=0.25)
    server.scene.add_box("/table", dimensions=spec["table_size"], position=spec["table_pos_env"],
                         color=(0.55, 0.45, 0.35))
    root = server.scene.add_frame("/robot_root", position=spec["robot_root_pos_env"],
                                  wxyz=spec["robot_root_quat_wxyz"], show_axes=False)

    def load_urdf():
        return yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_collision_scene_graph=False)

    robot = ViserUrdf(server, load_urdf(), root_node_name=root.name + "/measured")
    ghost = ViserUrdf(server, load_urdf(), root_node_name=root.name + "/targets",
                      mesh_color_override=(0.15, 0.85, 0.35, 0.3))
    mesh = load_mesh(mesh_path)
    obj = server.scene.add_mesh_trimesh("/object", mesh, visible=False)
    points = server.scene.add_point_cloud("/object_points", points=np.zeros((1, 3), np.float32),
                                          colors=np.zeros((1, 3), np.uint8), point_size=0.006, visible=False)
    obj_axes = server.scene.add_frame("/object/axes", axes_length=0.06, axes_radius=0.002, visible=False)
    cloud = server.scene.add_point_cloud("/point_cloud", points=np.zeros((1, 3), np.float32), colors=CLOUD_COLOR,
                                         point_size=0.004, visible=False)
    ref = {"points": server.scene.add_point_cloud("/point_cloud_ref", points=np.zeros((1, 3), np.float32),
                                                  colors=np.zeros((1, 3), np.uint8), point_size=0.007, visible=False),
           "outline": server.scene.add_line_segments("/point_cloud_ref/outline", points=np.zeros((4, 2, 3), np.float32),
                                                     colors=(255, 230, 0), thickness=0.002, visible=False)}
    zeros4 = np.zeros((4, 3), np.float32)
    kp = {"object_kp": server.scene.add_point_cloud("/keypoints/object", points=zeros4, colors=KP_COLOR,
                                                    point_size=0.014, visible=False),
          "goal_kp": server.scene.add_point_cloud("/keypoints/goal", points=zeros4, colors=GOAL_KP_COLOR,
                                                  point_size=0.014, visible=False),
          "lines": server.scene.add_line_segments("/keypoints/error", points=np.zeros((4, 2, 3), np.float32),
                                                  colors=KP_COLOR, thickness=0.002, visible=False)}
    goal = server.scene.add_mesh_simple("/goal", vertices=mesh.vertices, faces=mesh.faces,
                                        color=(0.95, 0.6, 0.1), opacity=0.4, visible=False)
    goal_axes = server.scene.add_frame("/goal/axes", axes_length=0.06, axes_radius=0.002, visible=False)
    sim_obj = server.scene.add_mesh_simple("/sim_object", vertices=mesh.vertices, faces=mesh.faces,
                                           color=(0.2, 0.45, 0.95), opacity=0.4, visible=False)
    extras = []
    for i, path in enumerate(extra_meshes, start=1):
        m = load_mesh(path)
        extras.append(server.scene.add_mesh_simple(f"/object_{i}", vertices=m.vertices, faces=m.faces,
                                                   color=EXTRA_COLORS[(i - 1) % len(EXTRA_COLORS)], visible=False))
        server.scene.add_frame(f"/object_{i}/axes", axes_length=0.06, axes_radius=0.002, visible=False)
    # Display toggles: one-click point cloud / goal / cameras / targets / axes (applies immediately)
    with server.gui.add_folder("Display"):
        show_pcl = server.gui.add_checkbox("point cloud (live)", True)
        show_ref = server.gui.add_checkbox("goal / reference", True)
        show_left = server.gui.add_checkbox("  left camera (blue)", True)
        show_right = server.gui.add_checkbox("  right camera (red)", True)
        show_taken = server.gui.add_checkbox("  only policy-taken points (n_points + n_ref)", False)
        show_targets = server.gui.add_checkbox("joint targets (green)", True)
        show_axes = server.gui.add_checkbox("coordinate axes / pose markers", False)
    # the newest of each, env frame: the node's cloud (xyz, bits) and reference / goal (xyz, colors); the
    # policy's taken points (goal_pose's taken_*), the same two
    last_cloud = {"full": None, "taken": None, "ref_full": None, "ref_taken": None, "outline": False}
    scene = {"cloud": cloud, "cloud_ref": ref, "show_pcl": show_pcl, "show_left": show_left, "show_right": show_right,
             "show_ref": show_ref, "show_taken": show_taken, "show_axes": show_axes,
             "obj_axes": obj_axes, "goal_axes": goal_axes, "last_cloud": last_cloud, "clouds": {}}
    for box in (show_pcl, show_left, show_right, show_ref, show_taken):
        box.on_update(lambda _: show_cloud(scene))

    def _toggle_axes(_=None) -> None:
        v = bool(show_axes.value)
        obj_axes.visible = v
        goal_axes.visible = v
        if not v and last_cloud["full"] is not None:
            goal.visible = False

    show_axes.on_update(_toggle_axes)

    return scene | {
        "robot": robot, "ghost": ghost, "object": obj, "goal": goal, "sim_object": sim_obj, "extras": extras,
        "points": points, "keypoints": kp,
        # viser's joint order -> index in the spec's joint order
        "order": [list(spec["joint_names"]).index(j) for j in robot.get_actuated_joint_names()],
        "show_targets": show_targets,
        "status": server.gui.add_markdown("waiting for messages ..."),
        "image": server.gui.add_image(np.zeros((48, 64, 3), np.uint8), label="camera"),
    }


def cloud_bits(cloud: dict) -> np.ndarray:
    """(n,) uint8, which camera saw each point of a point_cloud: 1 left, 2 right, 3 both. Its cams has bit
    i = its cameras[i]; without cams, a one-camera cloud is all that camera's, any other all 3 (unknown)."""
    n, cams = len(cloud["xyz"]), cloud.get("cams")
    names = [str(c) for c in cloud.get("cameras", [])]           # playback's: an array
    if cams is None:
        if len(names) != 1:
            return np.full(n, 3, np.uint8)
        cams = np.ones(n, np.uint8)
    cams = np.asarray(cams, np.uint8)
    out = np.zeros(n, np.uint8)
    for i, name in enumerate(names):
        out |= np.where(cams & (1 << i), np.uint8({"left": 1, "right": 2}.get(name, 3)), np.uint8(0))
    return out


def show_cloud(scene: dict) -> None:
    """The newest live cloud's points of the checked cameras (one seen by both: shown if either is checked),
    and the reference / goal: the node's whole cloud, or with "only the points the policy takes" the points
    policy.py fed the network (none until a point-cloud policy runs; its goal from ref_step)."""
    last, taken = scene["last_cloud"], scene["show_taken"].value
    live = last["taken" if taken else "full"]
    if live is None or not scene["show_pcl"].value:
        scene["cloud"].visible = False
    else:
        xyz, bits = live
        keep = (((bits & 1) > 0) & scene["show_left"].value) | (((bits & 2) > 0) & scene["show_right"].value)
        if keep.any():
            scene["cloud"].points = xyz[keep]
            scene["cloud"].colors = CLOUD_CAM_COLORS[bits[keep]]
        scene["cloud"].visible = bool(keep.any())
    ref, handles = last["ref_taken" if taken else "ref_full"], scene["cloud_ref"]
    has_ref = ref is not None and len(ref[0]) > 0
    if has_ref:
        handles["points"].points, handles["points"].colors = ref
    handles["points"].visible = scene["show_ref"].value and has_ref
    handles["outline"].visible = scene["show_ref"].value and last["outline"]


CLOUDS_KEPT = 30   # point_cloud messages remembered by seq: ~0.5 s at 60 Hz, the policy's cloud_seq among them


def remember_cloud(scene: dict, spec, cloud: dict) -> tuple[np.ndarray, np.ndarray]:
    """point_cloud's live points (xyz env frame, camera bits), remembered by its seq for goal_pose's
    taken_idx (the policy's cloud may be one or two older than the newest drawn). Call it on every cloud:
    the viewer draws at viewer.hz, clouds come at up to 60 Hz. A seq far behind the newest (the node
    restarted, a playback seek) forgets the others."""
    clouds, seq = scene["clouds"], int(cloud.get("seq", -1))
    if seq in clouds:
        return clouds[seq]
    if clouds and seq < max(clouds) - CLOUDS_KEPT:
        clouds.clear()
    clouds[seq] = (_env_points(spec, cloud["xyz"]), cloud_bits(cloud))
    while len(clouds) > CLOUDS_KEPT:
        del clouds[min(clouds)]
    return clouds[seq]


def _env_points(spec, xyz) -> np.ndarray:
    """(n, 3) base-frame points (a message's array, maybe empty) -> float32 env frame."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    return base_to_env(spec, xyz, IDENTITY)[0].astype(np.float32) if len(xyz) else xyz


def _ref_colors(n: int, moving) -> np.ndarray:
    """The reference's orange moving / dark blue stationary half (moving given), else the goal's green."""
    if moving is None:
        return np.full((n, 3), GOAL_COLOR, np.uint8)
    return np.where(np.asarray(moving, bool).reshape(-1)[:n, None], [[255, 140, 0]], [[30, 60, 200]]).astype(np.uint8)


def draw(server, scene: dict, spec, msgs: dict) -> None:
    """Put the robot, target ghost, object and goal where these messages say (topic -> newest message;
    missing or None topics are skipped). The camera image is not drawn here (decoding costs ~ms)."""
    order = scene["order"]
    with server.atomic():
        if msgs.get("joint_state") is not None:
            scene["robot"].update_cfg(msgs["joint_state"]["q"][order])
        show = scene["show_targets"].value and msgs.get("joint_target") is not None
        scene["ghost"].show_visual = show
        if show:
            scene["ghost"].update_cfg(msgs["joint_target"]["targets"][order])
        has_cloud = msgs.get(CLOUD_TOPIC) is not None
        for topic, name in (("object_pose", "object"), ("goal_pose", "goal"), ("sim_object_pose", "sim_object")):
            if msgs.get(topic) is not None:
                handle = scene[name]
                handle.position, handle.wxyz = base_to_env(spec, msgs[topic]["pos"], msgs[topic]["quat_wxyz"])
                # In point-cloud mode, hide the dummy /goal marker box on the table unless axes/markers toggled on
                handle.visible = bool(scene["show_axes"].value) if (name == "goal" and has_cloud) else True
        pts = msgs.get("object_points")
        if pts is not None and "points" in scene:
            seen = np.asarray(pts["visible"], dtype=bool)
            scene["points"].points = base_to_env(spec, np.asarray(pts["pos"], dtype=np.float32),
                                                 np.array([1.0, 0.0, 0.0, 0.0]))[0].astype(np.float32)
            scene["points"].colors = np.where(seen[:, None], [[40, 220, 60]], [[230, 40, 40]]).astype(np.uint8)
            scene["points"].visible = True
        cloud, goal = msgs.get(CLOUD_TOPIC), msgs.get("goal_pose")
        if "cloud" in scene and (cloud is not None or goal is not None):
            last = scene["last_cloud"]
            if cloud is not None and len(cloud["xyz"]):
                last["full"] = remember_cloud(scene, spec, cloud)
                key = "ref_xyz" if "ref_xyz" in cloud else "goal_xyz"     # the reference or the goal
                if key in cloud and len(cloud[key]):
                    xyz = _env_points(spec, cloud[key])
                    last["ref_full"] = (xyz, _ref_colors(len(xyz), cloud["ref_moving"] if key == "ref_xyz" else None))
                    corners = cloud.get("goal_corners", cloud.get("ref_corners"))
                    if corners is not None:
                        c = _env_points(spec, corners)
                        scene["cloud_ref"]["outline"].points = np.stack([c, np.roll(c, -1, axis=0)], axis=1)
                        last["outline"] = True
            if goal is not None and "taken_idx" in goal:   # a point-cloud policy's (policy.py taken_points)
                if "taken_cloud" in goal:   # playback's: the recorded cloud of cloud_seq
                    remember_cloud(scene, spec, goal["taken_cloud"])
                taken = scene["clouds"].get(int(goal["cloud_seq"]))   # the cloud it took them from
                idx = np.asarray(goal["taken_idx"], dtype=np.int64)
                fits = taken is not None and (len(idx) == 0 or idx.max() < len(taken[0]))
                last["taken"] = (taken[0][idx], taken[1][idx]) if fits else None
                if "taken_ref_xyz" in goal:   # sent once a second: the last is kept
                    ref = _env_points(spec, goal["taken_ref_xyz"])
                    last["ref_taken"] = (ref, _ref_colors(len(ref), goal.get("taken_ref_moving")))
                if not goal.get("reference_in", False):
                    last["ref_taken"] = None
            show_cloud(scene)
        if goal is not None and "object_kp" in goal and "keypoints" in scene:
            kp = scene["keypoints"]
            ends = {}
            for key in ("object_kp", "goal_kp"):
                ends[key] = base_to_env(spec, np.asarray(goal[key], dtype=np.float32), IDENTITY)[0].astype(np.float32)
                kp[key].points = ends[key]
            kp["lines"].points = np.stack([ends["object_kp"], ends["goal_kp"]], axis=1)
            for handle in kp.values():
                handle.visible = True
        poses = msgs.get("object_poses")
        if poses is not None:   # [0] is object_pose's, drawn above
            for handle, pos, quat in zip(scene.get("extras", []), poses["pos"][1:], poses["quat_wxyz"][1:]):
                handle.position, handle.wxyz = base_to_env(spec, pos, quat)
                handle.visible = True


def goal_text(spec, last: dict, tolerance: float) -> str:
    """goal_pose's status line; without one, "object -> goal ..." (Play); "" without the poses."""
    o, g = last.get("object_pose"), last.get("goal_pose")
    if g is not None and g.get("status"):
        return str(g["status"])
    if o is None or g is None:
        return ""
    d = keypoint_distance(spec, *base_to_env(spec, o["pos"], o["quat_wxyz"]),
                          *base_to_env(spec, g["pos"], g["quat_wxyz"]))
    return (f"object -> goal (keypoints, worst): **{100 * d:.1f} cm** "
            f"(success below {100 * tolerance:.1f} cm) · goal {g['goal_index'] + 1}")


def status_text(spec, last: dict, rates: dict, stale_s: float, tolerance: float) -> str:
    """Markdown: one line per topic, then the object -> goal distance."""
    lines = []
    for topic, m in last.items():
        if m is None:
            lines.append(f"- `{topic}`: nothing yet")
        else:
            a = age(m)
            flag = " **STALE**" if a > stale_s else ""
            lines.append(f"- `{topic}`: {rates[topic]:.0f} Hz, {1000 * a:.0f} ms old{flag}")
    state = last.get("joint_state")
    if state is not None and state.get("tripped"):
        lines.insert(0, f"**SAFETY TRIP: {state['tripped']}**\n")
    return "\n".join(lines) + "\n\n" + goal_text(spec, last, tolerance)


def success_tolerance(cfg, spec) -> float:
    """m: the keypoint distance under which the object counts as at the goal (Play: goals.success_tolerance;
    a config without it: training's)."""
    tol = OmegaConf.select(cfg, "goals.success_tolerance", default=None)
    return (tol or spec["success_tolerance_final"]) * spec["keypoint_scale"]


def add_sim_controls(server, cfg, spec, scene: dict):
    """Interactive Sim Scene panel, live 3D sim sheet + foam visualization, and 3D sheet-pose gizmo
    (robot.arm=sim, robot.sim.sheet.enabled). Publishes `sim_control` on robot.sim.control_port and
    subscribes to `sim_state` on robot.sim.state_port. Returns a dict with close()/update() or None."""
    if OmegaConf.select(cfg, "robot.arm", default=None) != "sim":
        return None
    if not OmegaConf.select(cfg, "robot.sim.sheet.enabled", default=False):
        return None
    port = OmegaConf.select(cfg, "robot.sim.control_port", default=None)
    if not port:
        return None

    # In sim-sheet mode, show only the robot and live 3D sheet mesh by default (all toggles still available)
    scene["show_pcl"].value = False
    scene["show_ref"].value = False
    scene["show_targets"].value = False
    scene["ghost"].show_visual = False
    show_cloud(scene)

    import viser
    from deploy.sim.robot_sim import build_world, cloth_layout

    sc = cfg.robot.sim
    sh = sc.sheet
    wc = cfg.workspace
    x_min, x_max = (float(v) for v in wc.table_x)
    y_min, y_max = (float(v) for v in wc.table_y)
    top_z = float(wc.table_top_z)
    is_cloth = str(sh.kind) == "cloth"
    is_vol = str(sh.kind) in ("beanie", "washcloth")
    is_flex = is_cloth or is_vol
    flex_cfg = sh[sh.kind] if is_flex else None
    if is_vol and flex_cfg.get("pose") is not None:
        base_pose = [float(v) for v in flex_cfg.pose]
    else:
        base_pose = [float(v) for v in sh.pose]
    if is_vol:
        _bscan = np.load(repo_path(flex_cfg.scan))
        size, along = float(_bscan["L"]), float(_bscan["W"])
    else:
        size, along = float(sh.size), float(sh.aspect) * float(sh.size)
    slab = float(sh.thickness)
    init_thick = float(flex_cfg.radius) * 2.0 if is_flex else slab
    init_margin = (float(flex_cfg.contact_margin) if is_flex and flex_cfg.get("contact_margin") is not None
                   else float(sh.contact_margin))
    init_fric = (float(flex_cfg.friction) if is_flex and flex_cfg.get("friction") is not None
                 else float(sh.friction))
    init_tfric = (float(flex_cfg.fingertip_friction) if is_flex and flex_cfg.get("fingertip_friction") is not None
                  else float(sh.fingertip_friction))

    # Build once to read exact MuJoCo joint addresses for live 3D sheet mesh rendering
    sim_model, _ = build_world(sc, wc)

    if is_vol:
        cl = cloth_layout(sim_model)
        scan = np.load(repo_path(flex_cfg.scan))
        b_faces = np.asarray(scan["faces"], dtype=np.int32)
        b_pts = np.asarray(scan["pts"], dtype=float)
        tri_x = b_pts[b_faces, 0].mean(axis=1)
        if str(sh.kind) == "beanie":
            split_x, col_stat, col_mov = -0.032, (0.60, 0.37, 0.04), (0.73, 0.48, 0.07)
        else:
            c0 = tuple(float(v) for v in (flex_cfg.get("color") or [0.55, 0.49, 0.33]))
            split_x, col_stat, col_mov = 0.0, tuple(v * 0.90 for v in c0), c0
        stat_faces = b_faces[tri_x < split_x]
        mov_faces = b_faces[tri_x >= split_x]
        v_rest = _env_points(spec, cl.rest)
        live_stat = server.scene.add_mesh_simple("/sim_sheet/stationary",
                                                 vertices=v_rest, faces=stat_faces,
                                                 color=col_stat, opacity=1.0, side="double",
                                                 flat_shading=False, visible=False)
        live_mov = server.scene.add_mesh_simple("/sim_sheet/moving",
                                                vertices=v_rest, faces=mov_faces,
                                                color=col_mov, opacity=1.0, side="double",
                                                flat_shading=False, visible=False)
        live_info = {"cloth": cl}
    elif is_cloth:
        import mujoco
        cl = cloth_layout(sim_model)
        fid = int(mujoco.mj_name2id(sim_model, mujoco.mjtObj.mjOBJ_FLEX, "sheet/cloth"))
        ne = int(sim_model.flex_elemnum[fid])
        ed0 = int(sim_model.flex_elemdataadr[fid])
        elems = sim_model.flex_elem[ed0:ed0 + 3 * ne].reshape(ne, 3).copy()   # exact MuJoCo physics triangles
        tri_x = cl.local[elems, 0].mean(axis=1)
        stat_elems = elems[tri_x < 0.0]
        mov_elems = elems[tri_x >= 0.0]

        def prism_faces(n_tri: int) -> np.ndarray:
            """Per-triangle closed prism faces: 6 verts per physics triangle (0..2 top, 3..5 bottom)."""
            base = (np.arange(n_tri, dtype=np.int32) * 6)[:, None]
            local = np.array([
                [0, 1, 2], [3, 5, 4],                         # top, bottom
                [0, 3, 4], [0, 4, 1],                         # side 0-1
                [1, 4, 5], [1, 5, 2],                         # side 1-2
                [2, 5, 3], [2, 3, 0],                         # side 2-0
            ], dtype=np.int32)
            return (base[:, :, None] + local[None, :, :]).reshape(-1, 3)

        def extrude_tris(verts_env: np.ndarray, tri_idx: np.ndarray, thickness: float) -> np.ndarray:
            """Offset each exact MuJoCo triangle by +-thickness/2 (= +-flex_radius) along its own face normal."""
            p = verts_env[tri_idx]                            # (T, 3, 3)
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
            off = (max(0.0005, thickness / 2.0) * n)[:, None, :]
            return np.concatenate([p + off, p - off], axis=1).reshape(-1, 3).astype(np.float32)

        v_rest = _env_points(spec, cl.rest)
        live_stat = server.scene.add_mesh_simple("/sim_sheet/stationary",
                                                 vertices=extrude_tris(v_rest, stat_elems, init_thick),
                                                 faces=prism_faces(len(stat_elems)),
                                                 color=(0.2, 0.45, 0.85), opacity=0.95, side="double",
                                                 flat_shading=True, visible=False)
        live_mov = server.scene.add_mesh_simple("/sim_sheet/moving",
                                                vertices=extrude_tris(v_rest, mov_elems, init_thick),
                                                faces=prism_faces(len(mov_elems)),
                                                color=(0.95, 0.55, 0.15), opacity=0.95, side="double",
                                                flat_shading=True, visible=False)
        live_info = {"cloth": cl, "extrude": extrude_tris, "stat_elems": stat_elems, "mov_elems": mov_elems}
    else:
        half = size / 2.0
        vis_h = slab                                          # exact physical plate thickness
        live_stat = server.scene.add_box("/sim_sheet/stationary", dimensions=(half, along, vis_h),
                                         color=(0.2, 0.45, 0.85), opacity=0.95, visible=False)
        live_mov = server.scene.add_box("/sim_sheet/moving", dimensions=(half, along, vis_h),
                                        color=(0.95, 0.55, 0.15), opacity=0.95, visible=False)
        live_info = {"free": int(sim_model.jnt_qposadr[sim_model.joint("sheet/free").id]),
                     "hinge": int(sim_model.jnt_qposadr[sim_model.joint("sheet/hinge").id]),
                     "half": half, "vis_h": vis_h}
    del sim_model

    pub = open_publisher(int(port))
    state_sub = open_subscriber(cfg.bus.host, int(sc.state_port), "sim_state")
    lock = threading.Lock()
    seq = [0]
    rng = np.random.default_rng()

    def publish(action: str, **fields) -> None:
        with lock:
            seq[0] += 1
            send(pub, "sim_control", {"seq": seq[0], "t": time.time(), "action": action, **fields})

    def pose_to_env(x: float, y: float, yaw_deg: float):
        a = np.radians(yaw_deg) / 2.0
        return base_to_env(spec, np.array([x, y, top_z + 0.004]), np.array([np.cos(a), 0.0, 0.0, np.sin(a)]))

    # 3D draggable sheet target preview (blue = stationary half, orange = moving half); hidden by default
    p0, q0 = pose_to_env(*base_pose)
    gizmo = server.scene.add_transform_controls(
        "/sim_target_sheet", scale=0.14, line_width=2.5,
        position=p0, wxyz=q0, visible=False,
    )
    server.scene.add_box("/sim_target_sheet/stationary", dimensions=(size / 2, along, 0.002),
                         position=(-size / 4, 0.0, 0.0), color=(0.2, 0.45, 0.85), opacity=0.22)
    server.scene.add_box("/sim_target_sheet/moving", dimensions=(size / 2, along, 0.002),
                         position=(size / 4, 0.0, 0.0), color=(0.95, 0.55, 0.15), opacity=0.22)

    syncing = [False]
    with server.gui.add_folder(f"Sim Scene ({sh.kind})"):
        show_live = server.gui.add_checkbox(f"show {sh.kind} mesh (live)", True)
        show_gizmo = server.gui.add_checkbox("show target pose gizmo", False)
        sx = server.gui.add_slider("sheet x [m]", x_min, x_max, 0.005, base_pose[0])
        sy = server.gui.add_slider("sheet y [m]", y_min, y_max, 0.005, base_pose[1])
        syaw = server.gui.add_slider("sheet yaw [deg]", -180.0, 180.0, 1.0, base_pose[2])

        btn_reset = server.gui.add_button("Reset & Run", color="green", icon=viser.Icon.PLAYER_PLAY)
        btn_rand = server.gui.add_button("Random Pose & Run", color="blue", icon=viser.Icon.DICE)
        btn_place = server.gui.add_button("Place Sheet Only (Pause)", icon=viser.Icon.HAND_STOP)
        chk_pause = server.gui.add_checkbox("pause policy", False)
        chk_repeat = server.gui.add_checkbox("auto-repeat (episodes=0)", False)

        with server.gui.add_folder("Physics (live)", expand_by_default=False):
            s_thick = server.gui.add_slider("thickness [mm]" if not is_vol else "contact radius x2 [mm]",
                                            1.0, 10.0, 0.5, init_thick * 1000.0)
            s_margin = server.gui.add_slider("contact margin [mm]", 0.0, 15.0, 0.1, round(init_margin * 1000.0, 1))
            bend_init = float(flex_cfg.get("bend_stiffness") or 0.0) if is_flex else 0.0
            plast_init = float(flex_cfg.get("bend_plasticity") or 0.0) if is_flex else 0.0
            s_bend = (server.gui.add_slider("bend stiffness [N/m]", 0.0, 30.0, 0.5, bend_init)
                      if is_flex else None)
            s_plast = (server.gui.add_slider("bend plasticity [1/s]", 0.0, 50.0, 1.0, plast_init)
                       if is_flex else None)
            s_fric = server.gui.add_slider("sheet friction", 0.05, 1.5, 0.02, init_fric)
            s_tfric = server.gui.add_slider("fingertip friction", 0.1, 2.0, 0.02, init_tfric)
            foam_on = bool(sc.foam.enabled)
            foam_s0 = float(sc.foam.solref[0])
            chk_foam = server.gui.add_checkbox("foam soft (uncheck = rigid)", foam_on)
            s_foam = server.gui.add_slider("foam softness [s]", 0.005, 0.20, 0.005, foam_s0)
            damp_init = float(flex_cfg.damping) if is_flex else float(sh.hinge_damping)
            damp_max = 0.5 if not is_cloth else 0.05
            damp_step = 0.005 if not is_cloth else 0.0005
            s_damp = server.gui.add_slider("edge damping" if is_flex else "hinge damping",
                                           0.0, damp_max, damp_step, damp_init)
            btn_phys_reset = server.gui.add_button("Reset physics defaults")

        with server.gui.add_folder("Sim Perception (live)", expand_by_default=False):
            s_noise = server.gui.add_slider("depth noise [mm]", 0.0, 10.0, 0.5, float(sh.depth_noise_m) * 1000.0)
            s_drop = server.gui.add_slider("drop fraction", 0.0, 0.6, 0.02, float(sh.drop_frac))

    def sync_gizmo_from_sliders(_=None) -> None:
        if syncing[0]:
            return
        syncing[0] = True
        try:
            p, q = pose_to_env(sx.value, sy.value, syaw.value)
            gizmo.position, gizmo.wxyz = p, q
        finally:
            syncing[0] = False

    def sync_sliders_from_gizmo(_) -> None:
        if syncing[0]:
            return
        syncing[0] = True
        try:
            pb, qb = env_to_base(spec, np.asarray(gizmo.position, float), np.asarray(gizmo.wxyz, float))
            x = float(np.clip(pb[0], x_min, x_max))
            y = float(np.clip(pb[1], y_min, y_max))
            yaw = float(np.degrees(2.0 * np.arctan2(qb[3], qb[0])))
            yaw = ((yaw + 180.0) % 360.0) - 180.0
            sx.value, sy.value, syaw.value = round(x, 3), round(y, 3), round(yaw, 1)
            p, q = pose_to_env(x, y, yaw)
            gizmo.position, gizmo.wxyz = p, q
        finally:
            syncing[0] = False

    show_live.on_update(lambda _: (setattr(live_stat, "visible", show_live.value),
                                   setattr(live_mov, "visible", show_live.value)))
    show_gizmo.on_update(lambda _: setattr(gizmo, "visible", show_gizmo.value))
    for sl in (sx, sy, syaw):
        sl.on_update(sync_gizmo_from_sliders)
    gizmo.on_update(sync_sliders_from_gizmo)

    def send_physics(_=None) -> None:
        extra = ({"bend_stiffness": float(s_bend.value), "bend_plasticity": float(s_plast.value)}
                 if s_bend is not None else {})
        publish("physics",
                thickness=float(s_thick.value) / 1000.0,
                sheet_friction=float(s_fric.value),
                fingertip_friction=float(s_tfric.value),
                contact_margin=float(s_margin.value) / 1000.0,
                damping=float(s_damp.value),
                foam_solref=float(s_foam.value) if chk_foam.value else 0.002,
                **extra)

    def send_perception(_=None) -> None:
        publish("perception",
                depth_noise_m=float(s_noise.value) / 1000.0,
                drop_frac=float(s_drop.value))

    @btn_reset.on_click
    def _(_):
        chk_pause.value = False
        publish("reset_run", pose=[float(sx.value), float(sy.value), float(syaw.value)])

    @btn_rand.on_click
    def _(_):
        r, a = float(sh.random_xy_m), float(sh.random_yaw_deg)
        x = float(np.clip(base_pose[0] + rng.uniform(-r, r), x_min, x_max))
        y = float(np.clip(base_pose[1] + rng.uniform(-r, r), y_min, y_max))
        yaw = ((base_pose[2] + rng.uniform(-a, a) + 180.0) % 360.0) - 180.0
        sx.value, sy.value, syaw.value = round(x, 3), round(y, 3), round(yaw, 1)
        chk_pause.value = False
        publish("random_run", pose=[x, y, yaw])

    @btn_place.on_click
    def _(_):
        chk_pause.value = True
        publish("place_only", pose=[float(sx.value), float(sy.value), float(syaw.value)])

    chk_pause.on_update(lambda _: publish("pause", paused=bool(chk_pause.value)))
    chk_repeat.on_update(lambda _: publish("auto_repeat", enabled=bool(chk_repeat.value)))

    for ctrl in [c for c in (s_thick, s_bend, s_plast, s_fric, s_tfric, s_margin, chk_foam, s_foam, s_damp) if c is not None]:
        ctrl.on_update(send_physics)
    for ctrl in (s_noise, s_drop):
        ctrl.on_update(send_perception)

    @btn_phys_reset.on_click
    def _(_):
        s_thick.value = init_thick * 1000.0
        if s_bend is not None:
            s_bend.value = bend_init
            s_plast.value = plast_init
        s_fric.value = init_fric
        s_tfric.value = init_tfric
        s_margin.value = init_margin * 1000.0
        chk_foam.value = foam_on
        s_foam.value = foam_s0
        s_damp.value = damp_init
        send_physics()

    def update() -> None:
        st = recv_latest(state_sub)
        if st is None:
            return
        qpos = np.asarray(st["qpos"], float)
        vis = bool(show_live.value)
        thick_m = float(s_thick.value) / 1000.0
        with server.atomic():
            if is_vol:
                cl = live_info["cloth"]
                verts_env = _env_points(spec, cl.rest + qpos[cl.slide])
                live_stat.vertices = verts_env
                live_mov.vertices = verts_env
            elif is_cloth:
                cl = live_info["cloth"]
                verts_env = _env_points(spec, cl.rest + qpos[cl.slide])
                live_stat.vertices = live_info["extrude"](verts_env, live_info["stat_elems"], thick_m)
                live_mov.vertices = live_info["extrude"](verts_env, live_info["mov_elems"], thick_m)
            else:
                f, h, half = live_info["free"], live_info["hinge"], live_info["half"]
                p_s, q_s = qpos[f:f + 3], qpos[f + 3:f + 7]
                th = float(qpos[h])
                q_m = quat_mul(q_s, np.array([np.cos(th / 2.0), 0.0, -np.sin(th / 2.0), 0.0]))
                z_scale = max(0.1, thick_m / live_info["vis_h"])
                live_stat.scale = (1.0, 1.0, z_scale)
                live_mov.scale = (1.0, 1.0, z_scale)
                live_stat.position, live_stat.wxyz = base_to_env(
                    spec, p_s + quat_apply(q_s, np.array([-half / 2.0, 0.0, 0.0])), q_s)
                live_mov.position, live_mov.wxyz = base_to_env(
                    spec, p_s + quat_apply(q_m, np.array([half / 2.0, 0.0, 0.0])), q_m)
            live_stat.visible = vis
            live_mov.visible = vis

    def close() -> None:
        pub.close(linger=0)
        state_sub.close(linger=0)

    print(f"[viewer] Sim Scene controls + live {sh.kind} mesh active (sim_control on port {port})", flush=True)
    return {"update": update, "close": close}


def add_object_controls(server, cfg, spec):
    """Sim eraser panel (robot.arm=sim, robot.sim.object.enabled, robot.sim.control_port): the rigid object's
    live pose, reset / place it, and its physics, as `sim_control` messages robot.py applies to the sim
    (robot_sim.SimWorld.reset_object / set_object_params). Returns a dict with close()/update() or None."""
    if OmegaConf.select(cfg, "robot.arm", default=None) != "sim":
        return None
    ob = OmegaConf.select(cfg, "robot.sim.object", default=None)
    port = OmegaConf.select(cfg, "robot.sim.control_port", default=None)
    if ob is None or not ob.get("enabled", False) or not port:
        return None
    sc = cfg.robot.sim
    start = np.asarray([float(v) for v in ob.pose], float)
    start[3:] /= np.linalg.norm(start[3:])
    top = float(sc.table.table_top_z)
    # the sim's foam pad (its top = the table top the sim uses), drawn over training's table
    (x0, x1), (y0, y1) = (tuple(float(v) for v in sc.table.table_x), tuple(float(v) for v in sc.table.table_y))
    if sc.foam.enabled:
        th = float(sc.foam.thickness)
        if sc.foam.get("size") is not None:       # a pad of its own size on the bare table (robot_sim.build_world)
            (fx, fy), (sx, sy) = (float(v) for v in sc.foam.center), (float(v) for v in sc.foam.size)
            pos, _ = base_to_env(spec, np.array([(x0 + x1) / 2, (y0 + y1) / 2, top - th - 0.01]), IDENTITY)
            server.scene.add_box("/sim_table", dimensions=(x1 - x0, y1 - y0, 0.02), position=tuple(pos),
                                 color=(0.62, 0.48, 0.34), opacity=1.0)
            # the real table replaces training's (0.28 m, 47.5 x 40 cm): drawn both, they overlap at the pad's foot
            server.scene.add_box("/table", dimensions=spec["table_size"], position=spec["table_pos_env"],
                                 color=(0.55, 0.45, 0.35), visible=False)
        else:
            (fx, fy), (sx, sy) = ((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0, y1 - y0)
        pos, _ = base_to_env(spec, np.array([fx, fy, top - th / 2]), IDENTITY)
        server.scene.add_box("/sim_foam", dimensions=(sx, sy, th), position=tuple(pos),
                             color=(0.12, 0.12, 0.12), opacity=0.95)
    pub = open_publisher(int(port))
    state_sub = open_subscriber(cfg.bus.host, int(sc.state_port), "sim_state")
    seq = [0]

    def publish(action: str, **fields) -> None:
        seq[0] += 1
        send(pub, "sim_control", {"seq": seq[0], "t": time.time(), "action": action, **fields})

    with server.gui.add_folder("Sim eraser"):
        readout = server.gui.add_markdown("waiting for sim_state ...")
        reset = server.gui.add_button("Reset scene (robot home, eraser at start)")
        x = server.gui.add_slider("x (m)", min=-0.30, max=0.30, step=0.005, initial_value=float(start[0]))
        y = server.gui.add_slider("y (m)", min=-0.80, max=-0.35, step=0.005, initial_value=float(start[1]))
        yaw = server.gui.add_slider("turn (deg)", min=-180.0, max=180.0, step=5.0, initial_value=0.0)
        reset_here = server.gui.add_button("Reset scene (robot home, eraser at x, y, turn)")
        place = server.gui.add_button("Move eraser only (x, y, turn)")
        fric = server.gui.add_slider("friction on foam", min=0.1, max=2.5, step=0.05, initial_value=float(ob.friction))
        tip = server.gui.add_slider("fingertip friction", min=0.1, max=2.5, step=0.05,
                                    initial_value=float(ob.fingertip_friction))
        mass = server.gui.add_slider("mass (g)", min=10.0, max=400.0, step=5.0, initial_value=float(ob.mass) * 1e3)
        apply = server.gui.add_button("Apply physics")

    def slider_pose() -> list:
        a = np.radians(yaw.value) / 2.0
        q = quat_mul(np.array([np.cos(a), 0.0, 0.0, np.sin(a)]), start[3:])      # the start's, turned about base z
        return [x.value, y.value, float(start[2]), *q.tolist()]

    @reset.on_click
    def _(_) -> None:
        x.value, y.value, yaw.value = float(start[0]), float(start[1]), 0.0
        publish("scene_reset", pose=start.tolist())

    @reset_here.on_click
    def _(_) -> None:
        publish("scene_reset", pose=slider_pose())

    @place.on_click
    def _(_) -> None:
        publish("object_reset", pose=slider_pose())

    @apply.on_click
    def _(_) -> None:
        publish("object_physics", friction=fric.value, fingertip_friction=tip.value, mass=mass.value / 1e3)

    def update() -> None:
        msg = recv_latest(state_sub)
        if msg is not None and msg.get("object") is not None:
            o = msg["object"]
            readout.content = (f"eraser x **{o[0]:+.3f}** y **{o[1]:+.3f}** z **{o[2]:.3f}** m  \n"
                               f"{100 * (o[2] - start[2]):+.1f} cm from its rest height")

    def close() -> None:
        pub.close(linger=0)
        state_sub.close(linger=0)

    print(f"[viewer] Sim eraser controls active (sim_control on port {port})", flush=True)
    return {"update": update, "close": close}


def main() -> None:
    import viser

    cfg = load_config()
    vc = cfg.viewer
    spec = load_spec(repo_path(cfg.spec_path))
    tolerance = success_tolerance(cfg, spec)

    server = viser.ViserServer(host="0.0.0.0", port=vc.port)
    scene = build_scene(server, spec, object_meshes(cfg, allow_missing=True))
    sim_ctrl = add_sim_controls(server, cfg, spec, scene)
    obj_ctrl = add_object_controls(server, cfg, spec)
    subs = {topic: open_subscriber(cfg.bus.host, cfg.bus[port], topic) for topic, port in TOPIC_PORTS.items()}
    cloud_sub = (open_subscriber(cfg.bus.host, cfg.bus[CLOUD_PORT], CLOUD_TOPIC, latest_only=False)
                 if CLOUD_PORT in cfg.bus else None)
    topics = list(TOPIC_PORTS) + ([CLOUD_TOPIC] if cloud_sub is not None else [])
    last = dict.fromkeys(topics)                       # newest message per topic
    counts = dict.fromkeys(topics, 0)                  # messages since t_rate
    t_rate = time.time()
    print(f"[viewer] http://localhost:{vc.port}", flush=True)

    try:
        while True:
            t0 = time.perf_counter()
            new = {}
            for topic, sub in subs.items():
                m = recv_latest(sub)
                if m is not None:
                    new[topic] = last[topic] = m
                    counts[topic] += 1
            while cloud_sub is not None and (m := recv_cloud(cloud_sub)) is not None:   # all queued: the rate
                new[CLOUD_TOPIC] = last[CLOUD_TOPIC] = m
                counts[CLOUD_TOPIC] += 1
                if len(m["xyz"]):
                    remember_cloud(scene, spec, m)   # each, for the policy's taken_idx
            if new:
                draw(server, scene, spec, last)
            if sim_ctrl is not None:
                sim_ctrl["update"]()
            if obj_ctrl is not None:
                obj_ctrl["update"]()
            if "camera_image" in new:
                scene["image"].image = decode_jpeg(new["camera_image"]["jpeg"])

            now = time.time()
            if now - t_rate >= 1.0:
                rates = {k: v / (now - t_rate) for k, v in counts.items()}
                counts, t_rate = dict.fromkeys(topics, 0), now
                scene["status"].content = status_text(spec, last, rates, vc.stale_s, tolerance)

            time.sleep(max(0.0, 1.0 / vc.hz - (time.perf_counter() - t0)))
    finally:
        if sim_ctrl is not None:
            sim_ctrl["close"]()
        if obj_ctrl is not None:
            obj_ctrl["close"]()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
