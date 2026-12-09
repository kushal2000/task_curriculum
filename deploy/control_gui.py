"""basic_control.py's page (viser): play with the arm and hand by hand. basic_control starts it (control.gui);
it only sends command lines, so basic_control's checks (joint limits, step size, the workspace along the path,
one move at a time) apply to everything sent from here.

    http://<robot PC>:8095 (control.gui_port)

  - the robot as measured, the table, the workspace (the box the hand stays in: deploy/utils/workspace.py)
  - a ghost at the sliders' pose: green inside the workspace, red outside, its samples that are out in red
  - sliders: 7 arm joints, the hand's close (0 open .. 1 closed) and its 20 joints; nothing moves until
    "move to the ghost"
  - nudge: one arm joint by +- step; home; open / close the hand; STOP (holds where it is)

Its own process: drawing the robot costs ms, which in basic_control would stall the arm's 1 kHz torque loop.
"""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for deploy.*
from deploy.basic_control import STATUS_TOPIC, LIMIT_MARGIN_DEG, closed_pose   # noqa: E402
from deploy.utils.config import REPO, load_config, repo_path                  # noqa: E402
from deploy.utils.link import open_subscriber, recv_latest                    # noqa: E402
from deploy.utils.spec import load_spec                                       # noqa: E402
from deploy.utils.workspace import Workspace                                  # noqa: E402

MESH_DIR = REPO / "assets" / "flexiv_wuji"   # the URDF's mesh paths are relative to it
HZ = 20.0
GREEN, RED = (0.15, 0.85, 0.35, 0.35), (0.95, 0.2, 0.2, 0.35)


def main() -> None:
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    cfg = load_config()
    cc, wc = cfg.control, cfg.workspace
    spec = load_spec(repo_path(cfg.spec_path))
    names = list(spec["joint_names"])
    ws = Workspace(spec, wc)

    push = zmq.Context.instance().socket(zmq.PUSH)
    push.connect(f"tcp://{cfg.bus.host}:{cc.command_port}")
    lock = threading.Lock()

    def send(line: str) -> None:
        with lock:
            push.send_string(line)

    server = viser.ViserServer(host="0.0.0.0", port=cc.gui_port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/floor", width=2.0, height=2.0, cell_size=0.25)
    # the scene is the robot base frame
    (x0, x1), (y0, y1), top = map(float, wc.table_x), map(float, wc.table_y), float(wc.table_top_z)
    server.scene.add_box("/table", color=(140, 110, 85), dimensions=(x1 - x0, y1 - y0, 0.04),
                         position=((x0 + x1) / 2, (y0 + y1) / 2, top - 0.02), opacity=0.8)
    i = float(wc.hand_inset_m)
    server.scene.add_box("/workspace", color=(60, 160, 255), wireframe=True,
                         dimensions=(x1 - x0 - 2 * i, y1 - y0 - 2 * i, float(wc.ceiling_m) - float(wc.clearance_m)),
                         position=((x0 + x1) / 2, (y0 + y1) / 2, top + (float(wc.clearance_m) + float(wc.ceiling_m)) / 2))

    def urdf():
        return yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_collision_scene_graph=False)

    robot = ViserUrdf(server, urdf(), root_node_name="/measured")
    ghosts = {"in": ViserUrdf(server, urdf(), root_node_name="/ghost_in", mesh_color_override=GREEN),
              "out": ViserUrdf(server, urdf(), root_node_name="/ghost_out", mesh_color_override=RED)}
    order = [names.index(j) for j in robot.get_actuated_joint_names()]   # viser's joint order -> spec index
    out_points = server.scene.add_point_cloud("/ghost_out_points", points=np.zeros((1, 3), np.float32),
                                              colors=(255, 0, 0), point_size=0.008, visible=False)

    # ---- the panel
    status = server.gui.add_markdown("waiting for basic_control's joint_state ...")
    with server.gui.add_folder("Move"):
        go = server.gui.add_button("move to the ghost", color="green", icon=viser.Icon.PLAYER_PLAY)
        stop = server.gui.add_button("STOP (hold here)", color="red", icon=viser.Icon.PLAYER_STOP)
        home = server.gui.add_button("home", icon=viser.Icon.HOME)
        sync = server.gui.add_button("ghost = robot now", hint="the sliders to the measured pose")
        ghost_home = server.gui.add_button("ghost = home", hint="the sliders to home (spec default_q)")
    with server.gui.add_folder("Nudge an arm joint"):
        nudge_joint = server.gui.add_dropdown("joint", tuple(str(k) for k in range(1, 8)), initial_value="7")
        nudge_step = server.gui.add_slider("step [deg]", 0.5, 20.0, 0.5, 5.0)
        minus = server.gui.add_button("-", icon=viser.Icon.MINUS)
        plus = server.gui.add_button("+", icon=viser.Icon.PLUS)
    with server.gui.add_folder("Hand"):
        hand_open = server.gui.add_button("open hand now", hint="hand 0: home")
        hand_close = server.gui.add_button("close hand now", hint="hand 1: basic_control's CLOSED pose")
        close = server.gui.add_slider("ghost: close", 0.0, 1.0, 0.05, 0.0, hint="the hand sliders: 0 open .. 1 closed")
    sliders = []
    margin = LIMIT_MARGIN_DEG
    with server.gui.add_folder("Arm joints (ghost) [deg]"):
        for k in range(7):
            lo, hi = np.degrees(spec["joint_lower"][k]) + margin, np.degrees(spec["joint_upper"][k]) - margin
            lo, hi = np.ceil(lo * 2) / 2, np.floor(hi * 2) / 2      # on the 0.5 deg grid, inside the limits
            sliders.append(server.gui.add_slider(f"{k + 1} {names[k]}", float(lo), float(hi), 0.5,
                                                 float(np.clip(np.degrees(spec["default_q"][k]), lo, hi))))
    with server.gui.add_folder("Hand joints (ghost) [deg]", expand_by_default=False):
        for k in range(7, 27):
            lo, hi = np.degrees(spec["joint_lower"][k]), np.degrees(spec["joint_upper"][k])
            sliders.append(server.gui.add_slider(names[k].removeprefix("r_"), round(lo, 1), round(hi, 1), 0.5,
                                                 float(np.degrees(spec["default_q"][k]))))

    def set_sliders(q: np.ndarray) -> None:
        for s, v in zip(sliders, np.degrees(q)):
            s.value = float(np.clip(round(v * 2) / 2, s.min, s.max))

    def slider_q() -> np.ndarray:
        return np.radians([s.value for s in sliders])

    last = {"state": None, "status": None}
    home_q, closed_q = spec["default_q"], closed_pose(spec)

    go.on_click(lambda _: send("ghost " + " ".join(f"{v:.3f}" for v in np.degrees(slider_q()))))
    stop.on_click(lambda _: send("stop"))
    home.on_click(lambda _: send("home"))
    sync.on_click(lambda _: last["state"] is not None and set_sliders(last["state"]["q"]))
    ghost_home.on_click(lambda _: set_sliders(home_q))
    minus.on_click(lambda _: send(f"arm {nudge_joint.value} -{nudge_step.value}"))
    plus.on_click(lambda _: send(f"arm {nudge_joint.value} +{nudge_step.value}"))
    hand_open.on_click(lambda _: send("hand 0"))
    hand_close.on_click(lambda _: send("hand 1"))

    def on_close(_) -> None:
        q = slider_q()
        q[7:] = home_q[7:] + close.value * (closed_q[7:] - home_q[7:])
        set_sliders(q)

    close.on_update(on_close)

    state_sub = open_subscriber(cfg.bus.host, cfg.bus.joint_state_port, "joint_state")
    status_sub = open_subscriber(cfg.bus.host, cc.status_port, STATUS_TOPIC)
    print(f"[control_gui] http://localhost:{cc.gui_port}", flush=True)
    shown = None
    try:
        while True:
            t0 = time.perf_counter()
            if (m := recv_latest(state_sub)) is not None:
                if last["state"] is None:
                    set_sliders(m["q"])           # the ghost starts where the robot is
                last["state"] = m
                robot.update_cfg(m["q"][order])
            if (m := recv_latest(status_sub)) is not None:
                last["status"] = m
                if m.get("error") or m.get("warning"):   # a refusal / warning: a popup, not only the status line
                    title, color = (("basic_control refused", "red") if m.get("error")
                                    else ("basic_control warning", "yellow"))
                    for client in server.get_clients().values():
                        client.add_notification(title, m["text"], color=color, auto_close_seconds=8.0)
            q = slider_q()
            if shown is None or not np.array_equal(q, shown):
                shown = q
                p, depth = ws.sample_depths(q)
                inside = bool((depth <= 0).all())
                ghosts["in"].show_visual, ghosts["out"].show_visual = inside, not inside
                ghosts["in" if inside else "out"].update_cfg(q[order])
                out_points.points = p[depth > 0].astype(np.float32) if not inside else np.zeros((1, 3), np.float32)
                out_points.visible = not inside
            st, msg = last["state"], last["status"]
            lines = []
            if st is not None:
                why = ws.check(st["q"])[1]
                lines.append("**robot**: " + ("inside the workspace" if why is None else f"OUTSIDE: {why}"))
            why = ws.check(shown)[1]
            lines.append("**ghost**: " + ("inside (green)" if why is None else f"OUTSIDE (red): {why}"))
            if msg is not None:
                lines.append(f"**basic_control** ({'moving' if msg['busy'] else 'idle'}): {msg['text']}")
            status.content = "  \n".join(lines)
            time.sleep(max(0.0, 1.0 / HZ - (time.perf_counter() - t0)))
    finally:      # viser's server threads would keep the process alive after Ctrl-C / SIGINT
        server.stop()
        for sock in (push, state_sub, status_sub):
            sock.close(linger=0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
