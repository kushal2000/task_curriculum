"""View rollout_goals.py's sim rollouts in viser: pick a goal and one of its envs, play it.

    .venv_deploy/bin/python deploy/simtoolreal/checks/view_goal_rollouts.py <out dir> \\
        [--real_site deploy/simtoolreal/recordings/2026-12-15_site] [--port 8093]

Robot: solid = sim joints; green ghost = the targets sent. Eraser: grey = the sim's, orange = the goal.
The real table and pad (the spec's). --real_site (export_web.py's runs.json) adds what the real robot did
on the same goal, for comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))   # repo root, for deploy.*
from deploy.utils.config import REPO                    # noqa: E402
from deploy.utils.spec import load_spec                 # noqa: E402
from deploy.nodes.viewer import add_table                # noqa: E402

MESH = HERE.parent / "objects" / "flat_eraser" / "flat_eraser.obj"
MESH_DIR = REPO / "assets" / "flexiv_wuji"
SPEC = REPO / "deploy" / "simtoolreal" / "spec" / "spec_flexiv_wuji_left_hl.json"


def mesh_frame(pos: np.ndarray, quat: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Box-centre poses (..., 3), wxyz (..., 4) -> the mesh frame's position: centre - R(q) c."""
    w, x, y, z = (quat[..., i] for i in range(4))
    rc = np.stack([
        (1 - 2 * (y * y + z * z)) * c[0] + 2 * (x * y - w * z) * c[1] + 2 * (x * z + w * y) * c[2],
        2 * (x * y + w * z) * c[0] + (1 - 2 * (x * x + z * z)) * c[1] + 2 * (y * z - w * x) * c[2],
        2 * (x * z - w * y) * c[0] + 2 * (y * z + w * x) * c[1] + (1 - 2 * (x * x + y * y)) * c[2],
    ], axis=-1)
    return pos - rc


def real_runs(site: Path | None) -> dict[str, list[dict]]:
    """rollout name (top<i>) -> the real runs on its goal (export_web.py's runs.json)."""
    if site is None or not (site / "runs.json").exists():
        return {}
    out: dict[str, list[dict]] = {}
    for r in json.loads((site / "runs.json").read_text())["runs"]:
        out.setdefault(r["rollout"], []).append(r)
    return out


def main() -> None:
    import trimesh
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--real_site", type=Path, default=REPO / "deploy/simtoolreal/recordings/2026-12-15_site")
    p.add_argument("--port", type=int, default=8093)
    args = p.parse_args()

    z = np.load(args.out / "rollouts.npz")
    s = json.loads((args.out / "summary.json").read_text())
    names = [str(n) for n in z["goal_names"]]
    goal_of_env, dt = z["goal_of_env"], float(z["dt"])
    c = z["box_centre_in_mesh"]
    obj_mesh_pos = mesh_frame(z["object_pos"], z["object_quat"], c)              # (T, N, 3)
    goal_mesh_pos = mesh_frame(z["goal_pos"], z["goal_quat"], c)                 # (G, 3)
    q_all, tg_all, oq_all = z["q"], z["targets"], z["object_quat"]
    success, done, kp = z["success"], z["done"], z["kp_dist"]
    real = real_runs(args.real_site)

    spec = load_spec(SPEC)
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/floor", width=2.0, height=2.0, cell_size=0.25)
    add_table(server, spec)
    root = server.scene.add_frame("/robot_root", position=spec["robot_root_pos_env"],
                                  wxyz=spec["robot_root_quat_wxyz"], show_axes=False)

    def urdf():
        return yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_collision_scene_graph=False)

    robot = ViserUrdf(server, urdf(), root_node_name=root.name + "/q")
    ghost = ViserUrdf(server, urdf(), root_node_name=root.name + "/targets",
                      mesh_color_override=(0.15, 0.85, 0.35, 0.3))
    order = [list(spec["joint_names"]).index(j) for j in robot.get_actuated_joint_names()]
    assert list(z["joint_names"]) == list(spec["joint_names"]), "joint order differs from the spec's"
    mesh = trimesh.load(MESH, force="mesh")
    obj = server.scene.add_mesh_simple("/sim_object", vertices=mesh.vertices, faces=mesh.faces, color=(0.6, 0.6, 0.6))
    goal = server.scene.add_mesh_simple("/goal", vertices=mesh.vertices, faces=mesh.faces,
                                        color=(0.95, 0.6, 0.1), opacity=0.4)

    rows = {r["goal"]: r for r in s["per_goal"]}

    def label(g: str) -> str:
        r = rows[g]
        return f"{g}: sim {r['hit']}/{r['envs']} hit"

    labels = [label(g) for g in names]
    which = server.gui.add_dropdown("goal", tuple(labels))
    env_k = server.gui.add_slider("env of this goal", 0, s["repeats"] - 1, 1, 0)
    t_slider = server.gui.add_slider("step", 0, q_all.shape[0] - 1, 1, 0)
    playing = server.gui.add_checkbox("playing", True)
    speed = server.gui.add_slider("speed", 0.1, 2.0, 0.1, 1.0)
    info = server.gui.add_markdown("")
    with server.gui.add_folder("all goals", expand_by_default=False):
        lines = ["| goal | z | sim hit (1 cm) | 1st hit s | real 12-15, old policy |", "|---|---|---|---|---|"]
        for g in names:
            r = rows[g]
            rr = real.get(g, [])
            real_txt = ", ".join(f"{'within 1.5 cm' if x.get('real_reach') is not None else 'not within 1.5 cm'} "
                                 f"(closest {x.get('real_min_cm')} cm)" for x in rr) or "-"
            fh = r["first_hit_s_median"]
            lines.append(f"| {g} | {r['goal_pos_env'][2]:.3f} | {r['hit']}/{r['envs']} | "
                         f"{'-' if fh is None else f'{fh:.1f}'} | {real_txt} |")
        server.gui.add_markdown("\n".join(lines))

    def env_index() -> int:
        g = labels.index(which.value)
        return int(np.flatnonzero(goal_of_env == g)[int(env_k.value)])

    def refresh(_=None) -> None:
        g = labels.index(which.value)
        e = env_index()
        r = rows[names[g]]
        hit_t = np.flatnonzero(success[:, e])
        fell_t = np.flatnonzero(done[:, e])
        rr = real.get(names[g], [])
        real_txt = "".join(
            f"  \nreal {x['name'][:19]}: {'within 1.5 cm at %.1f s' % x['real_reach'] if x.get('real_reach') is not None else 'not reached'}, "
            f"closest {x.get('real_min_cm')} cm" for x in rr)
        info.content = (
            f"**{names[g]}** — goal {np.round(z['goal_pos'][g], 3).tolist()} (env), "
            f"{100 * (z['goal_pos'][g][2] - s['table_top_env']):.1f} cm above the pad  \n"
            f"sim, {Path(s['checkpoint']).parent.name}: {r['hit']}/{r['envs']} envs hit it, {r['fell']} fell; "
            f"median first hit {r['first_hit_s_median'] if r['first_hit_s_median'] is not None else '-'} s  \n"
            f"this env ({int(env_k.value)}): "
            + (f"first hit at {hit_t[0] * dt:.1f} s" if len(hit_t) else "never hit")
            + (f", FELL at {fell_t[0] * dt:.1f} s" if len(fell_t) else "")
            + f", closest {100 * kp[:, e].min():.1f} cm" + real_txt
            + f"  \nall: {s['envs_hit']}/{s['envs']} envs hit their goal")

    which.on_update(refresh)
    env_k.on_update(refresh)
    refresh()
    print(f"[view] http://localhost:{args.port}  ({len(names)} goals x {s['repeats']} envs)", flush=True)

    last, t_float = time.time(), 0.0
    while True:
        e = env_index()
        now = time.time()
        if playing.value:
            t_float = (t_float + (now - last) * speed.value / dt) % q_all.shape[0]
            t_slider.value = int(t_float)
        else:
            t_float = float(t_slider.value)
        last = now
        k = int(t_slider.value)
        robot.update_cfg(q_all[k, e][order])
        ghost.update_cfg(tg_all[k, e][order])
        obj.position, obj.wxyz = obj_mesh_pos[k, e], oq_all[k, e]
        g = goal_of_env[e]
        goal.position, goal.wxyz = goal_mesh_pos[g], z["goal_quat"][g]
        time.sleep(1 / 30)


if __name__ == "__main__":
    main()
