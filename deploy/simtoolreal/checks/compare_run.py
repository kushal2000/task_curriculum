"""Real runs (recorder.py .jsonl) next to the sim rollouts their goals came from (goals.from_rollout's
openloop.npz), in viser, on one clock: t = 0 at the policy's first step in both.

    .venv_deploy/bin/python deploy/simtoolreal/checks/compare_run.py <recording.jsonl or dir> [...] \
        [--rollout <openloop.npz>] [--port 8093]

A directory means every .jsonl in it; "rescan" picks up recordings made since. The "run" dropdown switches
between them (a run whose policy never started, or with no goals.from_rollout, is listed but not shown).
Left: the real run (measured joints, FoundationPose's eraser in red, the goal in orange). Right (or on top,
"overlay"): the sim, either its closed-loop policy run or the open-loop replay of the saved targets (grey
eraser). The camera image is in the panel. Writes <recording>.compare.png for each run: eraser height and
keypoint distance to the goal (the run's success test: deploy.utils.observation.keypoint_distance) over
time, real vs sim, and prints a summary.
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
from deploy.nodes.playback import CameraSource, load_recording          # noqa: E402
from deploy.utils.config import REPO, repo_path                          # noqa: E402
from deploy.utils.observation import keypoint_distance                   # noqa: E402
from deploy.utils.spec import base_to_env, load_spec                     # noqa: E402
from deploy.nodes.viewer import add_table                                 # noqa: E402

MESH = HERE.parent / "objects" / "flat_eraser" / "flat_eraser.obj"
MESH_DIR = REPO / "assets" / "flexiv_wuji"
SIDE_BY_SIDE_X = 1.2          # m: the sim drawn this far along +x from the real run
SIMS = ("policy rollout", "open loop replay")


def series(times: np.ndarray, values: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The newest value at or before each of t (the first value before it starts)."""
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1)
    return values[i]


def load_run(path: Path, rollout: Path | None = None) -> dict:
    """A recording and its sim rollout as arrays on one clock (s from the policy's first step), env frame.
    {"error": why} if it cannot be compared."""
    from omegaconf import OmegaConf
    cfg, rec = load_recording(path)
    cfg = OmegaConf.create(cfg)
    spec = load_spec(repo_path(cfg.spec_path))
    if "joint_target" not in rec:
        return {"error": "the policy never ran (no joint_target)"}
    rollout = rollout or (repo_path(cfg.goals.from_rollout) if cfg.goals.from_rollout else None)
    if rollout is None or not Path(rollout).exists():
        return {"error": f"no sim rollout ({rollout or 'goals.from_rollout not set'})"}
    sim = np.load(rollout)
    t0 = rec["joint_target"][0][0]
    r = {"path": path, "spec": spec, "rec": rec, "rollout": Path(rollout), "t0": t0,
         "policy_end": rec["joint_target"][0][-1] - t0, "dt": float(sim["dt"]), "sim": sim}
    r["t_sim"] = np.arange(len(sim["q"])) * r["dt"]
    jt, jm = rec["joint_state"]
    r["q_t"], r["q"] = jt - t0, np.array([m["q"] for m in jm])
    ot, om = rec["object_pose"]
    poses = [base_to_env(spec, np.array(m["pos"]), np.array(m["quat_wxyz"])) for m in om]
    r["o_t"], r["pos"], r["quat"] = ot - t0, np.array([a for a, _ in poses]), np.array([b for _, b in poses])
    gt, gm = rec["goal_pose"]
    goals = [base_to_env(spec, np.array(m["pos"]), np.array(m["quat_wxyz"])) for m in gm]
    r["g_t"], r["gpos"], r["gquat"] = gt - t0, np.array([a for a, _ in goals]), np.array([b for _, b in goals])
    r["kp"] = np.array([keypoint_distance(spec, a, b, series(r["g_t"], r["gpos"], np.array([t]))[0],
                                          series(r["g_t"], r["gquat"], np.array([t]))[0])
                        for a, b, t in zip(r["pos"], r["quat"], r["o_t"])])
    r["sims"] = {"policy rollout": (sim["q"], sim["object_mesh_pos"], sim["object_quat"]),
                 "open loop replay": (sim["replay_q"], sim["replay_object_mesh_pos"], sim["replay_object_quat"])}
    r["sim_kp"] = {k: np.array([keypoint_distance(spec, a, b, g, gq) for a, b, g, gq in
                                zip(v[1], v[2], sim["goals_mesh_pos"], sim["goals_quat"])])
                   for k, v in r["sims"].items()}
    r["top"] = json.loads(str(sim["meta"])).get("table_top_env") if "meta" in sim.files else None   # recorded on

    tol = r["tol"] = float(cfg.goals.success_tolerance or 0.01) * spec["keypoint_scale"]
    after = r["o_t"] >= 0
    start_i = min(np.searchsorted(r["o_t"], 0.0), len(r["pos"]) - 1)
    off = 100 * (r["pos"][start_i] - sim["start_mesh_pos"])

    def first_below(kp, t):
        i = np.flatnonzero(kp <= tol)
        return f"{t[i[0]]:.2f} s" if len(i) else "never"
    r["lines"] = [
        f"**{path.stem}** vs {r['rollout'].parent.name}",
        f"real: policy ran {r['policy_end']:.2f} s; eraser start {off[0]:+.1f} / {off[1]:+.1f} / {off[2]:+.1f} cm "
        f"(x / y / z) from the sim's",
        f"within tolerance ({100 * tol:.1f} cm): real {first_below(r['kp'][after], r['o_t'][after])}, "
        f"sim policy {first_below(r['sim_kp']['policy rollout'], r['t_sim'])}, "
        f"open loop {first_below(r['sim_kp']['open loop replay'], r['t_sim'])}",
        f"closest: real {100 * r['kp'][after].min():.1f} cm, sim policy "
        f"{100 * r['sim_kp']['policy rollout'].min():.1f} cm, open loop {100 * r['sim_kp']['open loop replay'].min():.1f} cm",
    ]
    r["t_end"] = float(max(r["t_sim"][-1], r["o_t"][-1]))
    r["png"] = plot(r, tol)
    r["camera"] = CameraSource(path, rec)
    return r


def plot(r: dict, tol: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    after, sim, t_sim = r["o_t"] >= 0, r["sims"], r["t_sim"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(r["o_t"][after], r["pos"][after, 2], color="#c0392b", label="real (FoundationPose)")
    ax[0].plot(t_sim, sim["policy rollout"][1][:, 2], color="#2c3e50", label="sim policy")
    ax[0].plot(t_sim, sim["open loop replay"][1][:, 2], color="#7f8c8d", ls="--", label="sim open loop")
    ax[0].axhline(r["sim"]["goals_mesh_pos"][0, 2], color="#e67e22", lw=1, label="goal")
    ax[0].set_ylabel("eraser z, env (m)")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].plot(r["o_t"][after], 100 * r["kp"][after], color="#c0392b")
    ax[1].plot(t_sim, 100 * r["sim_kp"]["policy rollout"], color="#2c3e50")
    ax[1].plot(t_sim, 100 * r["sim_kp"]["open loop replay"], color="#7f8c8d", ls="--")
    ax[1].axhline(100 * tol, color="#27ae60", lw=1, label=f"tolerance {100 * tol:.1f} cm")
    ax[1].axvline(r["policy_end"], color="#c0392b", lw=1, ls=":", label="real policy stops")
    ax[1].set_ylabel("keypoint distance to goal (cm)")
    ax[1].set_xlabel("s from the policy's first step")
    ax[1].set_ylim(0, 40)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_xlim(0, r["t_end"])
    fig.suptitle(f"{r['path'].stem}  vs  {r['rollout'].parent.name}", fontsize=9)
    fig.tight_layout()
    png = r["path"].with_suffix(".compare.png")
    fig.savefig(png, dpi=120)
    plt.close(fig)
    return png


def main() -> None:
    import matplotlib.pyplot as plt
    import trimesh
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("paths", nargs="+", type=Path, help="recordings (.jsonl) or directories of them")
    p.add_argument("--rollout", type=Path, default=None, help="default: each run's goals.from_rollout")
    p.add_argument("--port", type=int, default=8093)
    args = p.parse_args()

    runs: dict[str, dict] = {}

    def scan() -> list[str]:
        """Load the recordings not loaded yet; returns the new names."""
        files = sorted({f for q in args.paths for f in (sorted(q.glob("*.jsonl")) if q.is_dir() else [q])})
        new = []
        for f in files:
            if f.stem in runs:
                continue
            try:
                runs[f.stem] = load_run(f, args.rollout)
            except Exception as e:     # e.g. a recording still being written
                print(f"[compare] {f.name}: not loaded ({type(e).__name__}: {e})", flush=True)
                continue
            r = runs[f.stem]
            if "error" in r:
                print(f"[compare] {f.name}: {r['error']}", flush=True)
            else:
                print("[compare] " + "\n[compare]   ".join(r["lines"]).replace("**", ""), flush=True)
            new.append(f.stem)
        return new

    scan()
    shown = [k for k, r in runs.items() if "error" not in r]
    if not shown:
        raise SystemExit("[compare] no run to compare")

    any_r = runs[shown[0]]
    spec = any_r["spec"]
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    mesh = trimesh.load(MESH, force="mesh")

    def urdf():
        return yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_collision_scene_graph=False)

    def side(name: str, x: float, eraser_color):
        base = server.scene.add_frame(f"/{name}", position=(x, 0, 0), show_axes=False)
        pad = add_table(server, spec, f"/{name}")   # the real table and its foam pad (the spec's)
        root = server.scene.add_frame(f"/{name}/robot_root", position=spec["robot_root_pos_env"],
                                      wxyz=spec["robot_root_quat_wxyz"], show_axes=False)
        robot = ViserUrdf(server, urdf(), root_node_name=root.name + "/q")
        obj = server.scene.add_mesh_simple(f"/{name}/eraser", vertices=mesh.vertices, faces=mesh.faces,
                                           color=eraser_color)
        goal = server.scene.add_mesh_simple(f"/{name}/goal", vertices=mesh.vertices, faces=mesh.faces,
                                            color=(0.95, 0.6, 0.1), opacity=0.4)
        server.scene.add_label(f"/{name}/label", name, position=(0, 0.1, 0.7))
        return base, pad, robot, obj, goal

    _, r_pad, r_robot, r_obj, r_goal = side("real", 0.0, (0.85, 0.15, 0.15))
    s_base, s_pad, s_robot, s_obj, s_goal = side("sim", SIDE_BY_SIDE_X, (0.6, 0.6, 0.6))
    order = [list(spec["joint_names"]).index(j) for j in r_robot.get_actuated_joint_names()]

    def label(k: str) -> str:
        return k if "error" not in runs[k] else f"{k} (not shown: {runs[k]['error']})"

    run_dd = server.gui.add_dropdown("run", tuple(label(k) for k in runs), initial_value=label(shown[-1]))
    rescan_btn = server.gui.add_button("rescan for new recordings")
    which = server.gui.add_dropdown("sim", SIMS)
    layout = server.gui.add_dropdown("layout", ("side by side", "overlay"))
    t_slider = server.gui.add_slider("t (s)", -1.0, 20.0, 0.01, 0.0)
    playing = server.gui.add_checkbox("playing", True)
    speed = server.gui.add_slider("speed", 0.1, 2.0, 0.1, 1.0)
    info = server.gui.add_markdown("")
    summary = server.gui.add_markdown("")
    cam_img = server.gui.add_image(np.zeros((240, 320, 3), np.uint8), label="camera")
    plot_img = server.gui.add_image(np.zeros((60, 90, 3), np.uint8), label="real vs sim")
    state = {"run": None, "cam_key": None}

    def select(_=None) -> None:
        k = run_dd.value.split(" (not shown")[0]
        r = runs[k]
        if "error" in r:
            summary.content = f"**{k}**: {r['error']}"
            return
        state["run"], state["cam_key"] = r, None
        state["order_sim"] = [list(r["sim"]["joint_names"]).index(j) for j in s_robot.get_actuated_joint_names()]
        t_slider.max = round(r["t_end"], 2)
        t_slider.value = 0.0
        note = ([] if r["top"] is not None and abs(r["top"] - float(spec["table_top_z_env"])) < 1e-3 else
                [f"**sim rollout recorded on a {r['top']} table, not the real foam pad "
                 f"({float(spec['table_top_z_env']):.3f})**: re-record it with record_lift.py"])
        summary.content = "  \n".join(r["lines"] + note)
        plot_img.image = plt.imread(r["png"])[:, :, :3]
        if not r["camera"]:
            cam_img.image = np.zeros((240, 320, 3), np.uint8)

    def rescan(_=None) -> None:
        new = scan()
        if new:
            current = run_dd.value
            run_dd.options = tuple(label(k) for k in runs)
            run_dd.value = current
            print(f"[compare] rescan: {len(new)} new: {', '.join(new)}", flush=True)

    run_dd.on_update(select)
    rescan_btn.on_click(rescan)
    layout.on_update(lambda _: setattr(s_base, "position",
                                       (0.0, 0, 0) if layout.value == "overlay" else (SIDE_BY_SIDE_X, 0, 0)))
    select()

    print(f"[compare] http://localhost:{args.port}  ({len(shown)} runs)", flush=True)
    last = time.time()
    while True:
        r = state["run"]
        now = time.time()
        if r is None:
            time.sleep(0.1)
            continue
        if playing.value:
            v = t_slider.value + (now - last) * speed.value
            t_slider.value = float(-1.0 if v > r["t_end"] else round(v, 2))
        last = now
        t = float(t_slider.value)
        tt = np.array([t])
        r_robot.update_cfg(series(r["q_t"], r["q"], tt)[0][order])
        r_obj.position, r_obj.wxyz = series(r["o_t"], r["pos"], tt)[0], series(r["o_t"], r["quat"], tt)[0]
        r_goal.position, r_goal.wxyz = series(r["g_t"], r["gpos"], tt)[0], series(r["g_t"], r["gquat"], tt)[0]
        q, opos, oquat = r["sims"][which.value]
        k = int(np.clip(round(t / r["dt"]), 0, len(q) - 1))
        s_robot.update_cfg(q[k][state["order_sim"]])
        s_obj.position, s_obj.wxyz = opos[k], oquat[k]
        s_goal.position, s_goal.wxyz = r["sim"]["goals_mesh_pos"][k], r["sim"]["goals_quat"][k]
        rk = series(r["o_t"], r["kp"], tt)[0]
        info.content = (f"**t = {t:.2f} s**{'  (real policy stopped)' if t > r['policy_end'] else ''}  \n"
                        f"keypoint distance to goal: real {100 * rk:.1f} cm, {which.value} "
                        f"{100 * r['sim_kp'][which.value][k]:.1f} cm")
        if r["camera"]:
            key, img = r["camera"].at(r["t0"] + t)
            if key is not None and key != state["cam_key"]:
                cam_img.image, state["cam_key"] = img, key
        time.sleep(1 / 30)


if __name__ == "__main__":
    main()
