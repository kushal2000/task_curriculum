"""Today's real runs and their sim rollouts as files for a three.js playback page.

    .venv_deploy/bin/python deploy/simtoolreal/checks/export_web.py <recordings dir> <out dir> [--fps 30]

Writes <out>/robot.json + robot_mesh.json (the URDF's kinematic tree and its visual meshes, thinned by
vertex clustering: base64 of little-endian float32 positions then uint32 indices, per mesh), <out>/runs.json (one line per run: the
summary compare_run.py prints), <out>/runs/<name>.json (joints, eraser and goal poses, keypoint distance on
one clock, t = 0 at the policy's first step, env frame) and <out>/runs/<name>.mp4 (the camera on the same
clock, starting at runs.json's cam_start). Also <out>/sheets/<name>.jpg: camera frames through the run, for
reading what happened.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from compare_run import MESH, MESH_DIR, load_run, series                 # noqa: E402
from deploy.utils.spec import table_boxes                                  # noqa: E402
from deploy.utils.video import VideoWriter                                # noqa: E402

PRE = 0.5          # s of camera before the policy's first step


def cluster(v: np.ndarray, f: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices in the same cell of a grid; drop faces that collapse."""
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    nv = np.zeros((n, 3))
    np.add.at(nv, inv, v)
    nv /= np.bincount(inv, minlength=n)[:, None]
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = np.unique(nf[ok], axis=0)
    return nv.astype(np.float32), nf.astype(np.uint32)


def export_robot(spec: dict, out: Path) -> None:
    import trimesh
    import yourdfpy
    u = yourdfpy.URDF.load(spec["urdf_path"], mesh_dir=str(MESH_DIR), build_collision_scene_graph=False)
    joints = [{"name": j.name, "type": j.type, "parent": j.parent, "child": j.child,
               "origin": (j.origin if j.origin is not None else np.eye(4)).T.ravel().round(6).tolist(),
               "axis": [float(a) for a in (j.axis if j.axis is not None else (0, 0, 1))],
               "mimic": [j.mimic.joint, j.mimic.multiplier, j.mimic.offset] if j.mimic else None}
              for j in u.joint_map.values()]
    blobs, visuals, off = [], [], 0
    for link in u.link_map.values():
        for vis in link.visuals:
            g = vis.geometry.mesh
            m = trimesh.load(MESH_DIR / g.filename, force="mesh")
            v = np.asarray(m.vertices) * (np.asarray(g.scale) if g.scale is not None else 1.0)
            T = vis.origin if vis.origin is not None else np.eye(4)
            v = v @ T[:3, :3].T + T[:3, 3]
            hand = link.name.startswith("l_")
            v, f = cluster(v, np.asarray(m.faces), 0.0012 if hand else 0.004)
            mat = vis.material
            color = (list(mat.color.rgba[:3]) if mat is not None and mat.color is not None else None)
            visuals.append({"link": link.name, "nv": len(v), "nf": len(f), "off": off, "hand": hand,
                            "ring": Path(g.filename).name == "ring.obj", "color": color})
            b = v.tobytes() + f.tobytes()
            blobs.append(b)
            off += len(b)
    em = trimesh.load(MESH, force="mesh")
    ev, ef = em.vertices.astype(np.float32), em.faces.astype(np.uint32)
    eraser = {"nv": len(ev), "nf": len(ef), "off": off}
    blobs.append(ev.tobytes() + ef.tobytes())
    import base64
    (out / "robot_mesh.json").write_text(json.dumps({"b64": base64.b64encode(b"".join(blobs)).decode()}))
    (out / "robot.json").write_text(json.dumps({
        "joints": joints, "visuals": visuals, "eraser": eraser, "root": u.base_link,
        "joint_names": list(spec["joint_names"]), "root_pos": spec["robot_root_pos_env"].tolist(),
        # the real table: every box (the slab, then the foam pad); table_size / table_pos: the slab, for pages
        # that draw one box
        "table_boxes": [{"pos": c.tolist(), "size": s.tolist()} for c, s in table_boxes(spec)],
        "table_size": table_boxes(spec)[0][1].tolist(), "table_pos": table_boxes(spec)[0][0].tolist()}))
    print(f"[web] robot: {len(visuals)} meshes, {sum(x['nf'] for x in visuals)} faces, {off / 1e6:.1f} MB")


def r4(a) -> list:
    return np.round(np.asarray(a, dtype=float), 4).tolist()


def export_run(r: dict, out: Path, fps: float) -> dict:
    import cv2
    spec, sim = r["spec"], r["sim"]
    names = list(spec["joint_names"])
    order_sim = [list(sim["joint_names"]).index(j) for j in names]
    tol = float(r["tol"])
    sim_reach = np.flatnonzero(r["sim_kp"]["policy rollout"] <= tol)
    sim_hit = float(r["t_sim"][sim_reach[0]]) if len(sim_reach) else None
    T = max(r["o_t"][-1], (sim_hit or 6.0) + 1.5)
    T = float(min(T, r["t_sim"][-1], 14.0))
    t = np.arange(-PRE, T + 1e-9, 1 / fps)
    k = np.clip(np.round(t / r["dt"]).astype(int), 0, len(sim["q"]) - 1)
    after = r["o_t"] >= 0

    def first(kp, tt):
        i = np.flatnonzero(kp <= tol)
        return float(tt[i[0]]) if len(i) else None
    start_i = min(np.searchsorted(r["o_t"], 0.0), len(r["pos"]) - 1)
    off = 100 * (r["pos"][start_i] - sim["start_mesh_pos"])
    real_kp_after = r["kp"][after]
    name = r["path"].stem
    rec = {
        "name": name, "rollout": r["rollout"].parent.name, "t0": PRE, "fps": fps, "n": len(t),
        "policy_end": round(float(r["policy_end"]), 3), "tol": tol, "top": r["top"],
        "real": {"q": r4(series(r["q_t"], r["q"], t)), "pos": r4(series(r["o_t"], r["pos"], t)),
                 "quat": r4(series(r["o_t"], r["quat"], t)), "gpos": r4(series(r["g_t"], r["gpos"], t)),
                 "gquat": r4(series(r["g_t"], r["gquat"], t)), "kp": r4(series(r["o_t"], r["kp"], t))},
        "sim": {"q": r4(sim["q"][k][:, order_sim]), "pos": r4(sim["object_mesh_pos"][k]),
                "quat": r4(sim["object_quat"][k]), "gpos": r4(sim["goals_mesh_pos"][k]),
                "gquat": r4(sim["goals_quat"][k]), "kp": r4(r["sim_kp"]["policy rollout"][k])},
        "open": {"q": r4(sim["replay_q"][k][:, order_sim]), "pos": r4(sim["replay_object_mesh_pos"][k]),
                 "quat": r4(sim["replay_object_quat"][k]), "kp": r4(r["sim_kp"]["open loop replay"][k])},
    }
    summary = {
        "name": name, "rollout": rec["rollout"], "policy_end": rec["policy_end"],
        "start_off_cm": r4(off), "real_reach": first(real_kp_after, r["o_t"][after]), "sim_reach": sim_hit,
        "open_reach": first(r["sim_kp"]["open loop replay"], r["t_sim"]),
        "real_min_cm": round(100 * float(real_kp_after.min()), 1),
        "sim_min_cm": round(100 * float(r["sim_kp"]["policy rollout"].min()), 1),
        "open_min_cm": round(100 * float(r["sim_kp"]["open loop replay"].min()), 1),
        "real_max_z": round(float(r["pos"][after][:, 2].max()), 3),
        "start_z": round(float(r["pos"][start_i, 2]), 3), "goal_z": round(float(sim["goals_mesh_pos"][0, 2]), 3),
    }
    # camera, resampled onto the page's clock
    cam = r["camera"]
    if cam:
        _, img0 = cam.at(r["t0"] + T)
        h0, w0 = img0.shape[:2]
        W = 480
        H = int(round(h0 * W / w0 / 2) * 2)
        cfps = 15.0
        ct = np.arange(-PRE, T + 1e-9, 1 / cfps)
        vw = VideoWriter(out / "runs" / f"{name}.mp4", W, H, cfps, "libx264", 30)
        blank = np.zeros((H, W, 3), np.uint8)
        frames = []
        for x in ct:
            _, img = cam.at(r["t0"] + x)
            fr = blank if img is None else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            vw.write(np.ascontiguousarray(fr))
            frames.append(fr)
        vw.close()
        rec["cam"] = {"file": f"runs/{name}.mp4", "start": -PRE, "fps": cfps, "w": W, "h": H}
        # contact sheet: 16 frames from 0 to past the policy's end
        ts = np.linspace(0, min(T, r["policy_end"] + 1.0), 16)
        tiles = []
        for x in ts:
            fr = frames[int(np.clip(round((x + PRE) * cfps), 0, len(frames) - 1))].copy()
            cv2.putText(fr, f"{x:.1f}s kp{100 * series(r['o_t'], r['kp'], np.array([x]))[0]:.0f}cm z"
                            f"{series(r['o_t'], r['pos'], np.array([x]))[0][2]:.2f}",
                        (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            tiles.append(fr)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)])
        cv2.imwrite(str(out / "sheets" / f"{name}.jpg"), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    (out / "runs" / f"{name}.json").write_text(json.dumps(rec, separators=(",", ":")))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recordings", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()
    for d in ("runs", "sheets"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    summaries, skipped, robot_done = [], [], False
    for f in sorted(args.recordings.glob("*.jsonl")):
        r = load_run(f)
        if "error" in r:
            skipped.append({"name": f.stem, "why": r["error"]})
            print(f"[web] {f.stem}: skipped ({r['error']})", flush=True)
            continue
        if not robot_done:
            export_robot(r["spec"], args.out)
            robot_done = True
        summaries.append(export_run(r, args.out, args.fps))
        print(f"[web] {f.stem}: {summaries[-1]}", flush=True)
    (args.out / "runs.json").write_text(json.dumps({"runs": summaries, "skipped": skipped}, indent=1))


if __name__ == "__main__":
    main()
