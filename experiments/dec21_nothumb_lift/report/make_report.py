"""Build report/index.html and report/robot.json (the artifact) from results/pinch_ik.json and the URDF meshes.

    .venv_isaacsim/bin/python experiments/dec21_nothumb_lift/report/make_report.py
"""

import base64
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "pinch_ik.json"
REPO = HERE.parents[2]
URDF = REPO / "assets" / "flexiv_wuji" / "rizon4s_right_wuji_real_limits.urdf"


def build_meshes() -> dict:
    """The URDF's visual meshes, each in its link frame, simplified by snapping vertices to a grid (1 mm for
    the hand, 2 mm for the arm), as one float32 positions + uint32 indices buffer, base64 in robot.json (the artifact serves no .bin); returns the header."""
    root = ET.parse(URDF).getroot()
    pos, idx, links = [], [], []
    nv = ni = 0
    for link in root.findall("link"):
        vis = link.find("visual")
        if vis is None:
            continue
        name = link.get("name")
        m = trimesh.load(URDF.parent / vis.find("geometry/mesh").get("filename"), force="mesh")
        assert vis.find("origin") is None or vis.find("origin").get("xyz").split() == ["0", "0", "0"]
        grid = 0.001 if name.startswith("r_") else 0.002
        m = trimesh.Trimesh(np.round(m.vertices / grid) * grid, m.faces, process=True)
        m.update_faces(m.nondegenerate_faces())
        m.remove_unreferenced_vertices()
        rgba = link.find("visual/material/color")
        color = [float(v) for v in rgba.get("rgba").split()[:3]] if rgba is not None else [0.86, 0.87, 0.88]
        links.append(dict(name=name, color=color, v=[nv, len(m.vertices)], i=[ni, 3 * len(m.faces)]))
        pos.append(m.vertices.astype(np.float32).ravel())
        idx.append(m.faces.astype(np.uint32).ravel())
        nv += len(m.vertices)
        ni += 3 * len(m.faces)
    pos, idx = np.concatenate(pos), np.concatenate(idx)
    blob = base64.b64encode(pos.tobytes() + idx.tobytes()).decode()
    (HERE / "robot.json").write_text(json.dumps({"b64": blob}))
    print(f"wrote {HERE / 'robot.json'}: {nv} vertices, {ni // 3} faces, {len(blob) / 1e6:.1f} MB")
    return dict(links=links, n_pos=int(pos.size), n_idx=int(idx.size))


def check_frames(frames: dict, pts, kind) -> float:
    """[mm] median distance from the stored hand surface points to the hand meshes placed by ``frames``."""
    root = ET.parse(URDF).getroot()
    verts = []
    for link in root.findall("link"):
        vis = link.find("visual")
        if vis is None or not link.get("name").startswith("r_") or link.get("name") not in frames:
            continue
        m = trimesh.load(URDF.parent / vis.find("geometry/mesh").get("filename"), force="mesh")
        f = np.array(frames[link.get("name")])
        verts.append(m.vertices @ f[:9].reshape(3, 3).T + f[9:])
    tree = trimesh.proximity.cKDTree(np.concatenate(verts))
    hand = np.array([p for p, k in zip(pts, kind) if k <= 4]) / 1e3
    return float(np.median(tree.query(hand)[0]) * 1e3)

NAMES = {
    "top_to_bottom": ("从上往下", "抬起的半边在远离机器人一侧"),
    "bottom_to_top": ("从下往上", "抬起的半边在靠机器人一侧"),
    "left_to_right": ("从左往右", "抬起的半边在机器人左手边"),
    "right_to_left": ("从右往左", "抬起的半边在机器人右手边"),
}

d = json.loads(RES.read_text())
meta = d["meta"]
dirs = []
for key, v in d["directions"].items():
    modes = {}
    for mode in ("touch", "above"):
        r = v[mode]
        b = r["best"]
        err = check_frames(b["links"], b["points"], b["kind"])
        print(f"{key} {mode}: link frames vs the stored surface points, median {err:.2f} mm")
        assert err < 2.0
        frames = {k: [round(x, 5) for x in f] for k, f in b["links"].items()}
        modes[mode] = dict(feasible=r["feasible"], hist=r["fingers_hist"], ok=b["ok"], finger_mm=b["finger_mm"],
                           thumb_mm=b["thumb_mm"], plate_mm=b["plate_mm"], floor_mm=b["floor_mm"], self_mm=b["self_mm"], frames=frames)
    dirs.append(dict(key=key, name=NAMES[key][0], desc=NAMES[key][1], m=v["m"], sim=v["sim_check"], **modes))

data = dict(dirs=dirs, restarts=meta["restarts"], deg=meta["raise_deg"], half=meta["plate_half_side"], mesh=build_meshes())
html = (HERE / "template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
(HERE / "index.html").write_text(html)
print(f"wrote {HERE / 'index.html'} ({len(html) / 1e3:.0f} kB)")
