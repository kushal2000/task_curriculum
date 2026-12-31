"""The stiffness video's strips row (S 0.5, 8 strips): render_mujoco.py unchanged, on a copy of the recording in which
the fold angle is the centre crease's alone (not the mean over all right-hand hinges) and the left strips are drawn 0.4 mm
lower (folded plates share one plane and flicker). One colour per strip, a low camera that looks along the creases.

    render_strips.py <results/strips_*_<cm>cm> <out.mp4> <label> <distance m> <azimuth deg> <elevation deg> [last frame]"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

src, out, label, distance, azimuth, elevation = Path(sys.argv[1]), *sys.argv[2:7]
last, ENV = "390", sys.argv[7]
JOINTS = {3: ["l2", "r1", "r2"], 7: ["l2", "r1", "l3", "r2", "r3", "r4", "r5"]}      # the order the probe printed (strips_d0, strips_d2)
copy = src.with_name(src.name + "_render")
copy.mkdir(exist_ok=True)
meta = json.loads((src / "meta.json").read_text())
meta["moving_hinge"] = [c == "r1" for c in [h.split("_")[-1] for h in meta["hinges"]]]
(copy / "meta.json").write_text(json.dumps(meta))
(copy / "release_175.npz").write_bytes((src / "release_175.npz").read_bytes())
rec = pickle.load(open(src / "release_175_rec.pkl", "rb"))


def lowered(env):
    return [(k, n, v - np.array([0, 0, 4e-4], v.dtype) if kind == "object" and re.search(r"l\d", n) else v, f, kind, c) for k, n, v, f, kind, c in env]


shapes = rec["shapes"]
rec["shapes"] = {e: lowered(s) for e, s in shapes.items()} if isinstance(shapes, dict) else [lowered(s) for s in shapes]
pickle.dump(rec, open(copy / "release_175_rec.pkl", "wb"))
code = (Path(__file__).resolve().parents[1] / "dec23_hinge_bounce/render_mujoco.py").read_text()
colours = [[0.96, 0.72, 0.16], [0.35, 0.70, 0.35], [0.55, 0.35, 0.20], [0.86, 0.20, 0.13], [0.20, 0.45, 0.90], [0.95, 0.50, 0.70], [0.10, 0.70, 0.70], [0.55, 0.30, 0.75], [0.35, 0.35, 0.40], [0.75, 0.85, 0.30]]
code, n = re.subn(r"(?m)^PALETTE = .*$", f"PALETTE = {colours}", code)
code, m = re.subn(re.escape("far.lookat[:] = c + [0, 0, 0.05]"), "far.lookat[:] = c + [0, 0, 0.01]", code)
assert n == m == 1
sys.argv = ["render_mujoco.py", str(copy / "release_175_rec.pkl"), out, "--envs", ENV, "--labels", label, "--by_plate", "--views", "far", "--no_robot", "--no_shell",
            "--cols", "1", "--w", "480", "--h", "296", "--far", distance, azimuth, elevation, "--frames", "0", last]
exec(compile(code, "render_mujoco.py", "exec"), {"__name__": "__main__", "__file__": "render_mujoco.py"})
