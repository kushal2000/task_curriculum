"""render_mujoco.py unchanged, on a copy of a box2 recording whose still plate is drawn 0.4 mm lower (without a shell the folded plates share one plane and flicker).
    render_folded.py <results dir> <phase> <out.mp4> <label>"""
import pickle
import sys
from pathlib import Path

import numpy as np

src, phase, out, label, ENV = Path(sys.argv[1]), *sys.argv[2:6]
copy = src.with_name(src.name + "_render")
copy.mkdir(exist_ok=True)
for name in ("meta.json", f"{phase}.npz"):
    (copy / name).write_bytes((src / name).read_bytes())
rec = pickle.load(open(src / f"{phase}_rec.pkl", "rb"))
rec["shapes"] = {e: [(k, n, v - np.array([0, 0, 4e-4], v.dtype) if kind == "object" and "right" not in n else v, f, kind, c) for k, n, v, f, kind, c in s] for e, s in rec["shapes"].items()}
pickle.dump(rec, open(copy / f"{phase}_rec.pkl", "wb"))
code = (Path(__file__).resolve().parents[1] / "dec23_hinge_bounce/render_mujoco.py").read_text()
sys.argv = ["render_mujoco.py", str(copy / f"{phase}_rec.pkl"), out, "--envs", ENV, "--labels", label, "--views", "far", "--no_robot", "--no_shell", "--cols", "1",
            "--w", "480", "--h", "296", "--far", "0.5", "35", "-28", "--frames", "0", "123"]
assert code.count("range(t0, t1, 2)") == 1
code = code.replace("range(t0, t1, 2)", "range(t0, t1)")          # every step at 30 fps: half speed
exec(compile(code, "render_mujoco.py", "exec"), {"__name__": "__main__", "__file__": "render_mujoco.py"})
