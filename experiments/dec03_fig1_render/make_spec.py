"""Write a render_blender.py spec: candidate frames of recordings, each framed on its sheet and hand.

    python experiments/dec03_fig1_render/make_spec.py out.json --n 6 --w 640 --h 480 --spp 64 rec.npz[=texture.png] ...
    python experiments/dec03_fig1_render/make_spec.py out.json --frames 40,-1 ... (explicit frames; negative = from the end)
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("recs", nargs="+")
p.add_argument("--n", type=int, default=6)
p.add_argument("--frames", default=None)
p.add_argument("--w", type=int, default=640)
p.add_argument("--h", type=int, default=480)
p.add_argument("--spp", type=int, default=64)
p.add_argument("--dist", type=float, default=0.36)
p.add_argument("--view", type=float, nargs=3, default=(0.8, -0.35, 0.75),
               help="camera direction from the target; the default (robot's right, raised) keeps the hand off the sheet")
p.add_argument("--focal", type=float, default=40.0)
p.add_argument("--visual", default=str(HERE / "visual_wuji.npz"))
p.add_argument("--dir", default=str(ROOT / "outputs/renders/fig1/stills"))
a = p.parse_args()
view = np.asarray(a.view) / np.linalg.norm(a.view)
shots = []
for r in a.recs:
    npz, _, tex = r.partition("=")
    ep = np.load(npz, allow_pickle=True)
    T = len(ep["cloth"])
    names = [str(x).rsplit("/", 1)[-1] for x in ep["body_label"]]
    wrist = np.asarray(ep["body_q"])[:, names.index("link7"), :3]
    cloth = np.asarray(ep["cloth"])
    # one camera per recording (both frames of a pair match): the sheet's rest centre, raised toward the hand
    c0 = cloth[0].mean(0)
    hand = wrist.mean(0)
    target = c0 + np.array([0.0, 0.02, 0.025])
    eye = target + a.dist * view
    frames = [int(x) for x in a.frames.split(",")] if a.frames else np.linspace(0, T - 1, a.n).round().astype(int).tolist()
    stem = Path(npz).parent.name + "__" + Path(npz).stem
    for t in frames:
        sc = {"npz": str(Path(npz).resolve()), "t": t}
        if tex:
            sc["texture"] = str(Path(tex).resolve())
        tt = t if t >= 0 else T + t
        shots.append({"out": f"{a.dir}/{stem}_t{tt:03d}.png", "w": a.w, "h": a.h, "spp": a.spp, "focal": a.focal,
                      "eye": eye.tolist(), "target": target.tolist(), "scenes": [sc]})
json.dump({"visual": str(Path(a.visual).resolve()), "shots": shots},
          open(a.out, "w"), indent=1)
print(f"{len(shots)} shots -> {a.out}")
