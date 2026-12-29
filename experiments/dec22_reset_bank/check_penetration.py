"""How far the robot's surface is inside the sheet in the states the page shows (summary.json, no sim).

    .venv_isaacsim/bin/python experiments/dec22_reset_bank/check_penetration.py experiments/dec22_reset_bank/results/<run>

The sheet is rebuilt from the stored hinge angles and the stationary part's shift, with the stationary part taken flat
(it really tilts 1 to 3 deg), so depths are good to about 2 mm. Depth is into the 1 mm plate itself (not its contact
shell): a point between the plate's two faces, or a link with points on both sides of one piece (it passes through).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isaacsimenvs.tasks.cloth.perception import robot_surface  # noqa: E402

run = Path(sys.argv[1])
s = json.loads((run / "summary.json").read_text())
meta = s["meta"]
L, shell = meta["plate_half_side"], meta["contact_margin"]
urdf = Path(__file__).resolve().parents[2] / "assets" / "flexiv_wuji" / "rizon4s_right_wuji_real_limits.urdf"
links = list(s["cells"][0]["shown"][0]["frames"]) if s["cells"][0]["shown"] else None
for c in s["cells"]:
    if c["shown"]:
        links = list(c["shown"][0]["frames"])
        break
surf = robot_surface.load(str(urdf), links)
body = np.array([links[b] for b in surf["body"]])
off = surf["offset"]
rows, through, worst_link = [], Counter(), Counter()
for c in s["cells"]:
    m = np.array(c["m"] + [0.0])
    up = np.array([0.0, 0.0, 1.0])
    lat = np.cross(up, m)
    for x in c["shown"]:
        pts = np.zeros((len(off), 3))
        for name in set(body):
            f = np.array(x["frames"][name])
            sel = body == name
            pts[sel] = off[sel] @ f[:9].reshape(3, 3).T + f[9:]
        pts = pts - np.array(x["shift"] + [0.0])
        b = pts @ lat
        deepest, deep_link, crossed = 0.0, "", []
        for k, poly in meta["plates"].items():
            xs, ys = [p[0] * L for p in poly], [p[1] * L for p in poly]
            th = np.radians(x["hinges"][k]) if k[0] == "r" else 0.0
            a = pts @ (np.cos(th) * m + np.sin(th) * up)
            cc = pts @ (-np.sin(th) * m + np.cos(th) * up)
            inside = (a > min(xs) + 0.002) & (a < max(xs) - 0.002) & (b > min(ys) + 0.002) & (b < max(ys) - 0.002)
            for name in set(body[inside]):
                sel = inside & (body == name)
                if (cc[sel] > 0.003).any() and (cc[sel] < -0.003).any():
                    crossed.append(f"{name} through {k}")
            # depth below the upper face for points above the mid-plane and the other way round is 0 for a thin plate:
            # report instead how far a link's points reach beyond the face it came from
            for name in set(body[inside]):
                sel = inside & (body == name)
                side = np.sign(np.median(cc[sel]))
                d = float((-side * cc[sel]).max())          # how far past the mid-plane, on the other side
                if d > deepest:
                    deepest, deep_link = d, f"{name} in {k}"
        rows.append((c["direction"], c["angle"], deepest, deep_link, crossed))
        for t in crossed:
            through[t.split(" through ")[0] + " through " + ("moving" if t.endswith(("r1", "r2")) else "stationary")] += 1
        if deepest > 0.003:
            worst_link[deep_link.split(" in ")[0]] += 1
d = np.array([r[2] for r in rows])
print(f"{run.name}: {len(rows)} shown states; a link past the plate's mid-plane by more than 1 mm: {(d > 0.001).sum()}, 3 mm: {(d > 0.003).sum()}, "
      f"5 mm: {(d > 0.005).sum()}, 10 mm: {(d > 0.01).sum()}; median {1e3 * np.median(d):.1f} mm, max {1e3 * d.max():.1f} mm")
print("  links through a piece (points 3 mm clear on both sides):", dict(through.most_common(12)))
print("  deepest link when over 3 mm:", dict(worst_link.most_common(12)))
