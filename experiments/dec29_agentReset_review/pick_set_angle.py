"""As pick_chain.py, but typical states: 1/3 and 2/3 of the way with the fingertips near the median distance / height of that direction and fraction
(reach.py), and lifted states SET at 15, 40 and 70 deg whose measured angle is near that set angle's median (this direction). -> results/chain_set.json"""
import json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
b = torch.load(HERE.parents[1] / "experiments/dec22_reset_bank/bank/strips_d2.pt", weights_only=False)
fam, d, st, ang, size, q = (b[k].numpy() for k in ("family", "direction", "stage", "angle", "size", "joint_pos"))
R = torch.load(HERE / "results/reach.pt"); rr = R["rows"].numpy()
near, low, mean = (np.full(len(d), np.nan) for _ in range(3))
near[rr], low[rr], mean[rr] = R["dist"].min(1).values.numpy() * 100, R["height"].min(1).values.numpy() * 100, R["height"].mean(1).numpy() * 100
pinch = np.array([f >= 0 and b["families"][f]["group"] == "pinch" for f in fam])
lab = np.array([b["labels"][i] for i in b["label"].tolist()])
out = {}
for D, dn in enumerate(("t2b", "b2t", "l2r", "r2l")):
    found = []
    for L in sorted(set(lab[pinch])):
        layers, info = [], []
        for s in (-3, -2, 15, 40, 70):
            cell = pinch & (d == D) & (st == s)
            rows = np.nonzero(cell & (lab == L) & (abs(size - .17) < .010))[0]
            if s < 0: c = sum(abs(v[rows] - np.nanmedian(v[cell])) for v in (near, low, mean)) / 3
            else: c = abs(ang[rows] - np.median(ang[cell]))
            layers.append((rows, c * 1.0 + abs(size[rows] - .17) * 100)); info.append(len(rows))
        print(dn, L, info, [f"{c.min():.1f}" if len(c) else "-" for _, c in layers])
        if min(info) == 0: continue
        cost, back = layers[0][1], []
        for (r0, _), (r1, c1) in zip(layers, layers[1:]):
            step = np.linalg.norm(q[r1][:, None] - q[r0][None], axis=-1) * .7 + cost[None]
            back.append(step.argmin(1)); cost = step.min(1) + c1
        path = [int(cost.argmin())]
        for bk in back[::-1]: path.append(int(bk[path[-1]]))
        rows = [int(layers[k][0][j]) for k, j in enumerate(path[::-1])]
        found.append((float(cost.min()), L, rows))
    for c, L, rows in sorted(found):
        print("  =>", dn, f"{c:.1f}", L, rows, "angles", [f"{ang[r]:.1f}" for r in rows[2:]], "near/low/mean", [f"{near[r]:.1f}/{low[r]:.1f}/{mean[r]:.1f}" for r in rows[:2]], "size", [f"{100*size[r]:.1f}" for r in rows])
    out[dn] = {L: rows for _c, L, rows in sorted(found)}
(HERE / "results/chain_set.json").write_text(json.dumps(out, indent=1))
