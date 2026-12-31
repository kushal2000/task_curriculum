"""Choose, per fold direction, five bank states of ONE finger grouping that look like one fold: 1/3 and 2/3 of the way to the sheet, lifted ~20, ~40, ~65 deg.
Every bank state lies at the same place, turned to its direction exactly, so only the hand and the size (kept near 17 cm) differ. -> results/chain.json"""
import json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
b = torch.load(HERE.parents[1] / "experiments/dec22_reset_bank/bank/strips_d2.pt", weights_only=False)
fam, d, st, ang, size, q = (b[k].numpy() for k in ("family", "direction", "stage", "angle", "size", "joint_pos"))
names = [f["name"] for f in b["families"]]
WANT = (("way1", None), ("way2", None), ("lift1", 20.0), ("lift2", 40.0), ("lift3", 65.0))
out = {}
for D, dn in enumerate(("t2b", "b2t", "l2r", "r2l")):
    found = []
    for lab in sorted({n.rsplit(" ", 1)[0] for n in names}):
        of = np.isin(fam, [i for i, n in enumerate(names) if n.rsplit(" ", 1)[0] == lab]) & (d == D) & (abs(size - .17) < .008)
        layers = []
        for k, want in WANT:
            rows = np.nonzero(of & ((st == {"way1": -3, "way2": -2}[k]) if want is None else (st > 0) & (abs(ang - want) < (6 if want < 60 else 9))))[0]
            layers.append((rows, abs(size[rows] - .17) * 100 + (0 if want is None else abs(ang[rows] - want) / 10)))
        if any(len(r) == 0 for r, _ in layers):
            print(dn, lab, "missing", [k for (k, _), (r, _c) in zip(WANT, layers) if len(r) == 0]); continue
        cost, back = layers[0][1], []
        for (r0, _), (r1, c1) in zip(layers, layers[1:]):
            step = np.linalg.norm(q[r1][:, None] - q[r0][None], axis=-1) * 2 + cost[None]
            back.append(step.argmin(1)); cost = step.min(1) + c1
        i = int(cost.argmin()); path = [i]
        for bk in back[::-1]:
            path.append(int(bk[path[-1]]))
        rows = [int(layers[k][0][j]) for k, j in enumerate(path[::-1])]
        found.append((float(cost.min()), lab, rows))
    for c, lab, rows in sorted(found):
        print(dn, f"{c:.2f}", lab, [f"{ang[r]:.0f}" for r in rows], [f"{100 * size[r]:.1f}" for r in rows])
    out[dn] = {lab: rows for _c, lab, rows in sorted(found)}
(HERE / "results/chain.json").write_text(json.dumps(out, indent=1))
