"""One top-to-bottom state SET at 40 deg per finger grouping of the strips bank: measured angle near that set angle's median, board near 17 cm, the stored forces
on the moving half agreeing with the grouping. -> results/gestures.json"""
import json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
b = torch.load(HERE.parents[1] / "experiments/dec22_reset_bank/bank/strips_d2.pt", weights_only=False)
old = json.loads((HERE / "results/gestures.json").read_text())
SIM = ("index", "middle", "pinky", "ring", "thumb")
lab = np.array([b["labels"][i] for i in b["label"].tolist()]); st, ang, size = b["stage"].numpy(), b["angle"].numpy(), b["size"].numpy(); F = b["finger_force"][..., 0].numpy()
cell = (b["direction"].numpy() == 0) & (st == 40); out = {}
for name, g in old.items():
    used = np.array([s in g["label"].replace("|", "+").split("+") for s in SIM])
    ok = cell & (lab == g["label"]); agree = ((F >= .05) == used).all(1)
    rows = np.nonzero(ok & agree)[0]
    r = int(rows[np.argmin(abs(ang[rows] - 37.) + 200 * abs(size[rows] - .17))])
    print(name, g["label"], "set 40 states", int(ok.sum()), "force agrees", len(rows), "| row", r, "angle %.1f size %.1f" % (ang[r], 100 * size[r]), dict(zip(SIM, F[r].round(2).tolist())))
    out[name] = dict(row=r, label=g["label"])
(HERE / "results/gestures.json").write_text(json.dumps(out, indent=1))
