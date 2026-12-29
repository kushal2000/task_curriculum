"""One bank file from the generation runs: results/<pose>_used*, <pose>_approach -> bank/merged.pt.

Every state that passed its check and was still there at 45 steps, with what a reset needs (joint positions / velocities / targets,
the sheet's root pose relative to its env's origin, hinge angles / velocities) and what it is (direction, the sheet's size, the
angle it settled at, -1/-2/-3 for the flat stage's arrived / part-way poses, the digits it uses).

    .venv_isaacsim/bin/python experiments/dec22_reset_bank/merge_bank.py
    ... merge_bank.py --results results_strips_d2 --out bank/strips_d2.pt --groups pinch
    ... merge_bank.py --results results_center_precise_diag_d1 --out bank/center_precise_diag_d1.pt --groups pinch

A results folder of a design made as one shape per size bin (center_precise_diag d1: <pose>_b0 .. _b7) gives a bank of several
shapes: every state keeps the shape it was made on (``shape_id`` into ``shapes``; each run's summary.json names its design).
"""

import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results", help="the folder of generation runs, under this script's folder")
parser.add_argument("--out", default="bank/merged.pt", help="the bank file, under this script's folder")
parser.add_argument("--groups", nargs="+", default=["pinch", "lift"], choices=["pinch", "lift"], help="the groups of families a training may draw from")
parser.add_argument("--min_pinch_digits", type=int, default=0, help="a pinch family needs this many digits in all (3: the thumb and two fingers)")
args = parser.parse_args()
KEYS = ("joint_pos", "joint_vel", "joint_targets", "sheet_root_vel", "hinge_pos", "hinge_vel", "direction", "size", "finger_force")
out = {k: [] for k in KEYS + ("sheet_root", "angle", "stage", "label", "shape_id")}
labels, shapes = [], []
for path in sorted((HERE / args.results).glob("*/bank.pt")):
    name = path.parent.name
    if "_used" not in name and not name.endswith("_approach"):
        continue
    meta = json.loads((path.parent / "summary.json").read_text())["meta"]
    roles = meta["roles"]                                                                 # the flat stage: the pose it was made for
    shape = meta.get("design", "split_d0_a100")
    if shape not in shapes:
        shapes.append(shape)
    intended = "|".join("+".join(d.replace("_finger", "") for d, r in roles.items() if r == part) for part in ("under", "top", "stat"))
    for stage, b in torch.load(path, weights_only=False).items():
        keep = b["stable"]
        if not bool(keep.any()):
            continue
        for k in KEYS:
            out[k].append(b[k][keep])
        root = b["sheet_root"][keep].clone()
        root[:, :3] -= b["env_origin"][keep]
        out["sheet_root"].append(root)
        out["angle"].append(b["angle"][keep])
        # a --withdraw state (the hand part of the way out from under the lifted sheet, key "w<fraction>"): stage 100
        out["stage"].append(torch.full((int(keep.sum()),), 100.0 if stage.startswith("w") else float(stage)))
        out["shape_id"].append(torch.full((int(keep.sum()),), shapes.index(shape), dtype=torch.long))
        for lab in (l for l, k in zip(b.get("label") or [intended] * len(keep), keep.tolist()) if k):
            if lab not in labels:
                labels.append(lab)
            out["label"].append(labels.index(lab))
bank = {k: (torch.tensor(v) if k == "label" else torch.cat(v)) for k, v in out.items()}
bank["labels"] = labels

# The families a training draws from (mdp/reset_bank.py): the poses of the page (report/make_report.py: digits next to each
# other, not ring + pinky alone, at least MIN_STATES lifted states), each split in its flat stage, its low states (gen_multi.py --withdraw: a digit
# still under the edge, the sheet a few degrees up) and its lifted states. Group
# "pinch": a digit on top of the moving part; "lift": none. family -1: a state no training uses.
HAND = ("thumb", "index", "middle", "ring", "pinky")
MIN_STATES = 500


def together(digits):
    at = sorted(HAND.index(d) for d in digits)
    return at == list(range(at[0], at[0] + len(at))) if at else True


families, family = [], torch.full((len(bank["label"]),), -1, dtype=torch.long)
for i, lab in enumerate(labels):
    under, top, stat = ([d for d in part.split("+") if d] for part in lab.split("|"))
    of_label = bank["label"] == i
    ring_pinky_only = {d for d in under + top if d != "thumb"} == {"ring", "pinky"}
    if stat or ring_pinky_only or not (together(under) and together(top)) or int((of_label & (bank["stage"] > 0) & (bank["stage"] < 100)).sum()) < MIN_STATES:
        continue
    group = "pinch" if top else "lift"
    if group not in args.groups or (group == "pinch" and len(under) + len(top) < args.min_pinch_digits):
        continue
    for name, rows in (("flat", of_label & (bank["stage"] < 0)), ("low", of_label & (bank["stage"] >= 100)),
                       ("lifted", of_label & (bank["stage"] > 0) & (bank["stage"] < 100))):
        if bool(rows.any()):
            family[rows] = len(families)
            families.append(dict(name=f"{lab} {name}", group=group, states=int(rows.sum())))
bank["family"], bank["families"], bank["shapes"] = family, families, shapes
if len(shapes) == 1:
    bank["shape"] = shapes[0]
out_path = HERE / args.out
out_path.parent.mkdir(exist_ok=True)
torch.save(bank, out_path)
print(f"{out_path}: shapes {shapes}")
n = len(bank["stage"])
for f in families:
    print(f"  {f['group']:5s} {f['name']:40s} {f['states']}")
print(f"{n} states, {len(labels)} labels; flat stage {int((bank['stage'] < 0).sum())}, low {int((bank['stage'] >= 100).sum())}, lifted {int(((bank['stage'] > 0) & (bank['stage'] < 100)).sum())}; sizes {float(bank['size'].min()):.3f} to {float(bank['size'].max()):.3f}")
