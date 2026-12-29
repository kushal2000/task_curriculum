"""The same grid at several physics rates: per metric, the median over all envs and the share of envs over a threshold."""
import json, sys
import numpy as np
runs = sys.argv[1:]
M = {r: json.load(open(f"results/{r}/metrics.json")) for r in runs}
g = M[runs[0]]["grid"]
train = np.array([x["armature"] == 1e-3 and 5e-3 <= x["stiffness"] <= 5e-2 and x["damping"] <= 2e-3 for x in g])
print(f"{train.sum()} of {len(g)} envs are in the training range (armature 1e-3, stiffness 5e-3..5e-2, damping 2e-4..2e-3)")
rows = [("release_175", "peak_hinge_dps", 1000), ("release_175", "stat_lift_mm", 10), ("release_175", "hop_mm", 2), ("release_175", "settle_s", 2), ("release_175", "nonfinite", 0.5),
        ("release_60", "peak_hinge_dps", 500), ("release_60", "stat_lift_mm", 10), ("release_60", "rebound_deg", 5), ("release_60", "settle_s", 2),
        ("press_20mm", "kick_deg", 2), ("press_20mm", "pen_hold_mm", 1), ("press_20mm", "force_hold_N", 1e9), ("press_20mm", "peak_pt_mps", 0.5),
        ("pinch_3mm", "slide_hold_mm", 10), ("pinch_3mm", "angle_free", 1e9), ("pinch_3mm", "peak_pt_mps", 0.5), ("pinch_3mm", "flew", 0.5)]
for sel, lab in ((np.ones(len(g), bool), "all envs"), (train, "training range"), (np.array([x["armature"] == 1e-5 for x in g]), "armature 1e-5")):
    print(f"\n{lab}:  median | share over the threshold")
    print(f"{'':42}" + "".join(f"{r:>22}" for r in runs))
    for ph, met, thr in rows:
        line = f"{ph + ' ' + met + ' > ' + format(thr, 'g'):42}"
        for r in runs:
            if ph not in M[r]["metrics"] or met not in M[r]["metrics"][ph]:
                line += f"{'-':>22}"; continue
            v = np.array(M[r]["metrics"][ph][met], float)[sel]
            line += f"{np.nanmedian(v):>12.3g} |{np.mean(v > thr):>7.2f}"
        print(line)
