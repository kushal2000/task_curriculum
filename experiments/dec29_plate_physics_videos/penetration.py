"""How deep the hand's surface goes past the contact surface of the plate it presses (signed: also when it is through the plate).
Contact surface: the shell's top for ours (5 mm above the plate), the plate's top for Kushal's (no shell).

    penetration.py <results/*_press>      -> per phase and env: peak and hold depth [mm]; also written to <dir>/<phase>_depth.npy (T, n)"""
import json
import sys
from pathlib import Path

import numpy as np

HALF_PLATE = 0.0005


def depth(run, phase, meta):
    z = np.load(run / f"{phase}.npz")
    shell = float(meta["args"]["contact_margin"])
    points, hand = z["points"], z["hand"]                                     # (T, n, points, 3), (T, n, surface points, 3)
    out = np.zeros(hand.shape[:2])
    for half in ("moving_idx", "stationary_idx")[:1]:
        p = points[:, :, meta[half]]
        c = p.mean(2, keepdims=True)
        _, _, axes = np.linalg.svd(p - c, full_matrices=False)
        normal = axes[..., 2, :] * np.sign(axes[..., 2, 2:3] + 1e-9)
        rel = hand - c
        s = (rel * normal[:, :, None]).sum(-1)
        flat = rel - s[..., None] * normal[:, :, None]
        inside = np.ones(s.shape, bool)
        for a in (0, 1):                                                      # over the plate: within its extent along both in-plane axes
            u = axes[..., a, :][:, :, None]
            inside &= np.abs((flat * u).sum(-1)) <= np.abs(((p - c) * u).sum(-1)).max(-1, keepdims=True)
        out = np.maximum(out, np.where(inside, HALF_PLATE + shell - s, 0.0).max(-1))
    return 1e3 * out, json.loads(str(z["marks"]))


if __name__ == "__main__":
    run = Path(sys.argv[1])
    meta = json.loads((run / "meta.json").read_text())
    for phase in meta["phases"]:
        d, marks = depth(run, phase, meta)
        np.save(run / f"{phase}_depth.npy", d)
        a, b = marks["close"], marks["open"]
        for e, g in enumerate(meta["grid"]):
            print(f"{phase:16s} density {g['mass_scale']:5.2f}: peak {d[a:b, e].max():5.1f} mm, end of hold {d[b - 5:b, e].mean():5.1f} mm")
