"""Tables from side_factors.py runs: share of attempts that lift the moving half >= 5 deg (ever / still at the end),
per press place and per factor. 95 % intervals resample the envs, because one env's trials share a start pose.
    python analyse_side_factors.py <results/side_factors> [prefix=full]
"""
import sys
from pathlib import Path
import torch

ROOT, PREFIX = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "full")
FACTORS = ("press_N", "height", "push", "up", "more")


def load(folder):
    x = torch.load(folder / "trials.pt", weights_only=False)
    n = torch.load(folder / "debug.pt", weights_only=False)["ok"].numel() if (folder / "debug.pt").exists() else 2048
    x["env"] = torch.arange(len(x["ok"])) % n
    x["ever"], x["end"] = (x[k].amax(-1) >= THRESH for k in ("angle_max", "angle_end"))
    x["good"] = x["ok"] & ~x["dead"]
    return x


def rate(y, env, draws=400):
    """[%] mean, low, high; whole envs resampled."""
    if not len(y): return float("nan"), float("nan"), float("nan"), 0, 0
    _, e = env.unique(return_inverse=True)
    k = int(e.max()) + 1
    s, c = torch.zeros(k).index_add_(0, e, y.float()), torch.zeros(k).index_add_(0, e, torch.ones(len(y)))
    i = torch.randint(k, (draws, k), generator=torch.Generator().manual_seed(0))
    b = 100 * s[i].sum(1) / c[i].sum(1)
    return 100 * float(y.float().mean()), float(b.quantile(0.025)), float(b.quantile(0.975)), len(y), k


def line(name, x, m):
    a, b = rate(x["ever"][m], x["env"][m]), rate(x["end"][m], x["env"][m])
    med = lambda k: float(x[k][m].float().flatten().nanmedian()) if int(m.sum()) else float("nan")
    print(f"  {name:22s} n {a[3]:6d} / {a[4]:4d} poses | ever {a[0]:5.1f} [{a[1]:4.1f} {a[2]:4.1f}] | end {b[0]:5.1f} [{b[1]:4.1f} {b[2]:4.1f}] | slid push {med('slid_push'):5.1f} end {med('slid'):5.1f} mm")


if __name__ == "__main__":
    for design, THRESH in (("split", 5.0), ("strips", 8.5)):  # strips: more than the outermost strip
        for press in ("fixed", "stat", "inner", "none"):
            f = ROOT / f"{PREFIX}_{design}_{press}"
            if not (f / "trials.pt").exists(): continue
            x = load(f); g = x["good"]
            print(f"\n== {design} / {press} (>= {THRESH} deg)")
            line("all", x, g)
            for k in FACTORS:
                if k == "press_N" and press in ("fixed", "none"): continue
                v = x[k]
                bins = [(float(u), float(u) + 1e-3) for u in v[g].unique()] if len(v[g].unique()) <= 6 else [(4, 7), (7, 15), (15, 25), (25, 35), (35, 50)]
                for lo, hi in bins: line(f"{k} {lo:g}", x, g & (v >= lo) & (v < hi))
            h = x["contact_h"].float().flatten(1).mean(-1)
            for lo, hi in ((-9, -1), (-1, 0), (0, 1), (1, 2), (2, 4), (4, 20)): line(f"measured h {lo}..{hi}", x, g & (h >= lo) & (h < hi))
            for lo, hi in ((-1, 3), (3, 8), (8, 20), (20, 200)): line(f"slid {lo}..{hi} mm", x, g & (x["slid_push"] >= lo) & (x["slid_push"] < hi))
