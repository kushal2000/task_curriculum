"""One line per variant of side_push_variants.py: how high the far edge / the highest point of the moving half came, as an angle of the half."""
import sys, torch
from pathlib import Path
for c in sys.argv[1:]:
    for d in sorted(p.parent for p in Path(c).glob("*/envs.pt")):
        x = torch.load(d / "envs.pt", weights_only=False); k = x["ok"]
        A = x["angle"][:, k]; far, high = A[..., 0], A[..., 1]; h = x["height"][k]; s = x["shift"][-1, k] * 1e3
        pc = lambda v: f"{100 * float(v.float().mean()):5.1f}"
        print(f"{Path(c).name:16s} {d.name:9s} n {int(k.sum())} | far edge >=5 ever {pc(far.amax(0) >= 5)} end {pc(far[-1] >= 5)} | >8.5 (more than the outer strip) far ever {pc(far.amax(0) >= 8.5)} end {pc(far[-1] >= 8.5)}, "
              f"highest ever {pc(high.amax(0) >= 8.5)} end {pc(high[-1] >= 8.5)} | below middle: far>=5 ever {pc(far.amax(0)[h < 0] >= 5)} end {pc(far[-1][h < 0] >= 5)} n {int((h < 0).sum())} | slid {float(s.median()):.0f} mm")
