"""Where every run of jobs.txt stands, from the [reset bank] report in its slurm log: epoch, fold rate from home, and the mean
fold rate of its flat-stage and lifted families.   .venv_isaacsim/bin/python experiments/dec27_agentReset/status.py [jobs file]"""
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for line in (Path(sys.argv[1]) if len(sys.argv) > 1 else here / "jobs.txt").read_text().splitlines():
    name, job = line.split()[0], line.split()[-1]
    text = (here.parents[1] / f"slurm_logs/px_train_{job}.out").read_text(errors="ignore")
    epoch = (re.findall(r"^  epoch\s+: ([\d,]+)", text, re.M) or ["0"])[-1]
    reports = re.findall(r"\[reset bank\] (\d+) episodes, fold rate / share of resets: (.*)", text)
    if not reports:
        print(f"{name:48s} epoch {epoch:>5}  no report yet")
        continue
    episodes, row = reports[-1]
    fam = [(m[0].strip(), float(m[1]), float(m[2])) for m in re.findall(r"([^,]+?) (\d\.\d\d)/(\d\.\d+)", row)]
    drawn = [f for f in fam[1:] if f[2] > 0]
    mean = lambda kind: sum(f[1] for f in drawn if f[0].endswith(kind)) / max(sum(f[0].endswith(kind) for f in drawn), 1)  # noqa: E731
    lifted = sorted((f[1], f[0]) for f in drawn if f[0].endswith("lifted"))
    flat = sorted((f[1], f[0]) for f in drawn if f[0].endswith("flat"))
    low = sorted((f[1], f[0]) for f in drawn if f[0].endswith("low")) or [(float("nan"), "")]
    print(f"{name:48s} epoch {epoch:>5}  {int(episodes) / 1e6:5.1f}M episodes  home {fam[0][1]:.2f}  flat {mean('flat'):.2f} (best {flat[-1][0]:.2f})  "
          f"low {mean('low'):.2f} ({low[0][0]:.2f} .. {low[-1][0]:.2f})  "
          f"lifted {mean('lifted'):.2f} ({lifted[0][0]:.2f} {lifted[0][1]} .. {lifted[-1][0]:.2f} {lifted[-1][1]})")
