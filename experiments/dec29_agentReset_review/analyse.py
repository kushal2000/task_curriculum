"""Paired outcomes of probe_paired.py: AgentReset against home only, env by env (same sheet, same start)."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / "results"
for s in ("split", "strips", "diag"):
    try: A, B = (json.loads((R / f"{s}_{n}_ep6000/outcomes.json").read_text()) for n in ("agentReset", "homeOnly"))
    except FileNotFoundError as e: print(e); continue
    a, b = ({r["env"]: r for r in x["rows"]} for x in (A, B))
    both = sorted(set(a) & set(b)); same = sum(abs(a[e]["side"] - b[e]["side"]) < 1e-6 for e in both)
    print(f"== {s}: {len(a)} / {len(b)} envs, in both {len(both)}, same side {same}; fold {np.mean([r['fold'] for r in a.values()]):.1%} / {np.mean([r['fold'] for r in b.values()]):.1%}")
    print("   paired (agentReset, homeOnly):", Counter((a[e]["fold"], b[e]["fold"]) for e in both))
    for n, x in (("agentReset", a), ("homeOnly", b)):
        f = [r for r in x.values() if not r["fold"]]
        reached = [r for r in f if r["best_deg"] > 150]
        print(f"   {n} failures {len(f)}: {Counter(r['reason'] for r in f)}; reached >150 deg {len(reached)/max(len(f),1):.0%} (their slide median {np.median([r['slide_cm'] for r in reached] or [0]):.1f} cm); best <30 deg {np.mean([r['best_deg']<30 for r in f]):.0%}; fold slide median {np.median([r['slide_cm'] for r in x.values() if r['fold']]):.1f}")
    for e in [e for e in A["recorded"] if e in b and e in B["recorded"]]:
        print("  ", e, f"{100*a[e]['side']:.1f}cm", *(f"| {'FOLD' if r['fold'] else r['reason']} best {r['best_deg']:.0f} end {r['end_deg']:.0f} slide {r['slide_cm']:.1f} n{r['steps']}" for r in (a[e], b[e])))
