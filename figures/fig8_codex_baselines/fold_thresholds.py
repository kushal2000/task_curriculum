"""Robotiq held-out episodes re-scored at looser fold-error bounds.
    python3 fold_thresholds.py DATA_DIR [DATA_DIR ...]
Per episode (settle segments dropped): first time the fold error stayed below each bound for 2 s (the simulator's
hold, without its gripper-clear condition), and the first fold = first grasp-release cycle (pads > .02 closed,
< .005 open): its release time and the fold error 2 s after release."""
import json, sys
TH = [.015, .02, .025, .03, .04, .05]
def episodes(p):
    segs, cur, last = [], [], -1
    for l in open(p):
        r = json.loads(l); t = r["simulation_time_s"]
        if t < last: segs.append(cur); cur = []
        cur.append((t, r["fold_error_m"], max(r["q_rad"][7:9]))); last = t
    segs.append(cur)
    return [s for s in segs if len(s) != 121]
def held(s, tau):
    run, prev, ep = 0, None, None
    for t, e, _ in s:
        run = run + (t - prev) if (prev is not None and e < tau and ep < tau) else 0
        prev, ep = t, e
        if run >= 2 - 1/60 - 1e-6: return t
def first_fold(s):
    closed = rel = None
    for i, (t, e, g) in enumerate(s):
        if closed is None and g > .02: closed = t
        if closed is not None and g < .005: rel = i; break
    if rel is None: return None, None
    tr = s[rel][0]; j = next((i for i in range(rel, len(s)) if s[i][0] >= tr + 2), len(s) - 1)
    return tr, s[j][1]
rows = []
for d in sys.argv[1:]:
    for k, s in enumerate(episodes(d + "/trajectory.jsonl"), 1):
        tr, ef = first_fold(s)
        rows.append((d.rstrip("/").split("/")[-2], k, min(e for _, e, _ in s), [held(s, t) for t in TH], tr, ef))
print(f"{'set':28} ep  min_err  first_release  err_after_first  | held-2s time per bound " + " ".join(f"{t*100:.1f}" for t in TH))
for n, k, m, h, tr, ef in rows:
    print(f"{n:28} {k:2d} {m*100:6.2f}cm  {'-' if tr is None else f'{tr:6.1f}s':>12}  {'-' if ef is None else f'{ef*100:6.2f}cm':>14}  | " + " ".join(f"{'-' if x is None else round(x,1):>5}" for x in h))
N = len(rows)
print(f"\nN = {N}\nbound   any-time(held 2 s)   first fold   first fold by 30 s")
for j, t in enumerate(TH):
    a = sum(r[3][j] is not None for r in rows); f = sum(r[5] is not None and r[5] < t for r in rows)
    print(f"{t*100:4.1f}cm   {a:2d}/{N}               {f:2d}/{N}")
ok = [r[4] for r in rows if r[5] is not None and r[5] < .03]
print(f"\nfirst folds within 3 cm: {len(ok)}, mean release {sum(ok)/len(ok):.1f} s  ({', '.join(f'{x:.1f}' for x in ok)})")
