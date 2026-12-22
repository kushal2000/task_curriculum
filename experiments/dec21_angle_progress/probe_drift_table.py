"""Tables from probe_drift.sh's .jsonl files: python3 experiments/dec21_angle_progress/probe_drift_table.py"""
import glob, json, os, statistics as st

for path in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_drift", "*.jsonl"))):
    R = [json.loads(line) for line in open(path)]
    print("=====", os.path.basename(path), len(R))
    m = lambda f, I: sum(f(r) for r in I) / max(len(I), 1)
    med = lambda k, I: st.median(abs(r[k]) for r in I) if I else float("nan")
    for r in R:
        r["full"] = r["hold_nogate"] >= 120           # folded and held 2 s with >= 3 fingers, wherever it was
    def row(name, I):
        F = [r for r in I if r["t170"] >= 0]
        print(f"{name:>12} n={len(I):4d} fold={m(lambda r: r['fold'], I):.2f} held_anywhere={m(lambda r: r['full'], I):.2f} "
              f"held_nofinger={m(lambda r: r['hold_nogate_nofinger'] >= 120, I):.2f} reach170={m(lambda r: r['t170'] >= 0, I):.2f} "
              f"best<30={m(lambda r: r['angle_best'] < 30, I):.2f} off={m(lambda r: r['off_table'], I):.2f} pen={m(lambda r: r['finger_penetration'], I):.2f} "
              f"timeout={m(lambda r: r['timeout'], I):.2f} | at170: drift={100 * med('drift170', F):.1f}cm shift={100 * med('shift170', F):.1f}cm |yaw|={med('yaw170', F):.0f} "
              f"signed={st.median(r['yaw170'] for r in F) if F else 0:.0f}")
    row("all", R)
    for k in range(12):
        lo = -180 + 30 * k
        row(f"dir {lo}", [r for r in R if lo <= r["dir"] < lo + 30])
    for lo, hi in ((.10, .13), (.13, .16), (.16, .19), (.19, .22), (.22, .251)):
        row(f"side {lo}", [r for r in R if lo <= r["side"] < hi])
    F = [r for r in R if r["t170"] >= 0]
    print("drift170 <", {c: round(m(lambda r: r["drift170"] < c / 100, F), 2) for c in (2, 3, 4, 6, 9, 12)})
    T = [r for r in R if r["timeout"] and not r["fold"]]
    print("timeouts", len(T), "never 170:", round(m(lambda r: r["t170"] < 0, T), 2), "| 170 then angle_end<170:", round(m(lambda r: r["t170"] >= 0 and r["angle_end"] < 170, T), 2),
          "| end folded:", round(m(lambda r: r["angle_end"] >= 170, T), 2), "| end angle_ok:", round(m(lambda r: r["angle_end_ok"], T), 2),
          "| held 2 s anywhere:", round(m(lambda r: r["full"], T), 2))
    for stage in (2, 3, 4, 6, 9, 12):
        print(f"gate {stage} cm: held_nogate & end drift below = {m(lambda r: r['full'] and r['drift'] < stage / 100, R):.3f}", end="; ")
    print("\nfinal yaw vs drift: |yaw|>=30 share of folds>=170:", round(m(lambda r: abs(r["yaw170"]) >= 30, F), 2))
