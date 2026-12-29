"""Which half turns over and which finger does it: python3 experiments/dec22_goal180_angle_pc/probe_table.py [name ...]
From outputs/probe_attempts/turning_<name>.jsonl (dec21_progress_goal/probe_turning.sh); default: every pcrl_* file."""
import glob, json, statistics as st, sys

names = sys.argv[1:] or [p.split("turning_")[1][:-6] for p in sorted(glob.glob("outputs/probe_attempts/turning_pcrl_*.jsonl"))]
for name in names:
    R = [json.loads(line) for line in open(f"outputs/probe_attempts/turning_{name}.jsonl")]
    n = len(R)
    share = lambda c: sum(map(c, R)) / n
    ends = {}
    for r in R:
        for e in r["end"]:
            ends[e] = ends.get(e, 0) + 1
    print(f"== {name}: {n} episodes, fold {share(lambda r: r['fold']):.3f}, best angle mean {st.mean(r['angle_best'] for r in R):.0f}, "
          f"while level {st.mean(r['angle_level'] for r in R):.0f}, stationary tilt mean {st.mean(r['stationary_tilt'] for r in R):.0f}")
    print(f"   > 90 deg: {share(lambda r: r['angle_best'] > 90):.2f}, right half (level) {share(lambda r: r['angle_level'] > 90):.2f}, "
          f"wrong half (angle > 90, stationary half past 90) {share(lambda r: r['angle_best'] > 90 and r['stationary_tilt'] > 90):.2f}; "
          f"> 170 deg {share(lambda r: r['angle_best'] > 170):.2f}, level {share(lambda r: r['angle_level'] > 170):.2f}")
    w = [sum(max(r["work"][f][0], 0.0) + max(r["work"][f][1], 0.0) for r in R) for f in range(5)]
    print("   work index/middle/little/ring/thumb", [round(x / max(sum(w), 1e-9), 2) for x in w], "| ends", {k: round(v / n, 2) for k, v in sorted(ends.items(), key=lambda t: -t[1])})
    for lo in range(0, 360, 60):
        I = [r for r in R if (lo - 30) % 360 <= r["dir"] % 360 < (lo - 30) % 360 + 60 or (lo == 0 and r["dir"] % 360 < 30)]
        if len(I) > 20:
            print(f"   dir {lo:3d}: n {len(I):4d}, level > 90 {sum(r['angle_level'] > 90 for r in I) / len(I):.2f}, wrong half {sum(r['angle_best'] > 90 and r['stationary_tilt'] > 90 for r in I) / len(I):.2f}")
