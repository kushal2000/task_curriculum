"""results/curves/raw_<job>.json + shape_stats.jsonl -> results/curves/training_curves.csv (run,board,method,start,epoch,metric,value): means over 25-epoch blocks, epoch = the block's last."""
import csv, glob, json, os, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent / "results/curves"
RUNS = [(476141, "split", "agentReset"), (476142, "split", "homeOnly"), (476170, "strips", "agentReset"), (476175, "strips", "homeOnly"), (476210, "diag", "agentReset"), (476176, "diag", "homeOnly")]
KIND = dict(home="home", on_the_way="bank_flat", lifted="bank_lifted"); rows = []
for job, board, method in RUNS:
    d = json.load(open(H / f"raw_{job}.json")); run, = glob.glob(f"outputs/*/*/*_{job}")
    def block(tag):
        s = np.zeros(361); n = np.zeros(361)
        for e, v in d[tag]: s[-(-e // 25)] += v; n[-(-e // 25)] += 1
        return s / np.maximum(n, 1) + np.where(n > 0, 0, np.nan)
    stats = {l["epoch"]: l["counts"] for l in map(json.loads, open(run + "/shape_stats.jsonl"))}
    eps = np.array([0.] + [sum(c[0] for c in stats[25 * k]) if 25 * k in stats else np.nan for k in range(1, 361)])
    # the counter is float32 and stops at 2**24 per sheet: no counts from there on
    cum = np.array([[0.] * len(next(iter(stats.values())))] + [[c[0] for c in stats[25 * k]] if 25 * k in stats else [0.] * len(next(iter(stats.values()))) for k in range(1, 361)]).cumsum(0)
    ok = (cum < 2 ** 24 - 1e4).all(1); eps[~ok] = np.nan; print("counts valid to epoch", 25 * int(np.nonzero(ok)[0][-1]), "sheets", cum.shape[1]); count = lambda v: np.where(ok, np.nancumsum(v), np.nan)
    M = {}
    M["all", "success_all_starts_pct"] = 100 * block("episode_final/done_fold")
    M["all", "slide_limit_cm"] = 100 * block("gate_max_in_place_dist"); M["home", "gate_window_success_pct"] = 100 * block("gate_window_rate")
    M["all", "max_angle_deg_mean"] = block("episode_final/fold_angle_deg"); M["all", "final_slide_cm_mean"] = 100 * block("episode_final/stationary_drift")
    M["all", "episodes_in_block"] = eps; M["all", "episodes_cumulative"] = count(eps)
    if method == "agentReset":
        for s, k in KIND.items():
            a = block("episode_final/start_" + k); M[s, "success_pct"] = 100 * block("episode_final/fold_from_" + k) / a
            M[s, "share_of_episodes_pct"] = 100 * a; M[s, "episodes_cumulative"] = count(eps * a)
    else:
        M["home", "success_pct"] = M["all", "success_all_starts_pct"]; M["home", "share_of_episodes_pct"] = np.full(361, 100.); M["home", "episodes_cumulative"] = count(eps)
    for (s, m), v in M.items():
        rows += [(job, board, method, s, 25 * k, m, "%.6g" % v[k]) for k in range(1, 361) if np.isfinite(v[k])]
    cks = sorted(int(m.group(1)) for f in os.listdir(run + "/nn") if (m := re.search(r"snap_.*_ep_(\d+)\.pth", f)))
    print("==", job, board, method, "| checkpoints", len(cks), cks[:3], cks[-3:], "all steps", set(np.diff(cks)))
    for s in KIND:
        if (s, "success_pct") not in M: continue
        v, c = M[s, "success_pct"], M[s, "episodes_cumulative"]; sm = np.array([np.nan] * 4 + [np.mean(v[k - 3:k + 1]) for k in range(4, 361)])
        print("  ", s, {f"{t}%": (25 * int(np.argmax(sm >= t)), "%.2fM" % (c[np.argmax(sm >= t)] / 1e6)) if (sm >= t).any() else None for t in (5, 10, 25, 50, 75)}, "end %.1f total %.1fM" % (np.nanmean(v[-4:]), np.nanmax(c) / 1e6))
        print("      at 500,1000..:", *["%.0f" % sm[k] for k in range(20, 361, 20)])
with open(H / "training_curves.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("run board method start epoch metric value".split()); w.writerows(rows)
print(len(rows), "rows")
