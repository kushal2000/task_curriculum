"""The 18 chosen clips at the 4 cm limit: results/cand4 -> videos/cells_4cm + page_cells_4cm (page + clips) + results/cells_4cm_used.json."""
import hashlib, json, pickle, shutil
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; C = json.load(open(H / "results/cells_4cm.json"))
PICK = dict(split_b2t=0, split_l2r=1, strips_t2b=0, strips_b2t=0, strips_l2r=2, strips_r2l=0, diag_t2b=0, diag_b2t=0, diag_r2l=0)
NAME = dict(t2b="Top to bottom", b2t="Bottom to top", l2r="Left to right", r2l="Right to left"); RUN = dict(ar="agentReset", home="homeOnly")
V, P = H / "videos/cells_4cm", H / "page_cells_4cm"; V.mkdir(parents=True, exist_ok=True); P.mkdir(exist_ok=True); used = []
for col, i in PICK.items():
    s, d = col.split("_"); w = C[col][i]; eps = {}
    for r, n in RUN.items():
        D = H / f"results/{s}_{n}_ep9000_four_slide0.04"; row = next(x for x in json.load(open(D / "outcomes.json"))["rows"] if x["env"] == w)
        assert row["direction"] == d
        eps[r] = pickle.load(open(D / f"episodes/home_{w:04d}.pkl", "rb")); f = f"{s}_{r}_{d}.mp4"
        for q in (V, P): shutil.copy(H / f"results/cand4/{col}_{i}_{r}.mp4", q / f)
        used.append(dict(file=f, board=s, direction=d, run=n, start=w, sha8=hashlib.sha256((V / f).read_bytes()).hexdigest()[:8], slide_cm=row["slide_cm"], best_deg=row["best_deg"], end_deg=row["end_deg"], success=bool(row["fold"]), reason=row["reason"]))
    a, b = (e["start"] for e in eps.values())
    same = all(np.array_equal(a[k], b[k]) for k in a) if isinstance(a, dict) else np.array_equal(a, b)
    print(col, w, "same start:", same); assert same
(H / "results/cells_4cm_used.json").write_text(json.dumps(used, indent=1))
for u in used: print("| {file} | {start} | {sha8} | {slide_cm:.1f} | {best_deg:.0f} | {end_deg:.0f} | {success} | {reason}".format(**u))
page = (H / "page_cells/index.html").read_text(); html = page[:page.index("<h1>")].replace("AgentReset vs home only: fold clips", "AgentReset vs home only: fold clips, 4 cm limit")
html += "<h1>AgentReset vs home only, 4 cm limit</h1><p>Every clip starts from home, epoch 9000. Same board and start in both rows. Success: folded and slid less than 4 cm.</p>"
for s in ("split", "strips", "diag"):
    html += f"<h2>{s.capitalize()}</h2>"
    for r, n in RUN.items():
        html += f"<h3>{'AgentReset' if r == 'ar' else 'Home only'}</h3><div class=\"g\">" + "".join(
            f"<figure><video src=\"{u['file']}\" autoplay muted loop playsinline controls></video><figcaption>{NAME[u['direction']]}: {'Success' if u['success'] else 'Failed'}, slid {u['slide_cm']:.1f} cm</figcaption></figure>"
            for u in used if u["board"] == s and u["run"] == n) + "</div>"
(P / "index.html").write_text(html + "</body></html>")
