"""The recreated states of results/start_poses_set: the board's angle in the picture against the stored one, and the fingertips."""
import sys; sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
from reach import *
use = json.loads((HERE / "results/chain_set_used.json").read_text()); src = sys.argv[2]
for dn, v in use.items():
    for c in range(1, 7):
        e = pickle.load(open(HERE / f"results/{src}/{dn}_{c}.pkl", "rb")); r = v["rows"][max(c - 2, 0)]
        k = {s[1].split("_")[-1]: s[0][1] for s in e["shapes"] if s[4] == "object"}; B = [x for kk, x in e["frame"].items() if kk not in (0, 2)][0]
        at = lambda n, x: B[k[n]][:3] + quatR(B[k[n]][3:])[:, 0] * x
        w = at("r5", .085) - at("r1", 0.); a = np.degrees(np.arctan2(w[2], np.hypot(w[0], w[1])))
        m = M[int(b["direction"][r])].numpy(); 
        o, h, D = measure(sim_tips(e)[None], b["direction"][[r]].long(), torch.tensor([.17]))
        print(dn, c, r, v["label"], "set", float(b["stage"][r]), "stored %.1f picture %.1f" % (b["angle"][r], a), "folds toward", (w[:2] @ m > 0), "size %.1f" % (100*b["size"][r]), "near %.1f low %.1f mean %.1f" % (100*D.min(), 100*h.min(), 100*h.mean()))
