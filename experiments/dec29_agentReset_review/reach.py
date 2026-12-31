"""Where the fingertips are, over all flat states of the strips bank (forward kinematics of the stored joints): height above the table and distance to the
board's moving edge. Checked against the simulated poses of results/start_poses. -> results/reach.pt, tables on stdout"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch, xml.etree.ElementTree as ET
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DN = ("t2b", "b2t", "l2r", "r2l"); M = torch.tensor([[0., -1], [0, 1], [1, 0], [-1, 0]])
e = pickle.load(open(HERE / "results/start_poses/b2t_3.pkl", "rb"))
bodies = {}
for s in e["shapes"]:
    if s[4] == "robot": bodies[s[0][1]] = s[1].split("/")[1]
names = [bodies[i] for i in range(28)]
urdf = next(p for p in map(Path, sys.argv[1:2]))
def rpy(v):
    r, p, y = v; cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
def quatR(q):                                                                  # xyzw or wxyz decided by the check below
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
TIPS = [n for n in names if n.endswith("distal")]                              # pad end: 2 mm short of the mesh end
TIPZ = {n: (-.028 if "thumb" in n else -.024) for n in TIPS}
def fk(q, Rb, tb):
    out, B = {"base_link": (torch.tensor(Rb).float().expand(len(q), 3, 3), torch.tensor(tb).float().expand(len(q), 3))}, len(q)
    def get(l):
        if l not in out:
            j = joints[l]; Rp, tp = get(j.find("parent").get("link")); o = j.find("origin")
            f = lambda k: [float(v) for v in (o.get(k) if o is not None and o.get(k) else "0 0 0").split()]
            R0, t0 = torch.tensor(rpy(f("rpy"))).float(), torch.tensor(f("xyz")).float()
            R, t = Rp @ R0, tp + Rp @ t0
            if j.get("type") != "fixed":
                a = torch.tensor([float(v) for v in j.find("axis").get("xyz").split()]); th = q[:, names.index(l) - 1]
                K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                R = R @ (torch.eye(3) + torch.sin(th)[:, None, None] * K + (1 - torch.cos(th))[:, None, None] * (K @ K))
            out[l] = (R, t)
        return out[l]
    return torch.stack([get(n)[1] + get(n)[0][:, :, 2] * TIPZ[n] for n in TIPS], 1)
def base(e): p = e["frame"][0][0].astype(float); return p[:3], p[3:]
tb, qb = base(e); print("base", tb.round(3), qb.round(3))
b = torch.load(ROOT / "experiments/dec22_reset_bank/bank/strips_d2.pt", weights_only=False)
tableZ = float(e["frame"][2][0][2]) + .15
chain = json.loads((HERE / "results/chain.json").read_text())
USE = dict(t2b="index+middle+ring|thumb|", b2t="thumb|index+middle+ring|", l2r="index+middle|thumb|", r2l="index+middle+ring|thumb|")
def sim_tips(e): return torch.tensor(np.stack([e["frame"][0][names.index(n)][:3] + quatR(e["frame"][0][names.index(n)][3:])[:, 2] * TIPZ[n] for n in TIPS])).float()
def measure(tips, d, size):                                                    # tips (B,5,3)
    m = M[d]; s = torch.stack([-m[:, 1], m[:, 0]], -1)
    out = (tips[..., :2] * m[:, None]).sum(-1) - size[:, None] / 2; side = ((tips[..., :2] * s[:, None]).sum(-1).abs() - size[:, None] / 2).clamp(min=0)
    h = tips[..., 2] - tableZ
    return out, h, (out ** 2 + h ** 2 + side ** 2).sqrt()
if __name__ == "__main__":
    print("tips", TIPS, "table top", round(tableZ, 3))
    Rb = quatR(qb); worst = 0
    for dn, lab in USE.items():
        for c in range(1, 7):
            e = pickle.load(open(HERE / f"results/start_poses/{dn}_{c}.pkl", "rb")); r = chain[dn][lab][max(c - 2, 0)]
            t = sim_tips(e)[None]; board = [v for k, v in e["frame"].items() if k not in (0, 2)][0]
            o, h, D = measure(t, b["direction"][[r]].long(), torch.tensor([.17]))
            err = float("nan") if c == 1 else float((fk(b["joint_pos"][[r]].float(), Rb, tb)[0] - t[0]).norm(dim=-1).max())
            print(dn, c, "row", r, "dir", DN[int(b["direction"][r])], "stage", float(b["stage"][r]), "size %.3f" % b["size"][r], "FKerr mm %.2f" % (1e3 * err),
                  "| nearest tip %.1f cm to edge, height of lowest %.1f, mean 5 tips: height %.1f out %.1f cm" % (100*D.min(), 100*h.min(), 100*h.mean(), 100*o.mean()), "board root", board[0][:3].round(3), "crease body z", board[:, 2].round(3).min())
    pinch = torch.tensor([f >= 0 and b["families"][f]["group"] == "pinch" for f in b["family"].tolist()])
    rows = torch.nonzero(pinch & (b["stage"] < 0)).flatten()
    o, h, D = measure(fk(b["joint_pos"][rows].float(), Rb, tb), b["direction"][rows].long(), b["size"][rows])
    torch.save(dict(rows=rows, out=o, height=h, dist=D, tips=TIPS), HERE / "results/reach.pt")
    f = lambda v: "%.1f (%.1f-%.1f)" % tuple(100 * np.percentile(v.numpy(), [50, 5, 95]))
    under_thumb = torch.tensor([b["labels"][l].startswith("thumb|") for l in b["label"][rows].tolist()])
    for d in range(4):
        for st, nm in ((-3, "1/3"), (-2, "2/3"), (-1, "arrived")):
            for sn, sel in (("all", torch.ones_like(under_thumb)), ("thumb under", under_thumb), ("fingers under", ~under_thumb)):
                k = (b["direction"][rows] == d) & (b["stage"][rows] == st) & sel
                if k.any(): print(DN[d], nm, sn, int(k.sum()), "nearest tip dist", f(D[k].min(1).values), "| lowest tip height", f(h[k].min(1).values), "| mean height", f(h[k].mean(1)))
    for c in ("t2b", "b2t", "l2r", "r2l"):
        for i, r in enumerate(chain[c][USE[c]][:2]):
            k = int((rows == r).nonzero()); s = (b["direction"][rows] == b["direction"][r]) & (b["stage"][rows] == b["stage"][r]); sf = s & (b["family"][rows] == b["family"][r])
            pc = lambda v, s_: "%.0f%%" % (100 * (v[s_] < v[k]).float().mean())
            print("shown", c, ("1/3", "2/3")[i], "dist pct", pc(D.min(1).values, s), "in family", pc(D.min(1).values, sf), "height pct", pc(h.min(1).values, s), pc(h.min(1).values, sf))
