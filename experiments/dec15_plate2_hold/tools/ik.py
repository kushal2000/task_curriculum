"""Kinematic start-state solve: Flexiv + right Wuji pinching the raised plate of plate2 (numpy/scipy)."""
import xml.etree.ElementTree as ET, numpy as np, sys, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
REPO = str(__import__("pathlib").Path(__file__).resolve().parents[3])
URDF = REPO + "/assets/flexiv_wuji/rizon4s_right_wuji_real_limits.urdf"
ROOT = np.array([0.0, 0.51, 0.20]); TABLE_Z = 0.53; SHELL = 0.005; TABLE_HALF = (0.3, 0.2)
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
PAD = {"thumb": -0.0229, "index_finger": -0.019, "middle_finger": -0.019, "ring_finger": -0.019, "pinky": -0.019}
HOME = dict(joint1=-2.0944, joint2=0.0, joint3=0.5236, joint4=1.7453, joint5=2.618, joint6=1.3963, joint7=2.0944)
ARM = tuple(f"joint{i}" for i in range(1, 8))
HAND = {"thumb": ("r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip"),
        **{f: (f"r_{f}_mcp_flex", f"r_{f}_pip", f"r_{f}_dip") for f in FINGERS[1:]}}
MOVED = ARM + tuple(n for f in FINGERS for n in HAND[f])

class Kin:
    def __init__(self):
        root = ET.parse(URDF).getroot()
        self.j = {}
        for j in root.findall("joint"):
            o = j.find("origin"); m = np.eye(4)
            if o is not None:
                m[:3, :3] = Rot.from_euler("xyz", [float(v) for v in (o.get("rpy") or "0 0 0").split()]).as_matrix()
                m[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            ax = j.find("axis"); ax = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None
            lim = j.find("limit")
            self.j[j.find("child").get("link")] = (j.get("name"), j.get("type"), j.find("parent").get("link"), m, ax,
                                                   (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None and j.get("type") == "revolute" else None)
        self.limits = {v[0]: v[5] for v in self.j.values() if v[5]}
        self.links = [l.get("name") for l in root.findall("link")]
    def fk(self, q):
        """link -> (4,4) in env frame."""
        out = {}
        def get(l):
            if l in out: return out[l]
            if l not in self.j:
                m = np.eye(4); m[:3, 3] = ROOT
            else:
                name, typ, parent, m0, ax, _ = self.j[l]
                m = get(parent) @ m0
                if typ == "revolute":
                    a = np.eye(4); a[:3, :3] = Rot.from_rotvec(ax / np.linalg.norm(ax) * q.get(name, 0.0)).as_matrix(); m = m @ a
            out[l] = m; return m
        for l in self.links: get(l)
        return out

def plate_frame(c, yaw, size, theta, cz=None):
    """Far-edge midpoint of the moving plate and its axes (env frame): u along the edge, e_r out along the
    plate (crease -> edge), n the plate's top-face normal."""
    L = size / 2; cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
    e_r = Rz @ np.array([np.cos(theta), 0, np.sin(theta)]); n = Rz @ np.array([-np.sin(theta), 0, np.cos(theta)])
    u = Rz @ np.array([0, 1.0, 0]); crease = np.array([c[0], c[1], TABLE_Z + SHELL + 0.0005 if cz is None else cz])
    return crease + L * e_r, u, e_r, n, crease

def solve(c, yaw, size, theta, variant, clear=0.0125, depth=0.012, seeds=6, rng=None, x0=None, tclear=None, arm=None, thumb_between=("middle_finger", "ring_finger"), out=0.03, tipw=0.03, fdepth=None, cz=None, table_z=None):
    """variant A: four fingers on the top face (+n), thumb on the bottom; B: thumb on top, fingers on the bottom."""
    kin = solve.kin; rng = rng or np.random.default_rng(0)
    edge, u, e_r, n, crease = plate_frame(c, yaw, size, theta, cz)
    tz = TABLE_Z if table_z is None else table_z
    sf = 1.0 if variant == "A" else -1.0   # the fingers' side of the plate along n
    lo = np.array([kin.limits[j][0] for j in MOVED]); hi = np.array([kin.limits[j][1] for j in MOVED])
    half_edge = size / 2
    def res(x, full=False):
        if arm is not None: x = np.concatenate([arm, x[7:]])
        q = dict(zip(MOVED, x)); T = kin.fk(q); r = []; pads = {}
        for f in FINGERS:
            D = T[f"r_{f}_distal"]; p = (D @ np.array([0, 0, PAD[f], 1.0]))[:3]; nrm = D[:3, 1]
            d = p - edge; pads[f] = np.array([d @ u, -(d @ e_r), d @ n]); s = sf if f != "thumb" else -sf
            cl = clear if f != "thumb" or tclear is None else tclear
            if f != "thumb" and fdepth is not None:   # finger pads anywhere in [fdepth[0], fdepth[1]] from the edge, all at one depth
                dres = max(0.0, fdepth[0] - pads[f][1]) + max(0.0, pads[f][1] - fdepth[1])
            else:
                dres = pads[f][1] - depth
            r += [dres, pads[f][2] - s * cl, 0.02 * (nrm @ n + s) * (arm is None)]
            if f != "thumb" and arm is None:          # the fingertip points into the plate (toward the crease), not back out of it
                r.append(tipw * (-(D[:3, 2]) @ (-e_r) - 1.0))
            r.append(max(0.0, abs(pads[f][0]) - (half_edge - 0.012)))          # on the plate along the edge
        us = [pads[f][0] for f in FINGERS[1:]]
        if fdepth is not None:
            vs = [pads[f][1] for f in FINGERS[1:]]; r += [0.5 * (v_ - np.mean(vs)) for v_ in vs]
        r.append(0.3 * np.mean(us))                                           # roughly centred on the edge
        r.append(pads["thumb"][0] - 0.5 * (pads[thumb_between[0]][0] + pads[thumb_between[1]][0]))
        for f in FINGERS[1:]: r.append(0.005 * (q[f"r_{f}_dip"] - 0.8 * q[f"r_{f}_pip"]))
        # keep the hand's other links and the arm off the table / root plate (10 mm + link radius ~12 mm)
        for l, T_ in T.items():
            if l.startswith("r_") or l in ("link7", "link6", "link5"):
                r.append(3.0 * max(0.0, tz + (0.03 if not l.startswith("r_") else 0.016) - T_[2, 3]))
        # the wrist, forearm and palm stay beyond the plate's far edge (v < -out): the hand comes over the edge
        if arm is None:
            pts = [T["link7"][:3, 3], T["link6"][:3, 3], (T["link7"] @ np.array([0.0018, -0.0149, 0.1948, 1.0]))[:3]] + \
                  [T[f"r_{f}_proximal"][:3, 3] for f in FINGERS]
            for i_, p_ in enumerate(pts):
                r.append(2.0 * max(0.0, -((p_ - edge) @ e_r) + (out if i_ < 3 else 0.0)))
        else:
            r += list(0.02 * (x[7:] - x0[7:]))      # the open / squeeze postures stay near the contact one
        r += list(0.002 * (x[:7] - np.array([HOME[j] for j in ARM])))
        return (np.array(r), pads, T) if full else np.array(r)
    best = None
    for k in range(seeds):
        if k == 0 and x0 is not None: s0 = x0
        else:
            s0 = np.concatenate([[HOME[j] for j in ARM], np.full(len(MOVED) - 7, 0.4)])
            if k: s0[:7] += rng.normal(0, 0.5, 7)
        s0 = np.clip(s0, lo + 1e-3, hi - 1e-3)
        sol = least_squares(res, s0, bounds=(lo, hi), x_scale="jac", max_nfev=300)
        if arm is not None: sol.x[:7] = arm
        r, pads, T = res(sol.x, True)
        err = max(max(abs(pads[f][1] - depth), abs(abs(pads[f][2]) - clear)) for f in FINGERS[1:]) * 1e3
        if best is None or sol.cost < best["cost"]:
            best = dict(cost=float(sol.cost), x=sol.x, pads=pads, err_mm=float(err), T=T)
        if best["err_mm"] < 1.0 and best["cost"] < 2e-5: break
    return best
solve.kin = Kin()

def solve_env(a):
    """One env's open / contact / squeeze postures (MOVED order) for the measured sheet: a = dict(c, yaw, size, theta, cz,
    table_z, clear, sq_f, sq_t)."""
    kw = dict(cz=a["cz"], table_z=a["table_z"]); args = (a["c"], a["yaw"], a["size"], a["theta"], "B")
    b = solve(*args, clear=a["clear"], seeds=6, rng=np.random.default_rng(a.get("seed", 0)), **kw)
    s_ = solve(*args, clear=a["clear"] - a["sq_f"], tclear=a["clear"] - a["sq_t"], seeds=1, x0=b["x"], arm=b["x"][:7], **kw)
    o = solve(*args, clear=a["clear"] + 0.025, tclear=a["clear"] + 0.020, seeds=1, x0=b["x"], arm=b["x"][:7], **kw)
    q = dict(zip(MOVED, b["x"])); T = b["T"]; edge, u, e_r, n, _ = plate_frame(a["c"], a["yaw"], a["size"], a["theta"], a["cz"])
    tip = max(float(np.degrees(np.arccos(np.clip(T[f"r_{f}_distal"][:3, 2] @ e_r, -1, 1)))) for f in FINGERS[1:])
    return dict(open=o["x"], contact=b["x"], squeeze=s_["x"], err_mm=b["err_mm"], tip_off_deg=tip)


if __name__ == "__main__":
    size = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    for variant in "AB":
        for theta in (30, 60, 90):
            row = []
            for yaw in range(0, 360, 45):
                b = solve((0.0, 0.0), np.radians(yaw), size, np.radians(theta), variant, seeds=4)
                zmin = min(T[2, 3] for l, T in b["T"].items() if l.startswith("r_") or l == "link7") - TABLE_Z
                row.append(f"{b['err_mm']:5.1f}/{zmin*100:4.1f}")
            print(variant, theta, " ".join(row), flush=True)
