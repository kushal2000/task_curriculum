"""Fig. 1 DOF schematic: the rigid proxy (2 plates, 1 hinge) and the VBD sheet (7 x 7 particles) mid-fold, drawn
as inline SVG at one scale and one view. The cloth is a real recorded frame; the proxy is box2 at the same flap angle.

    python figures/fig1_teaser/dof_schematic.py <vbd recording.npz> <frame> [out.json]

Prints / writes {"rigid": {...}, "cloth": {...}}: each an SVG viewBox size and its inner markup, for the artboard.
"""
import json
import sys

import numpy as np

rec, t = sys.argv[1], int(sys.argv[2])
out_path = sys.argv[3] if len(sys.argv) > 3 else None
A, E, S, PAD = np.radians(-32), np.radians(30), 1500.0, 12.0  # view azimuth / elevation, px per metre
N = 7

cl = np.asarray(np.load(rec, allow_pickle=True)["cloth"], np.float64)
c0 = cl[0].mean(0)
P = cl[t] - c0
P[:, 2] -= P[:, 2].min()
mov, st = P[:, 2] > 0.012, P[:, 2] < 0.004
band = P[(P[:, 2] >= 0.002) & (P[:, 2] <= 0.02)][:, :2]
cdir = np.linalg.svd(band - band.mean(0))[2][0]                 # the crease's direction
nrm = np.array([cdir[1], -cdir[0]])
if (P[mov][:, :2].mean(0) - P[st][:, :2].mean(0)) @ nrm < 0:
    nrm = -nrm
a = np.arctan2(nrm[1], nrm[0])
R = np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])
P[:, :2] = (P[:, :2] - band.mean(0)) @ R.T                      # crease on the y axis, flap toward +x
tip = P[mov][np.argmax(P[mov][:, 2])]
phi = np.arctan2(tip[2], abs(tip[0]) + 1e-4)


def proj(p):
    p = np.asarray(p, float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([np.cos(A) * x - np.sin(A) * y, -z * np.cos(E) + (np.sin(A) * x + np.cos(A) * y) * np.sin(E)], -1) * S


def depth(p):
    return np.sin(A) * p[0] + np.cos(A) * p[1] - 0.3 * p[2]


def svg(items, pts):
    lo, hi = pts.min(0) - PAD, pts.max(0) + PAD
    fmt = lambda q: f"{q[0] - lo[0]:.1f},{q[1] - lo[1]:.1f}"
    body = []
    for kind, data, style in items:
        if kind == "poly":
            body.append(f'<polygon points="{" ".join(fmt(q) for q in data)}" {style}></polygon>')
        elif kind == "line":
            body.append(f'<line x1="{data[0][0] - lo[0]:.1f}" y1="{data[0][1] - lo[1]:.1f}" x2="{data[1][0] - lo[0]:.1f}" '
                        f'y2="{data[1][1] - lo[1]:.1f}" {style}></line>')
        elif kind == "path":
            body.append(f'<polyline points="{" ".join(fmt(q) for q in data)}" {style}></polyline>')
        else:
            body.append(f'<circle cx="{data[0] - lo[0]:.1f}" cy="{data[1] - lo[1]:.1f}" {style}></circle>')
    w, h = hi - lo
    return {"w": round(float(w)), "h": round(float(h)), "svg": "".join(body)}


# ------------------------------------------------------------------ cloth: 72 triangles, 120 edges, 49 particles
G = P.reshape(N, N, 3)
Q = proj(G)
tris, edges = [], set()
for i in range(N - 1):
    for j in range(N - 1):
        a_, b_, c_, d_ = (i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)
        for tr in ([(a_, b_, d_), (a_, d_, c_)] if (i + j) % 2 == 0 else [(a_, b_, c_), (b_, d_, c_)]):  # checkerboard
            tris.append((np.mean([depth(G[p]) for p in tr]), tr))
            for k in range(3):
                edges.add(tuple(sorted((tr[k], tr[(k + 1) % 3]))))
tris.sort(key=lambda x: -x[0])
items = [("poly", [Q[p] for p in tr], 'fill="#8fa9cc" fill-opacity="0.6" stroke="none"') for _, tr in tris]
items += [("line", (Q[e0], Q[e1]), 'stroke="#2f4a6e" stroke-width="0.9"') for e0, e1 in sorted(edges)]
items += [("dot", Q[i, j], 'r="3.4" fill="#e8731c" stroke="#ffffff" stroke-width="0.8"') for i in range(N) for j in range(N)]
cloth = svg(items, Q.reshape(-1, 2))
cloth.update(particles=N * N, dof=3 * N * N, triangles=len(tris), edges=len(edges),
             bending=len(edges) - 4 * (N - 1))

# ------------------------------------------------------------------ rigid box2 at the same flap angle
h = 0.05
left = np.array([[-h, -h, 0], [0, -h, 0], [0, h, 0], [-h, h, 0]])
right = np.array([[0, -h, 0], [h * np.cos(phi), -h, h * np.sin(phi)], [h * np.cos(phi), h, h * np.sin(phi)], [0, h, 0]])
o = np.array([-h / 2, 0, 0.001])
axes = [proj(np.array([o, o + v * 0.032])) for v in np.eye(3)]
arc = proj(np.array([[0.024 * np.cos(s), -h, 0.024 * np.sin(s)] for s in np.linspace(0, phi, 14)]))
hinge = proj(np.array([[0, -h - 0.008, 0], [0, h + 0.008, 0]]))
items = [("poly", proj(left), 'fill="#a9c6e2" stroke="#39577a" stroke-width="1.4"'),
         ("poly", proj(right), 'fill="#f4bd86" stroke="#a5602a" stroke-width="1.4"'),
         ("line", hinge, 'stroke="#1b1d21" stroke-width="3" stroke-linecap="round"')]
items += [("line", ax, f'stroke="{c}" stroke-width="2.2" stroke-linecap="round"') for ax, c in zip(axes, ("#c0392b", "#2e8b57", "#1f4e8c"))]
items += [("path", arc, 'fill="none" stroke="#1b1d21" stroke-width="1.3"')]
pts = np.concatenate([proj(left), proj(right), hinge, *axes, arc])
rigid = svg(items, pts)
lo = pts.min(0) - PAD
rigid.update(theta=[round(float(arc[7][0] - lo[0])), round(float(arc[7][1] - lo[1]))],
             origin=[round(float(axes[0][0][0] - lo[0])), round(float(axes[0][0][1] - lo[1]))], phi_deg=round(float(np.degrees(phi))))

res = {"frame": t, "rigid": rigid, "cloth": cloth}
if out_path:
    json.dump(res, open(out_path, "w"))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "svg"} if isinstance(v, dict) else v for k, v in res.items()}))
