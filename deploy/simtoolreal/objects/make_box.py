"""Write a textured box mesh for FoundationPose: <out>/<name>.obj + material.mtl + material_0.png.

The box is centred on the origin (or on --center), sizes in metres along x, y, z (give the long side first
to keep x long, as flat_eraser). Each face is its own grid of vertices (flat normals, ~--step spacing). The texture has one
solid patch per face (--rgb, or --face_rgb for that face) and every UV points at its face's patch, so it
loads like flat_eraser.obj (trimesh visual.kind == 'texture').

    .venv_deploy/bin/python deploy/simtoolreal/objects/make_box.py wood_block 0.14 0.045 0.045 --rgb 214 180 135 \
        --face_rgb y 255 0 0 --face_rgb z 0 255 0

    # flat_eraser_red: flat_eraser's frame (x from -2.75 to 9.75 cm), red, -y the old eraser's brush colour
    .venv_deploy/bin/python deploy/simtoolreal/objects/make_box.py flat_eraser_red 0.125 0.027 0.05 \
        --center 0.035 0 0 --rgb 255 0 0 --face_rgb y- 26 25 26

--face_rgb SIDE R G B: SIDE is +x, -x, ... (or x+, x-, ...: argparse takes a bare -y for an option) for one
face, or x, y, z for both faces along that axis.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent


def face_grid(origin, u, v, n_u, n_v):
    """Vertices and triangles of the rectangle origin + s u + t v, s, t in [0, 1], wound so (u x v) faces out."""
    s, t = np.meshgrid(np.linspace(0, 1, n_u + 1), np.linspace(0, 1, n_v + 1), indexing="ij")
    verts = origin + s[..., None] * u + t[..., None] * v
    idx = np.arange((n_u + 1) * (n_v + 1)).reshape(n_u + 1, n_v + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return verts.reshape(-1, 3), faces


SIDES = ["+x", "-x", "+y", "-y", "+z", "-z"]   # box()'s face order
PATCH = 16                                     # texture pixels per face patch


def box(size, step, center=(0, 0, 0)):
    """Vertices, triangles, and each vertex's face (index into SIDES)."""
    h = np.asarray(size) / 2
    verts, faces, side = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3)
            n[axis] = sign
            a1, a2 = (axis + 1) % 3, (axis + 2) % 3
            u, v = np.zeros(3), np.zeros(3)
            u[a1], v[a2] = 2 * h[a1], 2 * h[a2]
            if sign < 0:
                u, v = v, u                     # keep u x v = outward normal
            origin = np.asarray(center) + n * h - u / 2 - v / 2
            vv, ff = face_grid(origin, u, v, max(1, round(np.linalg.norm(u) / step)),
                               max(1, round(np.linalg.norm(v) / step)))
            faces.append(ff + sum(len(x) for x in verts))
            verts.append(vv)
            side.append(np.full(len(vv), len(side)))
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(side)


def face_colours(rgb, face_rgb):
    """The 6 faces' colours (SIDES order): rgb, then each --face_rgb on top."""
    cols = [tuple(rgb)] * 6
    for side, *c in face_rgb or []:
        if len(side) == 2 and side[1] in "+-":
            side = side[1] + side[0]            # y- -> -y
        if side not in SIDES + ["x", "y", "z"]:
            raise SystemExit(f"--face_rgb {side}: one of {SIDES} or x, y, z")
        for i, s in enumerate(SIDES):
            if side in (s, s[1]):
                cols[i] = tuple(int(x) for x in c)
    return cols


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("size", type=float, nargs=3, help="x y z [m]")
    p.add_argument("--rgb", type=int, nargs=3, required=True, help="colour, 0-255 (best: as the camera sees it)")
    p.add_argument("--face_rgb", nargs=4, action="append", metavar=("SIDE", "R", "G", "B"),
                   help="one face's (+x ... -z) or both faces' (x, y, z) colour; repeat for more")
    p.add_argument("--center", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"),
                   help="box centre in the mesh frame [m] (the frame the policy and FoundationPose use)")
    p.add_argument("--step", type=float, default=0.005, help="vertex spacing [m]")
    p.add_argument("--out", type=Path, help="default: objects/<name>/")
    args = p.parse_args()

    out = args.out or HERE / args.name
    out.mkdir(parents=True, exist_ok=True)
    verts, faces, side = box(args.size, args.step, args.center)
    cols = face_colours(args.rgb, args.face_rgb)
    tex = Image.new("RGB", (6 * PATCH, PATCH))
    for i, c in enumerate(cols):
        tex.paste(c, (i * PATCH, 0, (i + 1) * PATCH, PATCH))
    uv = np.stack([(side + 0.5) / 6, np.full(len(side), 0.5)], 1)   # each vertex: the middle of its face's patch
    mesh = trimesh.Trimesh(verts, faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.SimpleMaterial(
                               image=tex, diffuse=(255, 255, 255, 255))))   # Kd 1: the texture as is
    closed = trimesh.Trimesh(verts, faces)      # faces own their vertices (flat normals); merged to check
    assert closed.is_watertight and closed.is_winding_consistent and closed.volume > 0
    # trimesh writes <name>.obj, material.mtl and material_0.png (the names flat_eraser uses)
    files = trimesh.exchange.obj.export_obj(mesh, include_texture=True, return_texture=True,
                                            mtl_name="material.mtl")
    obj, extra = files
    (out / f"{args.name}.obj").write_text(obj)
    for fname, data in extra.items():
        (out / fname).write_bytes(data)

    back = trimesh.load(out / f"{args.name}.obj", process=False)
    print(f"{out / (args.name + '.obj')}: {len(back.vertices)} vertices, {len(back.faces)} faces, "
          f"bounds {back.bounds.tolist()}, visual {back.visual.kind}, files {sorted(x.name for x in out.iterdir())}")
    print("  " + ", ".join(f"{s} {c}" for s, c in zip(SIDES, cols)))


if __name__ == "__main__":
    main()
