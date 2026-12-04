"""Paper Fig. 1 stills in Blender Cycles (GPU path tracing): recorded episodes (render_vbd.py --record /
record_successes.py .npz) with the Flexiv + Wuji visual meshes, an oak table, a pale studio floor, textured cloth or
PLA plates. Spec from make_spec.py (README.md has the setup); `"white": true` in the spec (or a shot) renders
the objects alone on white, shadows kept, cropped (transparent PNG + <name>_white.png):

    $BPY_PYTHON figures/fig1_teaser/render_blender.py spec.json

Isaac Sim's RTX renderer segfaults at startup in the container on this cluster (rtx.scenedb, L40S and A100), so
the stills are drawn here. No physics runs: every pose is the recording's. Positions are metres, env-local.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

spec = json.loads(Path(sys.argv[1]).read_text())
ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "outputs/figures/fig1_teaser/tex"  # make_textures.py
PLATE_BLUE, PLATE_ORANGE = (0.30, 0.52, 0.80), (0.95, 0.47, 0.12)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            print(f"[fig1] cycles device {kind}: {[d.name for d in devs]}", flush=True)
            break
    except TypeError:
        continue
scene.cycles.device = "GPU"
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Base Contrast"
scene.render.image_settings.file_format = "PNG"

# ------------------------------------------------------------------------------------------------ world, lights
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.92, 0.93, 0.95, 1.0)
bg.inputs["Strength"].default_value = float(spec.get("world", 0.55))


def area_light(name, loc, target, power, size):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = power
    ld.size = size
    ld.color = (1.0, 0.97, 0.93)
    ob = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(ob)
    ob.location = Vector(loc)
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


LIGHTS = []

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.sensor_width = 36.0
cam_data.clip_start = 0.01
cam_data.clip_end = 100.0

# ------------------------------------------------------------------------------------------------ materials
MATS: dict = {}


def principled(name, rgb=None, rough=0.5, spec=0.5, tex=None, sheen=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if tex is not None:
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(str(tex))
        nt.links.new(im.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*rgb, 1.0)
    return m


def mat(key, make):
    if key not in MATS:
        MATS[key] = make()
    return MATS[key]


# ------------------------------------------------------------------------------------------------ geometry
COL = bpy.data.collections.new("obj")
scene.collection.children.link(COL)


def add_mesh(name, v, f, material, uv=None, smooth=True, mods=()):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v, np.float64).tolist(), [], np.asarray(f, np.int64).reshape(-1, 3).tolist())
    me.update()
    if uv is not None:
        layer = me.uv_layers.new(name="UV")
        loops = np.zeros(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", loops)
        layer.data.foreach_set("uv", np.asarray(uv, np.float32)[loops].ravel())
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    COL.objects.link(ob)
    for kind, kw in mods:
        md = ob.modifiers.new(kind, kind)
        for k, val in kw.items():
            setattr(md, k, val)
    return ob


def quat_R(q):  # xyzw
    x, y, z, w = map(float, q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box(lo, hi, tile):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v, f, st = [], [], []
    for ax in range(3):
        u, w = [a for a in range(3) if a != ax]
        for s in (0, 1):
            base = len(v)
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = np.zeros(3)
                p[ax], p[u], p[w] = (lo, hi)[s][ax], (lo, hi)[du][u], (lo, hi)[dw][w]
                v.append(p)
                st.append((p[u] / tile, p[w] / tile))
            f += [(base, base + 1, base + 2), (base, base + 2, base + 3)] if s else [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    return np.array(v), np.array(f), np.array(st)


def prism(poly, thick):
    poly = np.asarray(poly, np.float64)
    n, h = len(poly), 0.5 * thick
    top, bot = np.c_[poly, np.full(n, h)], np.c_[poly, np.full(n, -h)]
    v = [top, bot]
    f = [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)]
    off = 2 * n
    for i in range(n):
        j = (i + 1) % n
        v.append(np.stack([bot[i], bot[j], top[j], top[i]]))
        f += [(off, off + 1, off + 2), (off, off + 2, off + 3)]
        off += 4
    return np.concatenate(v), np.array(f)


SMOOTH = 8  # Catmull-Rom samples per particle spacing


def catmull_rom_weights(n, k):
    ts = np.linspace(0.0, n - 1.0, k * (n - 1) + 1)
    W = np.zeros((len(ts), n))
    for a, t in enumerate(ts):
        i = min(int(np.floor(t)), n - 2)
        u = t - i
        c = (-0.5 * u ** 3 + u ** 2 - 0.5 * u, 1.5 * u ** 3 - 2.5 * u ** 2 + 1.0,
             -1.5 * u ** 3 + 2.0 * u ** 2 + 0.5 * u, 0.5 * u ** 3 - 0.5 * u ** 2)
        for m, w in zip((i - 1, i, i + 1, i + 2), c):
            if m < 0:                       # ghost point past the edge, extrapolated (2 p0 - p1): no kink in the end cell
                W[a, 0] += 2 * w; W[a, 1] -= w
            elif m > n - 1:
                W[a, n - 1] += 2 * w; W[a, n - 2] -= w
            else:
                W[a, m] += w
    return W


def grid_faces(m):
    f = []
    for a in range(m - 1):
        for b in range(m - 1):
            v00, v01, v10, v11 = a * m + b, a * m + b + 1, (a + 1) * m + b, (a + 1) * m + b + 1
            f += [(v00, v10, v11), (v00, v11, v01)]
    return np.array(f)


vis = np.load(spec["visual"], allow_pickle=True)
VIS = [(str(k).split("|")[0], vis[f"v{i}"].astype(np.float64), vis[f"f{i}"].astype(np.int64),
        tuple(float(c) / 255.0 for c in vis["rgb"][i])) for i, k in enumerate(vis["keys"])]


def srgb2lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def build_scene(i, sc):
    ep = np.load(sc["npz"], allow_pickle=True)
    t = int(sc["t"]) if int(sc["t"]) >= 0 else len(ep["cloth"]) + int(sc["t"])
    off = np.array([*sc.get("offset", (0.0, 0.0)), 0.0])
    names = [str(x).rsplit("/", 1)[-1] for x in ep["body_label"]]
    q = np.asarray(ep["body_q"][t], np.float64)
    for k, (body, v, f, rgb) in enumerate(VIS):
        if body not in names:
            continue
        p = q[names.index(body)]
        lum = sum(rgb) / 3
        m = mat(("robot", rgb), lambda rgb=rgb, lum=lum: principled(
            f"robot{len(MATS)}", srgb2lin(rgb), rough=0.32 if lum > 0.7 else 0.42, spec=0.5, coat=0.15 if lum > 0.7 else 0.0))
        add_mesh(f"s{i}_r{k}", v @ quat_R(p[3:7]).T + p[:3] + off, f, m)
    ts = np.asarray(ep["table_size"], np.float64) if "table_size" in ep.files else np.array([0.6, 0.4, 0.3])
    tq = q[names.index("box")] if "box" in names else np.asarray(ep["table_q"], np.float64)
    c = tq[:3] + off
    v, f, st = box(c - 0.5 * ts - [5e-4, 5e-4, 0], c + 0.5 * ts + [5e-4, 5e-4, 0], 0.6)
    add_mesh(f"s{i}_table", v, f, mat("oak", lambda: principled("oak", tex=TEX / "oak.png", rough=0.45, spec=0.4, coat=0.2)),
             st, smooth=False, mods=(("BEVEL", {"width": 0.004, "segments": 3}),))
    floor_z = c[2] - 0.5 * ts[2]
    if i == 0:
        v, f, st = box([-40, -40, floor_z - 0.02], [40, 40, floor_z], 1.0)
        add_mesh("floor", v, f, mat("floor", lambda: principled("floor", (0.62, 0.62, 0.61), rough=0.85, spec=0.2)), smooth=False)
    cloth = np.asarray(ep["cloth"], np.float64)
    if "plate_q" in ep.files:
        polys = [np.asarray(pp, np.float64) for pp in ep["plate_polys"]]
        if "plate_polys_m" in ep.files:
            polys = [np.asarray(pp, np.float64) for pp in ep["plate_polys_m"]]
        else:
            half = 0.5 * float(np.ptp(cloth[0][:, :2], axis=0).max())
            span = max(float(np.abs(pp).max()) for pp in polys)
            polys = [pp * (half / span) for pp in polys]
        pnames = [str(x) for x in ep["plate_names"]] if "plate_names" in ep.files else [str(k) for k in range(len(polys))]
        for k, pp in enumerate(polys):
            pq = np.asarray(ep["plate_q"][t][k], np.float64)
            v, f = prism(pp, float(ep["plate_thickness"]))
            rgb = PLATE_BLUE if (pnames[k].startswith("left") or (k == 0 and not pnames[0].startswith("r"))) else PLATE_ORANGE
            add_mesh(f"s{i}_plate{k}", v @ quat_R(pq[3:7]).T + pq[:3] + off, f,
                     mat(("pla", rgb), lambda rgb=rgb: principled(f"pla{len(MATS)}", srgb2lin(rgb), rough=0.55, spec=0.35)),
                     smooth=False, mods=(("BEVEL", {"width": 0.0006, "segments": 2}),))
    else:
        res = int(round(len(cloth[0]) ** 0.5))
        W = catmull_rom_weights(res, SMOOTH)
        m = W.shape[0]
        pts = np.einsum("ai,bj,ijc->abc", W, W, cloth[t].reshape(res, res, 3)).reshape(-1, 3)
        pts[:, 2] += float(sc.get("lift_m", 1.0e-3))
        tile = float(sc.get("tile_m", 0.1))
        size = float(np.ptp(cloth[0][:, :2], axis=0).max())
        uu, vv = np.meshgrid(np.linspace(0, size / tile, m), np.linspace(0, size / tile, m), indexing="ij")
        tex = sc["texture"]
        add_mesh(f"s{i}_cloth", pts + off, grid_faces(m),
                 mat(("cloth", tex), lambda: principled(f"cloth{len(MATS)}", tex=tex, rough=0.9, spec=0.15, sheen=0.4)),
                 np.c_[vv.ravel(), uu.ravel()],
                 mods=(("SOLIDIFY", {"thickness": float(sc.get("thick_m", 0.0015)), "offset": 0.0}),
                       ("SUBSURF", {"levels": 2, "render_levels": 2})))


def finish(out, white):
    """White mode: crop the RGBA render to its content (shadow included), keep it, and write <name>_white.png."""
    if not white:
        return
    from PIL import Image
    im = Image.open(out).convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.where(a > 6)
    if len(xs):
        pad = int(0.04 * max(im.size))
        im = im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height)))
    im.save(out)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    bg.convert("RGB").save(out.with_name(out.stem + "_white.png"))


for shot in spec["shots"]:
    for ob in list(COL.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for lt in LIGHTS:
        bpy.data.objects.remove(lt, do_unlink=True)
    for i, sc in enumerate(shot["scenes"]):
        build_scene(i, sc)
    # white: transparent film; tables and floor give way to one wide shadow-catcher plane at the table top
    # -> <out> (RGBA, cropped) + <out>_white.png
    white = bool(shot.get("white", spec.get("white", False)))
    scene.render.film_transparent = white
    scene.render.image_settings.color_mode = "RGBA" if white else "RGB"
    if white:
        top = None
        for ob in list(COL.objects):
            if ob.name.endswith("_table"):
                z = max(v.co.z for v in ob.data.vertices)
                top = z if top is None else max(top, z)
            if ob.name == "floor" or ob.name.endswith("_table"):
                bpy.data.objects.remove(ob, do_unlink=True)
        catcher = add_mesh("catcher", [(-50, -50, top or 0), (50, -50, top or 0), (50, 50, top or 0), (-50, 50, top or 0)],
                           [(0, 1, 2), (0, 2, 3)], mat("floor", lambda: principled("floor", (0.62, 0.62, 0.61), rough=0.85, spec=0.2)), smooth=False)
        catcher.is_shadow_catcher = True
    eye, tgt = Vector(shot["eye"]), Vector(shot["target"])
    cam.location = eye
    cam.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = float(shot.get("focal", 35.0))
    # key light above / front-left of the camera, fill from the right, both aimed at the target
    d = (eye - tgt).normalized()
    side = d.cross(Vector((0, 0, 1))).normalized()
    span = (eye - tgt).length
    LIGHTS[:] = [area_light("key", tgt + span * (0.6 * d - 0.7 * side + Vector((0, 0, 1.3))), tgt, 220.0 * span ** 2, 1.2 * span),
                 area_light("fill", tgt + span * (0.8 * d + 0.9 * side + Vector((0, 0, 0.5))), tgt, 70.0 * span ** 2, 1.5 * span)]
    scene.render.resolution_x = int(shot.get("w", 1200))
    scene.render.resolution_y = int(shot.get("h", 900))
    scene.render.resolution_percentage = 100
    scene.cycles.samples = int(shot.get("spp", 256))
    out = Path(shot["out"])
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    finish(out, white)
    print("[fig1]", out, flush=True)
