"""Fig. 1 panel: the rigid proxy (2 plates, 1 hinge) next to the VBD sheet (7 x 7 particles, 72 triangles) mid-fold,
path-traced in Blender Cycles at one view and one scale, each on a transparent background with its shadow.

    $BPY_PYTHON figures/fig1_teaser/render_rigid_vs_vbd.py <vbd recording.npz> <frame> <out_dir> [w h spp]

The cloth is the recorded frame itself (its real mesh: no subdivision, smooth-shaded), with every triangle edge and
particle drawn; the proxy is box2 at the same flap angle, as in dof_schematic.py. Writes <out_dir>/{rigid,cloth}.png
(RGBA, cropped to content) and <name>_white.png, plus scale.json (pixels per metre, the same for both).
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

rec, t, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
W, H, SPP = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1400, 1100, 256)
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "outputs/figures/fig1_teaser/tex/denim.png"
N, HALF, ORTHO = 7, 0.05, 0.17
PLATE_BLUE, PLATE_ORANGE = (0.30, 0.52, 0.80), (0.95, 0.47, 0.12)
WIRE, DOT, HINGE = (0.06, 0.10, 0.18), (0.95, 0.42, 0.08), (0.08, 0.08, 0.09)

# ------------------------------------------------------------------ the recorded frame, crease on y, flap toward +x
cl = np.asarray(np.load(rec, allow_pickle=True)["cloth"], np.float64)
P = cl[t] - cl[0].mean(0)
P[:, 2] -= P[:, 2].min()
mov, st = P[:, 2] > 0.012, P[:, 2] < 0.004
band = P[(P[:, 2] >= 0.002) & (P[:, 2] <= 0.02)][:, :2]
cdir = np.linalg.svd(band - band.mean(0))[2][0]
nrm = np.array([cdir[1], -cdir[0]])
if (P[mov][:, :2].mean(0) - P[st][:, :2].mean(0)) @ nrm < 0:
    nrm = -nrm
a = np.arctan2(nrm[1], nrm[0])
R = np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])
P[:, :2] = (P[:, :2] - band.mean(0)) @ R.T
tip = P[mov][np.argmax(P[mov][:, 2])]
phi = np.arctan2(tip[2], abs(tip[0]) + 1e-4)
P[:, 2] += 0.004  # particle radius: the sheet's mid-surface sits 4 mm above the table
print(f"[vbd] frame {t}: flap {np.degrees(phi):.0f} deg", flush=True)

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
scene.cycles.device = "CPU"
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            break
    except TypeError:
        continue
if scene.cycles.device == "CPU":  # login nodes cap threads per user
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
print(f"[vbd] device {scene.cycles.device}", flush=True)
scene.cycles.use_denoising = True
scene.cycles.samples = SPP
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Base Contrast"
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.resolution_x, scene.render.resolution_y = W, H

world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.93, 0.94, 0.96, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45


def principled(name, rgb=None, rough=0.5, spec=0.5, tex=None, sheen=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Sheen Weight"].default_value = sheen
    b.inputs["Coat Weight"].default_value = coat
    if tex is not None:
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(str(tex))
        nt.links.new(im.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*rgb, 1.0)
    return m


def mesh(name, v, f, material, uv=None, smooth=True, mods=()):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v, np.float64).tolist(), [], [list(map(int, q)) for q in f])
    me.update()
    if uv is not None:
        layer = me.uv_layers.new(name="UV")
        loops = np.zeros(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", loops)
        layer.data.foreach_set("uv", np.asarray(uv, np.float32)[loops].ravel())
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    for kind, kw in mods:
        m = ob.modifiers.new(kind.lower(), kind)
        for k, val in kw.items():
            setattr(m, k, val)
    return ob


def sphere(name, loc, r, material):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=r, location=tuple(loc))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return ob


def cylinder(name, p0, p1, r, material):
    p0, p1 = Vector(p0), Vector(p1)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r, depth=(p1 - p0).length, location=(p0 + p1) / 2)
    ob = bpy.context.active_object
    ob.name = name
    ob.rotation_euler = (p1 - p0).to_track_quat("Z", "Y").to_euler()
    ob.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return ob


def box(name, corners, thick, material):
    """A plate: the quad `corners` (4 x 3, counter-clockwise from above) extruded `thick` along its normal."""
    c = np.asarray(corners, np.float64)
    n = np.cross(c[1] - c[0], c[3] - c[0])
    n /= np.linalg.norm(n)
    v = np.r_[c - n * thick / 2, c + n * thick / 2]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh(name, v, f, material, smooth=False, mods=(("BEVEL", {"width": 0.0009, "segments": 3}),))


M_WIRE = principled("wire", WIRE, rough=0.45, spec=0.4)
M_DOT = principled("dot", DOT, rough=0.35, spec=0.5, coat=0.3)
M_HINGE = principled("hinge", HINGE, rough=0.35, spec=0.5)
M_CLOTH = principled("cloth", tex=TEX, rough=0.9, spec=0.15, sheen=0.4)
M_BLUE = principled("blue", PLATE_BLUE, rough=0.42, spec=0.5, coat=0.15)
M_ORANGE = principled("orange", PLATE_ORANGE, rough=0.42, spec=0.5, coat=0.15)
M_FLOOR = principled("floor", (0.62, 0.62, 0.61), rough=0.85, spec=0.2)

catcher = mesh("catcher", [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [(0, 1, 2, 3)], M_FLOOR, smooth=False)
catcher.is_shadow_catcher = True

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = ORTHO
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
tgt = Vector((0.0, 0.0, 0.02))
view = Vector((-0.50, -0.80, 0.62)).normalized()
cam.location = tgt + view * 1.0
cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()


def light(name, loc, power, size):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size, ld.color = power, size, (1.0, 0.97, 0.93)
    ob = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(ob)
    ob.location = Vector(loc)
    ob.rotation_euler = (tgt - ob.location).to_track_quat("-Z", "Y").to_euler()


side = view.cross(Vector((0, 0, 1))).normalized()
light("key", tgt + 0.6 * view - 0.7 * side + Vector((0, 0, 1.1)), 70.0, 0.9)
light("fill", tgt + 0.8 * view + 0.9 * side + Vector((0, 0, 0.4)), 20.0, 1.2)
light("rim", tgt - 0.9 * view + Vector((0, 0, 0.8)), 15.0, 0.8)

# ------------------------------------------------------------------ the two subjects, rendered one at a time
OBJS = []


def build_cloth():
    G = P.reshape(N, N, 3)
    tris = []
    for i in range(N - 1):
        for j in range(N - 1):
            a_, b_, c_, d_ = i * N + j, i * N + j + 1, (i + 1) * N + j, (i + 1) * N + j + 1
            tris += [(a_, b_, d_), (a_, d_, c_)] if (i + j) % 2 == 0 else [(a_, b_, c_), (b_, d_, c_)]
    uu, vv = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing="ij")
    OBJS.append(mesh("cloth", P, tris, M_CLOTH, uv=np.c_[vv.ravel(), uu.ravel()],
                     mods=(("SOLIDIFY", {"thickness": 0.0006, "offset": 0.0}),)))
    OBJS.append(mesh("cloth_wire", P, tris, M_WIRE, mods=(("WIREFRAME", {"thickness": 0.0014, "use_replace": True,
                                                                          "use_even_offset": True, "offset": 0.0}),)))
    for k, p in enumerate(G.reshape(-1, 3)):
        OBJS.append(sphere(f"p{k}", p, 0.0021, M_DOT))
    return {"particles": N * N, "triangles": len(tris), "dof": 3 * N * N}


def build_rigid():
    z0, th = 0.004, 0.0039
    lft = np.array([[-HALF, -HALF, z0], [0, -HALF, z0], [0, HALF, z0], [-HALF, HALF, z0]])
    c, s = np.cos(phi), np.sin(phi)
    rgt = np.array([[0, -HALF, z0], [HALF * c, -HALF, z0 + HALF * s], [HALF * c, HALF, z0 + HALF * s], [0, HALF, z0]])
    OBJS.append(box("plate_l", lft, th, M_BLUE))
    OBJS.append(box("plate_r", rgt, th, M_ORANGE))
    OBJS.append(cylinder("hinge", (0, -HALF - 0.006, z0), (0, HALF + 0.006, z0), 0.0021, M_HINGE))
    return {"bodies": 2, "hinges": 1, "dof": 7}


def crop(path):
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    al = np.asarray(im)[..., 3]
    ys, xs = np.where(al > 40)
    pad = int(0.03 * max(im.size))
    box_ = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height))
    im = im.crop(box_)
    im.save(path)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    bg.convert("RGB").save(path.with_name(path.stem + "_white.png"))
    return box_


info = {"frame": t, "flap_deg": round(float(np.degrees(phi)), 1), "px_per_m": W / ORTHO, "view": list(view)}
for name, build in (("rigid", build_rigid), ("cloth", build_cloth)):
    for ob in OBJS:
        bpy.data.objects.remove(ob, do_unlink=True)
    OBJS.clear()
    info[name] = build()
    out = OUT / f"{name}.png"
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    info[name]["crop"] = [int(x) for x in crop(out)]
    print(f"[vbd] {out}", flush=True)
(OUT / "scale.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info), flush=True)
