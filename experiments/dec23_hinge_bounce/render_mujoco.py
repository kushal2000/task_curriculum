"""A recorded probe phase (physics_probe.py --record) to .mp4 with MuJoCo's renderer; nothing is simulated.

    MUJOCO_GL=egl .venv_isaaclab3/bin/python experiments/dec23_hinge_bounce/render_mujoco.py <dir>/<phase>_rec.pkl <out.mp4> --envs 0 1 2 --labels a b c

One column per env; top row the whole hand, bottom row a close side view of the fingers on the sheet. Red: the half the
fingers press, gold: the other half, both drawn as the 1 mm slab; the light blue box around a slab is its contact shell
(the rest offset): a finger normally stops at the shell's surface.
"""
import argparse
import pickle

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("out")
ap.add_argument("--envs", type=int, nargs="+", required=True)
ap.add_argument("--labels", nargs="*", default=None)
ap.add_argument("--w", type=int, default=480)
ap.add_argument("--h", type=int, default=360)
ap.add_argument("--azimuth", type=float, default=0.0, help="of the close view [deg]")
ap.add_argument("--look", type=float, nargs=3, default=None, help="the close view's target relative to the sheet's middle [m]")
ap.add_argument("--dist", type=float, default=0.7)
ap.add_argument("--fovy", type=float, default=6.0, help="of the close view [deg]: narrow, nearly without perspective")
ap.add_argument("--no_thumb", action="store_true", help="leave the thumb's number out (a pinned sheet: the thumb presses the pinned plate)")
ap.add_argument("--views", default="both", choices=["both", "far"], help="far: only the whole-hand view, with the fold angle written on it")
ap.add_argument("--cols", type=int, default=0, help="tiles per row (0: all in one row)")
ap.add_argument("--far", type=float, nargs=3, default=[0.62, 35.0, -28.0], help="the far view: distance [m], azimuth and elevation [deg]")
ap.add_argument("--no_shell", action="store_true")
ap.add_argument("--by_plate", action="store_true", help="every plate its own colour (strips)")
ap.add_argument("--no_robot", action="store_true", help="only the table and the plates (release tests: the hand does nothing)")
ap.add_argument("--focus", default="fingers", choices=["fingers", "thumb"], help="what the close view looks at")
ap.add_argument("--into", default="shell", help="what the number on the close view is called (\"plate\" for a sheet without a shell)")
ap.add_argument("--still", default=None)
ap.add_argument("--frames", type=int, nargs=2, default=None)
a = ap.parse_args()
R = pickle.load(open(a.pkl, "rb"))
Z = np.load(a.pkl.replace("_rec.pkl", ".npz"))        # pad_dist (T, n, digit, half): each pad's distance to each half's mid plane
TOP = 0.0005 + float(R["shell"])
import json, os
META = json.load(open(os.path.join(os.path.dirname(a.pkl), "meta.json")))
MH = np.array(META["moving_hinge"], bool)                      # the shell's surface above a slab's mid plane [m]
labels = a.labels or [f"env {e}" for e in a.envs]
shell = float(R["shell"])


def build(env):
    shapes, frames = R["shapes"][env], R["frames"][env]
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = a.w, a.h
    spec.visual.quality.shadowsize = 4096
    spec.stat.extent = 1.0
    spec.visual.map.znear, spec.visual.map.zfar = 0.02, 6
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [0.42] * 3, [0.35] * 3, [0.05] * 3
    W = spec.worldbody
    objects = [s for s in shapes if s[4] == "object"]
    c = np.mean([frames[0][s[0][0]][s[0][1]][:3] for s in objects], axis=0)
    xs = np.array([frames[0][s[0][0]][s[0][1]][:3] for s in objects])
    W.add_light(pos=[c[0] + 0.5, c[1] - 0.7, c[2] + 1.6], dir=[-0.28, 0.39, -0.88], diffuse=[0.6] * 3, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.95, 0.96, 0.97], rgb2=[0.80, 0.84, 0.88], width=64, height=64)
    bodies = {}
    for i, (key, label, verts, faces, kind, rgb) in enumerate(shapes):
        if key is None or len(np.unique(verts.round(6), axis=0)) < 4 or (a.no_robot and kind == "robot"):
            continue
        if kind == "object":
            col = [0.86, 0.20, 0.13, 1] if any(t in label for t in MOVING) else [0.96, 0.72, 0.16, 1]
            if a.by_plate:
                names = sorted({s[1] for s in shapes if s[4] == "object"})
                col = PALETTE[names.index(label) % len(PALETTE)] + [1]
        else:
            col = [0.80, 0.82, 0.85, 1] if kind == "robot" else [0.52, 0.57, 0.62, 1]
        m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist())
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        if key not in bodies:
            bodies[key] = W.add_body(name=f"b{key[0]}_{key[1]}", mocap=True)
        bodies[key].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", rgba=col, contype=0, conaffinity=0)
        if kind == "object" and not a.no_shell:   # its contact shell: the slab grown by the rest offset on every side
            lo, hi = verts.min(0), verts.max(0)
            bodies[key].add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=((lo + hi) / 2).tolist(), size=((hi - lo) / 2 + shell).tolist(), rgba=[0.35, 0.65, 0.95, 0.16], contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mid = {k: model.body(f"b{k[0]}_{k[1]}").mocapid[0] for k in bodies}
    tips = [s[0] for s in shapes if s[4] == "robot" and s[0] is not None and "distal" in s[1] and (("thumb" in s[1]) == (a.focus == "thumb"))]
    fh = frames[min(R["marks"].get("hold", len(frames) - 1) + 20, len(frames) - 1)]
    tip = np.mean([fh[k[0]][k[1]][:3] for k in tips], axis=0) if tips else c
    return model, data, mid, frames, c, np.array([tip[0], tip[1], c[2] + 0.006])


def moving_labels(env):
    """The plates the four fingers press: the two whose middle is nearest the fingertips' side (the fold's moving half)."""
    return ("r1", "r2", "right")


PALETTE = [[0.96, 0.72, 0.16], [0.35, 0.70, 0.35], [0.20, 0.55, 0.85], [0.86, 0.20, 0.13], [0.60, 0.35, 0.75], [0.15, 0.70, 0.70], [0.90, 0.45, 0.65], [0.45, 0.45, 0.45]]
MOVING = moving_labels(a.envs[0])
scenes = [build(e) for e in a.envs]
rens = [mujoco.Renderer(m, a.h, a.w) for m, *_ in scenes]
opt = mujoco.MjvOption()
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except OSError:
    font = ImageFont.load_default()


def cams(c, tip):
    far = mujoco.MjvCamera()
    far.lookat[:] = c + [0, 0, 0.05]
    far.distance, far.azimuth, far.elevation = a.far[0], a.azimuth + a.far[1], a.far[2]
    near = mujoco.MjvCamera()
    near.lookat[:] = c + a.look if a.look else tip
    near.distance, near.azimuth, near.elevation = a.dist, a.azimuth, -1.5
    return far, near


def draw(t):
    cols = []
    for (model, data, mid, frames, c, tip), ren, label, env in zip(scenes, rens, labels, a.envs):
        fr = frames[min(t, len(frames) - 1)]
        for k, b in mid.items():
            if k[0] in fr:
                p = fr[k[0]][k[1]]
                data.mocap_pos[b], data.mocap_quat[b] = p[:3].astype(float), p[3:].astype(float)
        mujoco.mj_forward(model, data)
        ims = []
        for cam, fovy in list(zip(cams(c, tip), (45.0, a.fovy)))[: 1 if a.views == "far" else 2]:
            model.vis.global_.fovy = fovy
            ren.update_scene(data, cam, opt)
            ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            ims.append(ren.render())
        im = Image.fromarray(np.concatenate(ims, axis=0))
        d = ImageDraw.Draw(im)
        d.text((10, 8), label, fill=(20, 20, 20), font=font)
        tt = min(t, len(Z["pad_dist"]) - 1)
        if a.views == "far":
            d.text((10, a.h - 30), f"t = {t * R['dt']:.2f} s   fold {float(Z['hinge'][tt, env][MH].mean()):.0f} deg", fill=(20, 20, 20), font=font)
        else:
            pd = Z["pad_dist"][tt, env]
            fingers, thumb = 1e3 * max(0.0, TOP - float(pd[:4, 0].min())), 1e3 * max(0.0, TOP - float(pd[4, 1]))
            d.text((10, a.h + 8), f"t = {t * R['dt']:.2f} s", fill=(20, 20, 20), font=font)
            d.text((10, a.h + 32), f"fingers into the {a.into}: {fingers:.1f} mm" + ("" if a.no_thumb else f"   thumb: {thumb:.1f} mm"), fill=(20, 20, 20), font=font)
        cols.append(np.asarray(im))
    nc = a.cols or len(cols)
    cols += [np.full_like(cols[0], 255)] * (-len(cols) % nc)
    return np.concatenate([np.concatenate(cols[i:i + nc], axis=1) for i in range(0, len(cols), nc)], axis=0)


T = len(scenes[0][3])
t0, t1 = a.frames or (0, T)
if a.still:
    imageio.imwrite(a.still, draw(int(a.still.rsplit("_", 1)[-1].split(".")[0]) if a.still.rsplit("_", 1)[-1].split(".")[0].isdigit() else (t0 + t1) // 2))
else:
    w = imageio.get_writer(a.out, fps=round(1 / R["dt"] / 2), codec="libx264", quality=None, macro_block_size=8,
                           output_params=["-crf", "24", "-preset", "slow", "-movflags", "+faststart", "-pix_fmt", "yuv420p"])
    for t in range(t0, t1, 2):
        w.append_data(draw(t))
    w.close()
    print("ok", a.out, (t1 - t0) // 2, R["marks"])
for r in rens:
    r.close()
