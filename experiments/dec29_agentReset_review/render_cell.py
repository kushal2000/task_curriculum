"""Recorded episodes (probe_four.py) as single video cells: no text, no goal outline, every plate its own colour (warm: folds over, cool: stays).
  MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_cell.py <jobs.json> [--still]
jobs.json: [{"pkl", "out", "frames": total length, "cam": [azimuth, elevation, distance, dx, dy, dz]}, ...]; the last frame is held up to "frames".
--still: instead four frames of the episode side by side, <out>.png"""
import json, pickle, sys
from pathlib import Path
import imageio.v2 as imageio, mujoco, numpy as np
from strip_colours import STRIPS, rgb
WARM = [rgb(h) for h in ("b01020", "ffd41c", "ff9cc8", "f56a00", "7a4420")]; COOL = [rgb(h) for h in ("2458e0", "35dcc6", "6a2fb0")]
W, H = 640, 480


def rot(q, v):
    w, u = q[0], q[1:]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def scene(R):
    start, goal, frames = R["start"], R["goal"], R["frames"]
    moves = np.linalg.norm((start - goal)[:, :2], axis=1) > .004
    fold = (goal - start)[moves].mean(0)[:2]; fold /= np.linalg.norm(fold)
    crease = float((((start + goal) / 2)[moves][:, :2] @ fold).mean())
    spec = mujoco.MjSpec(); spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 4096; spec.visual.quality.offsamples = 8; spec.stat.extent = 1.0; spec.visual.map.znear = .02; spec.visual.map.zfar = 6
    spec.visual.headlight.ambient = [.45] * 3; spec.visual.headlight.diffuse = [.4] * 3; spec.visual.headlight.specular = [.05] * 3
    c = start.mean(0)
    spec.worldbody.add_light(pos=[c[0] + .4, c[1] - .5, c[2] + 1.6], dir=[-.22, .28, -.93], diffuse=[.5] * 3, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.8, .84, .88], width=64, height=64)
    strips = any(s[1].endswith("slat_r5") for s in R["shapes"])
    bodies, warm, cool, plates = {}, iter(WARM), iter(COOL), {}
    flat = frames[min(6, len(frames) - 1)]
    for i, (key, label, verts, faces, kind, _rgb) in enumerate(R["shapes"]):
        if len(np.unique(verts.round(6), axis=0)) < 4: continue
        if kind == "object":
            p = flat[key[0]][key[1]].astype(float); name = label.rsplit("_", 1)[-1]
            moving = (rot(p[3:], verts) + p[:3]).mean(0)[:2] @ fold < crease
            if key not in plates: plates[key] = STRIPS[name] if strips else next(warm if moving else cool)
            col = plates[key]
        else:
            col = [.80, .82, .85, 1] if kind == "robot" else [.52, .57, .62, 1]
        m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist()); m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        if key not in bodies: bodies[key] = spec.worldbody.add_body(name=f"b{key[0]}_{key[1]}", mocap=True)
        bodies[key].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", rgba=col, contype=0, conaffinity=0)
    model = spec.compile()
    return model, mujoco.MjData(model), {k: model.body(f"b{k[0]}_{k[1]}").mocapid[0] for k in bodies}, plates, c


for job in json.load(open(sys.argv[1])):
    R = pickle.load(open(job["pkl"], "rb")); model, data, mid, plates, c = scene(R)
    az, el, dist, *d = job["cam"]; cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = c + np.array(d)
    with mujoco.Renderer(model, H, W) as ren:
        def draw(fr):
            for k, b in mid.items():
                p = fr[k[0]][k[1]].astype(float)
                lift = .0015 * (1 - rot(p[3:], np.array([0, 0, 1.]))[2]) / 2 if k in plates else 0.      # folded plates coincide in the simulation
                data.mocap_pos[b], data.mocap_quat[b] = p[:3] + [0, 0, lift], p[3:]
            mujoco.mj_forward(model, data); ren.update_scene(data, cam); ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            return ren.render()
        F = R["frames"]; out = Path(job["out"]); out.parent.mkdir(parents=True, exist_ok=True)
        if "--still" in sys.argv:
            hit = [int(x) for x in np.linspace(0, len(F) - 1, 6)][1:]
            imageio.imwrite(out.with_suffix(".png"), np.concatenate([draw(F[x])[::2, ::2] for x in hit], 1))
        else:
            w = imageio.get_writer(out, fps=30, codec="libx264", quality=None, macro_block_size=8, output_params=["-crf", "23", "-preset", "slow", "-movflags", "+faststart", "-pix_fmt", "yuv420p"])
            for i in range(job["frames"]):
                if i < len(F): im = draw(F[i])
                w.append_data(im)
            w.close()
    print(out.name, len(F), flush=True)
