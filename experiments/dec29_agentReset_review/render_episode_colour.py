"""experiments/dec21_progress_goal/render_episode.py with the piece next to the crease coloured by its own side.
One recorded episode (record_episodes.py) to .mp4 with MuJoCo's renderer; nothing is simulated.
  MUJOCO_GL=egl .venv_isaaclab3/bin/python experiments/dec21_progress_goal/render_episode.py <pkl> <out.mp4> [--still <out.png>]
Red: the half that must travel; gold: the half that stays; green outline: where the goal wants the red half."""

import argparse
import pickle

import imageio
import mujoco
import numpy as np

from strip_colours import STRIPS

ap = argparse.ArgumentParser()
ap.add_argument("pkl"); ap.add_argument("out"); ap.add_argument("--still"); ap.add_argument("--stills_only", action="store_true")
ap.add_argument("--w", type=int, default=720); ap.add_argument("--h", type=int, default=480); ap.add_argument("--hold", type=int, default=20)
a = ap.parse_args()
R = pickle.load(open(a.pkl, "rb"))
start, goal, frames = R["start"], R["goal"], R["frames"]
moves = np.linalg.norm((start - goal)[:, :2], axis=1) > 0.004
fold = (goal - start)[moves].mean(0)[:2]; fold = fold / np.linalg.norm(fold)
crease = float((((start + goal) / 2)[moves][:, :2] @ fold).mean())
spec = mujoco.MjSpec()
spec.visual.global_.offwidth, spec.visual.global_.offheight = a.w, a.h
spec.visual.quality.shadowsize = 4096; spec.stat.extent = 1.0; spec.visual.map.znear = .08; spec.visual.map.zfar = 6
spec.visual.headlight.ambient = [0.42] * 3; spec.visual.headlight.diffuse = [0.35] * 3; spec.visual.headlight.specular = [0.05] * 3
W = spec.worldbody
c = start.mean(0)
W.add_light(pos=[c[0] + .5, c[1] - .7, c[2] + 1.6], dir=[-.28, .39, -.88], diffuse=[.6] * 3, castshadow=True)
sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.80, .84, .88], width=64, height=64)
bodies, last = {}, frames[0]


def pose(f, key):
    p = f[key[0]][key[1]]
    return p[:3].astype(float), p[3:].astype(float)


def rot(q, v):
    w, u = q[0], q[1:]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


for i, (key, label, verts, faces, kind, rgb) in enumerate(R["shapes"]):
    if kind == "object":
        p, q = pose(frames[min(6, len(frames) - 1)], key)
        # strips: a colour per strip; other sheets: which side of the crease the piece lies on while the sheet is flat (halfway between start and goal)
        strip = label.rsplit("_", 1)[-1]
        col = STRIPS[strip] if "slat_" in label and "strips" in a.pkl else [.86, .20, .13, 1] if (rot(q, verts) + p).mean(0)[:2] @ fold < crease else [.96, .72, .16, 1]
    else:
        col = [.80, .82, .85, 1] if kind == "robot" else [.52, .57, .62, 1]
    if len(np.unique(verts.round(6), axis=0)) < 4:
        continue
    m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist())
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    if key not in bodies:
        bodies[key] = W.add_body(name=f"b{key[0]}_{key[1]}", mocap=True)
    bodies[key].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", rgba=col, contype=0, conaffinity=0)
n = int(round(np.sqrt(len(goal)))); idx = np.arange(n * n).reshape(n, n); count = {}
for r in range(n - 1):
    for s in range(n - 1):
        q4 = [idx[r, s], idx[r, s + 1], idx[r + 1, s + 1], idx[r + 1, s]]
        if sum(bool(moves[x]) for x in q4) >= 2:
            for e in zip(q4, q4[1:] + q4[:1]):
                count[tuple(sorted(e))] = count.get(tuple(sorted(e)), 0) + 1
for (p, q), k in count.items():
    if k == 1 and np.linalg.norm(goal[p] - goal[q]) > 1e-5:           # the goal region's border
        W.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[goal[p] + [0, 0, .003], goal[q] + [0, 0, .003]], size=[.0013, 0, 0],
                   rgba=[.0, .55, .22, 1], contype=0, conaffinity=0)
model = spec.compile(); data = mujoco.MjData(model)
mid = {k: model.body(f"b{k[0]}_{k[1]}").mocapid[0] for k in bodies}
plates = {s[0] for s in R['shapes'] if s[4] == 'object'}
cam = mujoco.MjvCamera(); cam.lookat[:] = c + [0, 0, .03]; cam.distance = .50; cam.azimuth = 120; cam.elevation = -50
opt = mujoco.MjvOption()
ren = mujoco.Renderer(model, a.h, a.w)


def draw(fr):
    for k, b in mid.items():
        if k[0] in fr:
            pos, quat = pose(fr, k)
            if k in plates:                # folded plates coincide in the simulation: lift a turned-over one by up to 1.5 mm to be seen on top
                pos = pos + [0, 0, .0015 * (1 - rot(quat, np.array([0, 0, 1.0]))[2]) / 2]
            data.mocap_pos[b], data.mocap_quat[b] = pos, quat
    mujoco.mj_forward(model, data)
    ren.update_scene(data, cam, opt)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    return ren.render()


if a.still:
    imageio.imwrite(a.still, np.concatenate([draw(frames[int(x)]) for x in np.linspace(6, len(frames) - 1, 4)], axis=1))
if not a.stills_only:
    w = imageio.get_writer(a.out, fps=30, codec="libx264", quality=None, macro_block_size=8, output_params=["-crf", "25", "-preset", "slow", "-movflags", "+faststart", "-pix_fmt", "yuv420p"])
    for fr in frames:
        im = draw(fr); w.append_data(im)
    for _ in range(a.hold):
        w.append_data(im)
    w.close()
ren.close()
print("ok", a.out, len(frames), R["shape"], R["reason"])
