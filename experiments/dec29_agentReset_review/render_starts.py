"""start_poses.py's 24 starts, one picture each, all with the same camera; only the table, the sheet and the robot, no text.
  MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_starts.py <out folder> <azimuth> <elevation> <distance> [<name> ...]
Each strip has its colour (strip_colours.py). SRC=results/gestures LOOK=x,y,z change the folder and the point looked at."""
import os, pickle, sys
from pathlib import Path
import imageio.v2 as iio, mujoco, numpy as np

HERE = Path(__file__).resolve().parent
out, view, only = Path(sys.argv[1]), [float(x) for x in sys.argv[2:5]], sys.argv[5:]
SRC = os.environ.get("SRC", "results/start_poses")
W, H, LOOK = 1200, 900, [float(x) for x in os.environ.get("LOOK", "0,0,.62").split(",")]
out.mkdir(parents=True, exist_ok=True)


from strip_colours import STRIPS  # noqa: E402


for f in sorted((HERE / SRC).glob("*.pkl")):
    if only and f.stem not in only:
        continue
    e = pickle.load(open(f, "rb"))
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 8192; spec.visual.quality.offsamples = 8; spec.stat.extent = 1.0; spec.visual.map.znear = .05; spec.visual.map.zfar = 6
    spec.visual.headlight.ambient = [.42] * 3; spec.visual.headlight.diffuse = [.35] * 3; spec.visual.headlight.specular = [.05] * 3
    spec.worldbody.add_light(pos=[.5, -.7, 2.15], dir=[-.28, .39, -.88], diffuse=[.6] * 3, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.80, .84, .88], width=64, height=64)
    solid = [s for s in e["shapes"] if len(np.unique(s[2].round(6), axis=0)) >= 4]
    for i, (key, label, verts, faces, kind) in enumerate(solid):
        col = {"robot": [.80, .82, .85, 1], "table": [.52, .57, .62, 1]}.get(kind) or STRIPS[label.rsplit("_", 1)[-1]]
        m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist())
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        p = e["frame"][key[0]][key[1]].astype(float)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", pos=p[:3], quat=p[3:], rgba=col, contype=0, conaffinity=0)
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera(); cam.lookat[:] = LOOK; cam.azimuth, cam.elevation, cam.distance = view
    with mujoco.Renderer(model, H, W) as ren:
        ren.update_scene(data, cam); ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        iio.imwrite(out / f"{f.stem}.png", ren.render())
    print(f.stem)
