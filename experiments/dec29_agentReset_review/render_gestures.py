"""The hand gestures of results/gestures, close up: only the hand (no arm), thumb magenta and the other fingers in contact green (the grouping's label, which
agrees with the stored contact forces: pick_gestures.py), the rest light grey; each strip its colour. One camera per view for every gesture, no text.
  MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_gestures.py <out> <view>=<azimuth>,<elevation>,<distance>,<look x>,<look y>,<look z> ..."""
import json, pickle, sys
from pathlib import Path
import imageio.v2 as iio, mujoco, numpy as np
from strip_colours import STRIPS
HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); W, H = 1200, 900
views = {a.split("=")[0]: [float(x) for x in a.split("=")[1].split(",")] for a in sys.argv[2:]}
for name, g in json.loads((HERE / "results/gestures.json").read_text()).items():
    e = pickle.load(open(HERE / f"results/gestures/{name}.pkl", "rb")); used = g["label"].replace("|", "+").split("+")
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 8192; spec.visual.quality.offsamples = 8; spec.stat.extent = 1.0; spec.visual.map.znear = .01; spec.visual.map.zfar = 6
    spec.visual.headlight.ambient = [.5] * 3; spec.visual.headlight.diffuse = [.45] * 3; spec.visual.headlight.specular = [.05] * 3
    spec.worldbody.add_light(pos=[.4, -.5, 2.15], dir=[-.2, .22, -.95], diffuse=[.35] * 3, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.80, .84, .88], width=64, height=64)
    i = 0
    for key, label, verts, faces, kind in e["shapes"]:
        if len(np.unique(verts.round(6), axis=0)) < 4: continue
        link = label.split("/")[1]
        if kind == "robot":
            if link.startswith(("link", "base")) and not (link == "link7" and verts[:, 2].min() > .14): continue      # the palm is link7's last mesh
            finger = next((f for f in ("index", "middle_finger", "ring_finger", "pinky", "thumb") if f"r_{f}" in link), None)
            finger = finger and finger.split("_")[0]
            col = [.80, .82, .85, 1] if finger not in used else [.90, .05, .75, 1] if finger == "thumb" else [.35, .85, .10, 1]
        else:
            col = [.52, .57, .62, 1] if kind == "table" else STRIPS[label.rsplit("_", 1)[-1]]
        m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist()); m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        p = e["frame"][key[0]][key[1]].astype(float)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", pos=p[:3], quat=p[3:], rgba=col, contype=0, conaffinity=0); i += 1
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, H, W) as ren:
        for v, (az, el, dist, *look) in views.items():
            cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = look
            ren.update_scene(data, cam); ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            iio.imwrite(out / f"{name}_{v}.png", ren.render())
    print(name, g["label"], flush=True)
