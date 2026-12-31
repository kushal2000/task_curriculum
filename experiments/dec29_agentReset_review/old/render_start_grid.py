"""start_poses.py's states as one picture: a row per fold direction, a column per kind of start, one camera orientation and distance for all.
  MUJOCO_GL=egl ../../.venv_isaaclab3/bin/python render_start_grid.py [<direction>_<kind>=<which> ...]
Red: the half that is folded over; gold: the half that stays."""
import pickle, sys
from pathlib import Path
import imageio.v2 as iio, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE / "results/start_poses_strips"
W, H = 720, 600
AZIMUTH, ELEVATION, DISTANCE = 125, -28, .62
ROWS = (("090", "top2bottom"), ("270", "bottom2top"), ("180", "left2right"), ("000", "right2left"))
COLS = (("home", "home"), ("halfway", "平铺：手在半路上"), ("edge", "平铺：手到板子边上"), ("fingers_under", "抬起：手指在下，拇指在上"), ("thumb_under", "抬起：拇指在下，手指在上"))
FONT = ImageFont.truetype("/usr/share/fonts/opentype/unifont/unifont.otf", 48)
pick = dict(a.split("=") for a in sys.argv[1:])


def rot(q, v):
    w, u = q[0], q[1:]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def render(e):
    frame, spec = e["frame"], mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 4096; spec.stat.extent = 1.0; spec.visual.map.znear = .05; spec.visual.map.zfar = 6
    spec.visual.headlight.ambient = [.42] * 3; spec.visual.headlight.diffuse = [.35] * 3; spec.visual.headlight.specular = [.05] * 3
    c = e["points"].mean(0) if "home" not in e else e["points"].mean(0) * [1, 1, 0] + [0, 0, e["table_z"]]
    spec.worldbody.add_light(pos=[c[0] + .5, c[1] - .7, c[2] + 1.6], dir=[-.28, .39, -.88], diffuse=[.6] * 3, castshadow=True)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .96, .97], rgb2=[.80, .84, .88], width=64, height=64)
    # the plates in order along the fold: the half farther from where it folds to moves
    along = {}
    for key, _l, verts, _f, kind in e["shapes"]:
        if kind == "object" and len(np.unique(verts.round(6), axis=0)) >= 4:
            p = frame[key[0]][key[1]].astype(float)
            along.setdefault(key, []).append((rot(p[3:], verts) + p[:3]).mean(0)[:2] @ e["travel"])
    order = sorted(along, key=lambda k: np.mean(along[k]))
    red = set(order[: len(order) // 2])
    for i, (key, _l, verts, faces, kind) in enumerate(e["shapes"]):
        if len(np.unique(verts.round(6), axis=0)) < 4:
            continue
        col = {"robot": [.80, .82, .85, 1], "table": [.52, .57, .62, 1]}.get(kind) or ([.86, .20, .13, 1] if key in red else [.96, .72, .16, 1])
        m = spec.add_mesh(name=f"m{i}", uservert=verts.astype(float).ravel().tolist(), userface=faces.astype(int).ravel().tolist())
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        p = frame[key[0]][key[1]].astype(float)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", pos=p[:3], quat=p[3:], rgba=col, contype=0, conaffinity=0)
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera(); cam.lookat[:] = c + [0, 0, .06]; cam.distance, cam.azimuth, cam.elevation = DISTANCE, AZIMUTH, ELEVATION
    with mujoco.Renderer(model, H, W) as ren:
        ren.update_scene(data, cam); ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        return ren.render().copy(), len(order)


rows = []
for d, name in ROWS:
    tiles = []
    for k, _t in COLS:
        e = pickle.load(open(SRC / f"{d}_{k}_{pick.get(f'{d}_{k}', '0')}.pkl", "rb"))
        plates = [frame for frame in [e["frame"]]]
        if k == "home":                               # its points were read before the sheet landed
            keys = {s[0] for s in e["shapes"] if s[4] == "object"}
            e["home"], e["table_z"] = True, float(np.mean([e["frame"][a][b][2] for a, b in keys]))
        im, n = render(e); tiles.append(im)
        print(d, k, e["family"], f"{100 * e['side']:.0f} cm, {e['deg']:.0f} deg, {n} plates")
    left = Image.new("RGB", (300, H), "white"); ImageDraw.Draw(left).text((16, H // 2 - 24), name, fill=(20, 20, 20), font=FONT)
    rows.append(np.concatenate([np.array(left)] + [np.pad(t, ((0, 8), (0, 8), (0, 0)), constant_values=255)[:H] for t in tiles], 1))
head = Image.new("RGB", (rows[0].shape[1], 76), "white"); dr = ImageDraw.Draw(head)
for i, (_k, t) in enumerate(COLS):
    dr.text((300 + i * (W + 8) + 8, 12), t, fill=(20, 20, 20), font=FONT)
gap = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
grid = np.concatenate([np.array(head)] + [x for r in rows for x in (r, gap)], 0)
iio.imwrite(HERE / "images/starts_strips_4directions.png", grid)
Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(HERE / "images/starts_strips_4directions.jpg", quality=88)
