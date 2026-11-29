"""Render a cloth sysid test (scenes.TESTS, run with ``record=[]``) to MP4: the table and the sheet in the eval
videos' look (render_recording.py: wood table, light floor, blue cloth), a fixed side camera, labelled with the
test, the material and its metric. Headless (Newton's GL viewer)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _fit(dr, text: str, width: int, size: int = 20):
    """The largest font (<= ``size``) at which ``text`` fits in ``width`` pixels."""
    from PIL import ImageFont

    for sz in range(size, 9, -1):
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", sz)
        except OSError:
            return ImageFont.load_default()
        if dr.textlength(text, font=font) <= width:
            return font
    return font


def _labels(name: str, spec, m: dict, slowmo: float) -> tuple[str, str, str]:
    """Three short lines: the test and its material, the solver, the result in the test's own units."""
    from isaacsimenvs.scripts.cloth_sysid.scenes import NUMBER, ORDER

    num = (NUMBER.get(name) or (f"{ORDER.index(name) + 1:02d}" if name in ORDER else "")) + " "
    line1 = f"{num}{name} | ke {spec.edge_ke:.2g} N, kd {spec.edge_kd:.2g} N s, {spec.density:g} kg/m2"
    line2 = f"dt 1/{round(1 / spec.dt)} s, {spec.vbd_iterations} iters" + (f" | x{slowmo:g} slow-mo" if slowmo != 1 else "")
    g = m.get
    if name == "cantilever":
        res = f"droop {g('droop_deg')} deg, bending length {g('bending_length_cm')} cm"
    elif name == "flap":
        res = f"fall 80 -> 10 deg in {g('fall_s')} s"
    elif name == "incline":
        res = f"tilt {g('shown_angle_deg')} deg | slips at mu {g('mu_effective')} (set {g('mu_configured')})"
    elif name == "press":
        res = f"sink {g('sink_mm_0.5N')} / {g('sink_mm_1N')} / {g('sink_mm_2N')} mm at 0.5 / 1 / 2 N"
    elif name == "stretch":
        res = f"strain {g('strain_mean_pct')} %, E {g('E_effective_n_m'):.0f} N/m (expect {g('E_expected_n_m'):.0f})"
    elif name == "fold":
        res = f"settles at {g('final_fold_deg')} deg (180 = flat), fold {g('fold_height_mm')} mm tall (flat stack {g('flat_stack_mm')})"
    elif name == "crease":
        res = f"fold opens to {g('final_fold_deg')} deg (recovery {g('recovery_deg')} deg)"
    elif name == "resolution":
        c = g("bending_length_cm") or [None, None]
        f = g("fall_s") or [None, None]
        res = f"{g('coarse')}x{g('coarse')} vs {g('fine')}x{g('fine')}: length {c[0]} / {c[1]} cm, fall {f[0]} / {f[1]} s"
    else:
        res = ""
    return line1, line2, res


def render(name: str, spec, record: list, metrics: dict, out: Path, fps: int = 60, slowmo: float = 1.0,
           width: int = 960, height: int = 540) -> Path:
    import imageio.v2 as imageio
    import warp as wp
    from newton.viewer import ViewerGL
    from PIL import Image, ImageDraw, ImageFont

    from experiments.nov27_controlled_evals.render_recording import (CLOTH_RGB, FLOOR_RGB, SMOOTH, TABLE_RGB,
                                                                       box_mesh, catmull_rom_weights, grid_faces)

    from .scenes import TABLE_HALF, TABLE_X

    v = ViewerGL(width=width, height=height, headless=True)
    tx = TABLE_X[name]

    def mesh(nm, verts, faces, color, cull=True):
        v.log_mesh(nm, wp.array(np.asarray(verts, np.float32), dtype=wp.vec3),
                   wp.array(np.asarray(faces, np.int32).ravel(), dtype=wp.int32), color=color, backface_culling=cull)

    def place(nm, m, pos, color):
        v.log_instances(nm, m, wp.array([wp.transform(wp.vec3(*map(float, pos)), wp.quat_identity())], dtype=wp.transform),
                        wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3), wp.array([wp.vec3(*color)], dtype=wp.vec3), None)

    # the table and floor as meshes at their own positions (a log_mesh template is itself drawn at the origin,
    # which here is the table top: it hid the sheet)
    scene = metrics.get("scene") or {}
    tv, tfc = box_mesh(TABLE_HALF, TABLE_HALF, 0.05)
    tilt = math.radians(scene.get("table_angle_deg", 0.0))  # incline: the table turned about +y, its top through 0
    tv = tv + np.array([0.0, 0.0, -0.05], np.float32)
    c, s_ = math.cos(tilt), math.sin(tilt)
    tv = np.stack([c * tv[:, 0] + s_ * tv[:, 2], tv[:, 1], -s_ * tv[:, 0] + c * tv[:, 2]], -1)
    if not scene.get("no_table"):
        mesh("/table", tv + np.array([tx, 0.0, 0.0], np.float32), tfc, TABLE_RGB)
    block = scene.get("block_half")  # press: a block whose pose is recorded per frame
    if block is not None:
        bv, bfc = box_mesh(*block)
    fv, ffc = box_mesh(1.0, 1.0, 0.005)
    mesh("/floor", fv + np.array([0.0, 0.0, -0.4], np.float32), ffc, FLOOR_RGB)
    res = int(metrics.get("resolution_shown") or spec.resolution)
    W = catmull_rom_weights(res, SMOOTH)
    cf = grid_faces(W.shape[0])
    # a fixed three-quarter view of the centre line (x = 0): the fold line runs along y, so a view along y sees
    # the sheet edge-on (a zero-thickness line); this one sees both halves' surfaces and the bend's profile
    target = np.array([0.02, 0.0, -0.005])
    eye = target + np.array([0.20, -0.24, 0.16])
    if scene.get("no_table"):  # a hanging sheet: frame everything the cloth reaches over the whole run
        allq = np.concatenate([np.asarray(e[1]) for e in record])
        lo, hi = allq.min(0), allq.max(0)
        target = 0.5 * (lo + hi)
        span = float(np.linalg.norm(hi - lo))
        eye = target + np.array([0.20, -0.24, 0.10]) / np.linalg.norm([0.20, -0.24, 0.10]) * max(1.6 * span, 0.18)
    d = target - eye
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    ts = np.array([e[0] for e in record])
    frames = []
    n_frames = int(ts[-1] * fps * slowmo) + 1
    line1, line2, line3 = _labels(name, spec, metrics, slowmo)
    for i in range(n_frames):
        t = i / (fps * slowmo)
        entry = record[int(np.searchsorted(ts, t, side="right") - 1)]
        q = entry[1]
        pts = np.einsum("ai,bj,ijc->abc", W, W, np.asarray(q, np.float64).reshape(res, res, 3)).reshape(-1, 3)
        v.set_camera(pos=wp.vec3(*map(float, eye)), yaw=math.degrees(math.atan2(d[1], d[0])),
                     pitch=math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))))
        v.begin_frame(0.0)
        mesh("/cloth", pts, cf, CLOTH_RGB["vbd"], cull=False)
        if block is not None and len(entry) > 2 and len(entry[2]):
            bp = entry[2][0]
            x, y, z, w = (float(v_) for v_ in bp[3:7])
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            mesh("/block", bv @ R.T + bp[:3], bfc, (0.55, 0.55, 0.6))
        v.end_frame()
        im = Image.fromarray(v.get_frame().numpy()[..., :3].astype(np.uint8))
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, im.width, 92), fill=(0, 0, 0))
        for row, (text, col) in enumerate(((line1, (255, 255, 255)), (line2, (200, 200, 255)),
                                           (f"t {t:.2f} s | {line3}", (220, 220, 220)))):
            dr.text((10, 4 + 30 * row), text, fill=col, font=_fit(dr, text, im.width - 20))
        frames.append(np.asarray(im))
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, frames, fps=fps, quality=8, macro_block_size=8)
    return out
