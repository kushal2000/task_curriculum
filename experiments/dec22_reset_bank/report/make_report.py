"""Build report/index.html and data.json (the artifact page; robot.json beside it holds the meshes) from results/*/summary.json.

    .venv_isaacsim/bin/python experiments/dec22_reset_bank/report/make_report.py                                     the split sheet
    .venv_isaacsim/bin/python experiments/dec22_reset_bank/report/make_report.py --sheet strips_d2                   the 8-strip sheet
    .venv_isaacsim/bin/python experiments/dec22_reset_bank/report/make_report.py --sheet center_precise_d1           the decoy-crease sheet
The last two read results_<sheet>/ and write report_<sheet>/ from template_bending.html and TEXT below.
"""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
URDF = REPO / "assets" / "flexiv_wuji" / "rizon4s_right_wuji_real_limits.urdf"
NAMES = {
    "top_to_bottom": ("从上到下", "活动部分在远离机器人一侧，朝机器人翻"),
    "bottom_to_top": ("从下到上", "活动部分在靠机器人一侧，朝外翻"),
    "left_to_right": ("从左到右", "活动部分在机器人左手边"),
    "right_to_left": ("从右到左", "活动部分在机器人右手边"),
}
FINGER_ZH = {"index_finger": "食指", "middle_finger": "中指", "ring_finger": "无名指", "pinky": "小指", "thumb": "拇指"}
DIGIT = {"index": "index_finger", "middle": "middle_finger", "ring": "ring_finger", "pinky": "pinky", "thumb": "thumb"}
HAND = ["thumb", "index", "middle", "ring", "pinky"]          # across the hand: digits next to each other are neighbours here
SHOWN = 5         # states per cell on the page
TEXT = {   # the words of template_bending.html, per sheet
    "strips_d2": dict(
        title="8 条竖条板的折叠起点", name="8 条竖条板（strips d2，正方形）",
        sheet="整块板横着分成 8 条，活动的一半 5 条、静止的一半 3 条，条与条之间都有铰链，所以抬起后没被手指撑住的部分会垂下去。",
        note="只做了 strips 的 d2（8 条）正方形这一种。"),
    "center_precise_d1": dict(
        title="中间带干扰折痕的板的折叠起点", name="带干扰折痕的板（center_precise 竖直折痕 d1，正方形）",
        sheet="中间折痕两侧各多一条干扰折痕：静止一侧离中间约 9 mm，活动一侧约 14 mm。再往外是一整块硬板，所以板会在两条折痕上分着弯。",
        note="只做了 center_precise 竖直折痕的 d1 正方形，斜的那种没有做。八个尺寸段各是一块不同的板，折痕离中间的毫米数保持不变。"),
}
TEXT["center_precise_diag_d1"] = dict(
    title="斜干扰折痕板的折叠起点（只夹住）", name="带斜干扰折痕的板（center_precise_diag d1，正方形）",
    sheet="除了中间折痕，还有两条斜的干扰折痕：一条从静止一侧斜着穿过中间折痕到活动一侧（两端离中间 9.5 和 6.7 mm），另一条在活动一侧（离中间 9.8 到 13.7 mm）。再往外是一整块硬板。",
    note="只做了 center_precise_diag 的 d1 正方形，只有夹住的姿势。八个尺寸段各是一块不同的板，折痕离中间的毫米数保持不变。")
PINCH_ONLY = {"strips_d2", "center_precise_diag_d1"}        # Yibo (12-28): no lift-only and no hold states any more
for sheet, words in TEXT.items():
    slow = "松手后，受力不到 0.15 N 的手指再慢慢往里加压，最多 8 mm。"
    words["load"] = {"strips_d2": "拇指在下的姿势，" + slow, "center_precise_diag_d1": slow}.get(sheet, "")
    words["liftrule"] = "" if sheet in PINCH_ONLY else "只抬的姿势，下面至少两根手指 ≥0.1 N。"
args = argparse.ArgumentParser()
args.add_argument("--sheet", choices=list(TEXT), default=None)
SHEET = args.parse_args().sheet
RESULTS = HERE.parent / (f"results_{SHEET}" if SHEET else "results")
OUT = HERE.parent / f"report_{SHEET}" if SHEET else HERE
OUT.mkdir(exist_ok=True)
MIN_STATES = 100 if SHEET else 500  # a kind with fewer lifted states is not on the page (Yibo 12-27: drop the rare ones)
MIN_ANGLE = 15    # Yibo (12-27): the states placed at 8 and 10 deg are not needed


def mesh_header() -> dict:
    """The link table of robot.json (built by dec21_nothumb_lift/report/make_report.py: same URDF, same order)."""
    links, nv, ni = [], 0, 0
    for link in ET.parse(URDF).getroot().findall("link"):
        vis = link.find("visual")
        if vis is None:
            continue
        name = link.get("name")
        m = trimesh.load(URDF.parent / vis.find("geometry/mesh").get("filename"), force="mesh")
        grid = 0.001 if name.startswith("r_") else 0.002
        m = trimesh.Trimesh(np.round(m.vertices / grid) * grid, m.faces, process=True)
        m.update_faces(m.nondegenerate_faces())
        m.remove_unreferenced_vertices()
        rgba = link.find("visual/material/color")
        color = [float(v) for v in rgba.get("rgba").split()[:3]] if rgba is not None else [0.86, 0.87, 0.88]
        links.append(dict(name=name, color=color, v=[nv, len(m.vertices)], i=[ni, 3 * len(m.faces)]))
        nv += len(m.vertices)
        ni += 3 * len(m.faces)
    return dict(links=links, n_pos=3 * nv, n_idx=ni)


def together(digits):
    """The digits are next to each other on the hand (index+ring is not)."""
    at = sorted(HAND.index(d) for d in digits)
    return at == list(range(at[0], at[0] + len(at))) if at else True


def label_of_roles(roles):
    """gen_multi.py's label of a state that uses every digit it names: "under|top|stat", digits joined by +."""
    return "|".join("+".join(k for k, f in DIGIT.items() if roles[f] == r) for r in ("under", "top", "stat"))


# A kind = the digits a state really uses (gen_multi.py labels every state).
# Lifted states: results/<pose>_used*; the flat stage: results/<pose>_approach, under the pose it was made for.
kinds, meta, plate_sets = {}, None, {}
for path in sorted(RESULTS.glob("*/summary.json")):
    s = json.loads(path.read_text())
    stage = path.parent.name
    if "_withdraw" in stage:      # the low states between flat and lifted (gen_multi.py --withdraw): not on the page yet
        continue
    if "_used" in stage:
        meta = s["meta"]
        plate_sets[meta["design"]] = meta["plates"]
    elif stage.endswith("_approach"):
        for c in s["cells"]:
            c["label"] = label_of_roles(s["meta"]["roles"])
    else:
        continue
    for c in s["cells"]:
        if not c["kept"] or 0 < c["angle"] < MIN_ANGLE or (SHEET in PINCH_ONLY and not c["label"].split("|")[1]):
            continue
        o = kinds.setdefault(c["label"], {}).setdefault((c["direction"], c["angle"]), dict(dir=c["direction"], angle=c["angle"], kept=0, by_size=[0, 0, 0], angle_min=c["angle_min"], angle_max=c["angle_max"], shown=[]))
        o["kept"] += c["kept"]
        o["by_size"] = [a + b for a, b in zip(o["by_size"], c["kept_by_size"])]
        o["angle_min"], o["angle_max"] = min(o["angle_min"], c["angle_min"]), max(o["angle_max"], c["angle_max"])
        o["shown"].append([dict(angle=x["angle"], shift_mm=x["shift_mm"], pen=x["penetration_mm"], size=x["size"], force=x["force"], force_stat=x["force_stationary"],
                                frames=x["frames"], pieces=x["pieces"], **(dict(design=s["meta"]["design"], crease=x["crease"], hinges=x["hinges"]) if SHEET else {})) for x in c["shown"][:SHOWN]])
assert meta is not None, "no results/*_used*"


def kind(label):
    under, top, stat = ([DIGIT[d] for d in part.split("+") if d] for part in label.split("|"))
    return dict(lift=under, press=top or stat, mode="pinch" if top else "hold" if stat else "free")


def lifted(cells):
    return sum(c["kept"] for c in cells.values() if c["angle"] > 0)


shown_kinds, hidden = {}, {}
for label, cells in kinds.items():
    under, top, stat = ([d for d in part.split("+") if d] for part in label.split("|"))
    ring_pinky_only = {d for d in under + top if d != "thumb"} == {"ring", "pinky"}        # Yibo (12-27): not wanted
    if together(under) and together(top) and lifted(cells) >= MIN_STATES and not ring_pinky_only:
        shown_kinds[label] = cells
    elif lifted(cells):
        hidden[label] = lifted(cells)
angles = sorted({a for cells in shown_kinds.values() for (_, a) in cells})
runs = {}
for label, cells in sorted(shown_kinds.items(), key=lambda kv: -lifted(kv[1])):
    out = []
    for d in NAMES:
        for a in angles:
            c = cells.get((d, a)) or dict(dir=d, angle=a, kept=0, by_size=[0, 0, 0], angle_min=None, angle_max=None, shown=[])
            lists = c["shown"]                 # one list per result folder: taken in turn
            c["shown"] = [x for group in zip(*[l + [None] * SHOWN for l in lists]) for x in group if x is not None][:SHOWN] if lists else []
            out.append(c)
    runs[label] = out
mesh = mesh_header()
blob = json.loads((HERE / "robot.json").read_text())["b64"]
assert len(blob) * 3 // 4 >= 4 * (mesh["n_pos"] + mesh["n_idx"]), "robot.json does not match the URDF meshes"
data = dict(runs=runs, kinds={k: kind(k) for k in runs}, dirs=[dict(key=k, name=v[0], desc=v[1]) for k, v in NAMES.items()], fingers=FINGER_ZH,
            angles=angles, shell=meta["contact_margin"], plates=meta["plates"], **(dict(plate_sets=plate_sets) if SHEET else {}), count_n=meta["count_n"], used_n=meta["used_n"],
            hidden=dict(kinds=len(hidden), states=sum(hidden.values())), mesh=mesh)
(OUT / "data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
html = (HERE / ("template_bending.html" if SHEET else "template.html")).read_text()
if SHEET:
    for key, words in TEXT[SHEET].items():
        html = html.replace("{{" + key + "}}", words)
    shutil.copy(HERE / "robot.json", OUT / "robot.json")
(OUT / "index.html").write_text(html)
print(f"wrote {OUT / 'index.html'} ({len(html) / 1e3:.0f} kB), data.json {(OUT / 'data.json').stat().st_size / 1e6:.1f} MB")
for label, cells in runs.items():
    print(f"{label:40s} lifted {sum(c['kept'] for c in cells if c['angle'] > 0):6d}  flat {sum(c['kept'] for c in cells if c['angle'] < 0):6d}")
print("not on the page (digits apart, or under", MIN_STATES, "states):", dict(sorted(hidden.items(), key=lambda kv: -kv[1])))
