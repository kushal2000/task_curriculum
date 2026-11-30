"""Examples from the three locked v18 design sets, drawn to scale on their actual sheets.

    python experiments/nov29_cloth_model_unification/illustrate_locked_sets.py --sheets 0 7 42 123 517 --out <png>

One row per set (simple hinge / + vertical flaps / + random flaps), one column per sheet index: file i of every set
is the same sheet i (length x width x slab), so a column shows the three approximations of one sheet. Plates are
filled, creases drawn (the centre crease dark; flap creases accent), all at the same metres-per-inch scale.
"""
import argparse, importlib.util, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import yaml

REPO = Path(__file__).resolve().parents[2]
D = REPO / "isaacsimenvs/tasks/cloth/config/designs"
spec = importlib.util.spec_from_file_location("fold_shapes", REPO / "isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py")
fs = importlib.util.module_from_spec(spec); sys.modules["fold_shapes"] = fs; spec.loader.exec_module(fs)

SETS = [("box2_1000_locked", "Simple Hinge\nOnly"), ("2strips_any_1000_locked", "Simple Hinge\n+ Vertical Flaps"),
        ("2flaps_any_1000_locked", "Simple Hinge\n+ Random Flaps")]
FILL = {"l_in": "#d9dee8", "left": "#d9dee8", "r_in": "#eef0f5", "right": "#eef0f5", "l_out": "#f6d7b0", "r_out": "#f6d7b0"}

ap = argparse.ArgumentParser(); ap.add_argument("--sheets", type=int, nargs="+", default=[0, 7, 42, 123, 517])
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="*", default=None, help="locked set names (default: the three v18 sets)")
a = ap.parse_args()
if a.sets:
    SETS = [(s_, s_.replace("_any_1000_locked", "").replace("strips", " vertical").replace("flaps", " random")) for s_ in a.sets]
S = 0.25  # the largest sheet side [m]: every panel spans the same +-S/2 so sizes compare
fig, axes = plt.subplots(len(SETS), len(a.sheets), figsize=(2.1 * len(a.sheets) + 1.9, 2.1 * len(SETS) + 0.5))
for r, (set_name, title) in enumerate(SETS):
    for c, i in enumerate(a.sheets):
        ax = axes[r, c]; p = D / set_name / f"{set_name}_{i:04d}-top-both.yaml"
        y = yaml.safe_load(p.read_text()); G = y["locked"]["geometry"]
        sh = fs.load_design(p, size=G["length"], thickness=G["thickness"], width=G["width"])
        for pl in sh.plates:
            ax.add_patch(Polygon(pl.polygon if hasattr(pl, "polygon") else pl.points, closed=True,
                                 fc=FILL.get(pl.name, "#d9dee8" if pl.name.startswith("l") else "#eef0f5"), ec="#5b6475", lw=0.6))
        for h in sh.hinges:
            centre = abs(h.a[0]) < 1e-9 and abs(h.b[0]) < 1e-9
            ax.plot([h.a[0], h.b[0]], [h.a[1], h.b[1]], color="#1f2a44" if centre else "#d9480f",
                    lw=2.0 if centre else 1.6, solid_capstyle="round")
        ax.set_xlim(-S / 2, S / 2); ax.set_ylim(-S / 2, S / 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0:
            ax.set_title(f"sheet {i}\n{100 * G['length']:.1f} × {100 * G['width']:.1f} cm, {1000 * G['thickness']:.1f} mm",
                         fontsize=9, color="#333")
        if c == 0:
            ax.text(-S / 2 - 0.012, 0, title, ha="right", va="center", fontsize=10.5, weight="bold", color="#1f2a44", linespacing=1.3)
fig.text(0.5, 0.01, "To scale (each panel 25 × 25 cm). Dark line: the half-fold crease (simple hinge). Orange: flap creases "
         "(welded when emulating the simple hinge).\nSame column = same sheet.", ha="center", fontsize=8.5, color="#555")
fig.subplots_adjust(left=0.15, right=0.995, top=0.9, bottom=0.07, wspace=0.05, hspace=0.08); fig.savefig(a.out, dpi=170); print("wrote", a.out)
