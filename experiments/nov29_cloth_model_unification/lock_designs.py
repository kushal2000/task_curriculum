"""Write the three locked 1000-sheet design sets: each file one complete problem instance.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov29_cloth_model_unification/lock_designs.py [--holds outputs/audits/fold_hold_variants]

Writes ``designs/box2_1000_locked/``, ``designs/2strips_any_1000_locked/``, ``designs/2flaps_any_1000_locked/``
(the simple hinge, vertical creases, random creases), file i of each on THE SAME sheet i, so the three arms share
their sheets file by file. Each file is its source design (crease pattern in units of L = size / 2, the loader's
nominal size / thickness unchanged) under its own name ``<set>_NNNN-top-both`` plus a locked block:

    geometry        the actual sheet training builds: length (x, the fold direction), width (y), plate slab [m]
    plates_area_m2  each plate at that size
    hinges          each crease at that size [m]: parent, end points, length, angle from the y axis, its stiffness
                    factor (crease length / distance across it) and the set's bending correction (dr/materials.yaml),
                    joint range, and whether it is welded when the sheet emulates the simple hinge
    simple_hinge    the centre crease's factor x correction when emulating box2 (the flap creases welded)
    allowed         per mode (own, simple): the bending lengths the designated fold holds at (measured, tests/
                    fold_hold_check.py, 400 steps, opening < 5 deg and drift < 5 mm), and the density / bending-time
                    ranges, which do not change whether a fold holds

Geometry and holds come from the fold-hold CSVs (one row per env and bending length: design, length, width, slab,
holds), produced by the training geometry draw itself (seeded; sheet i <-> design i of every family). Re-run after
more hold CSVs land: it rewrites the folders. Each folder is built aside and moved in whole, so a job starting
meanwhile sees the old folder or the new one, never a partial one.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import math
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DESIGNS = REPO / "isaacsimenvs/tasks/cloth/config/designs"
FLAP_CREASES = ("l_out", "r_out")      # welded in the simple-hinge emulation (backend._init_design_emulation)
SETS = {  # locked set: (source family folder or None, source for the crease pattern)
    "2strips_any_1000_locked": "2strips_any_1000",
    "2flaps_any_1000_locked": "2flaps_any_1000",
    "box2_1000_locked": None,           # box2-top-both on every sheet
}


def _fs():
    spec = importlib.util.spec_from_file_location(
        "fold_shapes", REPO / "isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["fold_shapes"] = m
    spec.loader.exec_module(m)
    return m


FS = _fs()
MAT = yaml.safe_load((REPO / "isaacsimenvs/tasks/cloth/config/dr/materials.yaml").read_text())
_cloth = MAT.get("domain_randomization", MAT).get("cloth", MAT)
CORR = FS.bending_corrections(_cloth["design_bending_correction"])
W_RANGE = (0.06, 4.0)       # runs/material_finetune.yaml fold_w_edges [kg/m^2]
TAU_RANGE = tuple(_cloth["bending_time"])


def g(v):
    return f"{v:.6g}"


def read(folder: Path, fam: str, mode: str):
    """{sheet: {c: holds}} and {design index: sheet} from <fam>_<mode>_c*.csv (usable envs only)."""
    holds, sheet_of = defaultdict(dict), {}
    for f in sorted(glob.glob(str(folder / f"{fam}_{mode}_c*.csv"))):
        c = float(re.search(r"_c([0-9.]+)\.csv$", f).group(1))
        for r in csv.DictReader(open(f)):
            sheet = (float(r["length"]), float(r["width"]), float(r["slab"]))
            m = re.search(rf"{fam}_(\d+)-", r["design"])
            if m:
                sheet_of[int(m.group(1))] = sheet
            if r["alive"] == "1" and r["hand_near"] == "0" and float(r["start_open_deg"]) < 5.0:
                holds[sheet][c] = r["holds"] == "1"
    return holds, sheet_of


def c_max(h):
    best = None
    for c in sorted(h):
        if not h[c]:
            break
        best = c
    return best


def _on_centre(h) -> bool:
    """The centre crease (x = 0 on the sheet): the simple hinge; every other crease is welded to emulate it."""
    return abs(h.a[0]) < 1e-9 and abs(h.b[0]) < 1e-9


def block(name, src_path, sheet, modes, simple_ok):
    L, W, T = sheet
    shape = FS.load_design(src_path, size=L, thickness=T, width=W)
    corr = CORR.get(name, 1.0)
    out = ["# --- locked instance (experiments/nov29_cloth_model_unification/lock_designs.py). Metres, sheet frame",
           "# centred on the sheet (x: fold direction, +z up). Hinge stiffness = bending rigidity B = w g c^3 [N m] x",
           "# factor x correction (damping: B tau x the same); hold limits measured in the training simulator.",
           f"geometry: {{length: {g(L)}, width: {g(W)}, thickness: {g(T)}}}   # [m] x, y, plate slab",
           f"plates_area_m2: {{{', '.join(f'{p.name}: {g(abs(p.area))}' for p in shape.plates)}}}",
           "hinges:   # at this size; welded_in_simple: locked at 0 when this sheet emulates the simple hinge"]
    lo, hi = (math.degrees(x) for x in shape.joint_range())
    for h in shape.hinges:
        dx, dy = h.b[0] - h.a[0], h.b[1] - h.a[1]
        out.append(f"  {h.child}: {{parent: {h.parent}, a: [{g(h.a[0])}, {g(h.a[1])}], b: [{g(h.b[0])}, {g(h.b[1])}], "
                   f"length: {g(math.hypot(dx, dy))}, angle_from_y_deg: {g(math.degrees(math.atan2(dx, dy)) % 180)}, "
                   f"factor: {g(shape.hinge_material_factor(h.child))}, correction: {corr}, "
                   f"range_deg: [{g(lo)}, {g(hi)}], welded_in_simple: {str(simple_ok and not _on_centre(h)).lower()}}}")
    if simple_ok:
        box2 = FS.load_design(DESIGNS / "box2-top-both.yaml", size=L, thickness=T, width=W)
        free = next(h.child for h in shape.hinges if _on_centre(h))
        out.append(f"simple_hinge: {{free: {free}, factor: {g(box2.hinge_material_factor(box2.hinges[0].child))}, "
                   f"correction: {CORR.get('box2-top-both', 1.0)}}}   # box2-top-both's centre crease on this sheet")
    out.append("allowed:   # what training may draw on THIS sheet (a mode with no held length: never drawn)")
    for mode, h in modes:
        if h is None:
            out.append(f"  {mode}: null   # hold check not run yet")
            continue
        cm = c_max(h)
        held = ", ".join(f"{c:g}" for c in sorted(c for c in h if h[c])) or "none"
        out.append(f"  {mode}: {{bending_length_m: {'null' if cm is None else f'[0.008, {g(cm)}]'}, "
                   f"areal_density_kg_m2: [{W_RANGE[0]}, {W_RANGE[1]}], bending_time_s: [{TAU_RANGE[0]}, {TAU_RANGE[1]}], "
                   f"fold: {str(cm is not None).lower()}, move: {str(cm is not None).lower()}}}"
                   f"   # held at c = {held} of {', '.join(f'{c:g}' for c in sorted(h))}")
    out.append("# Density and bending time do not change whether a fold holds (gravity torque and stiffness both scale")
    out.append("# with w; tau only damps): their whole training ranges are allowed wherever a bending length is.")
    # Everything under ONE top-level key, so nothing collides with the design's own keys (plates, hinges, ...).
    head = [x for x in out[:3]]
    return "\n".join(head + ["locked:"] + [("  " + x) if not x.startswith("#") else ("  " + x) for x in out[3:]]) + "\n"


def refresh(folder: Path, sets=None) -> None:
    """Rewrite every locked file's block from the locked-set hold checks (<set>_<own|box2-top-both>_c*.csv in
    ``folder``, one startup per set): the sheet is the file's own locked geometry, matched to the CSV rows by it.
    ``sets``: which locked sets (default the three of SETS); a set not in SETS (build_locked_families.py) is its own
    crease source -- each file's plates / hinges are read from the file itself."""
    for set_name in sets or SETS:
        fam = SETS.get(set_name, "self")
        def rows(mode):
            out = defaultdict(dict)
            for f in sorted(glob.glob(str(folder / f"{set_name}_{mode}_c*.csv"))):
                c = float(re.search(r"_c([0-9.]+)\.csv$", f).group(1))
                for r in csv.DictReader(open(f)):
                    if r["alive"] == "1" and r["hand_near"] == "0" and float(r["start_open_deg"]) < 5.0:
                        out[(round(float(r["length"]), 5), round(float(r["width"]), 5), round(float(r["slab"]), 6))][c] = \
                            r["holds"] == "1"
            return out
        own, sim = rows("own"), rows("box2-top-both")
        d = DESIGNS / set_name
        n = n_own = n_sim = 0
        for p in sorted(d.glob("*.yaml")):
            y = yaml.safe_load(p.read_text())
            G = y["locked"]["geometry"]
            sheet = (G["length"], G["width"], G["thickness"])
            key = (round(sheet[0], 5), round(sheet[1], 5), round(sheet[2], 6))
            idx = int(re.search(r"_(\d{4})-", p.name).group(1))
            src = (DESIGNS / "box2-top-both.yaml" if fam is None else p if fam == "self"
                   else DESIGNS / fam / f"{fam}_{idx:03d}-top-both.yaml")
            modes = [("own", own.get(key))] + ([] if fam is None else [("simple", sim.get(key))])
            text = p.read_text()
            head = text[: text.index("# --- locked instance")].rstrip() + "\n"
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(head + block(y["name"], src, sheet, modes, fam is not None))
            os.replace(tmp, p)
            n += 1; n_own += own.get(key) is not None; n_sim += sim.get(key) is not None
        print(f"{set_name}: {n} files refreshed; own holds for {n_own}, simple holds for {n_sim}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holds", default=str(REPO / "outputs/audits/fold_hold_variants"))
    ap.add_argument("--refresh", action="store_true", help="update the locked folders' holds from locked-set CSVs")
    ap.add_argument("--sets", nargs="+", default=None, help="with --refresh: the locked sets to update (default: SETS)")
    a = ap.parse_args()
    folder = Path(a.holds)
    if a.refresh:
        refresh(folder, a.sets)
        return
    data, sheet_of = {}, {}
    for fam in ("2strips_any_1000", "2flaps_any_1000"):
        own, s_own = read(folder, fam, "own")
        sim, s_sim = read(folder, fam, "box2")
        data[fam] = (own, sim)
        for i, s in {**s_sim, **s_own}.items():
            if i in sheet_of and sheet_of[i] != s:
                raise SystemExit(f"sheet {i}: {s} in {fam} but {sheet_of[i]} elsewhere -- the arms would not share sheets")
            sheet_of[i] = s
    n = 1000
    missing = [i for i in range(n) if i not in sheet_of]
    if missing:
        raise SystemExit(f"{len(missing)} sheets not in any hold CSV yet (first {missing[:5]}): run a hold check first")
    simple_all = {}
    for fam in ("2strips_any_1000", "2flaps_any_1000"):   # box2's own holds: the emulated rows of either family
        for s, h in data[fam][1].items():
            simple_all.setdefault(s, h)
    for set_name, fam in SETS.items():
        stage = DESIGNS.parent / f".{set_name}.staging"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        n_meas = 0
        for i in range(n):
            sheet = sheet_of[i]
            name = f"{set_name}_{i:04d}-top-both"
            if fam is None:
                src = DESIGNS / "box2-top-both.yaml"
                modes = [("own", simple_all.get(sheet))]
                simple_ok = False
                head = (f"# {name}: the simple hinge (box2-top-both) on sheet {i} of the 1000 shared by the three "
                        f"locked sets\n")
            else:
                src = DESIGNS / fam / f"{fam}_{i:03d}-top-both.yaml"
                own, sim = data[fam]
                modes = [("own", own.get(sheet)), ("simple", sim.get(sheet))]
                simple_ok = True
                head = f"# {name}: {fam}_{i:03d}-top-both locked to sheet {i} of the 1000 shared by the three locked sets\n"
            text = src.read_text()
            text = re.sub(r"^name: .*$", f"name: {name}", text, count=1, flags=re.M)
            path = stage / f"{name}.yaml"
            path.write_text(head + text.rstrip() + "\n" + block(name, src, sheet, modes, simple_ok))
            # the file must load exactly as its source does (same plates and hinges) and carry its lock
            d, d0 = yaml.safe_load(path.read_text()), yaml.safe_load(src.read_text())
            assert d["name"] == name and "locked" in d and d["hinges"] == d0["hinges"] and d["plates"] == d0["plates"], name
            FS.load_design(path)
            n_meas += all(h is not None for _, h in modes)
        dst = DESIGNS / set_name
        old = DESIGNS.parent / f".{set_name}.old"
        shutil.rmtree(old, ignore_errors=True)
        if dst.exists():
            dst.rename(old)
        stage.rename(dst)   # the staging folder sits outside designs/: never registered half-written
        shutil.rmtree(old, ignore_errors=True)
        print(f"{set_name}: {n} files, {n_meas} with every hold check measured")
    try:   # the whole registry, as every job's import builds it (duplicate names, unloadable files)
        reg = FS.design_paths(DESIGNS)
        for nm, pth in reg.items():
            if "_locked" in nm:
                FS.load_design(pth)
        print(f"registry ok: {len(reg)} designs")
    except Exception:
        for set_name in SETS:
            shutil.rmtree(DESIGNS / set_name, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
