"""Build the CURATED locked set: 9 subproblems x 500 designs = 4500 locked problem files.

    /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python \
        experiments/nov29_cloth_model_unification/build_curated_locked.py [--per 500]

Source: ``designs/curated/<sub>/<sub>_NNN-top-both.yaml`` (isaacsimenvs/scripts/visualization/rigid_cloth/
make_curated.py). Writes ``designs/curated_<sub>_500_locked/curated_<sub>_500_locked_NNNN-top-both.yaml``, one folder
per subproblem = one variant group. Train with all nine groups and ``num_geometries = 9 x 500``: the groups SHARE the
sheets (``scene.draw_geometries``: geometry g is sheet g // 9), so file i of every subproblem is THE SAME sheet i --
drawn here exactly as the env draws it (``fold_pool.size_seed``, length / width / thickness ranges of the recipe).

Each file is its source design under its own name plus the locked block (``lock_designs.block``: the geometry, plates
and hinges at that size, every non-centre crease welded in the "simple" emulation, the simple-hinge crease); its
``allowed`` hold limits stay null until a hold check runs (``lock_designs.py --refresh --sets ...``). s0 (no other
crease) and s8 (strips joined to each other by cuts only: nothing to weld) have no simple mode.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
D = REPO / "isaacsimenvs/tasks/cloth/config/designs"
sys.path.insert(0, str(HERE))
import lock_designs as ld  # noqa: E402

SUBS = ["s0_hinge", "s1_outerflaps", "s2_strip", "s3_tpiece", "s4_crosscut", "s5_diagend", "s6_corners",
        "s7_twotees", "s8_cutstrips"]
NO_SIMPLE = {"s0_hinge", "s8_cutstrips"}


def recipe():
    """fold_pool size_seed and ranges as the material_finetune recipe resolves them (run file over task.yaml)."""
    task = yaml.safe_load((REPO / "isaacsimenvs/tasks/cloth/config/task.yaml").read_text())
    run = yaml.safe_load((REPO / "isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml").read_text())
    fp = dict(task["rigid"].get("env", task["rigid"])["fold_pool"])
    fp.update(run["env"]["fold_pool"])
    return int(fp.get("size_seed", 0)), fp["length_range"], fp["width_range"], fp["thickness_range"]


def sheets(n_sheets: int):
    """The env's draw (scene.draw_geometries with variant groups): n_sheets lengths, then widths, then slabs."""
    seed, lr, wr, tr = recipe()
    rng = np.random.default_rng(seed)
    L = rng.uniform(float(lr[0]), float(lr[1]), n_sheets)
    W = rng.uniform(float(wr[0]), float(wr[1]), n_sheets)
    T = rng.uniform(float(tr[0]), float(tr[1]), n_sheets)
    return [(round(float(a), 6), round(float(b), 6), round(float(c), 7)) for a, b, c in zip(L, W, T)], (seed, lr, wr, tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=500)
    a = ap.parse_args()
    sh, rc = sheets(a.per)
    print(f"[curated] {a.per} sheets from size_seed {rc[0]}, length {rc[1]}, width {rc[2]}, slab {rc[3]}")
    for sub in SUBS:
        set_name = f"curated_{sub}_{a.per}_locked"
        stage = REPO / "outputs" / "staging_designs" / set_name
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        for i in range(a.per):
            src = D / "curated" / sub / f"{sub}_{i:03d}-top-both.yaml"
            name = f"{set_name}_{i:04d}-top-both"
            text = src.read_text().replace(f"name: {sub}_{i:03d}-top-both", f"name: {name}")
            head = (f"# {name}: curated subproblem {sub}, design {i} locked to sheet {i} of the {a.per} shared by the "
                    f"nine curated sets\n" + text.rstrip() + "\n")
            p = stage / f"{name}.yaml"
            p.write_text(head)
            y = yaml.safe_load(p.read_text())
            modes = [("own", None)] + ([] if sub in NO_SIMPLE else [("simple", None)])
            p.write_text(head + ld.block(y["name"], p, sh[i], modes, sub not in NO_SIMPLE))
            ld.FS.load_design(p)           # every file must load
        dst = D / set_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(stage), str(dst))
        print(f"[curated] {set_name}: {a.per} files")
    # the full registry must still load (a duplicate name would stop every job at startup)
    n = len(ld.FS.design_paths())
    print(f"[curated] registry: {n} designs load")


if __name__ == "__main__":
    main()
