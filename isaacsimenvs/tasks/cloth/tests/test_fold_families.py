"""Fold-shape families (mdp/geometry/fold_families.py) and their tables (designs/<family>/family.yaml).

The promises checked: every (design, geometry) pair has its shape at the geometry's aspect; the envs spread evenly
over the pairs; the center precise decoys end 5-15 mm from the centre crease at every sheet side an env gets.
"""

from __future__ import annotations

import numpy as np
import pytest

from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families as ff
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs

FAMILIES = ["box2", "split", "corner_flaps", "strips", "center_precise_vert", "center_precise_diag"]
PRECISE = ("center_precise_vert", "center_precise_diag")


@pytest.mark.parametrize("folder", FAMILIES)
def test_family_tables(folder):
    fam = ff.load_family(folder)
    assert len(fam.geometries) == 100
    assert len(fam.designs) == (1 if folder == "box2" else 5)
    sides = np.array([s for s, _ in fam.geometries])
    assert sides.min() >= 0.10 and sides.max() < 0.25
    assert {a for _, a in fam.geometries} == {0.5, 0.75, 1.0}
    assert (fam.size_bins is not None) == (folder in PRECISE)
    for d in fam.designs:
        for g, (side, aspect) in enumerate(fam.geometries):
            sh = fs.shape(fam.shape_for(d, g))
            assert sh.aspect == aspect and sh.thickness == 0.001
            assert list(sh.folds) == [fs.HALF_FOLD]


@pytest.mark.parametrize("folder", PRECISE)
def test_precise_decoys_5_to_15_mm_at_every_side(folder):
    """Every decoy crease (hinge or seam piece) ending on the top / bottom edge, off the centre line, ends
    5-15 mm from the centre crease at the sheet side of every geometry that uses the shape."""
    fam = ff.load_family(folder)
    for d in fam.designs:
        for g, (side, aspect) in enumerate(fam.geometries):
            sh = fs.shape(fam.shape_for(d, g))
            L = sh.size / 2.0
            ends = []
            for a, b in [(h.a, h.b) for h in sh.hinges] + [(s.a, s.b) for s in sh.seams]:
                for x, y in (a, b):
                    if abs(abs(y) - aspect * L) < 1e-9 and abs(x) > 1e-9:
                        ends.append(abs(x) / L * side / 2.0 * 1e3)
            assert ends, (sh.name, "no decoy ends")
            assert min(ends) >= 5.0 - 1e-6 and max(ends) <= 15.0 + 1e-6, (sh.name, side, min(ends), max(ends))


def test_assign_spreads_envs_evenly():
    fams = {f: 1.0 for f in FAMILIES}
    a = ff.assign(fams, 24576, seed=3)
    assert len(a.env_shape) == len(a.env_size) == 24576
    counts = np.bincount(a.env_family, minlength=len(FAMILIES))
    assert counts.max() - counts.min() <= 1
    for i, fam in enumerate(a.families):
        envs = np.flatnonzero(a.env_family == i)
        pairs = {}
        for e in envs:
            pairs[(a.env_design[e], int(a.env_geometry[e]))] = pairs.get((a.env_design[e], int(a.env_geometry[e])), 0) + 1
            side, aspect = fam.geometries[a.env_geometry[e]]
            assert a.env_size[e] == side
            assert a.shape_names[a.env_shape[e]] == fam.shape_for(a.env_design[e], int(a.env_geometry[e]))
        assert len(pairs) == len(fam.designs) * len(fam.geometries)
        assert max(pairs.values()) - min(pairs.values()) <= 1
    # every shape in the pool is used by some env; the families need 288 at this many envs
    assert set(np.unique(a.env_shape)) == set(range(len(a.shape_names)))
    assert len(a.shape_names) == 288


def test_assign_small_and_weighted():
    a = ff.assign({"box2": 3.0, "strips": 1.0}, 8, seed=0)
    assert np.bincount(a.env_family).tolist() == [6, 2]
    assert len(a.shape_names) == len(set(a.env_shape.tolist()))
    with pytest.raises(ValueError):
        ff.assign({f: 1.0 for f in FAMILIES}, 4, seed=0)  # fewer envs than families


@pytest.mark.parametrize("name", ["box2-mid", "box4-mid", "plate2", "corner_flaps_d0_a100", "center_precise_vert_d0_b0_a100"])
def test_half_only_gives_the_full_search_half_fold(name):
    """``half_only`` skips the state search (strips16 has too many states); the half-fold task it gives is the
    one the full search gives."""
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_states as ft

    shape = fs.shape(name)
    full = ft.task_arrays(ft.enumerate_tasks(shape), 9, only_half=True)
    half = ft.task_arrays(ft.enumerate_tasks(shape, half_only=True), 9, only_half=True)
    assert len(full) == len(half) == 1
    for key in ("p_start", "p_goal", "moving", "kp", "rot", "direction"):
        np.testing.assert_array_equal(full[0][key], half[0][key])


@pytest.mark.parametrize("folder", FAMILIES)
def test_every_family_shape_has_its_half_fold_task(folder):
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_states as ft

    for name in ff.load_family(folder).shapes.values():
        assert len(ft.task_arrays(ft.enumerate_tasks(fs.shape(name), half_only=True), 9, only_half=True)) == 1, name


def test_assign_keeps_only_the_designs_asked_for():
    """``fold_pool.family_designs``: only those designs get envs; a family with none of them is an error."""
    import pytest

    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families

    a = fold_families.assign({"split": 1.0}, 64, seed=0, designs=["d0", "d1"])
    assert set(a.env_design) == {"d0", "d1"}
    assert all(name.startswith(("split_d0_", "split_d1_")) for name in a.shape_names)
    with pytest.raises(ValueError):
        fold_families.assign({"split": 1.0}, 64, seed=0, designs=["nope"])
