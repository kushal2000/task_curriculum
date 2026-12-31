"""``fold_pool.family_aspects``: only the sheets with these aspects. Simulator-free."""

import pytest

from isaacsimenvs.tasks.cloth.mdp.geometry import fold_families


def test_family_aspects():
    a = fold_families.assign({"center_precise_diag": 1.0}, 256, seed=0, designs=["d1"], aspects=[1.0])
    fam = a.families[0]
    assert all(fam.geometries[g][1] == 1.0 for g in a.env_geometry)
    assert all(name.startswith("center_precise_diag_d1_b") and name.endswith("_a100") for name in a.shape_names)
    assert len(a.shape_names) == 8                                   # one shape per size bin
    for e in range(256):                                             # the shape follows the env's size
        assert a.shape_names[a.env_shape[e]] == fam.shape_for("d1", int(a.env_geometry[e]))
    with pytest.raises(ValueError):
        fold_families.assign({"center_precise_diag": 1.0}, 8, seed=0, aspects=[0.3])


def test_family_designs_of_one_family():
    a = fold_families.assign({"strips": 1.0, "center_precise_diag": 1.0}, 256, seed=0, designs=["strips/d2", "center_precise_diag/d1"], aspects=[1.0])
    assert {(a.families[f].name, d) for f, d in zip(a.env_family, a.env_design)} == {("strips", "d2"), ("center_precise_diag", "d1")}
    assert sorted(int((a.env_family == f).sum()) for f in (0, 1)) == [128, 128]
