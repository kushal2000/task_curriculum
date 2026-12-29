"""The stage-2 fold-shape pool: every named fold is kinematically legal and lands where it says.

``fold_shapes`` is the definition the viewer and any future env read, so the failure that matters
is a fold that LOOKS fine in a simulator only because the solver papered over it -- a seam held
closed by a soft constraint the fold was fighting, or a flap that swung through the table on the
way. Both are asserted on the analytic kinematics, along the whole path, not just at the end.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from isaacsimenvs.conftest import load_module  # noqa: E402

L = 0.05

#: Loaded at import time too, because the fold list parametrises a test.
_POOL = load_module("isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py", "fold_shapes").POOL

#: The 2vert+hinge group (designs/legacy/2vert+hinge/): box4-mid's strips with the outer creases on a 5 x 5
#: grid, half fold only, one diagram for the whole folder.
VERT = {f"2vert_hinge-L{a}-R{b}" for a in (20, 35, 50, 65, 80) for b in (20, 35, 50, 65, 80)}

#: The 2flaps+hinge group (designs/legacy/2flaps+hinge/, make_2flaps_hinge.py): the half fold + one random
#: crease in each half, 32 seeded variants, one diagram for the whole folder.
FLAPS = {f"2flaps_hinge_{i:02d}" for i in range(32)}

#: The fold families (designs/<family>/, make_fold_families.py): 5 designs (box2: 1) x aspect 0.5 / 0.75 / 1;
#: the center precise ones also x 8 size bins (decoys 5-15 mm at every side). Each folder has a family.yaml (not a design).
FAMILY_SHAPES = (
    {f"box2_d0_a{a:03d}" for a in (50, 75, 100)}
    | {f"{f}_d{d}_a{a:03d}" for f in ("split", "corner_flaps", "strips") for d in range(5) for a in (50, 75, 100)}
    | {f"center_precise_{k}_d{d}_b{b}_a{a:03d}" for k in ("vert", "diag") for d in range(5) for b in range(8)
       for a in (50, 75, 100)}
)


@pytest.fixture(scope="module")
def pool(fold_shapes):
    return fold_shapes.POOL


def _path(shape, stages, n=41):
    """Every configuration a stage-by-stage linear ramp passes through."""
    ang = {h.child: 0.0 for h in shape.hinges}
    for st in stages:
        start = dict(ang)
        for s in np.linspace(0.0, 1.0, n):
            cur = dict(start)
            cur.update({k: start[k] + s * (v - start[k]) for k, v in st.items()})
            yield cur
        ang.update(st)


def test_pool_names(pool):
    assert set(pool) == {
        "box2-mid", "box2diag4-mid", "box2x8-mid", "cross4-mid", "corners8-mid", "box4-mid", "star8-mid", "plate2", "plate2_rect"
    } | VERT | FLAPS | FAMILY_SHAPES


def _footprint(sh, ang):
    tf = sh.transforms(ang)
    return np.array(
        [tf[p.name][0] @ np.array([*v, 0.0]) + tf[p.name][1] for p in sh.plates for v in p.polygon]
    )


def test_every_shape_half_folds(pool):
    """The membership rule: +x half over onto -x, landing on the left half of the sheet."""
    for sh in pool.values():
        half = next(f for f in sh.folds if f in ("half", "half: right over left"))
        xy = _footprint(sh, sh.fold_angles(half))
        assert xy[:, 0].max() < 1e-12 and xy[:, 0].min() > -L - 1e-12, sh.name
        assert abs(xy[:, 1]).max() < L + 1e-12, sh.name


def test_positive_angle_folds_up(pool):
    """+angle lifts every child off the table -- the convention every fold dict relies on."""
    for sh in pool.values():
        for h in sh.hinges:
            c = sh.plate(h.child).centroid
            a, d = np.asarray(h.a), np.subtract(h.b, h.a) / math.dist(h.a, h.b)
            across = abs(float((c[0] - a[0]) * d[1] - (c[1] - a[1]) * d[0]))  # narrow strips sit close to their hinge
            assert sh.point(h.child, c, {h.child: 0.5})[2] > 0.9 * math.sin(0.5) * across, (sh.name, h.child)


@pytest.mark.parametrize("name,fold", [(n, f) for n, sh in _POOL.items() for f in sh.folds])
def test_fold_is_legal(pool, name, fold):
    """Seams stay closed and nothing goes below the table, along the whole path; ends flat."""
    sh = pool[name]
    for cur in _path(sh, sh.folds[fold]):
        assert sh.seam_error(cur) < 1e-9
        tf = sh.transforms(cur)
        for p in sh.plates:
            for v in p.polygon:
                r, t = tf[p.name]
                assert (r @ np.array([*v, 0.0]) + t)[2] > -1e-9
    tf = sh.transforms(sh.fold_angles(fold))
    for p in sh.plates:
        for v in p.polygon:
            r, t = tf[p.name]
            assert abs((r @ np.array([*v, 0.0]) + t)[2]) < 1e-9


def test_corners_meet_in_the_centre(pool):
    sh = pool["corners8-mid"]
    ang = sh.fold_angles("all four corners")
    for k, corner in {"ne": (L, L), "nw": (-L, L), "sw": (-L, -L), "se": (L, -L)}.items():
        np.testing.assert_allclose(sh.point(k, corner, ang), 0.0, atol=1e-12)


@pytest.mark.parametrize("name", ["cross4-mid", "corners8-mid", "star8-mid"])
def test_quarter_fold_lands_on_the_root_quarter(pool, name):
    """Bottom up, then right over: everything ends on the -x/+y quarter."""
    sh = pool[name]
    xy = _footprint(sh, sh.fold_angles("quarter (bottom up, then right over)"))
    assert xy[:, 0].max() < 1e-12 and xy[:, 0].min() > -L - 1e-12
    assert xy[:, 1].min() > -1e-12 and xy[:, 1].max() < L + 1e-12


def test_diagonal_fold_moves_both_layers_together(pool):
    """After the half fold, r_out lies on l_out and must stay on it through the diagonal fold."""
    sh = pool["box2diag4-mid"]
    (half, diag) = sh.folds["half, then diagonal (both layers)"]
    for f in np.linspace(0.0, 1.0, 21):
        ang = {**half, **{k: f * v for k, v in diag.items()}}
        for x, y in [(L, -L), (L, L), (0.5 * L, -0.5 * L)]:
            np.testing.assert_allclose(
                sh.point("r_out", (x, y), ang), sh.point("l_out", (-x, y), ang), atol=1e-12
            )


@pytest.mark.parametrize(
    "fold,pairs",
    [
        (
            "half, then diagonal A (both layers)",
            [("r_b", "l_b", (0.6 * L, -0.9 * L)), ("r_r", "l_l", (0.9 * L, 0.1 * L))],
        ),
        (
            "half, then diagonal B (both layers)",
            [("r_t", "l_t", (0.5 * L, 0.8 * L)), ("r_r", "l_l", (0.9 * L, 0.1 * L))],
        ),
    ],
)
def test_x_halves_fold_both_layers_together(pool, fold, pairs):
    sh = pool["box2x8-mid"]
    (half, diag) = sh.folds[fold]
    for f in np.linspace(0.0, 1.0, 21):
        ang = {**half, **{k: f * v for k, v in diag.items()}}
        for right, left, (x, y) in pairs:
            np.testing.assert_allclose(
                sh.point(right, (x, y), ang), sh.point(left, (-x, y), ang), atol=1e-12
            )


def test_box4_outer_strips_fold_both_layers_together(pool):
    """After the half fold, s4 lies on s1 and must stay on it through the outer-strip fold."""
    sh = pool["box4-mid"]
    (half, outer) = sh.folds["half, then outer strip (both layers)"]
    for f in np.linspace(0.0, 1.0, 21):
        ang = {**half, **{k: f * v for k, v in outer.items()}}
        for x, y in [(L, -L), (0.75 * L, 0.3 * L), (0.5 * L, L)]:
            np.testing.assert_allclose(
                sh.point("s4", (x, y), ang), sh.point("s1", (-x, y), ang), atol=1e-12
            )


@pytest.mark.parametrize(
    "fold,mirror",
    [
        ("diagonal: lower right over upper left", lambda x, y: (y, x)),
        ("diagonal: lower left over upper right", lambda x, y: (-y, -x)),
    ],
)
def test_star_diagonal_folds_land_on_the_other_half(pool, fold, mirror):
    """A diagonal fold is a mirror across that diagonal: every moved point lands on its image."""
    sh = pool["star8-mid"]
    ang = sh.fold_angles(fold)
    tf = sh.transforms(ang)
    flipped = set()
    for p in sh.plates:
        r, t = tf[p.name]
        if r[2, 2] < 0:
            flipped.add(p.name)
        for v in [*p.polygon, tuple(p.centroid)]:
            got = r @ np.array([*v, 0.0]) + t
            want = (*mirror(*v), 0.0) if r[2, 2] < 0 else (*v, 0.0)
            np.testing.assert_allclose(got, want, atol=1e-12)
    assert len(flipped) == 4


def test_half_folds_cannot_mix(pool):
    """The seam is what makes the cross a sheet: half of each fold at once tears it open."""
    sh = pool["corners8-mid"]
    half = math.pi / 2.0
    assert sh.seam_error({"c_ne": half}) < 1e-12
    assert sh.seam_error({"c_ne": half, "c_sw": half, "c_se": half}) > 0.01


def test_tree_without_seam_rejected(fold_shapes):
    with pytest.raises(ValueError, match="two parent hinges"):
        fold_shapes.FoldShape(
            name="bad",
            label="bad",
            plates=(
                fold_shapes.Plate("a", ((-L, -L), (0, -L), (0, L), (-L, L))),
                fold_shapes.Plate("b", ((0, -L), (L, -L), (L, L), (0, L))),
            ),
            hinges=(
                fold_shapes.Hinge("b", "a", (0, -L), (0, L)),
                fold_shapes.Hinge("b", "a", (0, -L), (0, 0)),
            ),
        )


def test_start_poses_are_never_the_target_and_stay_legal_at_any_angles(pool):
    """Every folded start (``init_fold_starts: other``), each part at its own random angle up to a
    full fold: seams closed, nothing below the table, and the target hinge never moves."""
    rng = np.random.default_rng(0)
    for sh in pool.values():
        target = set(sh.folds["half: right over left"][0])
        for name, parts in sh.start_poses().items():
            moved = {h for part in parts for h in part}
            assert not moved & target, (sh.name, name)
            for _ in range(20):
                ang = {}
                for part in parts:  # one angle per part
                    a = rng.uniform(0.0, math.pi)
                    ang.update({h: a for h in part})
                assert sh.seam_error(ang) < 1e-9, (sh.name, name)
                assert _footprint(sh, ang)[:, 2].min() > -1e-9, (sh.name, name)


def test_start_pose_counts(pool):
    """box2's only fold is the target; a corner folded on a quarter cannot ride a bottom-up fold
    (it would turn into the table), and fold-shape seams forbid mixing crossing lines."""
    counts = {n: len(sh.start_poses()) for n, sh in pool.items()}
    assert counts == {
        "box2-mid": 0, "box2diag4-mid": 3, "box2x8-mid": 8, "cross4-mid": 1,
        "corners8-mid": 19, "box4-mid": 3, "star8-mid": 3, "plate2": 0, "plate2_rect": 0,
    } | {n: 0 for n in VERT} | {n: 3 for n in FLAPS} | {n: 0 for n in FAMILY_SHAPES}  # FLAPS: left, right, both
    assert "half: bottom up + corner sw" not in pool["corners8-mid"].start_poses()


def test_designs_are_the_pool(fold_shapes):
    """One YAML per pool shape, named after its file; a group subfolder has one diagram for the folder."""
    paths = sorted(p for p in fold_shapes.DESIGN_DIR.rglob("*.yaml") if p.name != fold_shapes.FAMILY_FILE)
    assert {p.stem for p in paths} == set(fold_shapes.POOL)
    assert set(fold_shapes.POOL) == {
        "box2-mid", "box2diag4-mid", "box2x8-mid", "cross4-mid", "corners8-mid", "box4-mid", "star8-mid", "plate2", "plate2_rect",
    } | VERT | FLAPS | FAMILY_SHAPES
    for p in paths:
        if p.parent != fold_shapes.DESIGN_DIR / "legacy":  # a group folder: one diagram named after the folder
            p = p.parent / f"{p.parent.name}.yaml"
        assert p.with_suffix(".png").exists(), f"{p.name}: render its diagram (render_fold_designs.py)"


def test_hinge_material_factor(fold_shapes, pool):
    """Material -> hinge: crease length / centroid distance across the crease (size-free)."""
    f = lambda name, child: pool[name].hinge_material_factor(child)  # noqa: E731
    assert f("box2-mid", "right") == pytest.approx(2.0)
    assert [f("box4-mid", c) for c in ("s1", "s3", "s4")] == pytest.approx([4.0, 4.0, 4.0])
    assert [f("2vert_hinge-L20-R20", c) for c in ("s1", "s3", "s4")] == pytest.approx([4.0, 10.0, 4.0])
    assert f("2vert_hinge-L80-R80", "s3") == pytest.approx(2.5)
    small = fold_shapes.sized("2vert_hinge-L35-R65", 0.13, 0.001)
    assert small.hinge_material_factor("s3") == pytest.approx(f("2vert_hinge-L35-R65", "s3"))


# --- hinge_loads: what each hinge carries (domain_randomization.cloth.hinge_from_geometry)


def _fs():
    return load_module("isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py", "fold_shapes")


def test_hinge_loads_box2_is_the_half_sheet():
    """One crease, a 15 cm sheet: the right half (15 x 7.5 cm) about its edge. k1 at 1 kg/m^2 is the
    1.32e-3 N m/rad measured in experiments/dec23_hinge_bounce (S = 1 is where the sheet starts to open)."""
    side = 0.15
    load, = _fs().sized("box2_d0_a100", side, 0.001).hinge_loads().values()
    assert load.first_moment == pytest.approx(side * (side / 2) ** 2 / 2)       # area x centroid distance
    assert load.second_moment == pytest.approx(side * (side / 2) ** 3 / 3)
    assert 9.81 * load.first_moment / math.pi == pytest.approx(1.32e-3, rel=5e-3)
    assert load.second_moment == pytest.approx(2.11e-5, rel=5e-3)


def test_hinge_loads_scale_with_the_side():
    fs = _fs()
    small, big = (fs.sized("corner_flaps_d2_a100", s, 0.001).hinge_loads() for s in (0.10, 0.25))
    for child, load in small.items():
        assert big[child].first_moment == pytest.approx(load.first_moment * 2.5**3)
        assert big[child].second_moment == pytest.approx(load.second_moment * 2.5**4)


def test_hinge_loads_split_crease_shares_by_length():
    """split: the pieces of the centre crease one right-hand plate has share that plate's load by their
    length, and all pieces together carry the whole right half."""
    side = 0.15
    sh = _fs().sized("split_d3_a100", side, 0.001)
    loads = sh.hinge_loads()
    crease = [h for h in sh.hinges if abs(h.a[0]) < 1e-9 and abs(h.b[0]) < 1e-9]
    assert sum(loads[h.child].first_moment for h in crease) == pytest.approx(side * (side / 2) ** 2 / 2)
    by_plate = {}
    for h in crease:
        right_plate = h.child if sh.plate(h.child).centroid[0] > 0 else h.parent
        by_plate.setdefault(right_plate, []).append((abs(h.b[1] - h.a[1]), loads[h.child].first_moment))
    assert any(len(v) > 1 for v in by_plate.values())
    for pieces in by_plate.values():
        per_length = [first_moment / length for length, first_moment in pieces]
        assert per_length == pytest.approx([per_length[0]] * len(per_length))


def test_hinge_loads_inner_hinge_carries_what_is_beyond_it():
    """strips: a hinge that is not on the centre crease carries its child and every strip after it."""
    sh = _fs().sized("strips_d1_a100", 0.15, 0.001)
    loads = sh.hinge_loads()
    assert set(loads) == {h.child for h in sh.hinges}
    assert all(load.first_moment > 0 and load.second_moment > 0 for load in loads.values())
    has_child = {h.parent for h in sh.hinges}
    outer = next(h for h in sh.hinges if h.child not in has_child and h.a[0] * sh.plate(h.child).centroid[0] > 0)
    outer_strip = sh.plate(outer.child)
    assert loads[outer.child].first_moment == pytest.approx(outer_strip.area * abs(outer_strip.centroid[0] - outer.a[0]))
