"""``PlatePool`` reads each env's ACTIVE shape as the sheet's grid, places it, and parks the others.

Against fakes that speak the REAL backend's API (Isaac Lab 2.3 on PhysX: wxyz quaternions on reads
and writes, ``env_ids`` as given) with body poses computed from ``fold_shapes``' own kinematics -- so a
wrong grid map, a wrong shape selection or a wrong park write shows up as a wrong cloud, not as a
passing test against a fake that agrees with the pool. Recorded root poses are kept as xyzw.
"""

from __future__ import annotations

import math

import pytest
from isaacsimenvs.conftest import load_module  # noqa: E402

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

RES = 7
fs = load_module("isaacsimenvs/tasks/cloth/mdp/geometry/fold_shapes.py", "fold_shapes")
SHAPES = [fs.POOL[n] for n in ("box2-mid", "box2diag4-mid", "box2x8-mid", "cross4-mid", "corners8-mid")]


@pytest.fixture(scope="module")
def pool_mod():
    return pytest.importorskip("isaacsimenvs.tasks.cloth.backends.rigid.pool")


def _rot_to_xyzw(r):
    """Rotation matrix -> (x, y, z, w)."""
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2.0
    if w > 1e-6:
        return [
            (r[2, 1] - r[1, 2]) / (4 * w),
            (r[0, 2] - r[2, 0]) / (4 * w),
            (r[1, 0] - r[0, 1]) / (4 * w),
            w,
        ]
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return q


class _Data:
    def __init__(self, pos, quat_xyzw):
        self.body_pos_w = pos
        self.body_quat_w = quat_xyzw
        self.body_lin_vel_w = torch.zeros_like(pos)
        self.body_ang_vel_w = torch.zeros_like(pos)


class _Art:
    """A stand-in articulation for one shape, posed by ``fold_shapes.transforms`` per env."""

    def __init__(self, shape, num_envs, angles_per_env=None, offset=(0.0, 0.0, 0.0), shuffle=False):
        names = ["slat_" + p.name for p in shape.plates]
        self.body_names = list(reversed(names)) if shuffle else names
        pos = torch.zeros((num_envs, len(names), 3))
        quat = torch.zeros((num_envs, len(names), 4))
        for e in range(num_envs):
            ang = (angles_per_env or {}).get(e)
            tf = shape.transforms(ang)
            for b, nm in enumerate(self.body_names):
                r, t = tf[nm[len("slat_") :]]
                pos[e, b] = torch.tensor(t, dtype=torch.float32) + torch.tensor(offset)
                x, y, z, w = _rot_to_xyzw(r)
                quat[e, b] = torch.tensor([w, x, y, z], dtype=torch.float32)  # PhysX reports wxyz
        self.data = _Data(pos, quat)
        self.num_joints = len(shape.hinges)
        self.pose_writes = []
        self.vel_writes = []
        self.joint_writes = []

    def write_root_pose_to_sim(self, root_pose, env_ids=None):
        xyzw = torch.cat((root_pose[:, :3], root_pose[:, 4:7], root_pose[:, 3:4]), dim=-1)
        self.pose_writes.append((xyzw, env_ids.clone()))

    def write_root_velocity_to_sim(self, vel, env_ids=None):
        self.vel_writes.append((vel.clone(), env_ids))

    def write_joint_state_to_sim(self, pos, vel, env_ids=None):
        self.joint_writes.append((pos.clone(), env_ids))


def _origins(n):
    return torch.tensor([[10.0 * e, 0.0, 0.0] for e in range(n)])


def _park(num_shapes):
    return torch.tensor([[0.0, 3.0 + 0.3 * s, 2.0] for s in range(num_shapes)])


def _make(mod, arts, n, *, carried=None, xy_scale=None, centre_offset=None, origins=None):
    return mod.PlatePool(
        arts,
        mappings=[fs.grid_plate_map(sh, RES) for sh in SHAPES],
        body_prefix="slat_",
        num_envs=n,
        device=torch.device("cpu"),
        xy_scale=xy_scale,
        park_local=_park(len(arts)),
        centre_offset=centre_offset,
        spawn_z=0.6,
        env_origins=_origins(n) if origins is None else origins,
        carried=carried,
    )


def _pool(mod, num_envs, *, angles=None, offsets=None, shuffle=False):
    arts = [
        _Art(sh, num_envs, (angles or {}).get(s), (offsets or {}).get(s, (0, 0, 0)), shuffle)
        for s, sh in enumerate(SHAPES)
    ]
    return arts, _make(mod, arts, num_envs)


def _grid():
    step = 0.1 / (RES - 1)
    return torch.tensor(
        [[i * step - 0.05, j * step - 0.05, 0.0] for i in range(RES) for j in range(RES)]
    )


def test_every_shape_reproduces_the_flat_sheet(pool_mod):
    _arts, pool = _pool(pool_mod, len(SHAPES), shuffle=True)
    pool.active[:] = torch.arange(len(SHAPES))
    cloud = pool.positions()
    for s in range(len(SHAPES)):
        torch.testing.assert_close(cloud[s], _grid(), atol=1e-6, rtol=0)


def test_the_cloud_follows_each_envs_active_shape(pool_mod):
    """Shapes posed at different offsets: env e must read shape active[e]'s offset, no other."""
    n = len(SHAPES)
    offsets = {s: (0.0, 0.0, 0.1 * (s + 1)) for s in range(n)}
    _arts, pool = _pool(pool_mod, n, offsets=offsets)
    pool.active[:] = torch.tensor([(e + 2) % n for e in range(n)])
    z = pool.positions()[:, :, 2].mean(dim=1)
    for e in range(n):
        assert abs(float(z[e]) - 0.1 * ((e + 2) % n + 1)) < 1e-6


def test_a_half_folded_shape_reads_as_a_half_folded_sheet(pool_mod):
    """Every grid point of the moving half lands on its mirror image across x = 0."""
    n = len(SHAPES)
    angles = {s: {0: SHAPES[s].fold_angles(fs.HALF_FOLD)} for s in range(n)}
    _arts, pool = _pool(pool_mod, 1, angles=angles)
    rest = _grid()
    moving = rest[:, 0] > 1e-9
    for s in range(n):
        pool.active[:] = s
        cloud = pool.positions()[0]
        want = rest[moving].clone()
        want[:, 0] = -want[:, 0]
        torch.testing.assert_close(cloud[moving], want, atol=1e-6, rtol=0)
        torch.testing.assert_close(cloud[~moving], rest[~moving], atol=1e-6, rtol=0)


def test_outline_is_every_plate_vertex_where_its_plate_carries_it(pool_mod):
    """Half folded, each plate's polygon vertices read where that plate's own transform puts them,
    padded rows included, for the active shape of each env."""
    n = len(SHAPES)
    angles = {s: {e: SHAPES[s].fold_angles(fs.HALF_FOLD) for e in range(n)} for s in range(n)}
    arts = [_Art(sh, n, angles[s]) for s, sh in enumerate(SHAPES)]
    outlines = [fs.plate_outline_map(sh) for sh in SHAPES]
    width = max(len(o) for o in outlines)
    padded = [o + [o[0]] * (width - len(o)) for o in outlines]
    pool = pool_mod.PlatePool(
        arts, mappings=[fs.grid_plate_map(sh, RES) for sh in SHAPES], outline=padded, body_prefix="slat_",
        num_envs=n, device=torch.device("cpu"), park_local=_park(n), spawn_z=0.6, env_origins=_origins(n),
    )
    pool.active[:] = torch.arange(n)
    got = pool.outline_positions()
    for s, sh in enumerate(SHAPES):
        tf = sh.transforms(sh.fold_angles(fs.HALF_FOLD))
        want = []
        for plate, (x, y, z) in padded[s]:
            r, t = tf[plate]
            want.append(np.asarray(r) @ np.array([x, y, z]) + np.asarray(t))
        want = torch.tensor(np.array(want), dtype=torch.float32)
        torch.testing.assert_close(got[s], want, atol=1e-6, rtol=0)


def test_reset_places_the_active_shape_and_parks_the_rest(pool_mod):
    n = 4
    arts, pool = _pool(pool_mod, n)
    origins, park = _origins(n), _park(len(arts))
    ids = torch.arange(n)
    pool.select(ids, torch.tensor([0, 2, 4, 2]))
    want_yaw = 0.7
    req = origins + torch.tensor([0.01, -0.02, 0.9])
    pool.place(ids, req[:, :2], torch.full((n,), want_yaw))
    for s, art in enumerate(arts):
        pose, env_ids = art.pose_writes[-1]
        assert env_ids.tolist() == ids.tolist()
        for e in range(n):
            if int(pool.active[e]) == s:
                assert torch.allclose(pose[e, :2], req[e, :2])
                assert abs(float(pose[e, 2]) - 0.6) < 1e-6
                # xyzw yaw quaternion about +z
                assert abs(float(pose[e, 6]) - math.cos(0.5 * want_yaw)) < 1e-6
                assert abs(float(pose[e, 5]) - math.sin(0.5 * want_yaw)) < 1e-6
            else:
                assert torch.allclose(pose[e, :3], origins[e] + park[s])
                assert torch.allclose(pose[e, 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]))
        # every shape of every reset env is flattened and stopped
        assert art.joint_writes[-1][0].abs().max() == 0.0


def test_park_writes_only_parked_envs(pool_mod):
    n = 5
    arts, pool = _pool(pool_mod, n)
    origins, park = _origins(n), _park(len(arts))
    pool.select(torch.arange(n), torch.tensor([1, 1, 3, 0, 1]))
    for a in arts:
        a.pose_writes.clear()
    pool.park()
    for s, art in enumerate(arts):
        parked = [e for e, a in enumerate([1, 1, 3, 0, 1]) if a != s]
        assert len(art.pose_writes) == 1
        pose, env_ids = art.pose_writes[0]
        assert env_ids.tolist() == parked
        assert torch.allclose(pose[:, :3], origins[parked] + park[s])


def test_start_angles_land_on_the_active_shape_only(pool_mod):
    n = 4
    arts, pool = _pool(pool_mod, n)
    origins = _origins(n)
    ids = torch.arange(n)
    pool.select(ids, torch.tensor([1, 1, 4, 0]))
    q1 = torch.full((2, arts[1].num_joints), 0.5)
    pool.set_start_joints(1, torch.tensor([0, 1]), q1)
    # Env 2 also gets start angles for shape 1 -- it is not its active shape, so they must not land.
    pool.set_start_joints(1, torch.tensor([2]), torch.full((1, arts[1].num_joints), 0.9))
    pool.place(ids, origins[:, :2], torch.zeros(n))
    pos, env_ids = arts[1].joint_writes[-1]
    assert env_ids is None or env_ids.tolist() == ids.tolist()
    assert torch.allclose(pos[:2], q1) and pos[2:].abs().max() == 0.0
    for s in (0, 2, 3, 4):
        assert arts[s].joint_writes[-1][0].abs().max() == 0.0
    # Back to flat once cleared.
    pool.set_start_joints(1, ids, torch.zeros((n, arts[1].num_joints)))
    pool.place(ids, origins[:, :2], torch.zeros(n))
    assert arts[1].joint_writes[-1][0].abs().max() == 0.0


def test_start_folds_turn_up_and_keep_the_seams_closed():
    for sh in SHAPES:
        folds = sh.start_folds()
        assert fs.HALF_FOLD in folds
        for name, dirs in folds.items():
            assert all(d == 1.0 for d in dirs.values()), (sh.name, name)
            for deg in (15.0, 120.0):
                ang = {h.child: 0.0 for h in sh.hinges}
                ang.update({c: math.radians(deg) for c in dirs})
                assert sh.seam_error(ang) < 1e-9, (sh.name, name, deg)


class _View:
    def __init__(self, paths):
        self.prim_paths = paths


def _subset_pool(mod, n, carriers, angles=None):
    """One shape per env: shape ``s`` exists only in ``carriers[s]`` (global env ids), its instances
    in that (deliberately shuffled) order, posed with ``angles[env]`` when given."""
    arts = []
    for s, sh in enumerate(SHAPES):
        envs = carriers[s]
        art = _Art(sh, len(envs), {i: (angles or {}).get(e) for i, e in enumerate(envs)})
        art.root_physx_view = _View([f"/World/envs/env_{e}/FoldPool{s}/slat_x" for e in envs])
        arts.append(art)
    carried = torch.zeros((len(SHAPES), n), dtype=torch.bool)
    for s, envs in enumerate(carriers):
        carried[s, envs] = True
    return arts, _make(mod, arts, n, carried=carried)


def test_one_shape_per_env_reads_each_envs_own_instance(pool_mod):
    n = 10
    shape_of = [e % 5 for e in range(n)]
    carriers = [[e for e in reversed(range(n)) if shape_of[e] == s] for s in range(5)]
    # Env e folded by a distinct amount, so a row mix-up shows as the wrong fold.
    angles = {}
    for e in range(n):
        sh = SHAPES[shape_of[e]]
        angles[e] = {h.child: 0.0 for h in sh.hinges}
        angles[e][next(iter(sh.folds[fs.HALF_FOLD][0]))] = 0.1 * (e + 1)
    arts, pool = _subset_pool(pool_mod, n, carriers, angles)
    pool.select(torch.arange(n), torch.tensor(shape_of))
    got = pool.positions()
    full_arts, full_pool = _pool(pool_mod, n, angles={s: angles for s in range(5)})
    full_pool.active[:] = torch.tensor(shape_of)
    want = full_pool.positions()
    assert torch.allclose(got, want, atol=1e-6)


def test_one_shape_per_env_writes_land_on_local_rows_only(pool_mod):
    n = 10
    shape_of = [e % 5 for e in range(n)]
    carriers = [[e for e in reversed(range(n)) if shape_of[e] == s] for s in range(5)]
    arts, pool = _subset_pool(pool_mod, n, carriers)
    origins = _origins(n)
    pool.select(torch.arange(n), torch.tensor(shape_of))
    with pytest.raises(ValueError):
        pool.select(torch.tensor([0]), torch.tensor([1]))  # env 0 carries shape 0 only
    ids = torch.tensor([2, 7, 3])
    q = torch.full((1, arts[2].num_joints), 0.4)
    pool.set_start_joints(2, torch.tensor([2]), q)
    req = origins[ids]
    for a in arts:
        a.pose_writes.clear()
        a.joint_writes.clear()
    pool.place(ids, req[:, :2], torch.zeros(3))
    # env 2 and env 7 run shape 2 (instances in reversed env order: 7 -> 0, 2 -> 1); env 3 runs shape 3.
    pose, local = arts[2].pose_writes[-1]
    assert sorted(local.tolist()) == [0, 1] and local.tolist() == [1, 0]
    assert torch.allclose(pose[:, :2], req[:2, :2])
    # Rows in request order, addressed by instance: env 2 = instance 1 (start angles), env 7 =
    # instance 0 (flat).
    pos, local = arts[2].joint_writes[-1]
    assert local.tolist() == [1, 0]
    assert torch.allclose(pos[0], q[0]) and pos[1].abs().max() == 0.0
    assert arts[3].pose_writes[-1][1].tolist() == [1]  # shape 3 instances: env 8, env 3
    for s in (0, 1, 4):
        assert not arts[s].pose_writes and not arts[s].joint_writes
    # Nothing is ever parked.
    for a in arts:
        a.pose_writes.clear()
    pool.park()
    assert all(not a.pose_writes for a in arts)


def test_a_subset_articulation_must_match_its_carriers(pool_mod):
    n = 10
    carriers = [[e for e in range(n) if e % 5 == s] for s in range(5)]
    arts = []
    for s, sh in enumerate(SHAPES):
        envs = carriers[s]
        art = _Art(sh, len(envs))
        art.root_physx_view = _View([f"/World/envs/env_{e}/FoldPool{s}/slat_x" for e in envs])
        arts.append(art)
    arts[1].root_physx_view = _View([f"/World/envs/env_{e}/FoldPool1/x" for e in (1, 6, 7)][:2] + ["/World/envs/env_7/FoldPool1/x"])
    carried = torch.zeros((len(SHAPES), n), dtype=torch.bool)
    for s, envs in enumerate(carriers):
        carried[s, envs] = True
    with pytest.raises(RuntimeError):
        _make(pool_mod, arts, n, carried=carried).positions()


def test_per_env_size_scales_the_grid_and_reset_shifts_the_centre(pool_mod):
    """Env e reads a sheet ``xy_scale[e]`` times the base grid, and resets at origin + offset."""
    n = 3
    arts = [_Art(sh, n) for sh in SHAPES]
    scale = torch.tensor([1.0, 1.5, 2.0])
    offset = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.07, 0.0]])
    pool = _make(pool_mod, arts, n, xy_scale=scale, centre_offset=offset, origins=torch.zeros((n, 3)))
    pool.active[:] = torch.tensor([0, 3, 4])
    cloud = pool.positions()
    base = _grid()
    for e in range(n):
        want = base.clone()
        want[:, :2] *= float(scale[e])
        torch.testing.assert_close(cloud[e], want, atol=1e-6, rtol=0)
    pool.select(torch.arange(n), torch.tensor([0, 3, 4]))
    pool.place(torch.arange(n), torch.zeros((n, 2)), torch.zeros(n))
    for e, s in enumerate([0, 3, 4]):
        pose, _ = arts[s].pose_writes[-1]
        torch.testing.assert_close(pose[e, :2], offset[e, :2])


def test_one_shape_per_env_gathered_reads_match_the_per_shape_reads(pool_mod):
    """With one shape per env the pool gathers every articulation once per read; positions and
    velocities (random spins) must equal the per-shape reads, and a reset visits only the shapes its
    envs carry."""
    n = 10
    shape_of = [e % 5 for e in range(n)]
    carriers = [[e for e in reversed(range(n)) if shape_of[e] == s] for s in range(5)]
    arts, pool = _subset_pool(pool_mod, n, carriers)
    g = torch.Generator().manual_seed(0)
    for a in arts:
        a.data.body_lin_vel_w = torch.randn(a.data.body_pos_w.shape, generator=g)
        a.data.body_ang_vel_w = torch.randn(a.data.body_pos_w.shape, generator=g)
    pool.select(torch.arange(n), torch.tensor(shape_of))
    assert pool._one_hot
    assert torch.allclose(pool.positions(), pool._positions_ref(), atol=1e-6)
    assert torch.allclose(pool.velocities(), pool._velocities_ref(), atol=1e-5)
    assert pool.shapes_in(torch.tensor([2, 7, 3])) == [2, 3]
    _arts, full = _pool(pool_mod, n)
    assert full.shapes_in(torch.tensor([2])) == [0, 1, 2, 3, 4]


class _PhysxView:
    """A stand-in PhysX articulation view over articulations of different sizes: rows in its own
    (shuffled) order, links / dofs padded to the widest with garbage, setters that take the view's
    full buffer and apply the rows named by ``indices`` -- the tensor API's contract."""

    def __init__(self, paths, max_links, max_dofs):
        self.prim_paths = list(paths)
        self.count, self.max_links, self.max_dofs = len(paths), max_links, max_dofs
        self._backend = object()
        g = torch.Generator().manual_seed(1)
        self.link_transforms = torch.randn((self.count, max_links, 7), generator=g)
        self.dof_pos = torch.randn((self.count, max_dofs), generator=g)
        self.dof_vel = torch.ones((self.count, max_dofs))
        self.dof_target = torch.full((self.count, max_dofs), 9.0)
        self.root = torch.zeros((self.count, 7))
        self.root_vel = torch.ones((self.count, 6))

    def get_link_transforms(self):
        return self.link_transforms

    def get_dof_positions(self):
        return self.dof_pos

    def _set(self, name, data, indices):
        assert data.shape == getattr(self, name).shape and indices.dtype == torch.int32
        getattr(self, name)[indices.long()] = data[indices.long()]

    def set_dof_position_targets(self, data, indices):
        self._set("dof_target", data, indices)

    def set_dof_positions(self, data, indices):
        self._set("dof_pos", data, indices)

    def set_dof_velocities(self, data, indices):
        self._set("dof_vel", data, indices)

    def set_root_transforms(self, data, indices):
        self._set("root", data, indices)

    def set_root_velocities(self, data, indices):
        self._set("root_vel", data, indices)


def test_merged_view_maps_envs_to_its_own_rows_and_masks_the_padding(pool_mod):
    """One view over the whole pool: reads come back in env order with the padding zeroed, a write for
    some envs lands on exactly their rows, root poses go in as xyzw."""
    n = 6
    shape_of = [0, 3, 0, 3, 0, 3]                              # box2-mid (1 hinge) and cross4-mid
    order = [4, 1, 5, 0, 3, 2]                                 # the view's rows, as env ids
    joints = {s: len(SHAPES[s].hinges) for s in (0, 3)}
    max_dofs, max_links = max(joints.values()), max(len(SHAPES[s].plates) for s in (0, 3))
    view = _PhysxView([f"/World/envs/env_{e}/FoldPool{shape_of[e]}/slat_root" for e in order], max_links, max_dofs)

    class _SimView:
        def create_articulation_view(self, paths):
            assert sorted(paths) == sorted(view.prim_paths)
            return view

        def update_articulations_kinematic(self):
            pass

    sim_view = _SimView()
    arts, members = [], []
    for s in (0, 3):
        envs = [e for e in range(n) if shape_of[e] == s]
        art = type("A", (), {})()
        art._physics_sim_view = sim_view
        art.root_physx_view = _View([f"/World/envs/env_{e}/FoldPool{s}/slat_root" for e in envs])
        art.num_joints, art.body_names = joints[s], ["slat_" + p.name for p in SHAPES[s].plates]
        arts.append(art)
        members.append(torch.tensor(envs))
    mv = pool_mod.MergedView(arts, members, n, "cpu")

    row_of = {e: r for r, e in enumerate(order)}
    q = mv.dof_positions()
    for e in range(n):
        j = joints[shape_of[e]]
        torch.testing.assert_close(q[e, :j], view.dof_pos[row_of[e], :j])
        assert float(q[e, j:].abs().sum()) == 0.0              # the garbage past its own hinges
        torch.testing.assert_close(mv.link_transforms()[e], view.link_transforms[row_of[e]])
    assert mv.link_mask.sum(dim=1).tolist() == [len(SHAPES[s].plates) for s in shape_of]

    ids = torch.tensor([5, 0])
    mv.set_dof_position_targets(torch.tensor([[0.5] * max_dofs, [0.25] * max_dofs]), ids)
    for e in range(n):
        want = {5: 0.5, 0: 0.25}.get(e, 9.0)
        assert view.dof_target[row_of[e]].tolist() == [want] * max_dofs
    mv.set_dof_position_targets(torch.arange(n, dtype=torch.float32).unsqueeze(1).expand(n, max_dofs))
    assert view.dof_target[:, 0].tolist() == [float(e) for e in order]

    pose = torch.tensor([[1.0, 2.0, 3.0, 0.9, 0.1, 0.2, 0.3]])   # wxyz
    mv.set_root_pose(pose, torch.tensor([3]))
    assert view.root[row_of[3]].tolist() == pytest.approx([1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9])
    assert float(view.root_vel[row_of[3]].abs().sum()) == 0.0 and float(view.root_vel.sum()) == 6.0 * (n - 1)
    mv.set_dof_state(torch.full((1, max_dofs), 0.7), torch.tensor([3]))
    assert view.dof_pos[row_of[3]].tolist() == pytest.approx([0.7] * max_dofs)
    assert float(view.dof_vel[row_of[3]].abs().sum()) == 0.0 and float(view.dof_vel.sum()) == max_dofs * (n - 1)
