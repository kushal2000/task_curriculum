"""The plates' physics draw (``backends/rigid/randomization.py``) on a fake PhysX that, like the real
one, applies only the rows named by the indices.

The draw keeps its own copy of what PhysX holds. It must stay equal to PhysX, and nothing may be read
back from PhysX at a reset (slow, see the comment in ``PlateRandomization.__init__``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

SHAPE_NAMES = ("box2_d0_a100", "corner_flaps_d2_a100")
NUM_ENVS = 12
PROPERTIES = ("masses", "inertias", "rest_offsets", "contact_offsets")


class FakeView:
    """``get_<property>`` / ``set_<property>`` of a PhysX articulation view; ``num_reads`` counts the gets."""

    def __init__(self, num_instances: int, num_plates: int) -> None:
        self.held = {
            "masses": torch.full((num_instances, num_plates), 0.02),
            "inertias": torch.full((num_instances, num_plates, 9), 1e-5),
            "rest_offsets": torch.full((num_instances, num_plates), 0.001),
            "contact_offsets": torch.full((num_instances, num_plates), 0.003),
        }
        self.num_reads = 0
        for name in PROPERTIES:
            setattr(self, f"get_{name}", lambda name=name: self._get(name))
            setattr(self, f"set_{name}", lambda values, rows, name=name: self._set(name, values, rows))

    def _get(self, name):
        self.num_reads += 1
        return self.held[name].clone()

    def _set(self, name, values, rows):
        self.held[name][rows.long()] = values[rows.long()]
        assert (self.held["rest_offsets"] < self.held["contact_offsets"]).all(), "PhysX refuses rest >= contact"


class FakeArticulation:
    def __init__(self, shape, num_instances: int) -> None:
        from isaacsimenvs.tasks.cloth.backends.rigid.assets import JOINT_PREFIX

        hinged = list(shape.hinge_loads())
        self.joint_names = [JOINT_PREFIX + plate for plate in hinged]
        self.root_physx_view = FakeView(num_instances, len(hinged) + 1)
        self.hinges = {k: torch.zeros(num_instances, len(hinged)) for k in ("stiffness", "damping", "armature")}

    def _write(self, name, values, env_ids):
        self.hinges[name][env_ids] = values

    def write_joint_stiffness_to_sim(self, values, env_ids):
        self._write("stiffness", values, env_ids)

    def write_joint_damping_to_sim(self, values, env_ids):
        self._write("damping", values, env_ids)

    def write_joint_armature_to_sim(self, values, env_ids):
        self._write("armature", values, env_ids)


def make_backend(contact_offset_follows_rest: bool = True, **cloth_dr):
    """Even envs carry the first shape, odd envs the second."""
    pytest.importorskip("isaacsimenvs.tasks.cloth.backends.rigid.randomization")
    from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes

    dr = dict(
        hinge_from_geometry=False, hinge_from_material=False, other_hinge_relative_to_centre=False,
        hinge_stiffness=(0.0, 0.0), hinge_stiffness_log=False, hinge_damping_scale=(1.0, 1.0),
        hinge_stiffness_ratio=(0.5, 1.5), hinge_damping_ratio=(1.5, 3.0),
        centre_hinge_stiffness_scale=(1.0, 1.0), centre_hinge_damping_scale=(1.0, 1.0),
        other_hinge_stiffness_scale=(1.0, 1.0), other_hinge_damping_scale=(1.0, 1.0),
        contact_margin_offset=(-0.0005, 0.0005), mass_scale=(0.5, 2.0),
    )
    dr.update(cloth_dr)
    shapes = [fold_shapes.POOL[name] for name in SHAPE_NAMES]
    arts = [FakeArticulation(shape, NUM_ENVS // 2) for shape in shapes]

    def pool_rows(k, ids):
        keep = ids % 2 == k
        return keep, ids[keep] // 2

    return SimpleNamespace(
        num_envs=NUM_ENVS, device="cpu", shapes=shapes, arts=arts, pool_rows=pool_rows,
        pool=SimpleNamespace(shapes_in=lambda ids: sorted(set((ids % 2).tolist()))),
        env_size=torch.linspace(0.10, 0.25, NUM_ENVS),
        cfg=SimpleNamespace(
            seed=0,
            domain_randomization=SimpleNamespace(cloth=SimpleNamespace(**dr)),
            rigid_cloth=SimpleNamespace(contact_margin=0.001, joint_damping=1e-4, density=1.0),
            physx_chain=SimpleNamespace(friction_model="priority", contact_offset_margin=0.002,
                                        contact_offset_follows_rest=contact_offset_follows_rest),
        ),
    )


def make_draw(backend):
    from isaacsimenvs.tasks.cloth.backends.rigid.randomization import PlateRandomization

    return PlateRandomization(backend)


RESETS = ([0, 1, 5], [4], [3, 7, 11], list(range(NUM_ENVS)), [2, 9])


@pytest.mark.parametrize("contact_offset_follows_rest", [True, False])
def test_the_kept_copies_stay_equal_to_physx_without_reading_back(contact_offset_follows_rest):
    torch.manual_seed(0)
    backend = make_backend(contact_offset_follows_rest)
    draw = make_draw(backend)
    views = [art.root_physx_view for art in backend.arts]
    reads_at_startup = [view.num_reads for view in views]
    for env_ids in RESETS:
        draw.draw(torch.tensor(env_ids))
        for k, view in enumerate(views):
            assert torch.equal(draw.rest_offsets_now[k], view.held["rest_offsets"])
            assert torch.equal(draw.contact_offsets_now[k], view.held["contact_offsets"])
            assert torch.equal(draw.mass_now[k], view.held["masses"])
            assert torch.equal(draw.inertia_now[k], view.held["inertias"])
    assert [view.num_reads for view in views] == reads_at_startup


def test_each_env_holds_its_own_draw_and_the_others_keep_theirs():
    torch.manual_seed(0)
    backend = make_backend()
    draw = make_draw(backend)
    before = {k: v.clone() for k, v in draw.sample.items()}
    reset = torch.tensor([0, 1, 5])
    draw.draw(reset)
    others = torch.ones(NUM_ENVS, dtype=torch.bool)
    others[reset] = False
    for name in ("contact_margin", "mass"):
        assert torch.equal(draw.sample[name][others], before[name][others])
        assert (draw.sample[name][reset] != before[name][reset]).all()
    for env in range(NUM_ENVS):
        held = backend.arts[env % 2].root_physx_view.held
        margin, mass_scale = draw.sample["contact_margin"][env], draw.sample["mass"][env]
        assert held["rest_offsets"][env // 2] == pytest.approx(float(margin))
        assert held["contact_offsets"][env // 2] == pytest.approx(float(margin) + 0.002)
        assert held["masses"][env // 2] == pytest.approx(0.02 * float(mass_scale))


def test_hinges_from_geometry_scale_with_size_and_density():
    """box2: one hinge that carries half the sheet, k = S x density x g x side^3 / 8 / pi, armature = density x side^4 / 24."""
    torch.manual_seed(0)
    backend = make_backend(hinge_from_geometry=True)
    draw = make_draw(backend)
    for env in range(0, NUM_ENVS, 2):                    # the envs with box2
        side = float(backend.env_size[env])
        density = 1.0 * float(draw.sample["mass"][env])
        hinge = {name: float(values[env // 2, 0]) for name, values in backend.arts[0].hinges.items()}
        stiffness = float(draw.sample["hinge_stiffness_ratio"][env]) * density * 9.81 * side**3 / 8 / math.pi
        armature = density * side**4 / 24
        damping = float(draw.sample["hinge_damping_ratio"][env]) * 2.0 * math.sqrt(stiffness * 2.0 * armature)
        assert hinge == pytest.approx(dict(stiffness=stiffness, damping=damping, armature=armature), rel=1e-4)
