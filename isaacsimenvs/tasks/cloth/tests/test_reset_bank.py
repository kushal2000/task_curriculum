"""Episodes that start from stored states (``reset.bank``): which states an env gets, and what the pinch reward and the
curricula make of such a start. Simulator-free."""

import copy

import pytest
import torch

from isaacsimenvs.tasks.cloth.mdp.reset_bank import HOME, START_FLAT, START_HOME, START_LIFTED, ResetBank
from isaacsimenvs.tasks.cloth.tests.test_pinch import UP, _forces, _pinch_task
from isaacsimenvs.tasks.cloth.tests.test_surface_success import N, _flat, _steps, _task, _view, cfg  # noqa: F401


def test_bank_is_off_by_default(cfg):  # noqa: F811
    bank = cfg.reset.bank
    assert bank.path is None and bank.flat_share is None and not bank.curricula_from_home_only


def test_no_pinch_reward_from_a_lifted_start(cfg):  # noqa: F811
    task = _pinch_task(cfg, pinch_steps=1)
    ids = torch.arange(N)
    task.reset(ids)
    kind = torch.full((N,), START_LIFTED)
    kind[0] = START_FLAT
    task.set_start_kind(ids, kind)
    task.finger_force_vector = _forces(task, UP * 0.3, -UP * 0.2, -UP * 0.2)
    assert task._first_pinch().tolist() == [True] + [False] * (N - 1)


def _gate_cfg(cfg):  # noqa: F811
    c = copy.deepcopy(cfg)
    gate = c.termination.gate_curriculum
    gate.max_in_place_dist, gate.slide_penalty_scale = [0.12, 0.02], [0.0, 1000.0]
    gate.advance_rate, gate.window_episodes, gate.start_stage = 0.5, N, 0
    return c


def test_curricula_count_the_starts_from_home_only(cfg):  # noqa: F811
    c = _gate_cfg(cfg)
    c.reset.bank.curricula_from_home_only = True
    task = _task(c, _flat())
    done = torch.ones(N, dtype=torch.bool)
    task.start_kind[:] = START_LIFTED
    task._advance_curricula(done, done)                              # every lifted start folds: not counted
    assert task.gate_curriculum.stage == 0
    task.start_kind[:] = START_HOME
    task._advance_curricula(done, ~done)                             # the starts from home do not fold
    assert task.gate_curriculum.stage == 0 and task.gate_curriculum.last_rate == 0.0
    task._advance_curricula(done, done)
    assert task.gate_curriculum.stage == 1

    c.reset.bank.curricula_from_home_only = False                    # as before: every episode counts
    task = _task(c, _flat())
    task.start_kind[:] = START_LIFTED
    task._advance_curricula(done, done)
    assert task.gate_curriculum.stage == 1


def _bank_file(tmp_path, shapes):
    """Two families (a flat and a lifted one) with 40 states each per shape, sizes 0.10 .. 0.25, one direction."""
    rows = 80 * len(shapes)
    family = torch.arange(rows) % 2
    bank = dict(
        joint_pos=torch.zeros(rows, 3), joint_targets=torch.zeros(rows, 3), sheet_root=torch.zeros(rows, 7),
        hinge_pos=torch.arange(rows, dtype=torch.float32)[:, None],          # a state's own row number
        family=family, direction=torch.zeros(rows, dtype=torch.long), size=torch.linspace(0.10, 0.25, 40).repeat_interleave(2).repeat(len(shapes)),
        families=[dict(name="index+middle|thumb| flat", group="pinch"), dict(name="index+middle|thumb| lifted", group="pinch")],
        shapes=shapes, shape_id=torch.arange(len(shapes)).repeat_interleave(80),
    )
    path = tmp_path / "bank.pt"
    torch.save(bank, path)
    return path


def _bank(cfg, path, env_shapes, **bank_cfg):  # noqa: F811
    c = copy.deepcopy(cfg.reset.bank)
    c.path, c.group_weights = str(path), {"pinch": 1.0}
    for key, value in bank_cfg.items():
        setattr(c, key, value)
    env_size = torch.full((len(env_shapes),), 0.15)
    return ResetBank(c, env_size, lambda name: torch.tensor([s == name for s in env_shapes]), "cpu")


def test_bank_states_come_from_the_envs_own_shape(cfg, tmp_path):  # noqa: F811
    env_shapes = ["a", "b"] * 200 + ["not in the bank"] * 10
    bank = _bank(cfg, _bank_file(tmp_path, ["a", "b"]), env_shapes)
    ids = torch.arange(len(env_shapes))
    states = bank.draw(ids)
    assert not bool((states.env_ids >= 400).any())                   # an env of another shape starts from home
    shape_of_state = (states.hinge_pos[:, 0] >= 80).long()           # rows 0-79 were made on "a", 80-159 on "b"
    assert shape_of_state.tolist() == (states.env_ids % 2).tolist()
    kind = bank.start_kind(ids)
    assert kind[400:].tolist() == [START_HOME] * 10
    is_flat = states.hinge_pos[:, 0].long() % 2 == 0
    assert kind[states.env_ids].tolist() == torch.where(is_flat, START_FLAT, START_LIFTED).tolist()


def test_bank_fixed_shares(cfg, tmp_path):  # noqa: F811
    path = _bank_file(tmp_path, ["a"])
    bank = _bank(cfg, path, ["a"] * 8, home_share=0.25, flat_share=0.25)
    bank.fold_rate[:] = torch.tensor([0.9, 0.0, 0.5])                # whatever the fold rates are
    assert torch.allclose(bank.shares(), torch.tensor([0.25, 0.25, 0.5]), atol=1e-6)
    bank = _bank(cfg, path, ["a"] * 8, home_share=0.25)              # as before: the flat family by its fold rate
    assert abs(float(bank.shares()[HOME]) - 0.25) < 1e-6 and abs(float(bank.shares()[1]) - 0.375) < 1e-6
    with pytest.raises(ValueError):
        _bank(cfg, path, ["a"] * 8, home_share=0.5, flat_share=0.5)


def test_group_without_a_family_gets_no_share(cfg, tmp_path):  # noqa: F811
    """A recipe's ``{pinch: 1.0}`` comes merged with the default ``lift: 0.5``; the bank holds no lift family."""
    weights = {"pinch": 1.0, "lift": 0.5}
    bank = _bank(cfg, _bank_file(tmp_path, ["a"]), ["a"] * 20000, home_share=0.25, flat_share=0.25, group_weights=weights)
    assert torch.allclose(bank.shares(), torch.tensor([0.25, 0.25, 0.5]), atol=1e-6)
    ids = torch.arange(20000)
    bank.draw(ids)
    drawn = torch.bincount(bank.start_kind(ids), minlength=3) / 20000
    assert torch.allclose(drawn, torch.tensor([0.25, 0.25, 0.5]), atol=0.02)


def test_drift_of_a_bank_start_counts_from_its_first_step(cfg):  # noqa: F811
    task = _task(cfg, _flat())
    task.set_start_kind(torch.arange(N), torch.tensor([START_HOME, START_FLAT, START_LIFTED]))
    task._update_drift(_view(_flat()), _steps(1))
    task._update_drift(_view(_flat() + torch.tensor([0.03, 0.04, 0.0])), _steps(2))
    expected = torch.tensor([0.0, 0.05, 0.05])                       # from home the sheet is still landing
    assert torch.allclose(task.drift, expected, atol=1e-6) and torch.allclose(task.slide_step, expected, atol=1e-6)
