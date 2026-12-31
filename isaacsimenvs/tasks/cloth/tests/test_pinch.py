"""The pinch reward (``reward.pinch_rew``). Simulator-free."""

import copy

import pytest
import torch

from isaacsimenvs.tasks.cloth.tests.test_surface_success import N, _flat, _task, cfg  # noqa: F401

UP = torch.tensor([0.0, 0.0, 1.0])


def _forces(task, thumb, *fingers):
    """(N, 5, 3): the moving half's force on the thumb and on the first fingers that are not the thumb."""
    force = torch.zeros(N, 5, 3)
    force[:, task.thumb] = torch.as_tensor(thumb, dtype=torch.float32)
    others = [i for i in range(5) if i != task.thumb]
    for i, f in zip(others, fingers):
        force[:, i] = torch.as_tensor(f, dtype=torch.float32)
    return force


def _pinch_task(cfg, **reward):  # noqa: F811
    c = copy.deepcopy(cfg)
    c.reward.pinch_rew = 25.0
    for key, value in reward.items():
        setattr(c.reward, key, value)
    return _task(c, _flat())


def test_pinch_is_off_by_default(cfg):  # noqa: F811
    assert cfg.reward.pinch_rew == 0.0


@pytest.mark.parametrize("thumb, fingers, pinched", [
    (UP * 0.3, [-UP * 0.2, -UP * 0.2], True),                       # thumb on top, two fingers under
    (-UP * 0.3, [UP * 0.2, UP * 0.2], True),                        # thumb under, two fingers on top
    (UP * 0.3, [-UP * 0.2], False),                                 # one finger only
    (UP * 0.3, [-UP * 0.2, -UP * 0.05], False),                     # the second finger too light
    (UP * 0.05, [-UP * 0.2, -UP * 0.2], False),                     # the thumb too light
    (UP * 0.3, [UP * 0.2, UP * 0.2], False),                        # all on the same face
    (UP * 3.0, [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], False),          # thumb presses on top, fingers push the edge sideways
    (UP * 0.3, [[0.1, 0.0, -0.2], [-0.1, 0.0, -0.2]], True),        # a pinch with some friction in it
])
def test_pinched(cfg, thumb, fingers, pinched):  # noqa: F811
    task = _pinch_task(cfg)
    task.finger_force_vector = _forces(task, thumb, *fingers)
    assert task.pinched().tolist() == [pinched] * N


def test_pinch_pays_once_after_it_lasted(cfg):  # noqa: F811
    task = _pinch_task(cfg, pinch_steps=3)
    held = _forces(task, UP * 0.3, -UP * 0.2, -UP * 0.2)
    task.finger_force_vector = held
    assert [bool(task._first_pinch().any()) for _ in range(4)] == [False, False, True, False]
    task.finger_force_vector = torch.zeros_like(held)               # let go, pinch again: paid already
    task._first_pinch()
    task.finger_force_vector = held
    assert not any(bool(task._first_pinch().any()) for _ in range(5))
    task.reset(torch.arange(N))                                     # the next episode can earn it again
    assert sum(int(task._first_pinch().sum()) for _ in range(3)) == N


def test_pinch_must_be_unbroken(cfg):  # noqa: F811
    task = _pinch_task(cfg, pinch_steps=3)
    held = _forces(task, UP * 0.3, -UP * 0.2, -UP * 0.2)
    for force in (held, held, torch.zeros_like(held), held, held):
        task.finger_force_vector = force
        assert not bool(task._first_pinch().any())
    assert bool(task._first_pinch().all())


def test_pinch_needs_the_force_readout(cfg):  # noqa: F811
    task = _pinch_task(cfg)
    with pytest.raises(RuntimeError):
        task.pinched()


def test_pinch_hold_is_off_by_default(cfg):  # noqa: F811
    assert list(cfg.reward.pinch_hold_weights) == []
    assert _pinch_task(cfg)._pinch_hold_share() == 1.0


@pytest.mark.parametrize("thumb, fingers, angle_deg, share", [
    (UP * 0.3, [], 40.0, 1.0),                                      # the thumb alone
    (UP * 0.3, [-UP * 0.2], 40.0, 1.5),
    (UP * 0.3, [-UP * 0.2, -UP * 0.2], 40.0, 2.0),
    (UP * 0.3, [-UP * 0.2, -UP * 0.2, -UP * 0.2, -UP * 0.2], 40.0, 2.5),   # more fingers than entries: the last one
    (UP * 0.05, [-UP * 0.2, -UP * 0.2], 40.0, 1.0),                 # no thumb, no pinch
    (UP * 0.3, [UP * 0.2, UP * 0.2], 40.0, 1.0),                    # all on the same face
    (UP * 0.3, [-UP * 0.2, -UP * 0.2], 130.0, 1.0),                 # past pinch_hold_max_deg
])
def test_pinch_hold_share(cfg, thumb, fingers, angle_deg, share):  # noqa: F811
    task = _pinch_task(cfg, pinch_hold_weights=[1.0, 1.5, 2.0, 2.5])
    task.finger_force_vector = _forces(task, thumb, *fingers)
    task.crease_angle = torch.full((N,), angle_deg).deg2rad()
    assert task._pinch_hold_share().tolist() == pytest.approx([share] * N)
