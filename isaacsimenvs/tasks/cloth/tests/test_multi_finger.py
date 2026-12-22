"""``mdp/multi_finger.py``: the finger count and its two uses."""

from types import SimpleNamespace

import pytest
import torch

from isaacsimenvs.tasks.cloth.mdp.multi_finger import MOVING, STATIONARY, FingerCount

INDEX, MIDDLE, RING, PINKY, THUMB = range(5)


def _count(force: torch.Tensor | None, *, on=True, progress_weights=(), hold_fingers=0) -> FingerCount:
    cfg = SimpleNamespace(on=on, contact_force=0.1, progress_weights=list(progress_weights), hold_fingers=hold_fingers)
    count = FingerCount(cfg, thumb=THUMB, num_envs=4, device="cpu")
    count.update(force)
    return count


@pytest.fixture
def force() -> torch.Tensor:
    f = torch.zeros(4, 5, 2)
    f[0, [INDEX, MIDDLE], MOVING] = f[0, THUMB, STATIONARY] = 0.5        # the thumb holds the stationary half: 3
    f[1, [INDEX, MIDDLE, RING, PINKY], STATIONARY] = 0.5                 # the other fingers do not count there: 0
    f[2, [INDEX, THUMB], MOVING] = f[2, THUMB, STATIONARY] = 0.5         # the thumb on both halves counts once: 2
    f[3, [INDEX, MIDDLE, RING], MOVING] = 0.05                           # below contact_force: 0
    return f


def test_count(force):
    assert _count(force).fingers_on_sheet.tolist() == [3, 0, 2, 0]


def test_progress_share_and_hold(force):
    count = _count(force, progress_weights=[0.0, 0.05, 0.5], hold_fingers=3)
    assert count.progress_share().tolist() == [0.5, 0.0, 0.5, 0.0]       # 3 fingers: past the list, its last entry
    assert count.enough_to_hold().tolist() == [True, False, False, False]


def test_off(force):
    count = _count(None, on=False)
    assert count.progress_share() == 1.0 and count.enough_to_hold().all()
    with pytest.raises(RuntimeError, match="contact force"):
        _count(None)
