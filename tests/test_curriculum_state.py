"""The success-tolerance curriculum survives a checkpoint resume (play/utils/curriculum_state.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import load_module

cs = load_module("isaacsimenvs/tasks/play/utils/curriculum_state.py", "curriculum_state")


def _env(tol=0.075, frame=0, last=0, start=0.075, floor=0.01):
    return SimpleNamespace(
        cfg=SimpleNamespace(termination=SimpleNamespace(success_tolerance=start, target_success_tolerance=floor)),
        _current_success_tolerance=tol,
        _frame_counter=frame,
        _last_curriculum_update=last,
    )


def test_round_trip_restores_a_tightened_curriculum():
    trained = _env(tol=0.0213, frame=123_456, last=120_000)
    fresh = _env()
    cs.set_tolerance_curriculum_state(fresh, cs.get_tolerance_curriculum_state(trained))
    assert fresh._current_success_tolerance == pytest.approx(0.0213)
    assert fresh._frame_counter == 123_456
    assert fresh._last_curriculum_update == 120_000


def test_state_from_an_old_checkpoint_leaves_the_fresh_curriculum():
    fresh = _env()
    cs.set_tolerance_curriculum_state(fresh, None)
    assert fresh._current_success_tolerance == 0.075
    assert fresh._frame_counter == 0


def test_restored_tolerance_respects_this_runs_bounds():
    saved = cs.get_tolerance_curriculum_state(_env(tol=0.005, floor=0.001))
    fresh = _env(floor=0.01)
    cs.set_tolerance_curriculum_state(fresh, saved)
    assert fresh._current_success_tolerance == 0.01


def test_unknown_version_is_refused():
    saved = cs.get_tolerance_curriculum_state(_env())
    saved["version"] = 99
    with pytest.raises(ValueError):
        cs.set_tolerance_curriculum_state(_env(), saved)
