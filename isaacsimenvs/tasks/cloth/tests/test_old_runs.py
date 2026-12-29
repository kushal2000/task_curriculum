"""``scripts/evaluation/training_run.py``: the run.json of older trainings, with settings removed or renamed since."""

import json

import pytest

from isaacsimenvs.scripts.evaluation.training_run import resolved_recipe, training_run


def _checkpoint(tmp_path, env, overrides=()):
    (tmp_path / "nn").mkdir()
    (tmp_path / "run.json").write_text(json.dumps({"experiment": "x", "env": env, "overrides": list(overrides)}))
    return tmp_path / "nn" / "last.pth"


def test_removed_and_renamed_settings(tmp_path):
    env = {"reset": {"fixed_sheet_curriculum": {"fixed_share": []}, "bank": {}}, "action": {"hand_speed_scale": 0.0},
           "termination": {"gate_curriculum": {"after_fixed_sheet": False, "advance_rate": 0.5}},
           "reward": {"approach_target": "outside_far_edge", "approach_outside_dist": 0.02}}
    overrides = ["env.reset.fixed_sheet_curriculum.fixed_share=[1.0]", "env.reward.approach_target=outside_far_edge", "env.reward.pinch_rew=25.0"]
    run = training_run(_checkpoint(tmp_path, env, overrides))
    assert run["overrides"] == ["env.reward.approach_target=pinch_start", "env.reward.pinch_rew=25.0"]
    assert resolved_recipe(run)["env"] == {
        "reset": {"bank": {}}, "action": {}, "termination": {"gate_curriculum": {"advance_rate": 0.5}},
        "reward": {"approach_target": "pinch_start", "pinch_start_dist": 0.02}}


def test_a_velocity_hand_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hand_speed_scale"):
        training_run(_checkpoint(tmp_path, {"action": {"hand_speed_scale": 18.0}}))
