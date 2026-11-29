"""Smoke test: every cloth sysid scene builds from an eval world and returns finite metrics."""

import pytest

pytest.importorskip("newton")


@pytest.mark.parametrize("name", ["cantilever", "flap"])
def test_scene_runs(name):
    import warp as wp

    from isaacsimenvs.scripts.cloth_sysid.scenes import TESTS, ClothSpec, run_test

    wp.init()
    spec = ClothSpec.from_protocol("isaacsimenvs/tasks/cloth/config/eval/default.yaml")
    out = run_test(name, spec, seconds=0.3) if name in TESTS else None
    assert out["finite"]
