"""``reward.approach_target: pinch_start``. Simulator-free."""

import copy
from types import SimpleNamespace

import torch

from isaacsimenvs.tasks.cloth.tests.test_surface_success import N, _flat, _task, cfg  # noqa: F401


def test_approach_target_beyond_the_far_edge(cfg):  # noqa: F811
    c = copy.deepcopy(cfg)
    c.reward.approach_target, c.reward.pinch_start_dist = "pinch_start", 0.02
    task = _task(c, _flat())
    # The table's body and the sheet on it as in the simulator: the sheet lies 0.25 m above ``table_z``
    # (``reset.table_object_z_offset``), so the target's height must come from the sheet, not from the table's body.
    task.table_z[:] = 0.38
    sheet_z = 0.38 + float(c.reset.table_object_z_offset) + 0.0055
    # The moving half's corners: crease-near at x = 0, crease-far at x = 0.1, the far edge lifted 3 cm.
    corners = torch.tensor([[0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [0.1, -0.1, 0.03], [0.1, 0.1, 0.03]]).repeat(N, 1, 1)
    corners[..., 2] += sheet_z
    view = SimpleNamespace(keypoints_w=corners + task.env_origins[:, None], object_pos_w=task.env_origins.clone())
    targets = task.approach_targets(view)
    assert targets.shape == (N, 5, 3)
    fingers = [i for i in range(5) if i != task.thumb]
    assert torch.allclose(targets[:, fingers], torch.tensor([0.12, 0.0, sheet_z]).expand(N, 4, 3), atol=1e-6)
    assert torch.allclose(targets[:, task.thumb], torch.tensor([0.1, 0.0, sheet_z + 0.03]).expand(N, 3), atol=1e-6)
    flat = corners.clone()                                           # lying flat: the target is at the far edge's own height
    flat[..., 2] = sheet_z
    view.keypoints_w = flat + task.env_origins[:, None]
    assert torch.allclose(task.approach_targets(view)[:, fingers, 2], torch.full((N, 4), sheet_z), atol=1e-6)
    task.approach_pinch_start, task.approach_far_edge = False, True    # the old targets: one for all
    assert task.approach_targets(view).shape == (N, 1, 3)
