"""Which way the fold carries the moving half: 0 / 1 / 2 / 3 = within 45 deg of 0 / 90 / 180 / 270 deg (env frame)."""
import math

import torch


def fold_direction(task, view) -> torch.Tensor:
    """(N,) from the sheet as it lies now, so ask while it is still flat."""
    moving, stationary = task.geometry.moving_idx, task.geometry.stationary_idx
    travel = view.points_w[:, stationary, :2].mean(dim=1) - view.points_w[:, moving, :2].mean(dim=1)
    angle = torch.nan_to_num(torch.atan2(travel[:, 1], travel[:, 0]))
    return torch.round(angle / (0.5 * math.pi)).long() % 4
