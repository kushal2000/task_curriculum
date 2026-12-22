"""The fold angle of a one-hinge sheet, read from its points (the simulator's joint angle has no fixed sign)."""

import torch


def fold_angle_deg(env) -> torch.Tensor:
    """``(N,)`` how far the moving half has turned towards the 180 deg goal. A keypoint at radius r from the hinge is
    ``2 r cos(angle / 2)`` from its goal place, so ``cos(angle / 2)`` is the fold error over the flat sheet's."""
    fold_error = env._step_state[1].fold_error
    ratio = (fold_error / env.task.flat_fold_err).clamp(0.0, 1.0)
    return torch.rad2deg(2.0 * torch.acos(ratio))
