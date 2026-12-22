"""Which fingers fold the sheet: ``eval.py``'s ``fold_progress_fingers`` block (only with ``multi_finger`` on).

Every number is an average over the fold, not over time: each step is weighted by how much it advanced its
episode's best fold, either in fold error [m] or, for the table by angle, in crease angle [rad].
"""

from __future__ import annotations

import math

import torch

from isaacsimenvs.tasks.cloth.mdp.multi_finger import MOVING, STATIONARY

__all__ = ["FingerStats"]

#: The crease angle bins of ``by_angle`` [deg].
ANGLE_BINS_DEG = (0.0, 2.0, 5.0, 10.0, 30.0, 90.0, 181.0)


def _rounded(values: torch.Tensor, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


class FingerStats:
    @staticmethod
    def applies_to(env) -> bool:
        multi_finger = getattr(env.cfg, "multi_finger", None)
        return multi_finger is not None and multi_finger.on

    def __init__(self, env) -> None:
        """``env``: the unwrapped ``ClothEnv`` (rigid backend)."""
        self.env = env
        n, device = env.num_envs, env.device
        self.fingers = list(env.backend.robot_spec.fingertip_link_names)
        n_fingers, n_bins = len(self.fingers), len(ANGLE_BINS_DEG) - 1
        # Weighted by the fold error's drop [m].
        self.progress_by_count = torch.zeros(n_fingers + 1, device=device)
        self.pressing = torch.zeros(n_fingers, 2, device=device)
        self.force = torch.zeros(n_fingers, 2, device=device)
        # Weighted by the crease angle's gain [rad], per angle bin.
        self.bin_edges = torch.tensor(ANGLE_BINS_DEG[1:-1], device=device).deg2rad()
        self.angle_gain = torch.zeros(n_bins, device=device)
        self.by_angle = {
            name: torch.zeros(n_bins, n_fingers, device=device)
            for name in ("force_moving", "force_moving_z", "force_stationary", "pressing_moving")
        }
        self.best_angle = torch.zeros(n, device=device)     # this episode's
        self.peak_angle = torch.zeros(n, device=device)     # the scored episode's

    def update(self, scoring: torch.Tensor, fold_error_drop: torch.Tensor) -> None:
        """One step. ``scoring``: (N,) bool, the env is on its scored episode; ``fold_error_drop``: (N,) [m]
        how far this step took the fold error below the episode's best (0 where not scored)."""
        backend = self.env.backend
        force = backend.finger_contact_force()
        pressing = (force >= float(self.env.cfg.multi_finger.contact_force)).float()

        weight = fold_error_drop[:, None, None]
        count = self.env.task.finger_count.fingers_on_sheet
        self.progress_by_count.index_add_(0, count, fold_error_drop)
        self.pressing += (pressing * weight).sum(dim=0)
        self.force += (force * weight).sum(dim=0)

        angle = backend.crease_angle(pieces="leading")
        gain = torch.where(scoring, (angle - self.best_angle).clamp(min=0.0), 0.0)
        self.peak_angle = torch.where(scoring, torch.maximum(self.peak_angle, angle), self.peak_angle)
        # An env that just reset (its angle fell back to flat) starts again from there.
        self.best_angle = torch.where(angle < 0.5 * self.best_angle, angle, torch.maximum(self.best_angle, angle))
        angle_bin = torch.bucketize(angle, self.bin_edges)
        self.angle_gain.index_add_(0, angle_bin, gain)
        for name, value in (
            ("force_moving", force[..., MOVING]),
            ("force_moving_z", backend.penetration.finger_force_z),
            ("force_stationary", force[..., STATIONARY]),
            ("pressing_moving", pressing[..., MOVING]),
        ):
            self.by_angle[name].index_add_(0, angle_bin, value * gain[:, None])

    def result(self) -> dict:
        progress = self.progress_by_count.sum().clamp(min=1e-9)
        return {
            # The share of all fold progress made with n fingers counted (``mdp/multi_finger.py``) ...
            "share_by_count": _rounded(self.progress_by_count / progress, 4),
            # ... and with each finger pressing on the moving / the stationary half.
            "fingers": self.fingers,
            "share_pressing_moving": _rounded(self.pressing[:, MOVING] / progress, 4),
            "share_pressing_stationary": _rounded(self.pressing[:, STATIONARY] / progress, 4),
            # Each finger's contact force [N] on the two halves.
            "force_moving": _rounded(self.force[:, MOVING] / progress, 3),
            "force_stationary": _rounded(self.force[:, STATIONARY] / progress, 3),
            # The widest crease angle of each env's scored episode.
            "peak_hinge_deg": [round(math.degrees(float(v)), 1) for v in self.peak_angle],
            "by_angle": [
                {
                    "deg": [ANGLE_BINS_DEG[k], ANGLE_BINS_DEG[k + 1]],
                    **{name: _rounded(total[k] / self.angle_gain[k].clamp(min=1e-9), 3) for name, total in self.by_angle.items()},
                }
                for k in range(len(ANGLE_BINS_DEG) - 1)
            ],
        }
