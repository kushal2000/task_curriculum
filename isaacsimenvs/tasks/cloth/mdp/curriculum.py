"""A curriculum that steps through stages on the fold rate. Simulator-free.

Finished episodes are counted in windows of ``window_episodes`` (over all envs); at the end of each
window the stage advances by one if the share of them that ended on a fold reached ``advance_rate``.
It never goes back. Used by the in-place gate (``termination.gate_curriculum``) and the table-edge
allowance (``termination.off_table_curriculum``); each reads its own values for :attr:`stage`.
"""

from __future__ import annotations

import torch

__all__ = ["StagedCurriculum"]


class StagedCurriculum:
    """``num_stages`` stages (0: off), starting at ``start_stage`` -- a resumed run passes the stage it
    had reached."""

    def __init__(self, num_stages: int, start_stage: int, advance_rate: float, window_episodes: int):
        self.num_stages = int(num_stages)
        self.stage = min(int(start_stage), max(self.num_stages - 1, 0))
        self.advance_rate = float(advance_rate)
        self.window_episodes = int(window_episodes)
        self.last_rate = 0.0  # fold rate of the last full window
        self._episodes = 0
        self._folds = 0

    @property
    def on(self) -> bool:
        return self.num_stages > 0

    def count(self, done: torch.Tensor, fold: torch.Tensor) -> bool:
        """Count this step's finished episodes (``done``) and those that ended on a fold; ``True``
        when this step advanced the stage."""
        if not self.on:
            return False
        self._episodes += int(done.sum())
        self._folds += int((done & fold).sum())
        if self._episodes < self.window_episodes:
            return False
        self.last_rate = self._folds / self._episodes
        self._episodes = self._folds = 0
        if self.last_rate >= self.advance_rate and self.stage < self.num_stages - 1:
            self.stage += 1
            return True
        return False
