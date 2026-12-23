"""FlipCheck: which symmetric copy of the object the cameras see, from colour, for one object.

The candidates are T_base_obj @ S for S in the vote set (Symmetry.vote_set, identity first). Depth cannot tell them
apart, only colour can. Each camera votes (Symmetry.vote) and the votes are summed over the cameras.

  at_registration(T, views)  the copy to start from: a candidate other than the current one wins when its net votes
                             reach reg_share (10%) of the pixels that tell the candidates apart.
  step(T, views)             every frame: a candidate other than the current one counts when its net votes reach
                             share (30%) of those pixels. The pose is switched only after frames (3) consecutive frames
                             for the same candidate, and step returns the new pose then (else None).
A view is (K, T_base_cam, rgb, depth m, robot_depth m or None) of one camera.
"""

from __future__ import annotations

import numpy as np

from deploy.perception.symmetry import Symmetry


class FlipCheck:
    def __init__(self, sym: Symmetry, share: float = 0.3, reg_share: float = 0.1, frames: int = 3) -> None:
        self.sym, self.share, self.reg_share, self.frames = sym, share, reg_share, frames
        self.count, self.cand = 0, 0
        self.last = None                   # (scores, n discriminating pixels) of the last vote, for logging

    def _vote(self, T_base: np.ndarray, views: list) -> tuple[np.ndarray, int]:
        s, nd = np.zeros(len(self.sym.vote_set)), 0
        for K, T_base_cam, rgb, depth, robot_depth in views:
            sc, n = self.sym.vote(np.linalg.inv(T_base_cam) @ T_base, K, rgb, depth, robot_depth)
            s, nd = s + np.asarray(sc), nd + n
        self.last = (s.astype(int).tolist(), nd)
        return s, nd

    def _winner(self, T_base: np.ndarray, views: list, share: float) -> int:
        """The candidate (index into the vote set) clearly preferred over the current pose, 0 if none."""
        if len(self.sym.vote_set) < 2:
            return 0
        s, nd = self._vote(T_base, views)
        j = int(np.argmax(s))
        return j if j and (s[j] - s[0]) / 2 >= share * nd else 0

    def at_registration(self, T_base: np.ndarray, views: list) -> np.ndarray:
        self.count, self.cand = 0, 0
        j = self._winner(T_base, views, self.reg_share)
        return T_base @ self.sym.vote_set[j] if j else T_base

    def step(self, T_base: np.ndarray, views: list) -> np.ndarray | None:
        j = self._winner(T_base, views, self.share)
        self.count = self.count + 1 if (j and j == self.cand) else int(bool(j))
        self.cand = j
        if self.count >= self.frames:
            self.count, self.cand = 0, 0
            return T_base @ self.sym.vote_set[j]
        return None

    def reset(self) -> None:
        self.count, self.cand = 0, 0
