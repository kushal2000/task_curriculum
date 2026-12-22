"""How many fingers are on the sheet, and what the count is used for (``multi_finger`` in the config).

One count per step, ``fingers_on_sheet``: the fingers pressing on the MOVING half with ``contact_force`` or
more, and the thumb also when it presses on the STATIONARY half (holding the sheet in place). It is used twice:

* ``progress_share``: the fold progress reward of a step is paid times ``progress_weights[count]``. The best
  fold so far still advances, so progress made with too few fingers is lost, not paid later;
* ``enough_to_hold``: a step counts towards the fold only with at least ``hold_fingers`` fingers.

The contact forces are the backend's (``ClothBackend.finger_contact_force``, rigid pool only).
"""

from __future__ import annotations

import torch

__all__ = ["MOVING", "STATIONARY", "FingerCount"]

#: The last axis of the backend's finger forces ``(N, 5, 2)``: which half of the sheet the finger presses on.
MOVING, STATIONARY = 0, 1


class FingerCount:
    def __init__(self, cfg, *, thumb: int, num_envs: int, device) -> None:
        """``cfg``: ``MultiFingerCfg``; ``thumb``: the thumb's index among the fingertips."""
        self.cfg = cfg
        self.thumb = thumb
        self.fingers_on_sheet = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.progress_weights = torch.tensor([float(w) for w in cfg.progress_weights], device=device)

    def update(self, finger_force: torch.Tensor | None) -> None:
        """Count this step's fingers from ``finger_force`` (N, 5, 2) [N]; does nothing when multi_finger is off."""
        if not self.cfg.on:
            return
        if finger_force is None:
            raise RuntimeError("multi_finger: the backend measures no finger contact force")
        pressing = finger_force >= float(self.cfg.contact_force)
        counted = pressing[..., MOVING].clone()
        counted[:, self.thumb] |= pressing[:, self.thumb, STATIONARY]
        self.fingers_on_sheet = counted.sum(dim=-1)

    def progress_share(self) -> torch.Tensor | float:
        """``(N,)`` the share of this step's fold progress that is paid (1 without ``progress_weights``)."""
        if self.progress_weights.numel() == 0:
            return 1.0
        most = self.progress_weights.numel() - 1            # more fingers than entries: the last entry
        return self.progress_weights[self.fingers_on_sheet.clamp(max=most)]

    def enough_to_hold(self) -> torch.Tensor:
        """``(N,)`` bool: enough fingers for this step to count towards the fold."""
        return self.fingers_on_sheet >= int(self.cfg.hold_fingers)
