"""``DelayLine``: a per-env delay of a signal (the point cloud, the proprioception). Torch only."""

from __future__ import annotations

import torch

__all__ = ["DelayLine"]


class DelayLine:
    """The last ``max_lag + 1`` values of a ``(N, *shape)`` signal per env (a ring buffer), read back at
    a per-env lag. ``max_lag = 0`` passes the signal through."""

    def __init__(self, num_envs: int, max_lag: int, shape, device, dtype=torch.float32) -> None:
        shape = (int(shape),) if isinstance(shape, int) else tuple(shape)
        self.size = int(max_lag) + 1
        self.buffer = torch.zeros(self.size, num_envs, *shape, device=device, dtype=dtype)
        self.ptr = 0
        self.env = torch.arange(num_envs, device=device)
        # steps since each env's history began (its last flush): a read never reaches further back
        self.age = torch.zeros(num_envs, dtype=torch.long, device=device)

    def push_and_read(self, values: torch.Tensor, flush: torch.Tensor | None, lag: torch.Tensor) -> torch.Tensor:
        """Push ``values`` and read each env's entry ``lag`` steps back. ``flush`` envs (the first step
        of an episode) start a new history: until it is ``lag`` steps long, a read gets its first
        value, so an episode never reads the previous one. (Masked: no host sync, and the buffer is
        written one slot a step.)"""
        values = values.to(self.buffer.dtype)
        if self.size == 1:
            return values
        self.ptr = (self.ptr + 1) % self.size
        self.buffer[self.ptr] = values
        self.age = (self.age + 1).clamp(max=self.size - 1)
        if flush is not None:
            self.age = torch.where(flush, 0, self.age)
        back = torch.minimum(lag.clamp(0, self.size - 1), self.age)
        return self.buffer[(self.ptr - back) % self.size, self.env]
