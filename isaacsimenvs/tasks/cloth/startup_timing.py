"""Wall time of each phase of the cloth env's construction, printed as it goes: ``[startup] <phase> <s>``.

    with phase("install the plate pool"):
        ...

Cheap (one clock read per phase), always on: startup is minutes to an hour, so the lines are worth it.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

__all__ = ["phase"]

_T0 = time.time()


@contextmanager
def phase(name: str):
    t = time.time()
    try:
        yield
    finally:
        print(f"[startup] {name}: {time.time() - t:.1f} s (t+{time.time() - _T0:.0f} s)", flush=True)
