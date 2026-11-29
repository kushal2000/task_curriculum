"""``torch.compile`` for the env's per-step tensor math (``ClothEnvCfg.torch_compile``, on by default).

The env step is launch-bound, not GPU-bound: eager, the fold, the goal, the dones and the observation issue
~1,700 small kernels per step, the CPU spends ~30 ms issuing them and the GPU ~5 ms running them. The hot
pieces are written as PURE functions of tensors (no ``self`` state, no RNG draws, no host reads) and
decorated with :func:`compiled`; Inductor fuses each into a few kernels.

* Off (``torch_compile: false``, or before ``configure`` is called -- tests, tools): every decorated function
  is the plain eager function, so the two paths share one definition.
* ``fullgraph=True, dynamic=False``: the env count is fixed for a run; a graph break is an error, not a
  silent fallback.
* RNG draws stay OUTSIDE the compiled functions (Inductor's RNG is not eager's stream): the random stream,
  and so every trained run's draws, is the same either way.
* ``CLOTH_COMPILE_VERIFY=1``: every call also runs the eager function on the same inputs and records the
  largest difference per function (:func:`verify_report`); for the equivalence check
  (``isaacsimenvs/scripts/evaluation/compile_equivalence.py``).
"""

from __future__ import annotations

import functools
import os
import types

import torch

__all__ = ["compiled", "configure", "constant", "enabled", "verify_report"]

_ENABLED = False
_VERIFY = os.environ.get("CLOTH_COMPILE_VERIFY", "0") == "1"
#: ``ClothEnv._get_observations`` reuses the dones' sim read and fold when no env was reset in between (a cache:
#: same values). ``CLOTH_DERIVE_ONCE=0`` turns it off (benchmarks).
DERIVE_ONCE = os.environ.get("CLOTH_DERIVE_ONCE", "1") == "1"
#: ``CLOTH_COMPILE_MODE``: a torch.compile mode for every function (e.g. "reduce-overhead", CUDA graphs; experiments).
_MODE = os.environ.get("CLOTH_COMPILE_MODE") or None
#: name -> {"calls", "max_abs", "max_rel", "mismatch"} (verify mode)
_STATS: dict[str, dict] = {}


def configure(enabled: bool) -> None:
    """Switch every :func:`compiled` function to its compiled (``True``) or eager form. ``ClothEnv`` calls it
    with ``cfg.torch_compile`` before it builds anything."""
    global _ENABLED
    _ENABLED = bool(enabled)
    if _ENABLED:
        import torch._inductor.config as inductor_config

        # Eager's RNG ops if one is ever traced (none is: draws stay outside), never Inductor's own stream.
        inductor_config.fallback_random = True


def enabled() -> bool:
    return _ENABLED


def constant(x):
    """A (nested) sequence of numbers as nested tuples of floats: a constant a compiled function can take."""
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if isinstance(x, (list, tuple)) or hasattr(x, "tolist"):
        return tuple(constant(v) for v in (x.tolist() if hasattr(x, "tolist") and not isinstance(x, (list, tuple)) else x))
    return float(x)


def _leaves(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for item in x for t in _leaves(item)]
    if isinstance(x, dict):
        return [t for item in x.values() for t in _leaves(item)]
    return []


def _compare(name: str, got, want) -> None:
    s = _STATS.setdefault(name, {"calls": 0, "max_abs": 0.0, "max_rel": 0.0, "mismatch": 0})
    s["calls"] += 1
    for a, b in zip(_leaves(got), _leaves(want)):
        if a.shape != b.shape:
            s["mismatch"] += 1
            continue
        if not a.is_floating_point():
            s["mismatch"] += int((a != b).sum())
            continue
        a, b = a.double(), b.double()
        same_nonfinite = (~torch.isfinite(a)) & (~torch.isfinite(b)) & ((a == b) | (torch.isnan(a) & torch.isnan(b)))
        s["mismatch"] += int(((torch.isfinite(a) != torch.isfinite(b)) | ((~torch.isfinite(a)) & ~same_nonfinite)).sum())
        fin = torch.isfinite(a) & torch.isfinite(b)
        if bool(fin.any()):
            d = (a - b).abs()[fin]
            s["max_abs"] = max(s["max_abs"], float(d.max()))
            s["max_rel"] = max(s["max_rel"], float((d / b.abs()[fin].clamp(min=1e-6)).max()))


def verify_report() -> dict[str, dict]:
    """Per compiled function: calls, largest |compiled - eager| (absolute and relative) and the count of
    elements that differ in kind (non-finite on one side only, or integer / bool elements that differ)."""
    return {k: dict(v) for k, v in sorted(_STATS.items())}


class _Compiled:
    def __init__(self, fn, name: str, options: dict) -> None:
        self.fn, self.name, self.options = fn, name, options
        self._compiled = None
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        if not _ENABLED:
            return self.fn(*args, **kwargs)
        if self._compiled is None:
            opts = dict(self.options)
            if _MODE and "mode" not in opts:
                opts["mode"] = _MODE
            self._compiled = torch.compile(self.fn, **opts)
        out = self._compiled(*args, **kwargs)
        if _VERIFY:
            _compare(self.name, out, self.fn(*args, **kwargs))
        return out

    def __get__(self, obj, objtype=None):  # as a method: bind like a function
        return self if obj is None else types.MethodType(self, obj)


def compiled(name: str | None = None, *, fullgraph: bool = True, dynamic: bool = False, mode: str | None = None):
    """Decorator: the function, compiled with ``torch.compile`` when the env's ``torch_compile`` is on."""

    def wrap(fn):
        opts = {"fullgraph": fullgraph, "dynamic": dynamic}
        if mode is not None:
            opts["mode"] = mode
        return _Compiled(fn, name or f"{fn.__module__}.{fn.__qualname__}", opts)

    return wrap
