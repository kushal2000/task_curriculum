"""Disk cache of the per-design one-fold tasks (``fold_states.enumerate_tasks`` + ``task_arrays``).

A design's states and task arrays depend only on its crease pattern (its design YAML), the grid resolution and the
mode -- not on the env's size, material or seed -- yet ``GoalTasks`` enumerated them for every design at every
startup, one by one: ~1.2 s per 4-crease design, ~25 min of a 2000-design (2+4 creases) startup (2026-11-30).

``tasks(shapes, resolution, only_half, allow_surface)`` returns ``[(states, rows)]`` per shape: from the cache
(``.cache/fold_tasks/<key>.pkl``) where present; the missing ones of registry designs are computed IN PARALLEL by
a clean helper process (this module's ``main``, a process pool over the job's CPUs, under a file lock so the ranks
of one job do it once), the rest (shapes not loaded from a design file) in this process. The key hashes the design
file's bytes, this geometry code (fold_shapes.py, fold_states.py) and the arguments, so an edit to either rebuilds.

    python -m isaacsimenvs.tasks.cloth.mdp.geometry.fold_states_cache --names_file f.json --resolution 7 \
        [--only_half] [--allow_surface] [--jobs N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import fold_shapes as fs
from . import fold_states as ft

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
CACHE = REPO / ".cache" / "fold_tasks"
_CODE = hashlib.sha1((HERE / "fold_shapes.py").read_bytes() + (HERE / "fold_states.py").read_bytes()).hexdigest()[:12]
_MIN_PARALLEL = 16   # fewer missing designs than this: compute in-process (a helper's startup is ~3 s)


def _design_file(name: str) -> Path | None:
    return fs._DESIGN_PATHS.get(name)   # the registry's (scanned once at import)


def key(name: str, resolution: int, only_half: bool, allow_surface: bool) -> str | None:
    """The cache key of registry design ``name`` (None: not loaded from a design file -- never cached)."""
    p = _design_file(name)
    if p is None:
        return None
    h = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
    return f"{name}__{h}__{_CODE}__r{int(resolution)}{'_half' if only_half else ''}{'_surf' if allow_surface else ''}"


def compute(shape, resolution: int, only_half: bool, allow_surface: bool):
    st = ft.enumerate_tasks(shape, allow_surface=allow_surface)
    return st.states, ft.task_arrays(st, resolution, only_half=only_half)


def _write(k: str, value) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE, prefix=".tmp_")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, CACHE / f"{k}.pkl")


def _read(k: str):
    try:
        with open(CACHE / f"{k}.pkl", "rb") as f:
            return pickle.load(f)
    except Exception:  # noqa: BLE001 - missing or partial: recompute
        return None


def _fill_parallel(names: list[str], resolution: int, only_half: bool, allow_surface: bool) -> None:
    """The helper process fills the cache for ``names``, one job at a time (a lock file: the job's ranks wait)."""
    import fcntl

    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # another rank may have filled them meanwhile: the helper skips those
        fd, nf = tempfile.mkstemp(dir=CACHE, prefix=".names_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(names, f)
        cmd = [sys.executable, "-m", "isaacsimenvs.tasks.cloth.mdp.geometry.fold_states_cache", "--names_file", nf,
               "--resolution", str(int(resolution))] + (["--only_half"] if only_half else []) \
            + (["--allow_surface"] if allow_surface else [])
        env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
        try:
            subprocess.run(cmd, check=True, cwd=str(REPO), env=env)
        finally:
            os.unlink(nf)


def tasks(shapes, resolution: int, only_half: bool, allow_surface: bool) -> list:
    """``[(states, task rows)]`` per shape (see the module doc)."""
    t0 = time.time()
    # only a registry design itself (fs.shape(name), as the backend loads it) is keyed by its file
    keys = [key(s.name, resolution, only_half, allow_surface) if s.name in fs.POOL and fs.POOL[s.name] is s else None
            for s in shapes]
    out = [None if k is None else _read(k) for k in keys]
    missing = [i for i, (k, v) in enumerate(zip(keys, out)) if k is not None and v is None]
    hit = sum(1 for k, v in zip(keys, out) if k is not None and v is not None)
    if len(missing) >= _MIN_PARALLEL:
        try:
            _fill_parallel([shapes[i].name for i in missing], resolution, only_half, allow_surface)
            for i in missing:
                out[i] = _read(keys[i])
        except Exception as e:  # noqa: BLE001 - fall back to computing here
            print(f"[fold_tasks] parallel fill failed ({e}); computing in-process", flush=True)
    n_here = 0
    for i, s in enumerate(shapes):
        if out[i] is None:
            out[i] = compute(s, resolution, only_half, allow_surface)
            n_here += 1
            if keys[i] is not None:
                _write(keys[i], out[i])
    print(f"[fold_tasks] {len(shapes)} designs: {hit} from cache, {len(missing)} missing"
          f"{' (filled in parallel)' if len(missing) >= _MIN_PARALLEL else ''}, {n_here} computed in-process; "
          f"{time.time() - t0:.1f} s ({CACHE})", flush=True)
    return out


def _work(args):
    name, resolution, only_half, allow_surface = args
    k = key(name, resolution, only_half, allow_surface)
    if k is None or (CACHE / f"{k}.pkl").exists():
        return 0
    _write(k, compute(fs.shape(name), resolution, only_half, allow_surface))
    return 1


def main() -> None:
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--names_file", required=True)
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--only_half", action="store_true")
    ap.add_argument("--allow_surface", action="store_true")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0: the CPUs this job may use)")
    a = ap.parse_args()
    names = json.load(open(a.names_file))
    jobs = a.jobs or max(1, len(os.sched_getaffinity(0)))
    t0 = time.time()
    with mp.get_context("fork").Pool(min(jobs, len(names))) as pool:
        n = sum(pool.imap_unordered(_work, [(nm, a.resolution, a.only_half, a.allow_surface) for nm in names],
                                    chunksize=4))
    print(f"[fold_tasks] helper: {n} of {len(names)} designs computed on {jobs} processes in {time.time() - t0:.1f} s",
          flush=True)


if __name__ == "__main__":
    main()
