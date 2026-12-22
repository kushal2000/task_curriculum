"""Per-shape training outcomes of the fold pool.

``ShapeStatsObserver`` reads the fold pool's per-shape outcome counts (``RigidBackend.shape_counts``:
episodes, folds, off-table / fall / timeout ends, finger penetration past 5 mm) every ``every`` epochs
and appends the counts since the previous dump to ``<experiment dir>/shape_stats.jsonl``, with the
curriculum stages in force. The first line carries the shape names and column names. Main rank only.

With ``stop_fold_rate`` > 0 (``fold_pool.families`` only) it also ends the training once EVERY family's
fold rate over the last ``stop_window`` epochs is at least ``stop_fold_rate``: it sets the agent's
``max_epochs`` to the current epoch, so rl_games saves its ``last_*`` checkpoint and stops (on every rank:
rank 0 broadcasts the exit). Only rank 0's envs are counted. With ``stop_at_last_stage`` the curricula that
are on (gate, off-table) must also have reached their last stage: a fold rate at a loose stage does not stop it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rl_games.common.algo_observer import AlgoObserver


class ShapeStatsObserver(AlgoObserver):
    def __init__(self, env, *, every: int = 25, stop_fold_rate: float = 0.0, stop_window: int = 200,
                 stop_at_last_stage: bool = False) -> None:
        super().__init__()
        self.env = env  # the unwrapped ClothEnv
        self.every = int(every)
        self.algo = None
        self.path: Path | None = None
        self.last = None
        self.stop_fold_rate = float(stop_fold_rate)
        self.stop_window = int(stop_window)
        self.stop_at_last_stage = bool(stop_at_last_stage)
        self.recent = []  # (epoch, per-shape counts) of the dumps inside the stop window
        self.shape_family = None  # (S,) each pool shape's family index
        self.family_names = None
        if self.stop_fold_rate > 0:
            assignment = env.backend.family_assignment
            if assignment is None:
                raise ValueError("stopping on the families' fold rates needs fold_pool.families")
            self.shape_family = np.zeros(len(assignment.shape_names), dtype=np.int64)
            self.shape_family[assignment.env_shape] = assignment.env_family
            self.family_names = [f.folder for f in assignment.families]

    def after_init(self, algo) -> None:
        self.algo = algo
        self.path = Path(algo.experiment_dir) / "shape_stats.jsonl"

    def _stages(self) -> dict:
        task = self.env.task
        return {"gate_stage": int(task.gate_curriculum.stage) if task.gate_curriculum.on else None,
                "off_table_stage": int(task.off_table_curriculum.stage) if task.off_table_curriculum.on else None}

    def after_print_stats(self, frame, epoch_num, total_time) -> None:
        backend = self.env.backend
        counts = getattr(backend, "shape_counts", None)
        if counts is None or epoch_num % self.every != 0:
            return
        now = counts.detach().cpu().double()
        delta = now if self.last is None else now - self.last
        first = self.last is None
        self.last = now
        line = {"epoch": int(epoch_num), "frame": int(frame), **self._stages(), "counts": delta.round().long().tolist()}
        if first:
            line["shapes"] = [sh.name for sh in backend.shapes]
            line["columns"] = list(backend.SHAPE_COUNT_COLUMNS)
        with open(self.path, "a") as f:
            f.write(json.dumps(line) + "\n")
        tot = delta.sum(dim=0)
        writer = getattr(self.algo, "writer", None)
        if writer is not None:
            writer.add_scalar("segment/fold_rate_all_blocks", float(tot[1] / tot[0]) if tot[0] > 0 else 0.0, frame)
        if self.stop_fold_rate > 0:
            self._stop_check(int(epoch_num), delta.numpy(), writer, frame)

    def _stop_check(self, epoch: int, delta: np.ndarray, writer, frame) -> None:
        """End the training once every family folds at ``stop_fold_rate`` or more over the window."""
        self.recent.append((epoch, delta))
        self.recent = [(e, d) for e, d in self.recent if e > epoch - self.stop_window]
        if epoch < self.stop_window:
            return  # the window is not full yet
        window = sum(d for _, d in self.recent)  # (S, columns)
        n_families = len(self.family_names)
        episodes = np.bincount(self.shape_family, weights=window[:, 0], minlength=n_families)
        folds = np.bincount(self.shape_family, weights=window[:, 1], minlength=n_families)
        rates = folds / np.maximum(episodes, 1.0)
        if writer is not None:
            for name, rate in zip(self.family_names, rates):
                writer.add_scalar(f"segment/fold_rate_{name}", float(rate), frame)
        task = self.env.task
        at_last = all(c.stage == c.num_stages - 1 for c in (task.gate_curriculum, task.off_table_curriculum) if c.on)
        if (rates >= self.stop_fold_rate).all() and (at_last or not self.stop_at_last_stage):
            print(f"[shape_stats] epoch {epoch}: every family folds at >= {self.stop_fold_rate} over the last "
                  f"{self.stop_window} epochs (" + ", ".join(f"{n} {r:.2f}" for n, r in zip(self.family_names, rates))
                  + "): stopping", flush=True)
            self.algo.max_epochs = epoch
