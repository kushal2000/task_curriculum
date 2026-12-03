"""Per-shape training outcomes of the fold pool.

``ShapeStatsObserver`` reads the fold pool's per-shape outcome counts (``RigidBackend.shape_counts``:
episodes, folds, off-table / fall / timeout ends, finger penetration past 5 mm) every ``every`` epochs
and appends the counts since the previous dump to ``<experiment dir>/shape_stats.jsonl``, with the
curriculum stages in force. The first line carries the shape names and column names. Main rank only.
"""

from __future__ import annotations

import json
from pathlib import Path

from rl_games.common.algo_observer import AlgoObserver


class ShapeStatsObserver(AlgoObserver):
    def __init__(self, env, *, every: int = 25) -> None:
        super().__init__()
        self.env = env  # the unwrapped ClothEnv
        self.every = int(every)
        self.algo = None
        self.path: Path | None = None
        self.last = None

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
