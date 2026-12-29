"""What a checkpoint was trained with: its run recipe and env overrides (stdlib only).

    python -m isaacsimenvs.scripts.evaluation.training_run <checkpoint .pth>

``train.py`` writes ``run.json`` into its Hydra run directory, two levels above ``nn/<file>.pth``;
since 2026-11-23 it also holds the env config the training resolved to (``env``), which an
evaluation applies instead of composing the recipe again (``resolved_recipe``): the world the policy
was trained in, whatever task.yaml has become since. ``distill_pc.py`` writes ``args.json`` next to
its student checkpoints. Checkpoints trained before 2026-11-22 have no ``run.json``: their recipe has
to be named (``experiments/eval.sh`` LIST column).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

#: Env overrides of the training command that are not part of the policy's world.
_NOT_CARRIED = ("env.scene.num_envs",)

#: Env config fields (or whole blocks) removed since, which an older ``run.json`` still lists: dropped when it is
#: read. A training that used one runs again from a snapshot branch: the first group from
#: yiboc/2026-12-22_snapshot_before_cleanup, the second from yiboc/2026-12-28_snapshot_before_cleanup.
_REMOVED_FIELDS = (
    "cloth.fold_error_points",
    "reward.progress_goal",
    "multi_finger.progress_thumb",
    "multi_finger.lift_weights", "multi_finger.lift_angle_deg", "multi_finger.lift_rew", "multi_finger.lift_max_height",

    "action.hand_speed_scale", "reset.fixed_sheet_curriculum", "termination.gate_curriculum.after_fixed_sheet",
)


#: Renamed since: ``reward.approach_target`` / ``reward.approach_outside_dist`` of runs from 2026-12-28.
_RENAMED = {"outside_far_edge": "pinch_start", "approach_outside_dist": "pinch_start_dist"}


def _renamed(override: str) -> str:
    for old, new in _RENAMED.items():
        override = override.replace(old, new)
    return override


def _key(override: str) -> str:
    return override.split("=", 1)[0].lstrip("+~")


def _is_removed(key: str) -> bool:
    """Whether the override ``key`` (``env.<field>``) sets a removed field, or one inside a removed block."""
    field = key.removeprefix("env.")
    return any(field == removed or field.startswith(removed + ".") for removed in _REMOVED_FIELDS)


def _check_removed(run: dict) -> None:
    """A policy trained with ``action.hand_speed_scale`` > 0 commands hand velocities; today's env would read
    them as positions. Refuse it instead of evaluating nonsense."""
    speed = ((run.get("env") or {}).get("action") or {}).get("hand_speed_scale", 0.0)
    if float(speed or 0.0) > 0.0:
        raise ValueError("this policy was trained with action.hand_speed_scale (the hand as a velocity), which was removed: "
                         "run it from the branch yiboc/2026-12-28_snapshot_before_cleanup")


def training_run(checkpoint: str | Path) -> dict | None:
    """``{"experiment": <recipe or None>, "overrides": [env.* hydra overrides], "env": <the resolved
    env config, or None>, "source": <the file>}``, or ``None`` if nothing next to the checkpoint
    records it."""
    for folder in list(Path(checkpoint).resolve().parents)[:3]:
        run = folder / "run.json"
        if run.is_file():
            meta = json.loads(run.read_text())
            overrides = [_renamed(o) for o in meta.get("overrides", []) if _key(o).startswith("env.")
                         and _key(o) not in _NOT_CARRIED and not _is_removed(_key(o))]
            _check_removed(meta)
            return {"experiment": meta.get("experiment"), "overrides": overrides, "env": meta.get("env"),
                    "task": meta.get("task"), "source": str(run)}
        args = folder / "args.json"
        if args.is_file():
            meta = json.loads(args.read_text())
            if "experiment" in meta:
                return {"experiment": meta["experiment"], "overrides": [], "env": None, "task": None,
                        "source": str(args)}
    return None


def resolved_recipe(run: dict) -> dict | None:
    """The training's resolved env as a composed recipe (``tasks/loader.py`` takes it as its
    ``experiment``), or ``None`` if ``run`` has none (run.json before 2026-11-23, args.json)."""
    if not run.get("env"):
        return None
    env = copy.deepcopy(run["env"])
    for field in _REMOVED_FIELDS:
        *blocks, name = field.split(".")
        parent = env
        for block in blocks:
            parent = parent.get(block) or {}
        parent.pop(name, None)
    reward = env.get("reward", {})
    for old, new in _RENAMED.items():
        if old in reward:
            reward[new] = reward.pop(old)
        if reward.get("approach_target") == old:
            reward["approach_target"] = new
    out = {"env": env, "agent": {}, "dr": [], "files": [run["source"] + " (resolved env)"]}
    if run.get("task"):
        out["task"] = run["task"]
    return out


def without_keys(overrides: list[str], given: list[str]) -> list[str]:
    """``overrides`` minus those whose key is also in ``given`` (Hydra rejects a key set twice)."""
    keys = {_key(o) for o in given}
    return [o for o in overrides if _key(o) not in keys]


if __name__ == "__main__":
    print(json.dumps(training_run(sys.argv[1])))
