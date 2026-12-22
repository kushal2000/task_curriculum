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

#: Env config fields removed since, which an older ``run.json`` still lists: dropped when it is read. All but
#: ``cloth.fold_error_points`` only set rewards, so the policy's world is the same without them. A training that
#: used one runs again from the branch yiboc/2026-12-22_snapshot_before_cleanup.
_REMOVED_FIELDS = (
    "cloth.fold_error_points",
    "reward.progress_goal",
    "multi_finger.progress_thumb",
    "multi_finger.lift_weights", "multi_finger.lift_angle_deg", "multi_finger.lift_rew", "multi_finger.lift_max_height",
)


def _key(override: str) -> str:
    return override.split("=", 1)[0].lstrip("+~")


def training_run(checkpoint: str | Path) -> dict | None:
    """``{"experiment": <recipe or None>, "overrides": [env.* hydra overrides], "env": <the resolved
    env config, or None>, "source": <the file>}``, or ``None`` if nothing next to the checkpoint
    records it."""
    for folder in list(Path(checkpoint).resolve().parents)[:3]:
        run = folder / "run.json"
        if run.is_file():
            meta = json.loads(run.read_text())
            overrides = [o for o in meta.get("overrides", []) if _key(o).startswith("env.")
                         and _key(o) not in _NOT_CARRIED and _key(o).removeprefix("env.") not in _REMOVED_FIELDS]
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
        block, name = field.split(".")
        env.get(block, {}).pop(name, None)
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
