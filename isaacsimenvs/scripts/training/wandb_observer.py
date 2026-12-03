"""Wandb observer for rl_games Runner.

Self-contained port of `isaacgymenvs/utils/wandb_utils.py` — same behavior,
no cross-package imports.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime

from rl_games.common.algo_observer import AlgoObserver

from isaacsimenvs.scripts.training.formatting import omegaconf_to_dict


def _retry(times: int, exceptions: tuple):
    """Retry decorator: calls `func` up to `times` times on the listed exceptions."""

    def decorator(func):
        def newfn(*args, **kwargs):
            attempt = 0
            while attempt < times:
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    print(f"Exception thrown when running {func}, attempt {attempt}/{times}")
                    time.sleep(min(2 ** attempt, 30))
                    attempt += 1
            return func(*args, **kwargs)

        return newfn

    return decorator


class WandbAlgoObserver(AlgoObserver):
    """Initialize wandb before rl_games' summary writer so sync_tensorboard works."""

    def __init__(self, cfg, run_config: dict | None = None):
        super().__init__()
        self.cfg = cfg
        #: Uploaded as wandb.config beside the wandb settings: task, recipe, prior, env / agent config.
        self.run_config = run_config or {}

    def before_init(self, base_name, config, experiment_name):
        import wandb

        # rl_games' `experiment_name` is derived from `agent_cfg.params.config.name`
        # (yaml-side, pinned and prefixed with `0_` to satisfy its policy_idx parsing).
        # The CLI `--wandb_name` value lives on `self.cfg.wandb_name` — prefer that
        # if set so per-run sub-file `EXPERIMENT_NAME`s actually show up in wandb.
        chosen = getattr(self.cfg, "wandb_name", "") or experiment_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        wandb_unique_id = f"{chosen}_{timestamp}"  # unique per launch; the timestamp stays in the id only
        # WANDB_RESUME_ID=<run id>: continue that wandb run (a resumed training, e.g. a multi-node run restarted
        # from its own checkpoint) instead of starting a new one.
        wandb_unique_id = os.environ.get("WANDB_RESUME_ID") or wandb_unique_id
        # Shown in the UI: the checkpoint name without train.sh's "0_<kind>_" prefix and "_s<seed>_<job>"
        # suffix, i.e. the RUN_TAG (seed and job stay in the tags s<seed> / job:<id>).
        display_name = re.sub(r"_s\d+_\d+$", "", re.sub(r"^0_[a-z]+_", "", chosen))
        print(f"[Wandb] unique id: {wandb_unique_id}")

        cfg = self.cfg
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        # Default log_code scope is the isaacsimenvs package; the full repo is
        # 19 GB and `wandb.run.log_code` walks every file (slow init). Override
        # via `wandb_logcode_dir=<path>` to point elsewhere, or `=''` unchanged.
        default_logcode_dir = os.path.join(repo_root, "isaacsimenvs")
        logcode_dir = cfg.wandb_logcode_dir if cfg.wandb_logcode_dir else default_logcode_dir

        # No `settings=wandb.Settings(start_method="fork")`: wandb removed that field when the
        # service launcher replaced the fork/spawn choice, and its Settings model forbids extras,
        # so on wandb >= 0.30 it raises `extra_forbidden` inside init and every run trains with
        # wandb silently off (metrics survive only as local tensorboard events). Jobs 146678-146683
        # and 150907 all lost their wandb logging to this.
        @_retry(3, (Exception,))
        def init_wandb():
            wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                group=cfg.wandb_group,
                tags=cfg.wandb_tags,
                notes=cfg.wandb_notes if hasattr(cfg, "wandb_notes") else "",
                sync_tensorboard=True,
                id=wandb_unique_id,
                name=display_name,
                resume=True,
            )
            wandb.run.log_code(root=logcode_dir)
            print(f"[Wandb] run dir: {wandb.run.dir} (log_code root: {logcode_dir})")

        print("[Wandb] initializing...")
        try:
            init_wandb()
            wandb.define_metric("*", step_metric="global_step")
        except Exception as exc:
            print(f"[Wandb] init failed: {exc}")

        if wandb.run is None:
            print("[Wandb] run is None — skipping diff + config upload.")
            return

        # Capture a git diff so the run is reproducible from HEAD.
        diff_path = os.path.join(wandb.run.dir, "diff.patch")
        with open(diff_path, "w") as f:
            os.system(f"cd {repo_root} && git diff > {f.name}")
        diff_artifact = wandb.Artifact("diff", type="file", description="Git diff")
        diff_artifact.add_file(diff_path)
        wandb.run.log_artifact(diff_artifact)

        cfg_dict = self.cfg if isinstance(self.cfg, dict) else omegaconf_to_dict(self.cfg)
        wandb.config.update(cfg_dict, allow_val_change=True)
        try:
            wandb.config.update(_jsonable(self.run_config), allow_val_change=True)
        except Exception as exc:
            print(f"[Wandb] run config upload failed: {exc}")


def _jsonable(value):
    """``value`` with everything wandb.config cannot hold (classes, callables, tensors) as its str."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
