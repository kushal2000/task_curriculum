"""Save and restore the success-tolerance curriculum across a checkpoint resume.

The curriculum lives on the env (``reset_utils.allocate_state_buffers`` starts it, and
``termination_utils.update_tolerance_curriculum`` shrinks it), so rl_games' own checkpoint does
not carry it. rl_games does put whatever ``vec_env.get_env_state()`` returns into each
checkpoint under ``env_state``, and hands it back through ``set_env_state`` on resume.
``rlgames_utils.register_rlgames_env`` routes those two calls to ``PlayEnv``, which calls these.
Without them every resumed chunk of a run restarted at ``termination.success_tolerance`` (0.075)
with its step counter at 0.

Kit-free and torch-free, so tests/test_curriculum_state.py loads it straight off disk.
"""

from __future__ import annotations

from typing import Any

#: Bumped if the saved fields change meaning.
VERSION = 1


def get_tolerance_curriculum_state(env) -> dict[str, Any]:
    return {
        "version": VERSION,
        "current_success_tolerance": float(env._current_success_tolerance),
        "frame_counter": int(env._frame_counter),
        "last_curriculum_update": int(env._last_curriculum_update),
    }


def set_tolerance_curriculum_state(env, state: dict[str, Any] | None) -> None:
    """Restore what ``get_tolerance_curriculum_state`` saved. ``None`` (a checkpoint written
    before this existed) leaves the env's fresh curriculum as it is.

    The tolerance is clamped to this run's [target_success_tolerance, success_tolerance], so a
    resume that overrides those bounds still respects them. ``_prev_episode_successes`` is not
    restored: it is per-env and refills within one episode.
    """
    if state is None:
        return
    if state.get("version") != VERSION:
        raise ValueError(f"unknown tolerance curriculum state version {state.get('version')!r}")
    term = env.cfg.termination
    tol = float(state["current_success_tolerance"])
    env._current_success_tolerance = max(min(tol, term.success_tolerance), term.target_success_tolerance)
    env._frame_counter = int(state["frame_counter"])
    env._last_curriculum_update = int(state["last_curriculum_update"])
    print(
        f"[curriculum] restored success tolerance {env._current_success_tolerance:.5f} "
        f"(saved {tol:.5f}), frame {env._frame_counter}, last update {env._last_curriculum_update}"
    )


__all__ = ["get_tolerance_curriculum_state", "set_tolerance_curriculum_state"]
