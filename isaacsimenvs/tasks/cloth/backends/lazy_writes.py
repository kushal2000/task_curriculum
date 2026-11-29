"""Joint commands written to PhysX only when they change (``CLOTH_LAZY_WRITES=0``: Isaac Lab's own path).

Isaac Lab's ``Articulation.write_data_to_sim`` runs on every physics substep: the actuator model, then the
effort, position-target and velocity-target writes for every env; ``Articulation.update`` (every scene update)
reads the joint velocities for a finite-difference ``joint_acc``. For an articulation whose actuators are all
IMPLICIT the actuator model passes the commands through unchanged (``ImplicitActuator.compute`` only books an
approximate torque), and PhysX keeps a target until it is overwritten. So here each of the three commands is
written only when its setter was called with new data since the last write -- the same values reach PhysX at
the same substeps, bit for bit -- and ``update`` only advances the data timestamp (buffers still refresh when
read). What goes stale: ``computed_torque`` / ``applied_torque`` and ``joint_acc`` of these articulations,
which nothing in the cloth task reads.

"New data": the setter got a different tensor, or the same tensor after an in-place change (its ``_version``),
or other indices. The last tensor is held, so an identity match cannot be a recycled object.
"""

from __future__ import annotations

import os

__all__ = ["install", "install_rigid"]

_COMMANDS = (
    ("set_joint_effort_target", "joint_effort_target", "set_dof_actuation_forces"),
    ("set_joint_position_target", "joint_pos_target", "set_dof_position_targets"),
    ("set_joint_velocity_target", "joint_vel_target", "set_dof_velocity_targets"),
)


def enabled() -> bool:
    return os.environ.get("CLOTH_LAZY_WRITES", "1") == "1"


def _implicit_only(art) -> bool:
    from isaaclab.actuators import ImplicitActuator

    acts = getattr(art, "actuators", None) or {}
    return bool(acts) and all(isinstance(a, ImplicitActuator) for a in acts.values())


def install(art, name: str = "") -> bool:
    """Make ``art``'s substep writes lazy (see the module doc). Returns False (and changes nothing) for an
    articulation with an explicit actuator model."""
    if not _implicit_only(art):
        return False
    write0, data = art.write_data_to_sim, art.data
    state = {cmd: {"dirty": True, "last": None} for _, _, cmd in _COMMANDS}

    for setter_name, _buf, cmd in _COMMANDS:
        setter0 = getattr(art, setter_name)
        st = state[cmd]

        def setter(target, joint_ids=None, env_ids=None, setter0=setter0, st=st):
            last = st["last"]
            same = (last is not None and last[0] is target and last[1] == getattr(target, "_version", None)
                    and last[2] is joint_ids and last[3] is env_ids and joint_ids is None and env_ids is None)
            if not same:
                st["dirty"] = True
                st["last"] = (target, getattr(target, "_version", None), joint_ids, env_ids)
            return setter0(target, joint_ids=joint_ids, env_ids=env_ids)

        setattr(art, setter_name, setter)

    # A joint-state write or a reset may replace PhysX's drive state (a re-created view, a reset that clears
    # targets): every command is re-sent at the next write, as Isaac Lab's own path would anyway.
    for name in ("write_joint_state_to_sim", "write_joint_position_to_sim", "write_joint_velocity_to_sim", "reset"):
        fn0 = getattr(art, name, None)
        if fn0 is None:
            continue

        def wrapped(*a, fn0=fn0, **k):
            for st_ in state.values():
                st_["dirty"] = True
            return fn0(*a, **k)

        setattr(art, name, wrapped)

    def write():
        if art._instantaneous_wrench_composer.active or art._permanent_wrench_composer.active:
            write0()  # external wrenches: Isaac Lab's full path
            for st in state.values():
                st["dirty"] = False
            return
        view, idx = art.root_physx_view, art._ALL_INDICES
        for _setter, buf, cmd in _COMMANDS:
            st = state[cmd]
            if not st["dirty"]:
                continue
            if cmd != "set_dof_actuation_forces" and not art._has_implicit_actuators:
                continue
            value = getattr(data, buf)
            # what _apply_actuator_model would have put in the *_sim buffer (implicit: the command itself)
            sim_buf = {"set_dof_actuation_forces": art._joint_effort_target_sim,
                       "set_dof_position_targets": art._joint_pos_target_sim,
                       "set_dof_velocity_targets": art._joint_vel_target_sim}[cmd]
            for act in art.actuators.values():  # each group's joints, as _apply_actuator_model copies them
                sim_buf[:, act.joint_indices] = value[:, act.joint_indices]
            getattr(view, cmd)(sim_buf, idx)
            st["dirty"] = False

    def update(dt):
        data._sim_timestamp += dt  # the timestamp only: buffers still refresh on read

    art.write_data_to_sim = write
    art.update = update
    return True


def install_rigid(obj) -> None:
    """A rigid object's ``write_data_to_sim`` only applies external wrenches and then zeroes the instantaneous
    composer: with neither composer active (nothing in the cloth task applies one) it is skipped -- the
    composer is already zero."""
    write0 = obj.write_data_to_sim

    def write():
        if obj._instantaneous_wrench_composer.active or obj._permanent_wrench_composer.active:
            write0()

    obj.write_data_to_sim = write
