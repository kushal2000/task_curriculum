"""Cloth system identification: small, hand-free VBD scenes that measure one material property each, built
from an evaluation world's own cloth configuration, so a fitted value means the same thing in the evals.

    scenes.py   the tests (a scene builder + its metric each): cantilever (bending stiffness), flap (bending
                damping)
    run.py      CLI: run tests on an eval world (+ overrides) -> JSON lines

Measured targets for real fabrics: ``isaacsimenvs/tasks/cloth/config/sysid/<fabric>.yaml``.
"""
