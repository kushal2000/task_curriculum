"""ordered_sym success distance (mdp/task.py goal_symmetry_variants / _ordered_dist): the fold made either way
passes, a scrunched sheet does not. Pure torch + the design kinematics (fold_states.state_grid), no simulator."""

from __future__ import annotations

import math

import numpy as np
import torch

from isaacsimenvs.tasks.cloth.mdp.geometry import fold_shapes as fs
from isaacsimenvs.tasks.cloth.mdp.geometry import fold_states as ft
from isaacsimenvs.tasks.cloth.mdp.task import _ordered_dist, goal_symmetry_variants

RES = 7


def grid(shape, angles: dict) -> torch.Tensor:
    return torch.as_tensor(ft.state_grid(shape, [angles.get(h.child, 0.0) for h in shape.hinges], RES),
                           dtype=torch.float32)


def world(g: torch.Tensor, yaw=0.7, t=(3.0, -2.0, 0.53)) -> torch.Tensor:
    """Put a sheet-frame grid somewhere in the world (yaw + far translation: world-scale coordinates)."""
    c, s = math.cos(yaw), math.sin(yaw)
    r = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return g @ r.T + torch.tensor(t)


def dists(sheet, goal):
    s, g = sheet.unsqueeze(0), goal.unsqueeze(0)
    return (float(_ordered_dist(s, g, hausdorff=False, symmetric=True)), float(_ordered_dist(s, g, hausdorff=True)),
            float(_ordered_dist(s, g, hausdorff=False)))


def half_fold(shape):
    st = ft.enumerate_tasks(shape, allow_surface=True)
    row = ft.task_arrays(st, RES, only_half=True)[0]
    ang = dict(zip([h.child for h in shape.hinges], row["angles"]))
    return ang


def test_goal_and_its_three_half_turns_all_pass():
    for name in ("box2-top-both", "strips4-top-both", "strips8-top-both"):
        sh = fs.sized(name, 0.16, 0.003, width=0.20)
        goal = world(grid(sh, half_fold(sh)))
        v = goal_symmetry_variants(goal.unsqueeze(0))[0]
        assert v.shape[0] == 4
        for k in range(4):
            sym, haus, ordered = dists(v[k], goal)
            assert sym < 1e-5, (name, k, sym)
            assert haus < 0.0035                       # each fills the goal's 3D space (to a slab)
            if k:
                assert ordered > 0.05                  # ... with every particle elsewhere: only the symmetry admits it


def test_offset_and_scrunch_fail():
    sh = fs.sized("strips4-top-both", 0.16, 0.003, width=0.20)
    goal_s = grid(sh, half_fold(sh))
    goal = world(goal_s)
    shifted = world(goal_s + torch.tensor([0.01, 0.0, 0.0]))
    sym, haus, _ = dists(shifted, goal)
    assert 0.0099 < sym < 0.0101 and haus > 0.009
    # scrunches of strips4 (accordions of the outer strips), placed on the goal's footprint as well as they can be
    worst_haus_pass = []
    for ang in ({"s4": math.pi, "s1": math.pi}, {"s4": math.pi, "s3": math.pi * 0.5}, {"s1": math.pi, "s3": math.pi}):
        g = grid(sh, ang)
        # best rigid placement onto the goal (translate the centroids together): the policy could reach that too
        g = g - g.mean(0) + goal_s.mean(0)
        sym, haus, _ = dists(world(g), goal)
        worst_haus_pass.append((haus, sym))
        assert sym > 0.02, (ang, sym)
    print("scrunch (hausdorff, ordered_sym) [m]:", [(round(h, 4), round(s, 4)) for h, s in worst_haus_pass])
