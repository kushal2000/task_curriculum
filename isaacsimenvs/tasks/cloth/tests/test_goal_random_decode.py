"""goal_random's bucket indexing (pure torch, no Isaac Sim): decode() vs the old layout, and a bijection on the new one."""
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
from isaacsimenvs.tasks.cloth.mdp.goal_random import GoalRandom  # noqa: E402


def layout(D=1, nb=1, move_yaw=False, move_xy=False, nc=3, nw=4, nt=2, ny=8):
    g = GoalRandom.__new__(GoalRandom)
    g.D, g.nb, g.nxy, g.nc, g.nw, g.nt, g.ny = D, nb, nb * nb, nc, nw, nt, ny
    g.Mt = nc * nw * nt
    g.My = ny if move_yaw else 1
    g.Mxy = g.nxy if move_xy else 1
    g.F = D * g.Mt * ny * g.nxy
    g.K = g.F + D * g.Mt * g.My * g.Mxy
    return g


def test_old_layout_unchanged():
    for move_yaw in (False, True):
        g = layout(move_yaw=move_yaw)
        k = torch.arange(g.K)
        d = g.decode(k)
        move = k >= g.F
        mat = torch.where(move, (k - g.F) // g.My, k // g.ny)          # the pre-2026-11-29 decode
        yi = torch.where(move, (k - g.F) % g.My, k % g.ny)
        assert torch.equal(d["move"], move) and torch.equal(d["yi"], yi)
        assert torch.equal(d["ci"], mat // (g.nw * g.nt)) and torch.equal(d["wi"], (mat % (g.nw * g.nt)) // g.nt)
        assert torch.equal(d["ti"], mat % g.nt) and int(d["d"].max()) == 0 and int(d["xi"].max()) == 0
        assert g.K == (384 if move_yaw else 216)


def test_new_layout_is_a_bijection_and_balanced():
    g = layout(D=3, nb=3, move_yaw=True, move_xy=True)
    assert g.F == 5184 and g.K == 10368                                # as many move as fold buckets
    d = g.decode(torch.arange(g.K))
    keys = list(zip(*(d[x].tolist() for x in ("move", "d", "ci", "wi", "ti", "yi", "xi"))))
    assert len(set(keys)) == g.K                                       # every bucket a distinct combination
    full = set(itertools.product([False, True], range(3), range(3), range(4), range(2), range(8), range(9)))
    assert set(keys) == full                                           # and every combination a bucket
