"""ordered_sym's placements on a synthetic folded box2 stack, pure torch (the two task.py functions, verbatim): the
goal and it turned 180 deg about each of its three axes all pass; a shift still costs."""
import os

import torch

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mdp", "task.py")


def _funcs():
    src = open(SRC).read()
    a, b = src.index("def goal_symmetry_variants"), src.index('@compiled("task.dones")')
    ns = {"torch": torch}
    exec(src[a:b], ns)
    return ns["_ordered_dist"]


def test_all_four_placements_pass():
    od = _funcs()
    res, L, W, t = 9, 0.20, 0.15, 0.002
    X, Y = torch.meshgrid(torch.linspace(-L / 2, L / 2, res), torch.linspace(-W / 2, W / 2, res), indexing="ij")
    f = X > 0
    goal = torch.stack((torch.where(f, -X, X), Y, torch.where(f, torch.full_like(X, 1.5 * t), torch.full_like(X, t / 2))),
                       -1).reshape(1, -1, 3) + torch.tensor([3.0, -2.0, 0.8])
    c = 0.5 * (goal.amax(1) + goal.amin(1))
    R = {"turned (z)": [[-1., 0, 0], [0, -1, 0], [0, 0, 1]], "flipped (y)": [[-1., 0, 0], [0, 1, 0], [0, 0, -1]],
         "flipped (x)": [[1., 0, 0], [0, -1, 0], [0, 0, -1]]}
    d = {k: float(od((goal - c) @ torch.tensor(m).T + c, goal, False, True)) for k, m in R.items()}
    assert float(od(goal, goal, False, True)) < 1e-6
    assert all(v < 1e-5 for v in d.values()), d
    assert float(od(goal + torch.tensor([0.01, 0, 0]), goal, False, True)) > 0.0099   # a shift still costs
