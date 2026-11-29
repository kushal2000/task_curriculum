"""Success Guided Sampling over the goal_random buckets (mdp/goal_curriculum.py): pure torch, no simulator."""

from __future__ import annotations

import math

import torch

from isaacsimenvs.tasks.cloth.mdp.goal_curriculum import SuccessGuidedSampler, fold_holds, geometry_bins


def test_unseen_buckets_are_uniform_and_the_prior_balances_cases():
    s = SuccessGuidedSampler(2, 108, history=100)
    s.prior_logit[96:] = math.log(96 / 12)          # 96 fold + 12 move buckets, balanced as goal_random does
    pr = s.probs()
    assert torch.allclose(pr[:, :96].sum(1), torch.full((2,), 0.5), atol=1e-5)
    assert torch.allclose(pr[:, :96], pr[:, :1].expand(-1, 96))


def test_record_fills_rings_and_estimates_success():
    s = SuccessGuidedSampler(1, 3, history=4)
    s.record(torch.tensor([0, 0, 0, 1]), torch.tensor([True, True, False, True]))
    assert s.filled.tolist() == [3, 1, 0]
    assert torch.allclose(s.p(), torch.tensor([2 / 3, 1.0, 0.5]))
    s.record(torch.tensor([0, 0, 0]), torch.tensor([False, False, False]))   # slots 3, 0, 1: the ring wraps
    assert int(s.filled[0]) == 4 and int(s.total[0]) == 6
    assert float(s.p()[0]) == 0.0                   # the last 4 outcomes: F (slot 2) and the three new F
    s.record(torch.tensor([-1]), torch.tensor([True]))  # -1: no bucket, skipped
    assert int(s.total.sum()) == 7


def test_kernel_prefers_medium_and_never_drops_to_zero():
    s = SuccessGuidedSampler(1, 3, history=10)
    s.record(torch.tensor([0] * 10 + [1] * 10 + [2] * 10),
             torch.tensor([True] * 10 + [True] * 5 + [False] * 5 + [False] * 10))
    pr = s.probs()[0]                               # p = 1.0, 0.5, 0.0
    assert pr[1] > pr[0] and pr[1] > pr[2]
    assert float(pr.min()) > 0.05                   # T = 2: a solved bucket keeps ~1/7 the share of a 50% one
    assert math.isclose(float(pr[0] / pr[1]), float(pr[2] / pr[1]), rel_tol=1e-3)


def test_masked_buckets_are_never_drawn():
    s = SuccessGuidedSampler(1, 5)
    allowed = torch.tensor([[True, False, True, False, True]]).expand(2000, -1)
    k = s.draw(torch.zeros(2000, dtype=torch.long), allowed)
    assert set(k.tolist()) <= {0, 2, 4}
    assert len(set(k.tolist())) == 3


def test_draw_returns_global_indices_of_the_env_group():
    s = SuccessGuidedSampler(3, 4)
    g = torch.tensor([0, 1, 2, 2])
    k = s.draw(g)
    assert ((k // 4) == g).all()


def test_geometry_bins():
    b, n = geometry_bins([0, 0, 1, 3], [0.10, 0.25, 0.17, 0.249], [0.001, 0.005, 0.003, 0.0049], 4,
                         [0.10, 0.25], [0.001, 0.005])
    assert n == 36 and b.tolist() == [0, 8, 13, 35]


def test_geometry_bins_with_width():
    # design x length x width x slab, 3 bins each: 4 x 27 = 108; width splits sheets of one length and slab
    b, n = geometry_bins([0, 0, 0, 3], [0.10, 0.10, 0.25, 0.249], [0.001, 0.001, 0.005, 0.0049], 4,
                         [0.10, 0.25], [0.001, 0.005], width=[0.10, 0.25, 0.17, 0.249], width_range=[0.10, 0.25])
    assert n == 108 and b.tolist() == [0, 6, 23, 107]
    # width_bins 1: exactly the old bins
    b1, n1 = geometry_bins([0, 0, 1, 3], [0.10, 0.25, 0.17, 0.249], [0.001, 0.005, 0.003, 0.0049], 4,
                           [0.10, 0.25], [0.001, 0.005], width=[0.1, 0.2, 0.15, 0.2], width_range=[0.10, 0.25],
                           width_bins=1)
    assert n1 == 36 and b1.tolist() == [0, 8, 13, 35]


def test_fold_holds_matches_the_measured_box2_threshold():
    w, L, W = torch.tensor(0.2), torch.tensor(0.10), torch.tensor(0.10)
    k = lambda c: w * 9.81 * c ** 3 * 3.9 * (W / L)  # noqa: E731
    assert bool(fold_holds(k(torch.tensor(0.008)), w, L, W))
    assert not bool(fold_holds(k(torch.tensor(0.04)), w, L, W))
