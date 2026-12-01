"""Which configuration each goal_random episode runs: Success Guided Sampling (SGS, arXiv 2610.12465).

A fixed set of configurations is drawn once (``goal_random.GoalRandom``): per geometry, ``M`` complete problems.
Each keeps its last ``H`` outcomes; its success estimate p is their mean (0.5 before any). At every episode end the
env's next configuration is drawn i.i.d. among its geometry's ``M``:

    w = (p + eps)^(kappa t) (1 - p + eps)^(kappa (1 - t))        a Beta kernel with its mode at success rate t
    P = softmax(log(w + eps) / T)

so configurations near ``t`` are drawn most, and solved or (so far) unsolved ones keep a nonzero share.
"""

from __future__ import annotations

import math

import torch

FOLD, MOVE = 0, 1


class SuccessGuidedSampler:
    def __init__(self, num_groups: int, per_group: int, *, history: int = 100, target: float = 0.5,
                 kappa: float = 1.0, eps: float = 1e-4, temperature: float = 2.0, device="cpu") -> None:
        self.device = torch.device(device)
        self.G, self.M, self.H = int(num_groups), int(per_group), int(history)
        self.t, self.kappa, self.eps, self.T = float(target), float(kappa), float(eps), float(temperature)
        n = self.G * self.M
        self.outcomes = torch.zeros(n, self.H, dtype=torch.bool, device=self.device)  # ring buffers
        self.stamp = torch.full((n, self.H), -1, dtype=torch.long, device=self.device)  # step of each outcome (-1: none)
        self.clock = 0                                                                # steps seen (lockstep on all ranks)
        self.filled = torch.zeros(n, dtype=torch.long, device=self.device)            # outcomes so far (<= H)
        self.head = torch.zeros(n, dtype=torch.long, device=self.device)              # next slot
        self.total = torch.zeros(n, dtype=torch.long, device=self.device)             # episodes ever
        #: ``(M,)`` added to every group's logits: a fixed prior share per bucket (e.g. balance two cases).
        self.prior_logit = torch.zeros(self.M, device=self.device)
        #: ``(M,)`` bool and share: the buckets of ``floor_mask`` get at least ``floor`` of each group's draws together
        #: (scaled up as a block, the others scaled down; see :meth:`probs`). None / 0: off.
        self.floor_mask: torch.Tensor | None = None
        self.floor = 0.0
        #: Pooled across processes by :meth:`sync` (multi-GPU training): ``(3, G * M)`` successes among, and the count
        #: of, each bucket's H most recent outcomes over ALL ranks' envs, and its episodes ever. None: this rank alone.
        self.pooled: torch.Tensor | None = None
        self.world = 1

    def sync(self) -> None:
        """Pool every process's outcomes (``torch.distributed``): per bucket, the H MOST RECENT outcomes across all
        ranks' envs (each rank keeps its own last H, stamped with the step they ended at; the step clock runs in
        lockstep on every rank). A collective: every rank must call it at the same point. One process: nothing."""
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
            return
        W, n, H = int(dist.get_world_size()), self.outcomes.shape[0], self.H
        os_ = [torch.empty(n, H, dtype=torch.uint8, device=self.device) for _ in range(W)]
        ts_ = [torch.empty(n, H, dtype=torch.long, device=self.device) for _ in range(W)]
        dist.all_gather(os_, self.outcomes.to(torch.uint8).contiguous())
        dist.all_gather(ts_, self.stamp.contiguous())
        o, t = torch.cat(os_, dim=1), torch.cat(ts_, dim=1)                # (n, W x H)
        recent = t.topk(H, dim=1).indices                                   # the H latest stamps (-1 = empty, last)
        tv = torch.gather(t, 1, recent)
        valid = tv >= 0
        succ = (torch.gather(o, 1, recent).bool() & valid).sum(dim=1).float()
        tot = self.total.float().clone()
        dist.all_reduce(tot)
        self.pooled, self.world = torch.stack((succ, valid.sum(dim=1).float(), tot)), W

    def counts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(G * M,)`` episodes ever and outcomes in the window(s): pooled over ranks once synced, else this rank's."""
        if self.pooled is not None:
            return self.pooled[2], self.pooled[1]
        return self.total.float(), self.filled.float()

    def p(self) -> torch.Tensor:
        """``(G * M,)`` success estimate: mean of the last H outcomes (pooled over ranks once synced), 0.5 before any."""
        if self.pooled is not None:
            s, n = self.pooled[0], self.pooled[1]
        else:
            s, n = self.outcomes.sum(dim=1).float(), self.filled.float()
        return torch.where(n > 0, s / n.clamp(min=1.0), torch.full_like(s, 0.5))

    def probs(self) -> torch.Tensor:
        """``(G, M)`` sampling probabilities within each group."""
        p = self.p().view(self.G, self.M)
        w = (p + self.eps) ** (self.kappa * self.t) * (1.0 - p + self.eps) ** (self.kappa * (1.0 - self.t))
        pr = torch.softmax(torch.log(w + self.eps) / self.T + self.prior_logit, dim=1)
        if self.floor_mask is not None and self.floor > 0.0:
            m = self.floor_mask.to(pr.device)
            share = pr[:, m].sum(dim=1, keepdim=True)                        # (G, 1) the block's share now
            low = share < self.floor
            up = torch.where(low, self.floor / share.clamp(min=1e-12), torch.ones_like(share))
            down = torch.where(low, (1.0 - self.floor) / (1.0 - share).clamp(min=1e-12), torch.ones_like(share))
            pr = torch.where(m.unsqueeze(0), pr * up, pr * down)
        return pr

    def draw(self, groups: torch.Tensor, allowed: torch.Tensor | None = None) -> torch.Tensor:
        """``(n,)`` a bucket (global index) for each of ``groups`` ``(n,)``; ``allowed`` ``(n, M)`` bool: buckets an
        env may not run (e.g. a material its sheet cannot hold folded) get probability 0."""
        g = groups.to(self.device, torch.long)
        pr = self.probs()[g]
        if allowed is not None:
            pr = pr * allowed.to(pr.dtype)
        j = torch.multinomial(pr, 1).squeeze(1)
        return g * self.M + j

    def tick(self) -> None:
        """One env step (every rank, every step): the stamp the next outcomes get."""
        self.clock += 1

    def record(self, configs: torch.Tensor, success: torch.Tensor) -> None:
        """Append the outcomes of the episodes that ran ``configs`` (``-1``: none, skipped)."""
        c = configs.to(self.device, torch.long)
        ok = c >= 0
        c, y = c[ok], success.to(self.device)[ok].bool()
        if c.numel() == 0:
            return
        # Several episodes of one configuration in one call: each takes the next slot of its ring.
        order = torch.argsort(c, stable=True)
        c, y = c[order], y[order]
        first = torch.ones_like(c, dtype=torch.bool)
        first[1:] = c[1:] != c[:-1]
        start = torch.cumsum(first.long(), 0) - 1
        idx_in_run = torch.arange(c.numel(), device=self.device) - torch.nonzero(first).flatten()[start]
        slot = (self.head[c] + idx_in_run) % self.H
        self.outcomes[c, slot] = y
        self.stamp[c, slot] = self.clock
        cnt = torch.zeros_like(self.head).index_add_(0, c, torch.ones_like(c))
        self.head = (self.head + cnt) % self.H
        self.filled = (self.filled + cnt).clamp(max=self.H)
        self.total += cnt

    def stats(self, case: torch.Tensor) -> dict[str, float]:
        """``case`` ``(G * M,)`` FOLD / MOVE of each configuration."""
        p, seen = self.p(), self.filled > 0
        pr = self.probs().view(-1) / self.G                                 # share of all draws
        out = {"goal_sgs/move_share": float(pr[case == MOVE].sum()),
               "goal_sgs/configs_seen": float(seen.float().mean()),
               "goal_sgs/episodes": float(self.total.sum())}
        for name, k in (("fold", FOLD), ("move", MOVE)):
            m = (case == k) & seen
            out[f"goal_sgs/{name}_success"] = float(p[m].mean()) if bool(m.any()) else float("nan")
            out[f"goal_sgs/{name}_solved_frac"] = float((p[m] >= 0.9).float().mean()) if bool(m.any()) else float("nan")
        return out


def fold_holds(k_fold: torch.Tensor, areal_density: torch.Tensor, length: torch.Tensor, width: torch.Tensor,
               margin: float = 0.8) -> torch.Tensor:
    """``(N,)`` bool: a half fold stays shut under its own weight -- the fold hinge's torque at 180 deg (k pi, rest
    angle 0) below ``margin`` x the folded half's gravity torque about the crease (m g L/4, m = w L W / 2)."""
    m_half = areal_density * length * width * 0.5
    return k_fold * math.pi < margin * m_half * 9.81 * length * 0.25


def geometry_bins(shape_idx, length, slab, num_shapes: int, length_range, thickness_range,
                  size_bins: int = 3, thickness_bins: int = 3, width=None, width_range=None,
                  width_bins: int = 3) -> tuple[torch.Tensor, int]:
    """``((N,) bin, num bins)``: design x length bin x slab bin (equal-width bins over the configured ranges)."""
    s = torch.as_tensor(shape_idx, dtype=torch.long)

    def bin_of(x, lo_hi, k):
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        x = torch.as_tensor(x, dtype=torch.float32)
        if hi <= lo:
            return torch.zeros_like(x, dtype=torch.long)
        return ((x - lo) / (hi - lo) * k).floor().long().clamp(0, k - 1)

    lb, tb = bin_of(length, length_range, size_bins), bin_of(slab, thickness_range, thickness_bins)
    # Width (the sheet's extent along the hinge lines): a third size bin when given; without it, as before.
    nw = int(width_bins) if (width is not None and width_range is not None and int(width_bins) > 1) else 1
    wb = bin_of(width, width_range, nw) if nw > 1 else torch.zeros_like(lb)
    return ((s * size_bins + lb) * nw + wb) * thickness_bins + tb, int(num_shapes) * size_bins * nw * thickness_bins
