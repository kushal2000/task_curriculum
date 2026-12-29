"""Episodes that start from a bank of stored states (``reset.bank``). Simulator-free.

The bank (experiments/dec22_reset_bank/merge_bank.py) holds scripted states of one sheet shape at every sheet size, or of
several shapes (a design made as one shape per size bin): the hand on its way to an edge, at the edge, or holding the moving part
lifted, each with the joint targets that hold it. Its states are in families (a pose, flat or lifted), the families in groups
("pinch" / "lift"). At a reset an env draws a group (``group_weights``), then one of that group's families or the usual start
from home, then a state of that family made on its own shape whose sheet is within ``size_tolerance`` of its own, in any of the
fold directions the family has at that size.

Families, and the states within a family, are drawn by success-guided sampling (SGS: "A Balanced Data Diet", arXiv 2610.12465,
Sec. 3.2 and App. B.2): a fold rate ``p`` gets the Beta-shaped weight ``w = (p + eps)^(k t) (1 - p + eps)^(k (1 - t))`` (target
rate ``t``, concentration ``k``) and is drawn with probability proportional to ``(max(w, eps) + eps)^(1 / T)`` -- the paper's
softmax over ``log w`` at temperature ``T``. The paper keeps the last ``H`` outcomes of every configuration and draws over all
of them; here that is each stored state (``sgs_history``; no outcome yet: p = 0.5, the paper does not say), drawn within its
family, and the families are drawn by the same rule on their running fold rates -- so every family starts with the same share
however many states it holds (Yibo, 12-27). ``home_share`` fixes the share of the starts from home, ``flat_share`` that of
the flat families together (split among them by the same rule).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["BankStates", "ResetBank", "START_HOME", "START_FLAT", "START_LIFTED"]

HOME = 0   # the family index of the usual start; the bank's families follow, shifted by one
#: Where an episode starts: the usual start from home, a flat state of the bank (the hand at the edge of the sheet
#: lying flat, or on its way there), any other state of the bank (the moving part held up).
START_HOME, START_FLAT, START_LIFTED = 0, 1, 2


@dataclass
class BankStates:
    env_ids: torch.Tensor        # (n,) the envs that start from the bank
    joint_pos: torch.Tensor      # (n, J) Lab order
    joint_targets: torch.Tensor  # (n, J)
    sheet_root: torch.Tensor     # (n, 7) the sheet articulation's root, env frame, xyzw
    hinge_pos: torch.Tensor      # (n, hinges)


class ResetBank:
    def __init__(self, cfg, env_size: torch.Tensor, envs_of_shape, device) -> None:
        """``env_size`` (N,) each env's sheet side [m]; ``envs_of_shape(name)`` (N,) bool, the envs that carry that shape."""
        bank = torch.load(cfg.path, weights_only=False)
        # One shape ("shape"), or several with each state's own ("shapes", "shape_id").
        self.shapes = list(bank["shapes"]) if "shapes" in bank else [bank["shape"]]
        N = env_size.numel()
        env_shape = torch.full((N,), -1, dtype=torch.long, device=device)   # which of the bank's shapes an env carries
        for s, name in enumerate(self.shapes):
            env_shape[envs_of_shape(name)] = s
        self.env_shape = env_shape
        eligible = env_shape >= 0
        used = bank["family"] >= 0
        order = torch.argsort(bank["size"][used])                 # by size: an env's candidates are one run of rows
        take = lambda k: bank[k][used][order].to(device)          # noqa: E731
        self.joint_pos, self.joint_targets = take("joint_pos"), take("joint_targets")
        self.sheet_root, self.hinge_pos = take("sheet_root"), take("hinge_pos")
        family, direction, size = take("family"), take("direction").long(), take("size")
        shape_id = take("shape_id").long() if "shape_id" in bank else torch.zeros_like(family)
        self.names = ["home"] + [f["name"] for f in bank["families"]]
        groups = sorted(cfg.group_weights)
        unknown = {f["group"] for f in bank["families"]} - set(groups)
        if unknown:
            raise ValueError(f"reset.bank.group_weights has no weight for the bank's groups {sorted(unknown)}")
        S, F, D = len(self.shapes), len(bank["families"]), int(direction.max()) + 1
        #: (groups, 1 + F) which families a group draws from: its own and home.
        self.in_group = torch.zeros(len(groups), 1 + F, device=device)
        self.in_group[:, HOME] = 1.0
        for f, fam in enumerate(bank["families"]):
            self.in_group[groups.index(fam["group"]), 1 + f] = 1.0
        self.group_weights = torch.tensor([float(cfg.group_weights[g]) for g in groups], device=device)
        # Per env, family and direction: the rows [lo, hi) of that family's states on the env's shape, within the size tolerance.
        self.rows, self.lo = [], torch.zeros(N, F, D, dtype=torch.long, device=device)
        self.hi = torch.zeros_like(self.lo)
        tol = float(cfg.size_tolerance)
        for s in range(S):
            envs = env_shape == s
            for f in range(F):
                for d in range(D):
                    rows = torch.nonzero((shape_id == s) & (family == f) & (direction == d)).flatten()
                    self.lo[envs, f, d] = torch.searchsorted(size[rows], env_size[envs] - tol)
                    self.hi[envs, f, d] = torch.searchsorted(size[rows], env_size[envs] + tol, right=True)
                    self.rows.append(rows)
        self.hi[~eligible] = 0
        self.offset = torch.tensor([0] + [r.numel() for r in self.rows], device=device).cumsum(0)[:-1].view(S, F, D)
        self.rows = torch.cat(self.rows)
        self.fold_rate = torch.full((1 + F,), 0.5, device=device)
        self.episodes, self.next_report = 0, 500_000
        self.home_share = None if cfg.home_share is None else float(cfg.home_share)
        self.flat_share = None if cfg.flat_share is None else float(cfg.flat_share)
        if (self.home_share or 0.0) + (self.flat_share or 0.0) >= 1.0:
            raise ValueError(f"reset.bank: home_share + flat_share must stay under 1, got {self.home_share} + {self.flat_share}")
        #: (1 + F,) 1 for the flat families (the hand at the edge of the sheet lying flat, or on its way there).
        self.is_flat = torch.tensor([0.0] + [float(f["name"].endswith("flat")) for f in bank["families"]], device=device)
        self.window = float(cfg.sgs_window)
        self.target, self.concentration = float(cfg.sgs_target), float(cfg.sgs_concentration)
        self.eps, self.temperature = float(cfg.sgs_eps), max(float(cfg.sgs_temperature), 1.0)
        # Per stored state (in `rows` order): its last H outcomes, how many it has had, and the row each env is running.
        self.history = torch.zeros(self.rows.numel(), int(cfg.sgs_history), dtype=torch.bool, device=device)
        self.outcomes = torch.zeros(self.rows.numel(), dtype=torch.long, device=device)
        self.folds = torch.zeros(self.rows.numel(), dtype=torch.long, device=device)   # of the kept outcomes
        self.state = torch.full((N,), -1, dtype=torch.long, device=device)
        self.family = torch.full((N,), -1, dtype=torch.long, device=device)      # of each env's running episode; -1: none yet
        n_dir = (self.hi > self.lo).sum(-1)
        print(f"[reset bank] {int(used.sum())} states of {', '.join(self.shapes)} in {F} families; {int(eligible.sum())} of {N} envs carry such a shape, "
              f"families with a state per env: {float((n_dir > 0).sum(-1).float().mean()):.1f} of {F}", flush=True)

    def record(self, env_ids: torch.Tensor, folded: torch.Tensor) -> None:
        """The episodes of ``env_ids`` have ended, ``folded`` (n,) bool: their families' fold rates move."""
        family = self.family[env_ids]
        known = family >= 0
        count = torch.zeros_like(self.fold_rate).index_add_(0, family[known], torch.ones_like(folded[known], dtype=torch.float32))
        folds = torch.zeros_like(self.fold_rate).index_add_(0, family[known], folded[known].float())
        step = 1.0 - (1.0 - 1.0 / self.window) ** count                         # `count` episodes of a running mean
        self.fold_rate += step * (folds / count.clamp(min=1.0) - self.fold_rate)
        state = self.state[env_ids]
        ran, state = folded[state >= 0], state[state >= 0]
        state, inverse = torch.unique(state, return_inverse=True)               # two envs on one state: one outcome is kept
        ran = ran[torch.zeros_like(state).scatter_(0, inverse, torch.arange(inverse.numel(), device=inverse.device))]
        slot = self.outcomes[state] % self.history.shape[1]
        self.folds[state] += ran.long() - self.history[state, slot].long()
        self.history[state, slot] = ran
        self.outcomes[state] += 1
        self.episodes += int(known.sum())
        if self.episodes >= self.next_report:                                   # the run's log: every family's rate and share
            self.next_report += 500_000
            rows = ", ".join(f"{name} {rate:.2f}/{share:.3f}" for name, rate, share in zip(self.names, self.fold_rate.tolist(), self.shares().tolist()))
            print(f"[reset bank] {self.episodes} episodes, fold rate / share of resets: {rows}", flush=True)

    def episode_final(self, folded: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-episode values for the logger (it averages over the finished episodes): the share of the episodes that
        started from home / a flat-stage state / a low state / a lifted state, and fold x [started there] -- so
        ``fold_from_<start> / start_<start>`` is the fold rate of that start."""
        home = self.family == HOME
        kind = lambda k: torch.tensor([name.endswith(k) for name in self.names], device=folded.device)[self.family.clamp(min=0)] & ~home  # noqa: E731
        out = {}
        for name, on in (("home", home), ("bank_flat", kind("flat")), ("bank_low", kind("low")), ("bank_lifted", kind("lifted"))):
            out[f"start_{name}"] = on.float()
            out[f"fold_from_{name}"] = (on & folded).float()
        return out

    def start_kind(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) where the running episode of each of ``env_ids`` started: ``START_HOME`` / ``START_FLAT`` / ``START_LIFTED``."""
        family = self.family[env_ids].clamp(min=HOME)
        kind = torch.where(self.is_flat[family] > 0, START_FLAT, START_LIFTED)
        return torch.where(family == HOME, START_HOME, kind)

    def sgs_weight(self, rate: torch.Tensor) -> torch.Tensor:
        """The SGS sampling weight of fold rates ``rate`` (module doc)."""
        k, t = self.concentration, self.target
        w = (rate + self.eps) ** (k * t) * (1.0 - rate + self.eps) ** (k * (1.0 - t))
        return (w.clamp(min=self.eps) + self.eps) ** (1.0 / self.temperature)

    def _weights(self, in_group: torch.Tensor) -> torch.Tensor:
        """(..., 1 + F) each family's weight where ``in_group`` (..., 1 + F) allows it; home at ``home_share`` and the
        flat families together at ``flat_share`` where set. A fixed share is of the resets of an env that has the other
        families too: where it has none of them, what it has is drawn as it comes."""
        weight = self.sgs_weight(self.fold_rate) * in_group
        is_home = torch.zeros_like(self.is_flat)
        is_home[HOME] = 1.0
        fixed = [(is_class, share) for is_class, share in ((is_home, self.home_share), (self.is_flat, self.flat_share)) if share is not None]
        if not fixed:
            return weight
        is_free = 1.0 - sum(is_class for is_class, _ in fixed)                  # the families the fold rates alone decide
        free_total = (weight * is_free).sum(-1, keepdim=True)
        free_share = 1.0 - sum(share for _, share in fixed)
        for is_class, share in fixed:
            class_total = (weight * is_class).sum(-1, keepdim=True)
            scale = torch.where((free_total > 0) & (class_total > 0), free_total * share / free_share / class_total.clamp(min=1e-12),
                                torch.ones_like(class_total))
            weight = weight * (1.0 + is_class * (scale - 1.0))
        return weight

    def shares(self) -> torch.Tensor:
        """(1 + F,) the share of the resets each family gets where every family has a state."""
        weight = self._weights(self.in_group)
        return (self.group_weights[:, None] * weight / weight.sum(-1, keepdim=True)).sum(0) / self.group_weights.sum()

    def draw(self, env_ids: torch.Tensor) -> BankStates:
        """The start of ``env_ids``: sets each one's family, returns the stored states of those that start from the bank."""
        n = env_ids.numel()
        lo, hi = self.lo[env_ids], self.hi[env_ids]
        has = hi > lo                                                            # (n, F, D)
        group = torch.multinomial(self.group_weights, n, replacement=True)
        in_group = self.in_group[group]
        in_group[:, 1:] *= has.any(-1)
        weight = self._weights(in_group)
        family = torch.multinomial(weight, 1).squeeze(1)
        self.family[env_ids] = family
        on = family != HOME
        f = family[on] - 1
        lo, hi, has = lo[on, f], hi[on, f], has[on, f]                           # (m, D)
        d = torch.multinomial(has.float(), 1).squeeze(1)
        m = torch.arange(f.numel(), device=f.device)
        # The candidates of each env: `length` states in a row, drawn by their own fold rates.
        first, length = self.offset[self.env_shape[env_ids[on]], f, d] + lo[m, d], hi[m, d] - lo[m, d]
        k = torch.arange(int(length.max()) if f.numel() else 0, device=f.device)
        cand = (first[:, None] + k).clamp(max=self.rows.numel() - 1)             # (m, longest)
        seen = self.outcomes[cand].clamp(max=self.history.shape[1])
        rate = torch.where(seen > 0, self.folds[cand] / seen.clamp(min=1), torch.full_like(seen, 0.5, dtype=torch.float32))
        state = cand[m, torch.multinomial(self.sgs_weight(rate) * (k < length[:, None]), 1).squeeze(1)] if f.numel() else first
        self.state[env_ids] = -1
        self.state[env_ids[on]] = state
        row = self.rows[state]
        return BankStates(env_ids[on], self.joint_pos[row], self.joint_targets[row], self.sheet_root[row].clone(), self.hinge_pos[row])
