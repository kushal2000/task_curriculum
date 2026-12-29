"""Episodes that start from a bank of stored states (``reset.bank``). Simulator-free.

**The bank** (made by experiments/dec22_reset_bank/merge_bank.py). A stored state is the hand on its way to an
edge of the sheet, at the edge, or holding the moving part lifted, with the joint targets that hold it. It was made
on one sheet shape, at one sheet size, for one fold direction. The states belong to *families* (one hand pose, on the
flat or on the lifted sheet), and the families to *groups* ("pinch" / "lift").

**A reset** draws, for every env:

1. a group (``group_weights``);
2. one of the group's families, or the usual start from home;
3. a fold direction, among those the family has for this env;
4. a stored state of that family and direction, made on the env's own shape and within ``size_tolerance`` of its size.

**Success-guided sampling** (SGS: "A Balanced Data Diet", arXiv 2610.12465, Sec. 3.2 and App. B.2) sets the odds in
steps 2 and 4: starts that fold about half the time are drawn most, starts that always or never fold least
(:meth:`ResetBank.sgs_weight`). Step 2 uses each family's running fold rate, step 4 each state's fold rate over its last
``sgs_history`` episodes. The paper draws over all states at once; here the family comes first, so that at the start
every family gets the same share, however many states it holds (Yibo, 12-27). ``home_share`` and ``flat_share`` fix
the share of the starts from home and of the flat families together.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["BankStates", "ResetBank", "START_HOME", "START_FLAT", "START_LIFTED"]

#: Family index of the usual start. The bank's own families follow, from 1.
HOME = 0
#: Where an episode starts: the usual start from home, a flat state of the bank (the hand at the edge of the sheet
#: lying flat, or on its way there), any other state of the bank (the moving part held up).
START_HOME, START_FLAT, START_LIFTED = 0, 1, 2
#: The fold rate of a family or a state without any episode yet.
UNKNOWN_FOLD_RATE = 0.5
#: Print every family's fold rate and share once per this many episodes.
REPORT_EVERY = 500_000


@dataclass
class BankStates:
    env_ids: torch.Tensor        # (n,) the envs that start from the bank
    joint_pos: torch.Tensor      # (n, joints) Lab order
    joint_targets: torch.Tensor  # (n, joints)
    sheet_root: torch.Tensor     # (n, 7) the sheet articulation's root, env frame, xyzw
    hinge_pos: torch.Tensor      # (n, hinges)


class ResetBank:
    def __init__(self, cfg, env_size: torch.Tensor, envs_of_shape, device) -> None:
        """``env_size`` (N,): each env's sheet side [m]. ``envs_of_shape(name)``: (N,) bool, the envs that carry that shape."""
        self.cfg, self.device, self.num_envs = cfg, device, env_size.numel()
        self.home_share = None if cfg.home_share is None else float(cfg.home_share)
        self.flat_share = None if cfg.flat_share is None else float(cfg.flat_share)
        if (self.home_share or 0.0) + (self.flat_share or 0.0) >= 1.0:
            raise ValueError(f"reset.bank: home_share + flat_share must stay under 1, got {self.home_share} + {self.flat_share}")
        bank = torch.load(cfg.path, weights_only=False)
        self._load_families(bank["families"])
        self._load_states(bank)
        self._find_states_of_envs(env_size, envs_of_shape)
        # What the running episode of each env started as; -1: no episode yet, or (state) a start from home.
        self.family = torch.full((self.num_envs,), -1, dtype=torch.long, device=device)
        self.state = torch.full((self.num_envs,), -1, dtype=torch.long, device=device)
        # The fold rates that guide the sampling.
        self.fold_rate = torch.full((len(self.names),), UNKNOWN_FOLD_RATE, device=device)      # per family, home first
        num_states = self.joint_pos.shape[0]
        self.recent_folds = torch.zeros(num_states, int(cfg.sgs_history), dtype=torch.bool, device=device)   # a ring buffer
        self.num_recent_folds = torch.zeros(num_states, dtype=torch.long, device=device)
        self.num_outcomes = torch.zeros(num_states, dtype=torch.long, device=device)          # all, not only the recent ones
        self.num_episodes, self.next_report = 0, REPORT_EVERY

    # ------------------------------------------------------------------ setup

    def _load_families(self, families: list[dict]) -> None:
        """The families' names and kinds, and which of them each group draws from."""
        self.names = ["home"] + [family["name"] for family in families]

        def ends_with(word: str) -> torch.Tensor:
            return torch.tensor([name.endswith(word) for name in self.names], device=self.device)

        self.is_home = torch.arange(len(self.names), device=self.device) == HOME
        self.is_flat = ends_with("flat")
        self.is_low = ends_with("low")
        self.is_lifted = ends_with("lifted")
        groups_in_bank = {family["group"] for family in families}
        unknown = groups_in_bank - set(self.cfg.group_weights)
        if unknown:
            raise ValueError(f"reset.bank.group_weights has no weight for the bank's groups {sorted(unknown)}")
        # A recipe's weights are merged with the default ones, so they can name a group this bank does not have. Drawing
        # it could only give a start from home, on top of home_share.
        groups = sorted(groups_in_bank)
        self.group_weights = torch.tensor([float(self.cfg.group_weights[group]) for group in groups], device=self.device)
        # (groups, 1 + families) bool: a group draws from its own families and home.
        self.in_group = torch.tensor(
            [[True] + [family["group"] == group for family in families] for group in groups], device=self.device)

    def _load_states(self, bank: dict) -> None:
        """The stored states, sorted by shape, then family, direction and size: the states that fit an env in one
        family and direction are then one run of rows."""
        self.shapes = list(bank["shapes"]) if "shapes" in bank else [bank["shape"]]
        family, direction = bank["family"].long(), bank["direction"].long()
        shape = bank["shape_id"].long() if "shape_id" in bank else torch.zeros_like(family)
        num_families = len(bank["families"])
        self.num_directions = int(direction[family >= 0].max()) + 1
        used = torch.nonzero(family >= 0).flatten()                  # family -1: a state no training uses
        used = used[torch.argsort(bank["size"][used])]
        run = (shape * num_families + family) * self.num_directions + direction
        order = used[torch.argsort(run[used], stable=True)]
        self.joint_pos = bank["joint_pos"][order].to(self.device)
        self.joint_targets = bank["joint_targets"][order].to(self.device)
        self.sheet_root = bank["sheet_root"][order].to(self.device)
        self.hinge_pos = bank["hinge_pos"][order].to(self.device)
        self.state_size = bank["size"][order].to(self.device)
        num_runs = len(self.shapes) * num_families * self.num_directions
        self.run_lengths = torch.bincount(run[order], minlength=num_runs).tolist()

    def _find_states_of_envs(self, env_size: torch.Tensor, envs_of_shape) -> None:
        """``first_state`` and ``end_state`` (envs, families, directions): the rows [first, end) of the states on the env's
        shape and within ``size_tolerance`` of its size. Empty for an env whose shape is not in the bank."""
        num_families, tolerance = len(self.names) - 1, float(self.cfg.size_tolerance)
        self.first_state = torch.zeros(self.num_envs, num_families, self.num_directions, dtype=torch.long, device=self.device)
        self.end_state = torch.zeros_like(self.first_state)
        num_envs_in_bank = 0
        run_lengths, run_start = iter(self.run_lengths), 0
        for shape_name in self.shapes:
            envs = envs_of_shape(shape_name)
            num_envs_in_bank += int(envs.sum())
            for family in range(num_families):
                for direction in range(self.num_directions):
                    run_end = run_start + next(run_lengths)
                    sizes = self.state_size[run_start:run_end]
                    first = torch.searchsorted(sizes, env_size[envs] - tolerance)
                    end = torch.searchsorted(sizes, env_size[envs] + tolerance, right=True)
                    self.first_state[envs, family, direction] = run_start + first
                    self.end_state[envs, family, direction] = run_start + end
                    run_start = run_end
        families_per_env = self._has_state().any(dim=-1).sum(dim=-1).float().mean()
        print(f"[reset bank] {len(self.state_size)} states of {', '.join(self.shapes)} in {num_families} families; "
              f"{num_envs_in_bank} of {self.num_envs} envs carry such a shape, families with a state per env: "
              f"{float(families_per_env):.1f} of {num_families}", flush=True)

    def _has_state(self) -> torch.Tensor:
        """(envs, families, directions) bool: whether any stored state fits."""
        return self.end_state > self.first_state

    # ------------------------------------------------------------------ the draw at a reset

    def draw(self, env_ids: torch.Tensor) -> BankStates:
        """Draw how the next episode of ``env_ids`` starts; returns the stored states of those that start from the bank."""
        family = self._draw_family(env_ids)
        from_bank = family != HOME
        bank_envs = env_ids[from_bank]
        state = self._draw_state(bank_envs, family[from_bank])
        self.family[env_ids] = family
        self.state[env_ids] = -1
        self.state[bank_envs] = state
        return BankStates(bank_envs, self.joint_pos[state], self.joint_targets[state], self.sheet_root[state], self.hinge_pos[state])

    def _draw_family(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) a family, or ``HOME``, for each of ``env_ids``."""
        group = torch.multinomial(self.group_weights, env_ids.numel(), replacement=True)
        can_draw = self.in_group[group]                                          # (n, 1 + families)
        can_draw[:, 1:] &= self._has_state()[env_ids].any(dim=-1)
        return torch.multinomial(self._family_weights(can_draw), 1).squeeze(1)

    def _draw_state(self, env_ids: torch.Tensor, family: torch.Tensor) -> torch.Tensor:
        """(n,) a stored state of ``family`` (n,) that fits each of ``env_ids``: first its direction, evenly, then the
        state by its own fold rate."""
        if env_ids.numel() == 0:
            return env_ids
        first, end = self.first_state[env_ids, family - 1], self.end_state[env_ids, family - 1]      # (n, directions)
        direction = torch.multinomial((end > first).float(), 1)
        first, end = first.gather(1, direction), end.gather(1, direction)        # (n, 1)
        # Each env's candidates in a row; the shorter rows are padded, at weight 0.
        most_candidates = int((end - first).max())
        candidates = first + torch.arange(most_candidates, device=self.device)   # (n, most_candidates)
        is_candidate = candidates < end
        candidates = candidates.clamp(max=self.num_outcomes.numel() - 1)
        weight = self.sgs_weight(self._state_fold_rate(candidates)) * is_candidate
        return candidates.gather(1, torch.multinomial(weight, 1)).squeeze(1)

    def _state_fold_rate(self, state: torch.Tensor) -> torch.Tensor:
        num_recent = self.num_outcomes[state].clamp(max=self.recent_folds.shape[1])
        rate = self.num_recent_folds[state] / num_recent.clamp(min=1)
        return torch.where(num_recent > 0, rate, UNKNOWN_FOLD_RATE)

    # ------------------------------------------------------------------ sampling weights

    def sgs_weight(self, fold_rate: torch.Tensor) -> torch.Tensor:
        """The success-guided sampling weight of each fold rate p: (p + eps)^(k t) (1 - p + eps)^(k (1 - t)), highest at the
        target rate t; the concentration k sharpens it, the temperature flattens it (the paper's softmax over log weight)."""
        eps, target, concentration = float(self.cfg.sgs_eps), float(self.cfg.sgs_target), float(self.cfg.sgs_concentration)
        temperature = max(float(self.cfg.sgs_temperature), 1.0)
        weight = (fold_rate + eps) ** (concentration * target) * (1.0 - fold_rate + eps) ** (concentration * (1.0 - target))
        return (weight.clamp(min=eps) + eps) ** (1.0 / temperature)

    def _family_weights(self, can_draw: torch.Tensor) -> torch.Tensor:
        """(..., 1 + families) the sampling weight of home and each family, 0 where ``can_draw`` is False. Home and the
        flat families are scaled to their fixed shares, where set (not where nothing else can be drawn)."""
        weight = self.sgs_weight(self.fold_rate) * can_draw
        fixed_shares = [(which, share) for which, share in ((self.is_home, self.home_share), (self.is_flat, self.flat_share))
                        if share is not None]
        if not fixed_shares:
            return weight
        is_free = ~torch.stack([which for which, _share in fixed_shares]).any(dim=0)      # their fold rates alone decide
        free_share = 1.0 - sum(share for _which, share in fixed_shares)
        free_weight = (weight * is_free).sum(dim=-1, keepdim=True)
        for which, share in fixed_shares:
            fixed_weight = (weight * which).sum(dim=-1, keepdim=True)
            wanted_weight = free_weight * share / free_share
            can_scale = (free_weight > 0) & (fixed_weight > 0)
            scaled = weight * wanted_weight / fixed_weight.clamp(min=1e-12)
            weight = torch.where(which & can_scale, scaled, weight)
        return weight

    def shares(self) -> torch.Tensor:
        """(1 + families,) the share of the resets that home and each family get, in an env that has states of every family."""
        weight = self._family_weights(self.in_group)
        share_in_group = weight / weight.sum(dim=-1, keepdim=True)
        return self.group_weights @ share_in_group / self.group_weights.sum()

    # ------------------------------------------------------------------ the outcomes

    def record(self, env_ids: torch.Tensor, folded: torch.Tensor) -> None:
        """The episodes of ``env_ids`` have ended, ``folded`` (n,) bool: update the fold rates."""
        family, state = self.family[env_ids], self.state[env_ids]
        self._update_family_rates(family[family >= 0], folded[family >= 0])
        self._update_state_rates(state[state >= 0], folded[state >= 0])
        self.num_episodes += int((family >= 0).sum())
        if self.num_episodes >= self.next_report:
            self.next_report += REPORT_EVERY
            rows = ", ".join(f"{name} {rate:.2f}/{share:.3f}" for name, rate, share in zip(self.names, self.fold_rate.tolist(), self.shares().tolist()))
            print(f"[reset bank] {self.num_episodes} episodes, fold rate / share of resets: {rows}", flush=True)

    def _update_family_rates(self, family: torch.Tensor, folded: torch.Tensor) -> None:
        """Move each family's running fold rate by its episodes, a mean over about the last ``sgs_window``."""
        num_families = len(self.names)
        num_ended = torch.bincount(family, minlength=num_families)
        num_folded = torch.bincount(family[folded], minlength=num_families)
        step = 1.0 - (1.0 - 1.0 / float(self.cfg.sgs_window)) ** num_ended                 # 0 for a family without an episode
        self.fold_rate += step * (num_folded / num_ended.clamp(min=1) - self.fold_rate)

    def _update_state_rates(self, state: torch.Tensor, folded: torch.Tensor) -> None:
        """Put each state's outcome in its ring buffer. Of two envs that ran the same state, one outcome counts."""
        state, which_state = torch.unique(state, return_inverse=True)
        episodes = torch.arange(which_state.numel(), device=self.device)
        one_episode = torch.zeros_like(state).scatter_(0, which_state, episodes)
        folded = folded[one_episode]
        slot = self.num_outcomes[state] % self.recent_folds.shape[1]
        self.num_recent_folds[state] += folded.long() - self.recent_folds[state, slot].long()
        self.recent_folds[state, slot] = folded
        self.num_outcomes[state] += 1

    # ------------------------------------------------------------------ what an episode started as

    def start_kind(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) where the running episode of each of ``env_ids`` started: ``START_HOME`` / ``START_FLAT`` / ``START_LIFTED``."""
        family = self.family[env_ids].clamp(min=HOME)
        kind = torch.where(self.is_flat[family], START_FLAT, START_LIFTED)
        return torch.where(family == HOME, START_HOME, kind)

    def episode_final(self, folded: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-episode values for the logger, which averages them over the finished episodes: ``start_<kind>``, whether
        the episode started there, and ``fold_from_<kind>``, whether it also folded. The second mean divided by the first
        is the fold rate of that start."""
        out = {}
        for kind, is_kind in (("home", self.is_home), ("bank_flat", self.is_flat), ("bank_low", self.is_low), ("bank_lifted", self.is_lifted)):
            started_there = is_kind[self.family.clamp(min=0)] & (self.family >= 0)
            out[f"start_{kind}"] = started_there.float()
            out[f"fold_from_{kind}"] = (started_there & folded).float()
        return out
