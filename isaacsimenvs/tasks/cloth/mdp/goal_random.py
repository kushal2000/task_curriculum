"""goal_random (``fold_pool.goal_task.placement: random``): each episode's problem and its fixed goal.

Buckets, per geometry bin (design x length x slab: fixed per env, it pools the bin's envs' outcomes):

* fold buckets -- the Cartesian product of ranges: bending length (``fold_c_edges``) x areal density
  (``fold_w_edges``) x bending time (``fold_tau_edges``) x start heading (``fold_yaw_edges_deg``). The sheet starts
  flat; the goal is it folded in place.
* move buckets -- the material product again: bending length x areal density x bending time. The sheet starts
  folded; the goal is the same folded sheet moved by an offset (distance uniform in [0, ``random_max_dist``], any
  direction, a turn uniform in -180..180 deg about the in-place part's centroid), any heading. Bending length only
  below the env's ``c_max`` (the fold holds shut): a move bucket whose bin lies wholly above it is not drawn.

Every episode draws its bucket with Success Guided Sampling (``goal_curriculum.SuccessGuidedSampler``) and every
variable uniformly inside the bucket's ranges; the start position is fitted on the table at that heading
(``fit_on_table``). Not in a bucket, drawn every reset as before: the robot's start joints, the table height.

A move offset is accepted only if the whole goal lies on the table (``fit_margin`` in), within reach (its far edge
at most ``reach_far`` past the table centre) and at least ``random_min_move`` from the start; of 32 candidates the
first that passes is used (none: the episode runs as a fold in place, counted for the move bucket's group as a
fold -- rare). The goal is fixed at reset from the placement itself (the pool's root plate pose; no read-back).

Hooks, called by ``cloth_env._reset_idx`` in this order: :meth:`pre_reset`, :meth:`set_start`, :meth:`start_yaw`
(passed to ``write_sheet``), :meth:`place_goals`, :meth:`set_material` (before the DR draw in ``end_reset``).
"""

from __future__ import annotations

import math

import torch

from .goal_curriculum import FOLD, MOVE, SuccessGuidedSampler, geometry_bins

TRIES = 32


def _rz(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).view(-1, 3, 3)


class GoalRandom:
    def __init__(self, env) -> None:
        self.env = env
        b, cfg = env.backend, env.cfg
        g, fp = cfg.fold_pool.goal_task, cfg.fold_pool
        if not bool(g.on_table) or not bool(getattr(fp, "spawn_on_table", False)):
            raise ValueError("goal_task.placement=random needs goal_task.on_table and fold_pool.spawn_on_table")
        if b.env_shape_np is None:
            raise ValueError("goal_task.placement=random needs fold_pool.one_shape_per_env")
        if b.physics_dr is None or float(cfg.domain_randomization.cloth.bending_length[1]) <= 0.0:
            raise ValueError("goal_task.placement=random needs the fabric DR (domain_randomization.cloth.bending_length)")
        self.g, self.cfg, self.gt = g, cfg, b.goal_tasks
        dev, n = env.device, env.num_envs
        self.device = dev
        wr = getattr(fp, "width_range", None)
        self.by_geometry = bool(getattr(g, "sgs_group_by_geometry", True))
        if self.by_geometry:
            self.geo, G = geometry_bins(b.env_shape_np, b.env_size_np, b.env_slab_np, len(b.shapes), fp.length_range,
                                        fp.thickness_range, width=b.env_width_np if wr is not None else None,
                                        width_range=wr, width_bins=int(getattr(g, "geometry_width_bins", 3)),
                                        size_bins=int(getattr(g, "geometry_length_bins", 3)),
                                        thickness_bins=int(getattr(g, "geometry_slab_bins", 3)))
        else:   # one set of buckets for every geometry
            self.geo, G = torch.zeros(n, dtype=torch.long), 1
        self.geo = self.geo.to(dev)
        self.design_names = [str(d) for d in (getattr(g, "design_buckets", None) or [])]
        self.D = max(1, len(self.design_names))
        if self.D > 1 and getattr(b, "emu", None) is None:
            raise ValueError("goal_task.design_buckets needs fold_pool.shapes [strips8-top-both] (design emulation)")
        self.nb = max(1, int(getattr(g, "start_xy_bins", 1)))   # start-position bins per axis
        self.nxy = self.nb * self.nb
        e = lambda k: torch.as_tensor([float(v) for v in getattr(g, k)], device=dev)  # noqa: E731
        self.c_e, self.w_e, self.tau_e = e("fold_c_edges"), e("fold_w_edges"), e("fold_tau_edges")
        self.yaw_e = torch.deg2rad(e("fold_yaw_edges_deg"))
        self.nc, self.nw, self.nt, self.ny = (len(x) - 1 for x in (self.c_e, self.w_e, self.tau_e, self.yaw_e))
        self.Mt = self.nc * self.nw * self.nt                    # material buckets
        self.My = self.ny if bool(getattr(g, "move_yaw_buckets", False)) else 1   # move heading bins
        self.Mxy = self.nxy if bool(getattr(g, "move_xy_buckets", False)) else 1   # move start-position bins
        # A bucket, within its case: ((((design x c) x w) x tau) x heading) x start cell (see decode()).
        self.F = self.D * self.Mt * self.ny * self.nxy           # fold buckets per group
        self.K = self.F + self.D * self.Mt * self.My * self.Mxy   # + move buckets: F..K-1
        grp = "one group shared by every geometry" if not self.by_geometry else (
            f"{G} geometry bins (design x length x width x slab; width bins {int(getattr(g, 'geometry_width_bins', 3))})")
        print(f"[goal_random] SGS: {grp} x {self.K} buckets ({self.F} fold, {self.K - self.F} move; designs "
              f"{self.design_names or 'fixed per env'}, start cells {self.nb}x{self.nb})", flush=True)
        # sgs_history: each bucket's estimate is its sgs_history MOST RECENT outcomes across all envs of all GPUs
        # (sampler.sync, every 16 steps; each GPU keeps its own last sgs_history, stamped with the step).
        self.sampler = SuccessGuidedSampler(G, self.K, history=int(g.sgs_history), target=g.sgs_target, kappa=g.sgs_kappa,
                                            eps=g.sgs_eps, temperature=g.sgs_temperature, device=dev)
        fl = float(getattr(g, "sgs_min_fold_share", 0.0) or 0.0)
        if fl > 0.0:   # fold-in-place buckets get at least this share of the draws together (see the config)
            self.sampler.floor_mask = torch.arange(self.K, device=dev) < self.F
            self.sampler.floor = fl
            print(f"[goal_random] SGS: fold-in-place buckets get at least {fl:.0%} of the draws", flush=True)
        # No prior: all K buckets weigh the same until their success estimates differ (96 fold + 12 move: moves start at
        # 12 / 108 of the draws); SGS decides the fold / move mix from there.
        self.bucket = torch.full((n,), -1, dtype=torch.long, device=dev)   # global bucket index this episode
        self.case = torch.zeros(n, dtype=torch.long, device=dev)
        self.yaw = torch.zeros(n, device=dev)
        self.offset_dist = torch.zeros(n, device=dev)
        self.offset_yaw = torch.zeros(n, device=dev)
        self.slab = torch.as_tensor(b.env_slab_np, dtype=torch.float32, device=dev)
        self.length = torch.as_tensor(b.env_size_np, dtype=torch.float32, device=dev)
        self.width = torch.as_tensor(b.env_width_np, dtype=torch.float32, device=dev)
        r = torch.tensor([float(v) for v in fp.reach_shift], device=dev)
        self.reach_dir = r / r.norm().clamp(min=1e-9)
        self.c_max = self._c_max()
        gt = self.gt
        gt.fixed_R = torch.eye(3, device=dev).repeat(n, 1, 1)
        gt.fixed_t = torch.zeros(n, 3, device=dev)
        gt.fixed_on = torch.zeros(n, dtype=torch.bool, device=dev)
        b.material_fixed = {k: torch.ones(n, device=dev) for k in ("c", "mass", "tau")}
        b.start_u = torch.zeros(n, 2, device=dev) if self.nb > 1 else None   # the start cell's position, [-1, 1]^2
        self._dec_all = self.decode(torch.arange(self.K, device=dev))
        # Partial folds (fold_frac_edges): a fraction bin per fold episode from its own sampler (per geometry group);
        # bins [e0, e1), ..., [e_{n-1}, 1) uniform inside, then the full fold (f = 1 exactly). Evaluation: full only.
        fe = getattr(g, "fold_frac_edges", None)
        self.frac_e = None
        if fe and not bool(getattr(g, "random_fold_only", False)):
            self.frac_e = torch.as_tensor([float(v) for v in fe], device=dev)
            # From 0 allowed: near f = 0 the flat start already meets the tolerance (a free success; SGS draws it less).
            if not (0.0 <= float(self.frac_e[0]) and float(self.frac_e[-1]) == 1.0 and bool((self.frac_e.diff() > 0).all())):
                raise ValueError(f"fold_frac_edges must rise from 0 or more to 1.0, got {list(fe)}")
            self.nf = len(fe)                                    # len - 1 partial bins + the full fold
            self.frac_sampler = SuccessGuidedSampler(G, self.nf, history=int(g.sgs_history), target=g.sgs_target,
                                                     kappa=g.sgs_kappa, eps=g.sgs_eps, temperature=g.sgs_temperature,
                                                     device=dev)
            self.frac_bin = torch.full((n,), -1, dtype=torch.long, device=dev)   # global (group x bin); -1: none
            gt.frac = torch.ones(n, device=dev)
            self.frac_names = [f"f{float(self.frac_e[i]):g}-{float(self.frac_e[i + 1]):g}" for i in range(self.nf - 1)]
            self.frac_names.append("full")
            print(f"[goal_random] partial folds: fraction bins {self.frac_names} (own SGS per geometry group)", flush=True)

    def decode(self, local: torch.Tensor) -> dict[str, torch.Tensor]:
        """A bucket's (local index within its group) parts: move (bool), design d, c / w / tau bins, heading bin yi,
        start cell xi (row-major ix * nb + iy)."""
        move = local >= self.F
        r = torch.where(move, local - self.F, local)
        X = torch.where(move, torch.full_like(r, self.Mxy), torch.full_like(r, self.nxy))
        Y = torch.where(move, torch.full_like(r, self.My), torch.full_like(r, self.ny))
        xi = r % X
        r = r // X
        yi = r % Y
        r = r // Y
        ti = r % self.nt
        r = r // self.nt
        wi = r % self.nw
        r = r // self.nw
        ci = r % self.nc
        d = r // self.nc
        return {"move": move, "d": d, "ci": ci, "wi": wi, "ti": ti, "yi": yi, "xi": xi}

    # ------------------------------------------------------------------ the fold-holds limit

    def _c_max(self) -> torch.Tensor:
        """``(N,)`` the largest bending length whose fold stays shut on each env's sheet: the fold hinge
        k = w g c^3 x design correction x crease factor x ratio; holds iff k pi < margin x (w L W / 2) g L / 4 --
        w cancels: c^3 < margin L^2 W / (8 pi corr fac ratio)."""
        b, gt, dr = self.env.backend, self.gt, self.env.backend.physics_dr
        table = getattr(self.g, "hold_limit_table", None)
        if table:
            return self._c_max_measured(str(table))
        if self.D > 1 or getattr(self.cfg.fold_pool, "emulate_design", None):
            # The analytic limit knows only real designs: no limit (a hold audit measures it; training sets the table).
            print("[goal_random] WARNING emulated designs without hold_limit_table: NO hold limit (every bending length "
                  "allowed) -- only for measuring the limits", flush=True)
            return torch.full((self.env.num_envs, self.D), float(self.c_e[-1]) * 10.0, device=self.device)
        rd = self.cfg.domain_randomization.cloth
        corr = __import__("isaacsimenvs.tasks.cloth.mdp.geometry.fold_shapes", fromlist=["x"]).bending_corrections(rd.design_bending_correction)
        n = self.env.num_envs
        denom = torch.ones(n, device=self.device)
        fold_j = gt.m_q[gt.task, 0].argmax(dim=1)
        active = b.pool.active.to(self.device)
        for s, sh in enumerate(b.shapes):
            on = (active == s).nonzero().flatten()
            if on.numel() == 0:
                continue
            fac = dr.hinge_factor[s].to(self.device)[fold_j[on]]
            ratio = dr.hinge_ratio[s].to(self.device)[on, fold_j[on]]
            denom[on] = float(corr.get(sh.name, 1.0)) * fac * ratio
        m = float(self.g.random_hold_margin)
        c = (m * self.length ** 2 * self.width / (8 * math.pi * denom)).clamp(min=0) ** (1.0 / 3.0)
        lo = float(self.c_e[0])
        if bool((c <= lo).any()):
            print(f"[goal_random] {int((c <= lo).sum())} envs cannot hold any fold in the bending-length range: "
                  "their moves use the softest material", flush=True)
        return c.clamp(min=lo * 1.0001).unsqueeze(1)

    def _c_max_measured(self, path: str) -> torch.Tensor:
        """``(N, D)`` each env's measured hold limit from ``hold_limit_table`` (matched on design, length, width, slab),
        per bucket design (``design_buckets``; else the env's own design, or the one ``emulate_design``)."""
        import csv
        import os

        import numpy as np

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        full = path if os.path.isabs(path) else os.path.join(root, path)
        rows = list(csv.DictReader(open(full)))
        b = self.env.backend
        own = [b.designs[int(d)].name for d in np.asarray(b.env_design_np).tolist()]   # each env's own design
        fixed = getattr(self.cfg.fold_pool, "emulate_design", None)
        # "own": the env's own pool shape, nothing locked (backend._init_design_emulation)
        cols = ([own if d == "own" else [d] * len(own) for d in self.design_names] if self.design_names
                else [[fixed] * len(own) if fixed else own])
        L, W, S = (np.asarray(x, dtype=float) for x in (b.env_size_np, b.env_width_np, b.env_slab_np))
        by_design = {}
        for r in rows:
            by_design.setdefault(r["design"], []).append((float(r["length"]), float(r["width"]), float(r["slab"]),
                                                          float(r["c_max"])))
        tabs = {d: np.asarray(v) for d, v in by_design.items()}
        c = np.zeros((len(own), len(cols)))
        missing = 0
        for k, names in enumerate(cols):
            for i, nm in enumerate(names):
                t = tabs.get(nm)
                if t is None:
                    missing += 1
                    continue
                d = np.abs(t[:, 0] - L[i]) + np.abs(t[:, 1] - W[i]) + np.abs(t[:, 2] - S[i])
                j = int(d.argmin())
                if d[j] > 1e-5:
                    missing += 1
                    continue
                c[i, k] = t[j, 3]
        if missing:
            raise ValueError(f"[goal_random] hold_limit_table {path}: {missing} env x design lookups are not in it "
                             "(another size_seed / num_geometries / design set?)")
        c = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        lo = float(self.c_e[0])
        print(f"[goal_random] measured hold limits ({path}): c_max median {1000 * float(c.median()):.0f} mm; "
              f"{int((c < lo - 1e-9).sum())} envs hold no fold in range (they use the softest material), "
              f"{int((c - lo).abs().le(1e-9).sum())} only at the softest ({1000 * lo:.0f} mm); "
              f"fold AND move buckets barred above each env's limit", flush=True)
        if c.shape[1] > 1:   # several designs: a design the sheet holds at no bending length is never drawn for it
            return torch.where(c < lo - 1e-9, torch.zeros_like(c), c.clamp(min=lo * 1.0001))
        return c.clamp(min=lo * 1.0001)

    # ------------------------------------------------------------------ 1. the bucket and its draws

    def _allowed(self, ids: torch.Tensor) -> torch.Tensor:
        """``(n, K)`` bool: the buckets env ``ids`` may draw (its sheet holds the fold at the bucket's bending length;
        ``random_move_only``: moves only). Shared by the draw and the logged sampling probabilities."""
        dec = self._dec_all
        # each bucket's bending-length bin must start below the env's hold limit for the bucket's design
        holds = self.c_e[dec["ci"]].unsqueeze(0) < self.c_max[ids][:, dec["d"]]          # (n, K)
        measured = bool(getattr(self.g, "hold_limit_table", None))
        # measured limits bar fold AND move buckets (a fold that springs open is no goal); analytic: moves only
        allowed = holds if measured else (holds | ~dec["move"].unsqueeze(0))
        if bool(getattr(self.g, "random_move_only", False)):
            # Debugging: moves only; an env with no holdable move material keeps its folds (never an empty row).
            has_move = allowed[:, self.F:].any(dim=1, keepdim=True)
            allowed[:, : self.F] &= ~has_move
        if bool(getattr(self.g, "random_fold_only", False)):
            # Evaluation: folds in place only (flat start); an env with no holdable fold keeps its moves.
            has_fold = allowed[:, : self.F].any(dim=1, keepdim=True)
            allowed[:, self.F:] &= ~has_fold
        return allowed

    def _design_stats(self, ids: torch.Tensor) -> None:
        """The design curriculum's raw data (env CLOTH_DESIGN_STATS_DIR set): per env, the finished episodes and
        successes of fold-in-place problems on its OWN design, and of every problem; written to
        <dir>/rank<RANK>.npz with each env's geometry index every 800 env steps."""
        import os

        out = os.environ.get("CLOTH_DESIGN_STATS_DIR")
        if not out:
            return
        if not hasattr(self, "_ds"):
            n = self.env.num_envs
            self._ds = torch.zeros(n, 4, device=self.device)        # own-fold episodes, successes; all episodes, successes
            self._ds_t = 0
            own = [i for i, d in enumerate(self.design_names) if d == "own"] or [0]
            self._ds_own = int(own[0])
        k = self.bucket[ids]
        ok = k >= 0
        if bool(ok.any()):
            i, kk = ids[ok], k[ok] % self.K
            dec = self.decode(kk)
            succ = (self.env.task.successes[i] > 0).float()
            own_fold = ~dec["move"] & (dec["d"] == self._ds_own)
            if self.frac_e is not None:   # partial folds: the family table counts full folds only
                own_fold &= (self.frac_bin[i] >= 0) & (self.frac_bin[i] % self.nf == self.nf - 1)
            own_fold = own_fold.float()
            self._ds[i, 0] += own_fold
            self._ds[i, 1] += own_fold * succ
            self._ds[i, 2] += 1.0
            self._ds[i, 3] += succ
        self._ds_t += 1
        if self._ds_t % 800 == 0:      # pre_reset runs once per env step (the env resets its finished envs each step)
            import numpy as np

            geom = getattr(self.env.backend, "env_geometry_np", None)
            if geom is not None:
                os.makedirs(out, exist_ok=True)
                tmp = os.path.join(out, f"rank{os.environ.get('RANK', '0')}.tmp.npz")
                np.savez(tmp, geometry=np.asarray(geom), counts=self._ds.cpu().numpy(), calls=self._ds_t)
                os.replace(tmp, os.path.join(out, f"rank{os.environ.get('RANK', '0')}.npz"))

    def pre_reset(self, ids: torch.Tensor) -> None:
        self._design_stats(ids)
        self.sampler.record(self.bucket[ids], self.env.task.successes[ids] > 0)
        if self.frac_e is not None:
            self.frac_sampler.record(self.frac_bin[ids], self.env.task.successes[ids] > 0)
        n = ids.numel()
        measured = bool(getattr(self.g, "hold_limit_table", None))
        k = self.sampler.draw(self.geo[ids], self._allowed(ids))
        self.bucket[ids] = k
        local = k % self.K
        dec = self.decode(local)
        move, di, ci, wi, ti, yi, xi = (dec[x] for x in ("move", "d", "ci", "wi", "ti", "yi", "xi"))
        self.case[ids] = torch.where(move, MOVE, FOLD)
        u = torch.rand(n, 6, device=self.device)
        if self.D > 1:   # the bucket's design: its locked hinges and hinge stiffness, before the material is written
            self.env.backend.set_design(ids, di)
        if self.nb > 1:   # the bucket's start cell (a move without start cells: anywhere)
            cell = torch.stack((xi // self.nb, xi % self.nb), dim=-1).float()
            su = -1.0 + (2.0 / self.nb) * (cell + u[:, 4:6])
            anywhere = move & (self.Mxy == 1)
            su = torch.where(anywhere.unsqueeze(1), 2.0 * u[:, 4:6] - 1.0, su)
            self.env.backend.start_u[ids] = su

        def logu(edges, i, x):
            lo, hi = torch.log(edges[i]), torch.log(edges[i + 1])
            return torch.exp(lo + (hi - lo) * x)

        def uni(edges, i, x):
            return edges[i] + (edges[i + 1] - edges[i]) * x

        # A move's bending length: inside its bin but below the env's hold limit (the bin's lower edge is below it).
        c_lo, c_hi = self.c_e[ci], torch.minimum(self.c_e[ci + 1], self.c_max[ids, di])
        c_move = torch.exp(torch.log(c_lo) + (torch.log(c_hi) - torch.log(c_lo)) * u[:, 0])
        c = c_move if measured else torch.where(move, c_move, logu(self.c_e, ci, u[:, 0]))
        w = uni(self.w_e, wi, u[:, 1])
        tau = logu(self.tau_e, ti, u[:, 2])
        if self.My > 1:   # move buckets carry a heading bin too
            self.yaw[ids] = uni(self.yaw_e, yi, u[:, 3])
        else:
            self.yaw[ids] = torch.where(move, (2 * u[:, 3] - 1) * math.pi, uni(self.yaw_e, yi, u[:, 3]))
        mf = self.env.backend.material_fixed
        mf["c"][ids], mf["mass"][ids], mf["tau"][ids] = c, w / float(self.cfg.rigid_cloth.density), tau
        if self.frac_e is not None:   # the fold fraction (moves: the full fold, unrecorded)
            fk = self.frac_sampler.draw(self.geo[ids])
            fi = fk % self.nf
            lo = self.frac_e[fi.clamp(max=self.nf - 2)]
            hi = self.frac_e[(fi + 1).clamp(max=self.nf - 1)]
            f = torch.where(fi == self.nf - 1, torch.ones_like(lo), lo + (hi - lo) * torch.rand(n, device=self.device))
            self.gt.frac[ids] = torch.where(move, torch.ones_like(f), f)
            self.frac_bin[ids] = torch.where(move, torch.full_like(fk, -1), fk)

    def start_yaw(self, ids: torch.Tensor) -> torch.Tensor:
        return self.yaw[ids]

    # ------------------------------------------------------------------ 2. start angles

    def set_start(self, ids: torch.Tensor) -> None:
        b, gt = self.env.backend, self.gt
        frac = float(self.g.random_start_deg) / 180.0
        q_goal = gt.m_q_signed[gt.task[ids], 0] * frac
        q = torch.where((self.case[ids] == MOVE).unsqueeze(1), q_goal, torch.zeros_like(q_goal))
        active = b.pool.active.to(self.device)[ids]
        for s, art in enumerate(b.arts):
            on = active == s
            if bool(on.any()):
                b.pool.set_start_joints(s, ids[on], q[on][:, : art.num_joints])

    # ------------------------------------------------------------------ 3. the goal, fixed

    def place_goals(self, ids: torch.Tensor) -> torch.Tensor:
        """Fix the goal of ``ids`` from their placement; returns the moves with no feasible offset (run as folds)."""
        env, gt, g = self.env, self.gt, self.g
        pool = env.backend.pool
        n = ids.numel()
        p = gt.p_goal[gt.task[ids]] * env.task.geometry._scale3()[ids]
        r0 = _rz(pool.root_yaw[ids])
        t0 = pool.root_pos_w[ids].clone()
        t0[:, 2] = env._table_top_w(ids) + 0.5 * self.slab[ids]
        g0 = torch.einsum("nij,npj->npi", r0, p) + t0.unsqueeze(1)
        stay = ~gt.moving[gt.task[ids]]
        c = (g0 * stay.unsqueeze(-1)).sum(1) / stay.sum(1, keepdim=True).clamp(min=1)
        move = self.case[ids] == MOVE
        R, t = r0, t0
        bad = torch.zeros(n, dtype=torch.bool, device=self.device)
        dist = torch.zeros(n, device=self.device)
        turn = torch.zeros(n, device=self.device)
        if bool(move.any()):
            K = TRIES
            u = torch.rand(n, K, 3, device=self.device)
            d = float(g.random_max_dist) * u[..., 0]
            phi = 2 * math.pi * u[..., 1]
            psi = (2 * u[..., 2] - 1) * math.pi
            shift = torch.stack((d * torch.cos(phi), d * torch.sin(phi), torch.zeros_like(d)), dim=-1)
            rz = _rz(psi.reshape(-1)).view(n, K, 3, 3)
            cand = torch.einsum("nkij,npj->nkpi", rz, g0 - c.unsqueeze(1)) + (c.unsqueeze(1) + shift).unsqueeze(2)
            xy = cand[..., :2] - env.scene.env_origins[ids, :2].view(n, 1, 1, 2)
            hx, hy = (float(v) for v in env.cfg.termination.table_half_extents)
            m = float(env.cfg.fold_pool.fit_margin)
            ok = ((xy[..., 0].abs() <= hx - m) & (xy[..., 1].abs() <= hy - m)).all(-1)
            ok &= (xy @ self.reach_dir[:2]).amin(-1) >= -float(env.cfg.fold_pool.reach_far)
            ok &= (cand - g0.unsqueeze(1)).norm(dim=-1).amax(-1) >= float(g.random_min_move)
            first = torch.where(ok, torch.arange(K, device=self.device).expand(n, K),
                                torch.full_like(ok, K, dtype=torch.long)).amin(1)
            has = first < K
            pick = first.clamp(max=K - 1)
            ar = torch.arange(n, device=self.device)
            psi_k, shift_k = psi[ar, pick], shift[ar, pick]
            rk = _rz(psi_k)
            use = move & has
            R = torch.where(use.view(-1, 1, 1), rk @ r0, r0)
            t = torch.where(use.view(-1, 1), torch.einsum("nij,nj->ni", rk, t0 - c) + c + shift_k, t0)
            bad = move & ~has
            dist = torch.where(use, shift_k[:, :2].norm(dim=-1), dist)
            turn = torch.where(use, psi_k, turn)
        gt.fixed_R[ids], gt.fixed_t[ids] = R, t
        gt.fixed_on[ids] = True
        self.offset_dist[ids], self.offset_yaw[ids] = dist, turn
        env.task.geometry._goal_sheet_cache = None
        return ids[bad]

    def as_fold(self, ids: torch.Tensor) -> None:
        """A move with no feasible offset runs as a fold in place (flat start); its outcome is not recorded."""
        self.case[ids] = FOLD
        self.bucket[ids] = -1
        if self.frac_e is not None:
            self.gt.frac[ids] = 1.0
            self.frac_bin[ids] = -1

    # ------------------------------------------------------------------ logs

    C_NAMES, W_NAMES, TAU_NAMES = ("soft", "medium", "stiff"), ("light", "heavy"), ("fast", "slow")

    def bucket_names(self) -> list[str]:
        """The ``K`` bucket names of a geometry bin, as logged: ``sgs_fold/<c>_<w>_<tau>_yaw<centre>``,
        ``sgs_move/<c>_<w>_<tau>``."""
        def nm(names, i):
            return names[i] if i < len(names) else f"bin{i}"
        # Density bins by their edges [kg/m^2] (w0.06-0.17, ...): there can be any number of them.
        w_names = [f"w{float(self.w_e[i]):g}-{float(self.w_e[i + 1]):g}" for i in range(self.nw)]
        mats = [f"{nm(self.C_NAMES, ci)}_{w_names[wi]}_{nm(self.TAU_NAMES, ti)}"
                for ci in range(self.nc) for wi in range(self.nw) for ti in range(self.nt)]
        centres = [round(math.degrees(float(0.5 * (self.yaw_e[i] + self.yaw_e[i + 1])))) for i in range(self.ny)]
        des = [d.replace("-top-both", "") + "_" for d in self.design_names] or [""]
        cells = [f"_x{i // self.nb}y{i % self.nb}" for i in range(self.nxy)]

        def case(prefix, Y, X):
            yaws = [f"_yaw{c:+04d}" for c in centres] if Y > 1 else [""]
            xys = cells if X > 1 else [""]
            return [f"{prefix}/{d}{m}{y}{x}" for d in des for m in mats for y in yaws for x in xys]
        return case("sgs_fold", self.ny, self.nxy) + case("sgs_move", self.My, self.Mxy)

    def sync(self) -> None:
        """Pool the SGS estimates across GPUs (a collective: called on every rank at the same step)."""
        self.sampler.sync()
        if self.frac_e is not None:
            self.frac_sampler.sync()

    def tick(self) -> None:
        """Every env step on every rank: the SGS step clock (the outcomes' recency stamps)."""
        self.sampler.tick()
        if self.frac_e is not None:
            self.frac_sampler.tick()

    def _drawable(self) -> torch.Tensor:
        """``(G, K)`` bool: buckets some env of the group may draw (hold limits / move-only; static per run)."""
        if getattr(self, "_drawable_gk", None) is None:
            G = self.sampler.G
            m = torch.zeros(G, self.K, dtype=torch.bool, device=self.device)
            for chunk in torch.arange(self.env.num_envs, device=self.device).split(2048):
                a = self._allowed(chunk)
                for g in torch.unique(self.geo[chunk]).tolist():
                    m[g] |= a[self.geo[chunk] == g].any(dim=0)
            self._drawable_gk = m
        return self._drawable_gk

    def stats(self) -> dict[str, float]:
        sp = self.sampler
        p = sp.p().view(sp.G, self.K)
        n = sp.counts()[1].view(sp.G, self.K)
        tot = n.sum(dim=0)
        avg = torch.where(tot > 0, (p * n).sum(dim=0) / tot.clamp(min=1), torch.full_like(tot, float("nan")))
        names = self.bucket_names()
        per_bucket = self.K <= 1024   # thousands of buckets: their marginals only (wandb would drown in keys)
        out = {k: float(v) for k, v in zip(names, avg.tolist())} if per_bucket else {}

        def marg(mask_of, labels, prefix):
            for lab, m in zip(labels, mask_of):
                w = n[:, m].sum()
                out[f"{prefix}/{lab}"] = float((p[:, m] * n[:, m]).sum() / w) if float(w) > 0 else float("nan")

        dec = self._dec_all
        move, ci, wi, ti, yi, xi, di = (dec[x] for x in ("move", "ci", "wi", "ti", "yi", "xi", "d"))
        marg([~move, move], ["fold", "move"], "sgs_case")
        if self.D > 1:
            marg([di == i for i in range(self.D)], [d.replace("-top-both", "") for d in self.design_names], "sgs_by_design")
        if self.nb > 1:
            marg([(~move) & (xi == i) for i in range(self.nxy)], [f"x{i // self.nb}y{i % self.nb}" for i in range(self.nxy)],
                 "sgs_by_xy")
        marg([ci == i for i in range(self.nc)], self.C_NAMES[: self.nc], "sgs_by_c")
        marg([wi == i for i in range(self.nw)], [f"w{float(self.w_e[i]):g}-{float(self.w_e[i + 1]):g}" for i in range(self.nw)], "sgs_by_w")
        marg([ti == i for i in range(self.nt)], self.TAU_NAMES[: self.nt], "sgs_by_tau")
        centres = [round(math.degrees(float(0.5 * (self.yaw_e[i] + self.yaw_e[i + 1])))) for i in range(self.ny)]
        marg([(~move) & (yi == i) for i in range(self.ny)], [f"yaw{c:+04d}" for c in centres], "sgs_by_yaw")
        if self.My > 1:
            marg([move & (yi == i) for i in range(self.My)], [f"yaw{c:+04d}" for c in centres], "sgs_by_yaw_move")
        share = sp.probs().mean(dim=0)
        out["sgs_share/fold"], out["sgs_share/move"] = float(share[~move].sum()), float(share[move].sum())
        out["sgs_share/move_now"] = float((self.case == MOVE).float().mean())
        # How much data the estimates rest on: episodes per bucket (pooled over GPUs once synced).
        tot, win = (x.view(sp.G, self.K) for x in sp.counts())
        dr = self._drawable()
        out["sgs/episodes"] = float(tot.sum())
        out["sgs/gpus_pooled"] = float(sp.world)
        if bool(dr.any()):
            td = tot[dr]
            out["sgs_count/min"], out["sgs_count/median"] = float(td.min()), float(td.median())
            out["sgs_count/mean"], out["sgs_count/max"] = float(td.mean()), float(td.max())
            out["sgs_filled/frac"] = float((win[dr] >= sp.H).float().mean())   # buckets with a full H-outcome window
        cb = tot.sum(dim=0)                                                               # (K,) over groups
        if per_bucket:
            for nm, v in zip(names, cb.tolist()):
                out[nm.replace("sgs_fold/", "sgs_count_fold/").replace("sgs_move/", "sgs_count_move/")] = float(v)

        def csum(masks, labels, prefix):
            for lab, m_ in zip(labels, masks):
                out[f"{prefix}/{lab}"] = float(cb[m_].sum())

        csum([~move, move], ["fold", "move"], "sgs_count_case")
        csum([ci == i for i in range(self.nc)], self.C_NAMES[: self.nc], "sgs_count_by_c")
        csum([wi == i for i in range(self.nw)], [f"w{float(self.w_e[i]):g}-{float(self.w_e[i + 1]):g}" for i in range(self.nw)],
             "sgs_count_by_w")
        csum([ti == i for i in range(self.nt)], self.TAU_NAMES[: self.nt], "sgs_count_by_tau")
        csum([(~move) & (yi == i) for i in range(self.ny)], [f"yaw{c:+04d}" for c in centres], "sgs_count_by_yaw")
        if self.My > 1:
            csum([move & (yi == i) for i in range(self.My)], [f"yaw{c:+04d}" for c in centres], "sgs_count_by_yaw_move")
        if self.D > 1:
            csum([di == i for i in range(self.D)], [d.replace("-top-both", "") for d in self.design_names], "sgs_count_by_design")
        if self.nb > 1:
            csum([(~move) & (xi == i) for i in range(self.nxy)], [f"x{i // self.nb}y{i % self.nb}" for i in range(self.nxy)],
                 "sgs_count_by_xy")
        # What is actually drawn: each env's SGS probabilities over the buckets it may run (hold limits, move-only),
        # renormalised, averaged over all envs -- sgs_prob_fold/<bucket>, sgs_prob_move/<bucket> and their marginals.
        all_ids = torch.arange(self.env.num_envs, device=self.device)
        probs = sp.probs()
        q = torch.zeros(self.K, device=self.device)
        for chunk in all_ids.split(2048):   # envs x buckets in chunks: thousands of buckets x 24k envs
            qc = probs[self.geo[chunk]] * self._allowed(chunk).float()
            q += (qc / qc.sum(dim=1, keepdim=True).clamp(min=1e-12)).sum(dim=0)
        q /= all_ids.numel()
        if per_bucket:
            for nm, v in zip(names, q.tolist()):
                out[nm.replace("sgs_fold/", "sgs_prob_fold/").replace("sgs_move/", "sgs_prob_move/")] = float(v)

        def qsum(masks, labels, prefix):
            for lab, m in zip(labels, masks):
                out[f"{prefix}/{lab}"] = float(q[m].sum())

        qsum([~move, move], ["fold", "move"], "sgs_prob_case")
        qsum([ci == i for i in range(self.nc)], self.C_NAMES[: self.nc], "sgs_prob_by_c")
        qsum([wi == i for i in range(self.nw)], [f"w{float(self.w_e[i]):g}-{float(self.w_e[i + 1]):g}" for i in range(self.nw)],
             "sgs_prob_by_w")
        qsum([ti == i for i in range(self.nt)], self.TAU_NAMES[: self.nt], "sgs_prob_by_tau")
        qsum([(~move) & (yi == i) for i in range(self.ny)], [f"yaw{c:+04d}" for c in centres], "sgs_prob_by_yaw")
        if self.My > 1:
            qsum([move & (yi == i) for i in range(self.My)], [f"yaw{c:+04d}" for c in centres], "sgs_prob_by_yaw_move")
        if self.D > 1:
            qsum([di == i for i in range(self.D)], [d.replace("-top-both", "") for d in self.design_names], "sgs_prob_by_design")
        if self.nb > 1:
            qsum([(~move) & (xi == i) for i in range(self.nxy)], [f"x{i // self.nb}y{i % self.nb}" for i in range(self.nxy)],
                 "sgs_prob_by_xy")
        if self.frac_e is not None:   # partial folds: success estimate, episodes and draw share per fraction bin
            fs = self.frac_sampler
            fp_, (ft, _fw) = fs.p().view(fs.G, self.nf), (x.view(fs.G, self.nf) for x in fs.counts())
            fq = fs.probs().mean(dim=0)
            for j, nm in enumerate(self.frac_names):
                w_ = ft[:, j].sum()
                out[f"sgs_frac/{nm}"] = float((fp_[:, j] * ft[:, j]).sum() / w_) if float(w_) > 0 else float("nan")
                out[f"sgs_count_frac/{nm}"] = float(w_)
                out[f"sgs_prob_frac/{nm}"] = float(fq[j])
            fold_now = self.case == FOLD
            out["sgs_frac/mean_now"] = float(self.gt.frac[fold_now].mean()) if bool(fold_now.any()) else float("nan")
        return out
