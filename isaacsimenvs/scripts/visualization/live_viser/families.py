"""The ``families`` target: ONE env of the overnight design families (experiments/dec02_overnight_families), from the
pinned start, rebuilt on demand.

Isaac Sim fixes the env's plates (design and sheet) at startup, so a new (family, design, sheet) is a REBUILD: the
viewer re-executes itself with the new choice (~1 min for one env), keeping the policy, the success tolerance and the
pinned material. The "Design and sheet" panel picks the family, the design, a preset sheet (10 x 10, 15 x 15, 25 x 15,
25 x 25 cm) and its slab (1 / 3 / 5 mm); "Load a policy" takes any checkpoint, or the latest of an overnight run.

    python -m isaacsimenvs.scripts.visualization.live_viser families --family cpdiag --design 03 --sheet 25x15 --slab 3
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .feature import Feature

ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "experiments" / "dec02_overnight_families"
RECIPE = str(HERE / "overnight_families.yaml")
DESIGN_DIR = ROOT / "isaacsimenvs" / "tasks" / "cloth" / "config" / "designs"
FAMILIES = ("box2", "twocuts", "cornerflaps", "strips4", "strips8", "cpvert", "cpdiag")
#: The preset sheets [cm] (length x width) and slabs [mm].
SHEETS = ("10x10", "15x15", "25x15", "25x25")
SLABS = ("1", "3", "5")
RUNS_DIR = ROOT / "outputs" / "overnight_families"
#: Fixed menu entries (the bases of the overnight runs); the runs' latest checkpoints are added at start.
BASES = {
    "Play base (start of A, C2)": "pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_tol75_c_last_20261130_2228.pth",
    "v18 (start of D, E)": "outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth",
    "Play DR sysid cam30 (start of F)": "pretrained_policy/finetune_base/play_pc_real_rl_from_dagger_sysid_cam30_last_20261203_0007.pth",
}


def sheet_m(sheet: str, slab: str) -> tuple[float, float, float]:
    """``("25x15", "3")`` -> (0.25, 0.15, 0.003) [m]."""
    L, W = (float(x) / 100 for x in sheet.lower().split("x"))
    return L, W, float(slab) / 1000


def designs(family: str) -> list[str]:
    """The design numbers of a family (``00`` ... ``19``; box2 has one)."""
    return sorted(p.stem.replace("-top-both", "").rsplit("_", 1)[1] for p in (DESIGN_DIR / f"ov1_{family}").glob("*.yaml"))


def design_name(family: str, design: str) -> str:
    return f"ov1_{family}_{design}-top-both"


def overrides(family: str, design: str, sheet: str, slab: str, yaw_deg: float = -90.0) -> list[str]:
    """Hydra overrides of the one env: the design, the sheet, folds in place only, at the pinned heading (goal_random's
    -90 deg bin = the controlled evals' heading 90: the half on the robot's side folds away; experiments/
    dec01_v18_redteam). The start position is goal_random's (the table centre, fitted on the table). The presets are
    not training sheets, so they have no measured hold limit: no bending length is barred."""
    L, W, t = sheet_m(sheet, slab)
    return [
        "env.fold_pool.variant_groups=[]",
        f"env.fold_pool.shapes=[{design_name(family, design)}]",
        f"env.fold_pool.geometry_list=[[{L:.6g},{W:.6g},{t:.6g}]]",
        "env.fold_pool.num_geometries=1",
        "env.fold_pool.geometry_rank_offset=false",
        "env.fold_pool.geometry_weights=null",
        f"env.fold_pool.goal_task.fold_yaw_edges_deg=[{yaw_deg - 0.5:g},{yaw_deg + 0.5:g}]",
        "env.fold_pool.goal_task.random_fold_only=true",
        "env.fold_pool.goal_task.hold_limit_table=null",
    ]


def latest_checkpoint(run_dir: Path) -> Path | None:
    """The newest ``snap_*`` / ``periodic_*`` checkpoint of an overnight run (by epoch)."""
    cands = list(run_dir.glob("0_*/nn/snap_*_ep_*.pth")) + list(run_dir.glob("0_*/nn/periodic_*_ep_*.pth"))
    if not cands:
        return None
    return max(cands, key=lambda p: (int(p.stem.rsplit("_ep_", 1)[1]), p.stat().st_mtime))


def run_dirs() -> list[Path]:
    return sorted(d for d in RUNS_DIR.glob("ov1_*") if d.is_dir() and list(d.glob("0_*/nn")))


def menu() -> dict[str, tuple[str, str | None]]:
    """The policy menu: the bases, then the latest checkpoint of every overnight run."""
    m = {k: (str(ROOT / v), None) for k, v in BASES.items() if (ROOT / v).is_file()}
    for d in run_dirs():
        ck = latest_checkpoint(d)
        if ck is not None:
            m[f"{d.name} ep {ck.stem.rsplit('_ep_', 1)[1]}"] = (str(ck), None)
    return m


def _set_arg(argv: list[str], flag: str, values: list[str] | None) -> list[str]:
    """``argv`` with ``flag`` and its values replaced by ``values`` (None: removed)."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == flag:
            i += 1
            while i < len(argv) and not argv[i].startswith("--") and "=" not in argv[i]:
                i += 1
            continue
        out.append(argv[i])
        i += 1
    return out if values is None else [*out, flag, *values]


class FamilyPicker(Feature):
    """The one env's (family, design, sheet), rebuilt on demand; the material of the next episodes; the success
    tolerance; the policy (any checkpoint); this env's success tally."""

    def __init__(self, viewer) -> None:
        import torch

        super().__init__(viewer)
        inner = viewer.inner
        rb, gr = inner.backend, inner.goal_random
        self.rb, self.gr, self.task = rb, gr, inner.task
        base = rb.shapes[0].name.replace("-top-both", "").replace("ov1_", "")
        self.family, _, self.design = base.rpartition("_")
        self.L, self.W, self.t = (float(np.asarray(x)[0]) for x in (rb.env_size_np, rb.env_width_np, rb.env_slab_np))
        self.sheet = f"{round(self.L * 100):d}x{round(self.W * 100):d}"
        self.slab = f"{round(self.t * 1000):d}"
        # Material buckets: the fold buckets (folds in place only, one heading).
        self.bucket_labels = [b.replace("sgs_fold/", "") for b in gr.bucket_names()[: gr.F]]
        want = os.environ.get("LIVE_FAMILY_BUCKET", "")
        self.forced = self.bucket_labels.index(want) if want in self.bucket_labels else -1
        self.refused = False
        self._ids = None
        _pre, sp = gr.pre_reset, gr.sampler
        draw = sp.draw
        # The fold fraction of the next episodes (partial folds, as E / F train on them): the moving piece turned
        # frac x 180 deg about the crease, the other hinges flat (goal_tasks.goal_rest); 1 = the full fold.
        self.frac = min(1.0, max(0.1, float(os.environ.get("LIVE_FAMILY_FRAC", "1") or 1)))
        if getattr(gr.gt, "frac", None) is None:
            gr.gt.frac = torch.ones(inner.num_envs, device=inner.device)

        def pre_reset(ids):
            self._ids = ids
            try:
                return _pre(ids)
            finally:
                self._ids = None
                gr.gt.frac[ids] = self.frac
                inner.task.geometry._goal_sheet_cache = None

        def forced_draw(groups, allowed=None):
            k = draw(groups, allowed)
            if self._ids is None or self.forced < 0:
                self.refused = False
                return k
            ok = torch.ones_like(k, dtype=torch.bool)
            if allowed is not None:   # a material the sheet cannot hold folded is never forced (the draw stands)
                ok = allowed[:, self.forced].bool()
            self.refused = not bool(ok.all())
            return torch.where(ok, groups.to(k.device) * sp.M + self.forced, k)

        gr.pre_reset, sp.draw = pre_reset, forced_draw
        self.eps = self.succ = 0
        self.tally_policy = None

    def env_label(self, w: int) -> str:
        return f"{self.family} #{self.design} | {self.L * 100:.0f} x {self.W * 100:.0f} cm, {self.t * 1000:.0f} mm"

    # ------------------------------------------------------------------ rebuild
    def _rebuild(self) -> None:
        fam, des, sheet, slab = self.g_fam.value, self.g_des.value, self.g_sheet.value, self.g_slab.value
        argv = [a for a in sys.orig_argv if not a.startswith("env.termination.ordered_tolerance=")]
        for flag, val in (("--family", fam), ("--design", des), ("--sheet", sheet), ("--slab", slab)):
            argv = _set_arg(argv, flag, [val])
        v = self.v
        ckpt = v.players.menu[v.active][0] if getattr(v, "active", None) in v.players.menu else None
        if ckpt is not None:
            argv = _set_arg(argv, "--policy", [ckpt])
        argv.append(f"env.termination.ordered_tolerance={float(self.g_tol.value) * 1e-3:.4f}")
        os.environ["LIVE_FAMILY_FRAC"] = f"{self.frac:g}"
        os.environ["LIVE_FAMILY_BUCKET"] = "" if self.g_bucket.value == "training draw" else self.g_bucket.value
        self.g_note.content = f"**rebuilding {fam} #{des} on {sheet} cm, {slab} mm** ... reload the page in ~1-2 min"
        print(f"[live] rebuild: {' '.join(argv)}", flush=True)
        self.v.server.stop()
        os.execv(sys.executable, argv)

    # ------------------------------------------------------------------ GUI
    def top_gui(self) -> None:
        gui, v = self.v.server.gui, self.v
        with gui.add_folder("Design and sheet", expand_by_default=True):
            gui.add_markdown(f"**now:** {self.env_label(0)}")
            self.g_fam = gui.add_dropdown("family", list(FAMILIES), initial_value=self.family)
            self.g_des = gui.add_dropdown("design", designs(self.family), initial_value=self.design)
            self.g_sheet = gui.add_dropdown("sheet [cm]", list(SHEETS),
                                            initial_value=self.sheet if self.sheet in SHEETS else SHEETS[0])
            self.g_slab = gui.add_dropdown("slab [mm]", list(SLABS), initial_value=self.slab if self.slab in SLABS else SLABS[0])
            g_go = gui.add_button("rebuild with this design and sheet (~1-2 min)")
            self.g_note = gui.add_markdown("")
        with gui.add_folder("Material and success", expand_by_default=True):
            self.g_bucket = gui.add_dropdown("material (next episodes)", ["training draw", *self.bucket_labels],
                                             initial_value=self.bucket_labels[self.forced] if self.forced >= 0
                                             else "training draw")
            gui.add_markdown("design version (own hinges / simple: box2) _ bending length (soft 8-12, medium 12-20, "
                             "stiff 20-32 mm) _ areal density [kg/m^2] _ bending time (fast / slow). The preset sheets "
                             "have no measured hold limit: a stiff material may not stay folded on its own.")
            self.g_frac = gui.add_slider("fold fraction (next episodes; 1 = full fold)", 0.1, 1.0, 0.05, self.frac)
            self.g_tol = gui.add_slider("success tolerance [mm]", 5.0, 40.0, 0.5,
                                        1000 * float(v.inner.cfg.termination.ordered_tolerance))
            self.g_tally = gui.add_markdown("(no episode has ended yet)")
        with gui.add_folder("Load a policy", expand_by_default=True):
            self.g_path = gui.add_text("checkpoint (.pth, repo-relative or absolute)", "")
            g_load = gui.add_button("load checkpoint")
            runs = [d.name for d in run_dirs()]
            self.g_run = gui.add_dropdown("overnight run", runs or ["(none)"])
            g_latest = gui.add_button("load its latest checkpoint")
            self.g_load_msg = gui.add_markdown("")

        @self.g_fam.on_update
        def _(_e):
            ds = designs(self.g_fam.value)
            self.g_des.options = ds
            if self.g_des.value not in ds:
                self.g_des.value = ds[0]

        g_go.on_click(lambda _e: self._rebuild())

        @self.g_bucket.on_update
        def _(_e):
            self.forced = -1 if self.g_bucket.value == "training draw" else self.bucket_labels.index(self.g_bucket.value)
            self.v.reset_one = True

        @self.g_frac.on_update
        def _(_e):
            self.frac = float(self.g_frac.value)
            self.v.reset_one = True

        self.g_tol.on_update(lambda _e: setattr(self.v.inner.cfg.termination, "ordered_tolerance",
                                                 float(self.g_tol.value) * 1e-3))

        def load(path: str, name: str | None = None) -> None:
            p = Path(path.strip())
            p = p if p.is_absolute() else ROOT / p
            if not p.is_file():
                self.g_load_msg.content = f"**no such file:** `{path}`"
                return
            if name is None:
                name = f"{p.parent.parent.parent.name}/{p.stem}" if p.parent.name == "nn" else p.stem
            self.v.players.menu[name] = (str(p), None)
            opts = list(self.v.g_pol.options)
            if name not in opts:
                self.v.g_pol.options = [*opts, name]
            self.v.g_pol.value = name
            self.v.policy_name = name      # a server-side .value write does not fire on_update
            self.g_load_msg.content = f"loading **{name}** ..."
            self._pending = name

        g_load.on_click(lambda _e: load(self.g_path.value))

        @g_latest.on_click
        def _(_e):
            d = RUNS_DIR / self.g_run.value
            ck = latest_checkpoint(d)
            if ck is None:
                self.g_load_msg.content = f"**no checkpoint in** `{d}`"
                return
            load(str(ck), f"{d.name} ep {ck.stem.rsplit('_ep_', 1)[1]}")

    # ------------------------------------------------------------------ tally
    def after_step(self, ended) -> None:
        active = (getattr(self.v, "active", None), self.frac)
        if active != self.tally_policy:
            self.tally_policy, self.eps, self.succ = active, 0, 0
        if not bool(ended[0]):
            return
        self.eps += 1
        self.succ += int(float(self.task.prev_episode_successes[0]) > 0)
        self.g_tally.content = (f"this env, **{self.tally_policy[0]}**, fold fraction {self.tally_policy[1]:g}: **{self.succ} / {self.eps}** episodes folded "
                                f"({100 * self.succ / self.eps:.0f}%) at "
                                f"{1000 * float(self.v.inner.cfg.termination.ordered_tolerance):.1f} mm")

    # ------------------------------------------------------------------ status
    def hud(self, w: int) -> list[tuple[str, str]]:
        pending = getattr(self, "_pending", None)
        if pending is not None:   # the loop switches the policy: say when it did (or why not)
            if getattr(self.v, "active", None) == pending:
                self._pending = None
                self.g_load_msg.content = (f"**loaded {pending}**; the episode restarted"
                                           + ("" if self.v.playing else " -- paused: press Play"))
            elif "not loaded" in str(getattr(self.v.g_msg, "content", "")):
                self._pending = None
                self.g_load_msg.content = self.v.g_msg.content
        gr, rb = self.gr, self.rb
        k = int(gr.bucket[w])
        bucket = self.bucket_labels[k % gr.K] if k >= 0 and k % gr.K < gr.F else "(none yet)"
        mf = rb.material_fixed
        dens = float(self.v.inner.cfg.rigid_cloth.density)
        return [("design", f"**{self.family} #{self.design}**"),
                ("sheet", f"{self.L * 100:.0f} x {self.W * 100:.0f} cm, {self.t * 1000:.0f} mm"),
                ("goal", "full fold" if self.frac >= 1.0 else f"partial fold {self.frac * 100:.0f}% ({self.frac * 180:.0f} deg)"),
                ("material", bucket + (" (**pinned one refused: not holdable**)" if self.refused else
                                       (" (pinned)" if self.forced >= 0 else ""))),
                ("bending length / density / time", f"{1000 * float(mf['c'][w]):.1f} mm / "
                                                     f"{float(mf['mass'][w]) * dens:.2f} kg/m^2 / {float(mf['tau'][w]):.2f} s")]
