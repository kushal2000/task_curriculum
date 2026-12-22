"""What surface_ordered rejects (2026-12-20): train.py with the actor frozen and ``success: surface``, and on
every step also the surface_ordered distance, written per episode to $PROBE_OUT (one .jsonl line per dump).

Per ended episode: family, sheet side [m], surface fold (the episode's end), the designated fold criterion
(fold_designated) at that step, and the ordered distance there: the max over particles after the yaw / xy
fit, its vertical and in-plane parts, the 90th percentile, and the in-place one; plus the longest run of
steps the ordered criterion held (tolerance and gate) anywhere in the episode, and the episode's smallest
ordered and surface distances. Run by probe_ordered.sh.
"""

import json
import os
import runpy
import sys

import torch

OUT = os.environ["PROBE_OUT"]
FLUSH_EVERY = 2000  # steps
DUMP = os.environ.get("PROBE_DUMP", "")  # .pt: the sheet and goal of up to DUMP_N surface folds ordered rejects
DUMP_N = 300


def _dump(env, task, ended, ord_ok, tol, max_in_place):
    """Keep the particles (sheet now, sheet at the goal's freeze, frozen goal) of ended surface folds."""
    if not hasattr(env, "probe_dump"):
        env.probe_dump = []
    if len(env.probe_dump) >= DUMP_N:
        return
    view = env._step_state[1]
    p = task.probe
    for i in ended.tolist():
        if not bool(task.termination_reasons["fold"][i]) or len(env.probe_dump) >= DUMP_N:
            continue
        env.probe_dump.append({
            "family": env.probe_names[int(env.probe_family[i])], "shape": int(env.backend.family_assignment.env_shape[i]),
            "side": float(task.sheet_size()[i]), "tol": float(tol[i]), "gate": max_in_place,
            "ord_ok": bool(ord_ok[i]), **{k: float(v[i]) for k, v in p.items()},
            "sheet": view.points_w[i].cpu(), "goal": task.frozen_goal_w[i].cpu(), "start": task.probe_start[i].cpu(),
            "moving_idx": getattr(task.geometry, "moving_idx", None),
        })
    if len(env.probe_dump) >= DUMP_N:
        torch.save(env.probe_dump, DUMP)
        print(f"[probe] {DUMP_N} surface folds -> {DUMP}", flush=True)


def patch(task_mod, env_mod):
    from isaacsimenvs.tasks.cloth.mdp import surface_match

    update0 = task_mod.ClothTask._update_surface

    def update_surface(self, view, episode_length_buf):
        frozen_before = self.goal_is_frozen.clone()
        update0(self, view, episode_length_buf)
        if not hasattr(self, "probe_start"):
            self.probe_start = torch.zeros_like(self.frozen_goal_w)
        now = self.goal_is_frozen & ~frozen_before
        self.probe_start[now] = view.points_w[now]
        sheet = torch.nan_to_num(view.points_w, nan=0.0, posinf=0.0, neginf=0.0)
        goal = self.frozen_goal_w
        ordered = surface_match.ordered_distance(sheet, goal)
        sheet_c = torch.cat((sheet[..., :2] - sheet[..., :2].mean(dim=1, keepdim=True), sheet[..., 2:]), dim=-1)
        goal_c = torch.cat((goal[..., :2] - goal[..., :2].mean(dim=1, keepdim=True), goal[..., 2:]), dim=-1)
        resid = surface_match._rotate_about_z(sheet_c, ordered["yaw"]) - goal_c
        valid = torch.isfinite(view.points_w).all(dim=-1).all(dim=-1) & self.goal_is_frozen
        inf = torch.full_like(ordered["max"], float("inf"))
        self.probe = {
            "ord": torch.where(valid, ordered["max"], inf),
            "ord_z": torch.where(valid, resid[..., 2].abs().amax(dim=1), inf),
            "ord_xy": torch.where(valid, resid[..., :2].norm(dim=-1).amax(dim=1), inf),
            "ord_p90": torch.where(valid, torch.quantile(resid.norm(dim=-1), 0.9, dim=1), inf),
            "ord_in_place": torch.where(valid, ordered["in_place"], inf),
        }

    task_mod.ClothTask._update_surface = update_surface

    dones0 = env_mod.ClothEnv._get_dones

    def get_dones(self):
        terminated, truncated = dones0(self)
        task = self.task
        p = task.probe
        n = self.num_envs
        if not hasattr(self, "probe_acc"):
            assignment = self.backend.family_assignment
            self.probe_family = torch.as_tensor(assignment.env_family, device=self.device)
            self.probe_names = [f.folder for f in assignment.families]
            z = lambda: torch.zeros(n, device=self.device)
            self.probe_acc = {"hold": z(), "best_hold": z(), "min_ord": z() + float("inf"), "min_surf": z() + float("inf")}
            self.probe_rows, self.probe_steps = [], 0
        acc = self.probe_acc
        tol = task.surface_tolerance()
        max_in_place, _ = task.gate()
        ord_ok = (p["ord"] < tol) & (p["ord_in_place"] < max_in_place)
        acc["hold"] = torch.where(ord_ok, acc["hold"] + 1, torch.zeros_like(acc["hold"]))
        acc["best_hold"] = torch.maximum(acc["best_hold"], acc["hold"])
        acc["min_ord"] = torch.minimum(acc["min_ord"], p["ord"])
        acc["min_surf"] = torch.minimum(acc["min_surf"], task.surface_dist)

        ended = (terminated | truncated).nonzero(as_tuple=False).squeeze(1)
        if DUMP and ended.numel() > 0:
            _dump(self, task, ended, ord_ok, tol, max_in_place)
        if ended.numel() > 0:
            reasons = task.termination_reasons
            cols = {
                "family": self.probe_family[ended],
                "side": task.sheet_size()[ended],
                "surf_fold": reasons["fold"][ended].float(),
                "designated": reasons["fold_designated"][ended].float(),
                "fall": reasons["fall"][ended].float(),
                "timeout": reasons["timeout"][ended].float(),
                "surf": task.surface_dist[ended],
                **{k: v[ended] for k, v in p.items()},
                "best_hold": acc["best_hold"][ended],
                "min_ord": acc["min_ord"][ended],
                "min_surf": acc["min_surf"][ended],
            }
            cols = {k: v.detach().float().cpu().tolist() for k, v in cols.items()}
            self.probe_rows.extend(dict(zip(cols, vals)) for vals in zip(*cols.values()))
            for k in ("hold", "best_hold"):
                acc[k][ended] = 0.0
            for k in ("min_ord", "min_surf"):
                acc[k][ended] = float("inf")
        self.probe_steps += 1
        if self.probe_steps % FLUSH_EVERY == 0 and self.probe_rows:
            with open(OUT, "a") as f:
                for r in self.probe_rows:
                    r["family"] = self.probe_names[int(r["family"])]
                    f.write(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}) + "\n")
            self.probe_rows = []
        return terminated, truncated

    env_mod.ClothEnv._get_dones = get_dones
    print(f"[probe] ordered distances per episode -> {OUT}", flush=True)


class Hook:
    """Patch ClothTask / ClothEnv as soon as cloth_env is imported (after Kit has started)."""

    def find_spec(self, name, path, target=None):
        if name != "isaacsimenvs.tasks.cloth.cloth_env":
            return None
        sys.meta_path.remove(self)
        import importlib.util

        spec = importlib.util.find_spec(name)
        exec0 = spec.loader.exec_module

        def exec_module(module):
            exec0(module)
            patch(sys.modules["isaacsimenvs.tasks.cloth.mdp.task"], module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
sys.argv = ["train"] + sys.argv[1:]
runpy.run_module("isaacsimenvs.scripts.training.train", run_name="__main__", alter_sys=True)
