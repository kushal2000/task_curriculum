"""Which episodes fold: train.py with the actor frozen; one .jsonl line per ended episode ($PROBE_OUT): shape, side,
the sheet's start (position in the env frame, the direction the fold travels), the episode's DR draw, the largest
crease angle while level, the largest at any tilt, the stationary half's largest tilt, how close the fingertips came,
how far the sheet was pushed, how the episode ended. Run by probe_attempts.sh."""

import json
import os
import runpy
import sys

import torch

OUT = os.environ["PROBE_OUT"]


def patch(env_mod):
    dones0 = env_mod.ClothEnv._get_dones
    n_steps = [0]

    def get_dones(self):
        terminated, truncated = dones0(self)
        task, view, n, dev = self.task, self._step_state[1], self.num_envs, self.device
        if not hasattr(self, "pa"):
            self.pa = {k: torch.zeros(n, device=dev) for k in ("angle_any", "piece_max", "pieces_up", "pieces150", "tilt", "x0", "y0", "dir0")}
            self.pa["best_aligned"] = torch.full((n,), 9.0, device=dev)
            self.pa["tip"] = torch.full((n,), 9.0, device=dev)
            self.pa_new = torch.ones(n, dtype=torch.bool, device=dev)
            self.pa_rows = []
        a = self.pa
        if bool(self.pa_new.any()):
            new = self.pa_new
            c = view.points_w.mean(dim=1) - self.scene.env_origins
            for k, v in (("x0", c[:, 0]), ("y0", c[:, 1]), ("dir0", torch.rad2deg(task.geometry.goal_travel_direction(view.points_w)))):
                a[k] = torch.where(new, v, a[k])
            self.pa_new = torch.zeros_like(new)
        angle = torch.rad2deg(torch.nan_to_num(task.crease_angle))
        a["angle_any"] = torch.maximum(a["angle_any"], angle)
        q = torch.rad2deg(self.backend.pool.hinge_angles().abs())           # (N, hinges); each crease piece on its own
        crease = self.backend._crease_mask
        a["piece_max"] = torch.maximum(a["piece_max"], torch.where(crease, q, 0.0).amax(dim=1))
        a["pieces_up"] = torch.maximum(a["pieces_up"], ((q > 90.0) & crease).sum(dim=1).float())
        a["pieces150"] = torch.maximum(a["pieces150"], ((q > 150.0) & crease).sum(dim=1).float())
        a["tilt"] = torch.maximum(a["tilt"], torch.rad2deg(torch.acos(view.frame_r[:, 2, 2].clamp(-1, 1))))
        a["best_aligned"] = torch.minimum(a["best_aligned"], task.aligned_dist)
        a["tip"] = torch.minimum(a["tip"], task.curr_fingertip_distances.amin(dim=1))
        ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(1)
        if ids.numel():
            r = task.termination_reasons
            cols = {"shape": self.backend.family_assignment.env_shape_t[ids] if hasattr(self.backend.family_assignment, "env_shape_t")
                    else torch.as_tensor(self.backend.family_assignment.env_shape, device=dev)[ids],
                    "side": task.sheet_size()[ids], "pieces": self.backend._crease_mask[ids].sum(dim=1), "aligned": task.aligned_dist[ids], "in_place": task.in_place_dist[ids], "best_aligned": a["best_aligned"][ids], "len": self.episode_length_buf[ids],
                    "angle": torch.rad2deg(task.best_crease_angle[ids]), "drift": task.drift[ids], "drift_max": task.drift_max[ids],
                    **{k: v[ids] for k, v in a.items()}, **{k: v[ids].float() for k, v in r.items()},
                    **{"dr_" + k: v[ids] for k, v in self.backend.physics_dr.sample.items() if v.dim() == 1 and v.shape[0] == n}}
            cols = {k: v.detach().float().cpu().tolist() for k, v in cols.items()}
            self.pa_rows += [dict(zip(cols, vals)) for vals in zip(*cols.values())]
            for k in ("angle_any", "piece_max", "pieces_up", "pieces150", "tilt"):
                a[k][ids] = 0.0
            a["tip"][ids] = 9.0
            a["best_aligned"][ids] = 9.0
            self.pa_new[ids] = True
        n_steps[0] += 1
        if n_steps[0] % 400 == 0 and self.pa_rows:
            names = [s.name for s in self.backend.shapes]
            with open(OUT, "a") as f:
                for row in self.pa_rows:
                    row["shape"] = names[int(row["shape"])]
                    f.write(json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()}) + "\n")
            print(f"[probe] {len(self.pa_rows)} episodes -> {OUT}", flush=True)
            self.pa_rows = []
        return terminated, truncated

    env_mod.ClothEnv._get_dones = get_dones


class Hook:
    """Patch ClothEnv as soon as cloth_env is imported (after Kit has started)."""

    def find_spec(self, name, path, target=None):
        if name != "isaacsimenvs.tasks.cloth.cloth_env":
            return None
        sys.meta_path.remove(self)
        import importlib.util

        spec = importlib.util.find_spec(name)
        exec0 = spec.loader.exec_module

        def exec_module(module):
            exec0(module)
            patch(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
sys.argv = ["train"] + sys.argv[1:]
runpy.run_module("isaacsimenvs.scripts.training.train", run_name="__main__", alter_sys=True)
