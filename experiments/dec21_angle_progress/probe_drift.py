"""Where a fold is lost: eval.py with one .jsonl line ($PROBE_OUT) for each env's FIRST episode: the sheet's side and
start (position in the env frame, the world direction its moving half travels), the largest crease angle, how far and
which way the stationary half was moved and turned (when the fold first passed 170 deg, and at the end), the longest
hold with and without the in-place gate, how the episode ended. Run by probe_drift.sh."""

import json
import os
import runpy
import sys

import torch

OUT = os.environ["PROBE_OUT"]


def signed_yaw(task, view):
    """(N,) [deg] in-plane turn of the stationary half since it was latched (``ClothTask._update_drift``, signed)."""
    now = view.points_w[:, task.geometry.stationary_idx, :2]
    a, b = task.drift_anchor_xy - task.drift_anchor_xy.mean(1, keepdim=True), now - now.mean(1, keepdim=True)
    yaw = torch.atan2((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(-1), (a * b).sum((-1, -2)))
    shift = (now.mean(1) - task.drift_anchor_xy.mean(1)).norm(dim=-1)
    on = task.drift_anchored.float()
    return torch.rad2deg(yaw) * on, shift * on


def patch(env_mod):
    dones0 = env_mod.ClothEnv._get_dones

    def get_dones(self):
        terminated, truncated = dones0(self)
        task, view, n, dev = self.task, self._step_state[1], self.num_envs, self.device
        if not hasattr(self, "pd"):
            zeros = lambda: torch.zeros(n, device=dev)
            self.pd = {k: zeros() for k in ("x0", "y0", "dir", "hold", "hold_nogate", "hold_nogate_nofinger",
                                            "t170", "yaw170", "shift170", "drift170")}
            self.pd_run = {"nogate": zeros(), "nofinger": zeros()}
            self.pd_left = torch.ones(n, dtype=torch.bool, device=dev)
        # An episode's first step: latch its start. eval.py resets again after its warm-up steps, so not only once.
        new = self.pd_left & (self.episode_length_buf <= 1)
        if bool(new.any()):
            g = task.geometry
            travel = view.points_w[:, g.stationary_idx].mean(1) - view.points_w[:, g.moving_idx].mean(1)
            centre = view.points_w.mean(1) - self.scene.env_origins
            start = {"x0": centre[:, 0], "y0": centre[:, 1], "dir": torch.rad2deg(torch.atan2(travel[:, 1], travel[:, 0])),
                     "t170": torch.full((n,), -1.0, device=dev)}
            for k in self.pd:
                self.pd[k] = torch.where(new, start.get(k, torch.zeros(n, device=dev)), self.pd[k])
            for k in self.pd_run:
                self.pd_run[k] = torch.where(new, 0.0, self.pd_run[k])
        a, run, live = self.pd, self.pd_run, self.pd_left
        yaw, shift = signed_yaw(task, view)
        angle_ok = view.fold_error < task.goal_angle_tolerance()
        fingers_ok = task.finger_count.fingers_on_sheet >= int(self.cfg.multi_finger.hold_fingers)
        run["nofinger"] = torch.where(angle_ok, run["nofinger"] + 1, 0.0)
        run["nogate"] = torch.where(angle_ok & fingers_ok, run["nogate"] + 1, 0.0)
        a["hold_nogate"] = torch.maximum(a["hold_nogate"], torch.where(live, run["nogate"], 0.0))
        a["hold_nogate_nofinger"] = torch.maximum(a["hold_nogate_nofinger"], torch.where(live, run["nofinger"], 0.0))
        a["hold"] = torch.maximum(a["hold"], torch.where(live, task.fold_hold.float(), 0.0))
        first = live & (a["t170"] < 0) & (torch.rad2deg(torch.nan_to_num(task.crease_angle)) >= 170.0)
        for key, now in (("t170", self.episode_length_buf.float()), ("yaw170", yaw), ("shift170", shift), ("drift170", task.drift)):
            a[key] = torch.where(first, now, a[key])
        ids = ((terminated | truncated) & live).nonzero(as_tuple=False).squeeze(1)
        if ids.numel():
            angle_end = torch.rad2deg(torch.nan_to_num(task.crease_angle))
            cols = {"env": torch.arange(n, device=dev), "side": task.sheet_size(), "len": self.episode_length_buf,
                    "angle_end": angle_end, "angle_end_ok": angle_ok, "drift": task.drift, "drift_max": task.drift_max,
                    "yaw": yaw, "shift": shift, "fingers": task.finger_count.fingers_on_sheet, **a, **task.termination_reasons,
                    # The ratchet is updated in the reward, after the dones: this step's angle belongs to it.
                    "angle_best": torch.maximum(torch.rad2deg(task.best_crease_angle), angle_end)}
            cols = {k: v[ids].float().cpu().tolist() for k, v in cols.items()}
            with open(OUT, "a") as f:
                for vals in zip(*cols.values()):
                    f.write(json.dumps({k: round(v, 5) for k, v in zip(cols, vals)}) + "\n")
            live[ids] = False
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
sys.argv = ["eval"] + sys.argv[1:]
runpy.run_module("isaacsimenvs.scripts.evaluation.eval", run_name="__main__", alter_sys=True)
