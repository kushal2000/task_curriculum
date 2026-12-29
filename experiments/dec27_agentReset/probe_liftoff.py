"""How a policy gets a sheet that lies flat off the table: eval.py with one .jsonl line ($PROBE_OUT) per env's first episode. At the first step
the crease angle passes 5 deg (and again at 20 deg): how many fingertips are UNDER the moving half (within 1.5 cm of one of its points
horizontally, below it) and how many ON it (above); how far the stationary half has been pushed since the start; how far the sheet's outermost
point is from the table's edge; the largest force a finger put on the stationary half / the moving half up to then. Run through
experiments/dec21_progress_goal/probe_turning.sh with SCRIPT=../dec27_agentReset/probe_liftoff.py (any checkpoint, its own training world)."""

import json
import os
import runpy
import sys

import torch

OUT = os.environ["PROBE_OUT"]
NEAR = 0.015


def patch(env_mod):
    dones0 = env_mod.ClothEnv._get_dones

    def get_dones(self):
        terminated, truncated = dones0(self)
        task, view, n, dev = self.task, self._step_state[1], self.num_envs, self.device
        g = task.geometry
        if not hasattr(self, "lo"):
            self.lo = {"at5": [None] * n, "at20": [None] * n}
            self.lo_left = torch.ones(n, dtype=torch.bool, device=dev)
            self.lo_start = torch.zeros(n, 3, device=dev)
            self.lo_force = torch.zeros(n, 2, device=dev)
            self.lo_best = torch.zeros(n, device=dev)
        new = self.episode_length_buf <= 1
        pts = view.points_w
        stat_c = pts[:, g.stationary_idx].mean(1)
        self.lo_start = torch.where(new[:, None], stat_c, self.lo_start)
        force = self.backend.finger_contact_force()                               # (N, 5, [moving, stationary])
        peak = torch.stack((force[..., 1].amax(-1), force[..., 0].amax(-1)), -1)
        self.lo_force = torch.where(new[:, None], peak, torch.maximum(self.lo_force, peak))
        angle = torch.rad2deg(torch.nan_to_num(task.crease_angle))
        self.lo_best = torch.where(new, angle, torch.maximum(self.lo_best, angle))
        tips = self.robot.data.body_pos_w[:, [self.robot.body_names.index(x) for x in self.backend.robot_spec.fingertip_link_names]]
        mov = pts[:, g.moving_idx]                                                # (N, M, 3)
        d = (tips[:, :, None, :2] - mov[:, None, :, :2]).norm(dim=-1)             # (N, 5, M)
        near, k = d.min(-1)
        z_sheet = torch.gather(mov[..., 2][:, None].expand(-1, 5, -1), 2, k[..., None]).squeeze(-1)
        under = (near < NEAR) & (tips[..., 2] < z_sheet)
        over = (near < NEAR) & (tips[..., 2] >= z_sheet)
        local = pts - self.scene.env_origins[:, None]
        half = torch.tensor([float(v) for v in self.backend.table_half], device=dev)
        margin = (half - local[..., :2].abs().amax(1)).amin(-1)
        for key, deg in (("at5", 5.0), ("at20", 20.0)):
            for i in torch.nonzero((angle >= deg) & ~new & self.lo_left).flatten().tolist():
                if self.lo[key][i] is None:
                    self.lo[key][i] = dict(step=int(self.episode_length_buf[i]), under=int(under[i].sum()), over=int(over[i].sum()),
                                           pushed_mm=round(1e3 * float((stat_c[i] - self.lo_start[i])[:2].norm()), 1), edge_margin_mm=round(1e3 * float(margin[i]), 1),
                                           press_stationary_N=round(float(self.lo_force[i, 0]), 2), force_moving_N=round(float(self.lo_force[i, 1]), 2),
                                           tip_z_mm=[round(1e3 * float(v), 1) for v in (tips[i, :, 2] - z_sheet[i])], tip_near_mm=[round(1e3 * float(v), 1) for v in near[i]])
        ids = ((terminated | truncated) & self.lo_left & ~new).nonzero(as_tuple=False).squeeze(1)
        if ids.numel():
            r = task.termination_reasons
            with open(OUT, "a") as f:
                for i in ids.tolist():
                    f.write(json.dumps({"side": float(task.sheet_size()[i]), "len": int(self.episode_length_buf[i]), "fold": bool(r["fold"][i]),
                                        "angle_best": round(float(self.lo_best[i]), 1), "end": [k_ for k_, v in r.items() if bool(v[i]) and not k_.startswith(("shape_", "fold_"))],
                                        "at5": self.lo["at5"][i], "at20": self.lo["at20"][i]}) + "\n")
            self.lo_left[ids] = False
        return terminated, truncated

    env_mod.ClothEnv._get_dones = get_dones


class Hook:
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
