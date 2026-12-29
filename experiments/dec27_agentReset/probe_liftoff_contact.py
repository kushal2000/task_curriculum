"""What touches the moving half when a flat sheet comes off the table: eval.py with one .jsonl line ($PROBE_OUT) per env's first episode.
Over the steps the crease is at 0.5 - 5 deg, per finger: the force on the moving half, split into pressing down / carrying up (its vertical part)
and the rest (horizontal: a push on the sheet's side or a drag along it), and the force on the stationary half. At the first step past 2 deg:
each fingertip's centre relative to the moving half (beyond the far edge / a side edge / the crease, height above it). Fingers in the order
index, middle, pinky, ring, thumb. Run through experiments/dec21_progress_goal/probe_turning.sh with SCRIPT=../dec27_agentReset/probe_liftoff_contact.py."""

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
        g, pen = task.geometry, self.backend.penetration
        if not hasattr(self, "lc"):
            self.lc = {"snap": [None] * n}
            self.lc_left = torch.ones(n, dtype=torch.bool, device=dev)
            self.lc_sum = torch.zeros(n, 5, 4, device=dev)      # per finger over the steps at 0.5 - 5 deg: |F| on the moving half, press down, carry up, |F| on the stationary half
            self.lc_steps = torch.zeros(n, device=dev)
            self.lc_best = torch.zeros(n, device=dev)
        new = self.episode_length_buf <= 1
        self.lc_sum[new] = 0.0
        self.lc_steps[new] = 0.0
        angle = torch.rad2deg(torch.nan_to_num(task.crease_angle))
        self.lc_best = torch.where(new, angle, torch.maximum(self.lc_best, angle))
        force, fz = pen.finger_force, pen.finger_force_z                           # (N, 5, [moving, stationary]), (N, 5) z > 0: the finger presses down
        rising = (angle >= 0.5) & (angle < 5.0) & ~new
        self.lc_sum += rising[:, None, None] * torch.stack((force[..., 0], fz.clamp(min=0), (-fz).clamp(min=0), force[..., 1]), -1)
        self.lc_steps += rising.float()
        pts = view.points_w
        mov, stat = pts[:, g.moving_idx], pts[:, g.stationary_idx]
        mov_c = mov.mean(1)
        u = mov_c - stat.mean(1)
        u[:, 2] = 0.0
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)                      # horizontal, from the crease to the moving half's far edge
        v = torch.stack((-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])), -1)
        along = ((mov - mov_c[:, None]) * u[:, None]).sum(-1)
        across = ((mov - mov_c[:, None]) * v[:, None]).sum(-1)
        tips = self.robot.data.body_pos_w[:, [self.robot.body_names.index(x) for x in self.backend.robot_spec.fingertip_link_names]]
        t_along = ((tips - mov_c[:, None]) * u[:, None]).sum(-1)                   # (N, 5)
        t_across = ((tips - mov_c[:, None]) * v[:, None]).sum(-1)
        past_far = t_along - along.amax(-1, keepdim=True)                         # > 0: the fingertip's centre is beyond the far edge
        past_crease = along.amin(-1, keepdim=True) - t_along                      # > 0: on the stationary half's side of the crease
        past_side = t_across.abs() - across.abs().amax(-1, keepdim=True)          # > 0: beyond a side edge
        height = tips[..., 2] - mov[..., 2].mean(-1, keepdim=True)                # the fingertip's centre above the moving half
        for i in torch.nonzero((angle >= 2.0) & ~new & self.lc_left).flatten().tolist():
            if self.lc["snap"][i] is None:
                r = lambda x: [round(float(q), 2) for q in x]  # noqa: E731
                mm = lambda x: [round(1e3 * float(q), 1) for q in x]  # noqa: E731
                self.lc["snap"][i] = dict(step=int(self.episode_length_buf[i]), angle=round(float(angle[i]), 1), force_moving=r(force[i, :, 0]), force_z=r(fz[i]),
                                          force_stationary=r(force[i, :, 1]), past_far_mm=mm(past_far[i]), past_crease_mm=mm(past_crease[i]),
                                          past_side_mm=mm(past_side[i]), height_mm=mm(height[i]))
        ids = ((terminated | truncated) & self.lc_left & ~new).nonzero(as_tuple=False).squeeze(1)
        if ids.numel():
            r = task.termination_reasons
            with open(OUT, "a") as f:
                for i in ids.tolist():
                    f.write(json.dumps({"side": float(task.sheet_size()[i]), "len": int(self.episode_length_buf[i]), "fold": bool(r["fold"][i]),
                                        "angle_best": round(float(self.lc_best[i]), 1), "rise_steps": int(self.lc_steps[i]),
                                        "rise_sum": [[round(float(q), 2) for q in row] for row in self.lc_sum[i]], "at2": self.lc["snap"][i]}) + "\n")
            self.lc_left[ids] = False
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
