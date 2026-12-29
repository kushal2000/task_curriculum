"""Which finger turns the plates over: eval.py with one .jsonl line ($PROBE_OUT) per env's first episode. For every finger, the work its contact
force does on the plates' tilting: (fingertip - plate origin) x force, times the plate's turn about a horizontal axis since the last step (sliding and
in-plane turning do not count). Also which half turns over: the largest crease angle, the largest while the stationary half is within 30 deg of flat,
the stationary half's largest tilt, and how the episode ended. Work is summed separately while a plate stands at 3-90 deg and past 90 deg. Fingers in RobotSpec.fingertip_link_names order."""

import json
import os
import runpy
import sys

import torch

OUT = os.environ["PROBE_OUT"]


def patch(env_mod):
    from isaacsimenvs.tasks.cloth.backends.rigid import penetration as pen

    BODY_PREFIX = pen.fsa.BODY_PREFIX

    cls = next(c for c in vars(pen).values() if isinstance(c, type) and "read" in vars(c) and "_build_views" in vars(c))
    read0 = cls.read

    def read(self):
        out = read0(self)
        b = self.b
        F = torch.zeros(b.num_envs, len(self.finger_prefixes), max(v.filter_count for v, *_ in self.views), 3, device=b.device)
        for view, env, finger, _moving in self.views:                    # the force ON each finger link; on the plate it is the opposite
            f = -torch.nan_to_num(view.get_contact_force_matrix(dt=self.physics_dt).to(b.device))
            F.index_put_((env[:, None], finger[:, None], torch.arange(f.shape[1], device=b.device)[None]), f, accumulate=True)
        self.plate_force_vec = F
        return out

    cls.read = read
    dones0 = env_mod.ClothEnv._get_dones

    def get_dones(self):
        terminated, truncated = dones0(self)
        task, view, n, dev = self.task, self._step_state[1], self.num_envs, self.device
        p = self.backend.penetration
        F = p.plate_force_vec
        P = F.shape[2]
        pos, normal = torch.zeros(n, P, 3, device=dev), torch.zeros(n, P, 3, device=dev)
        normal[..., 2] = 1.0
        for shape, art in enumerate(self.backend.arts):
            envs = self.backend.pool.members(shape)
            if len(envs) == 0:
                continue
            idx = torch.tensor([i for i, name in enumerate(art.body_names) if name.startswith(BODY_PREFIX)])   # the contact view's plate order
            x, q = self.backend.pool._pose(art)
            x, q = x[:, idx].to(dev), q[:, idx].to(dev)
            w, a, b_, c = q.unbind(-1)
            pos[envs, : idx.numel()] = x
            normal[envs, : idx.numel()] = torch.stack((2 * (a * c + w * b_), 2 * (b_ * c - w * a), 1 - 2 * (a * a + b_ * b_)), -1)
        if not hasattr(self, "pt"):
            self.pt = {"work": torch.zeros(n, 5, 2, device=dev), "dir": torch.zeros(n, device=dev), "force": torch.zeros(n, 5, device=dev),
                       **{k: torch.zeros(n, device=dev) for k in ("angle_best", "angle_level", "stationary_tilt")}}
            self.pt_left, self.pt_prev = torch.ones(n, dtype=torch.bool, device=dev), normal
        new = self.episode_length_buf <= 1
        g = task.geometry
        tasks = g.goal_tasks is not None and g.goal_tasks.task is not None
        if tasks:
            travel = torch.rad2deg(g.goal_travel_direction(view.points_w))
        else:
            t = view.points_w[:, g.stationary_idx].mean(1) - view.points_w[:, g.moving_idx].mean(1)
            travel = torch.rad2deg(torch.atan2(t[:, 1], t[:, 0]))
        self.pt["dir"] = torch.where(new, travel % 360, self.pt["dir"])
        turn = torch.cross(self.pt_prev, normal, dim=-1)                 # (N, P, 3): axis x sin(step's turn); a vertical normal ignores yaw
        turn[..., 2] = 0.0
        turn[new] = 0.0
        self.pt_prev = normal
        tips = getattr(self, "fingertip_pos_w", None)
        if tips is None:
            tips = self.robot.data.body_pos_w[:, [self.robot.body_names.index(x) for x in self.backend.robot_spec.fingertip_link_names]]
        arm = tips[:, :, None] - pos[:, None]                            # (N, 5, P, 3)
        dW = (torch.cross(arm, F, dim=-1) * turn[:, None]).sum(-1)       # (N, 5, P)
        tilt = torch.rad2deg(torch.acos(normal[..., 2].clamp(-1, 1)))
        for k, on in enumerate(((tilt > 3) & (tilt <= 90), tilt > 90)):
            self.pt["work"][..., k] = torch.where(new[:, None], 0.0, self.pt["work"][..., k] + (dW * on[:, None]).sum(-1))
        angle = torch.rad2deg(torch.nan_to_num(task.crease_angle))
        flat = torch.rad2deg(torch.acos(view.frame_r[:, 2, 2].clamp(-1, 1)))
        for key, now in (("angle_best", angle), ("angle_level", torch.where(flat < 30.0, angle, 0.0)), ("stationary_tilt", flat)):
            self.pt[key] = torch.where(new, 0.0, torch.maximum(self.pt[key], now))
        ids = ((terminated | truncated) & self.pt_left & ~new).nonzero(as_tuple=False).squeeze(1)
        if ids.numel():
            r = task.termination_reasons
            piece = torch.rad2deg(torch.nan_to_num(task.crease_angle))
            with open(OUT, "a") as f:
                for i in ids.tolist():
                    f.write(json.dumps({"dir": float(self.pt["dir"][i]), "side": float(task.sheet_size()[i]), "len": int(self.episode_length_buf[i]),
                                        "angle": float(piece[i]), "fold": bool(r["fold"][i]), "drift": float(task.drift[i]),
                                        **{k: round(float(self.pt[k][i]), 2) for k in ("angle_best", "angle_level", "stationary_tilt")},
                                        "end": [k for k, v in r.items() if bool(v[i])],
                                        "work": [[round(float(v), 5) for v in x] for x in self.pt["work"][i]]}) + "\n")
            self.pt_left[ids] = False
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
