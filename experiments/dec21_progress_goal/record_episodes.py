"""Whole episodes for videos: train.py with the actor frozen (as probe_attempts.py); every ended episode of the last $REC_ENVS envs
(the SAPG block without exploration bonus) goes to $REC_OUT/<i>.pkl: meshes, body poses per step, the goal, how it ended."""

import os
import pickle
import runpy
import sys

import numpy as np
import torch

OUT, M, STRIDE = os.environ["REC_OUT"], int(os.environ.get("REC_ENVS", 128)), 2
os.makedirs(OUT, exist_ok=True)


def travel(env):
    """(N,) [deg] the direction the fold carries the moving half (runs without goal tasks: moving half -> stationary half)."""
    g, x = env.task.geometry, env._step_state[1].points_w
    if g.goal_tasks is not None and g.goal_tasks.task is not None:
        return torch.rad2deg(g.goal_travel_direction(x))
    t = x[:, g.stationary_idx].mean(1) - x[:, g.moving_idx].mean(1)
    return torch.rad2deg(torch.atan2(t[:, 1], t[:, 0]))


def half_goal(env, w, start, origin):
    """The start sheet with its moving half folded over, for a run without a goal sheet; None with one."""
    if env.task.surface:
        return None
    goal = start.copy()
    goal[torch.as_tensor(env.task.geometry.moving_idx).cpu().numpy()] = env.folded_half_w()[w].cpu().numpy() - origin
    return goal


def patch(env_mod):
    dones0 = env_mod.ClothEnv._get_dones
    n_saved = [0]

    def pieces(self, w, s):
        """[deg] the angles of env ``w``'s centre-crease pieces (``s``: its shape)."""
        b, on = self.backend, self.backend.physics_dr.centre[s]
        if b.pool.mv is not None:
            q = b.pool.hinge_angles()[w, : on.numel()]
        else:
            q = torch.as_tensor(b.arts[s].data.joint_pos)[(b.pool.members(s) == w).nonzero()[0, 0]]
        return torch.rad2deg(q.abs()[on.to(q.device)])

    def get_dones(self):
        from isaacsimenvs.scripts.visualization.live_viser.scene import PhysxScene

        terminated, truncated = dones0(self)
        task, view = self.task, self._step_state[1]
        envs = list(range(self.num_envs - M, self.num_envs))
        if not hasattr(self, "rec_scene"):
            self.rec_scene = PhysxScene(self)
            self.rec = {w: {"frames": [], "start": None} for w in envs}
            self.rec_idx = [(k, torch.as_tensor([inst[w] for w in envs if w in inst], device=self.device, dtype=torch.long), {w: j for j, w in enumerate(x for x in envs if x in inst)})
                            for k, (_a, _r, inst, _b) in enumerate(self.rec_scene.assets)]
        sc = self.rec_scene
        length = self.episode_length_buf[envs].cpu().numpy()
        active = self.backend.pool.active[envs].cpu().numpy()
        org = self.scene.env_origins[envs].cpu().numpy()
        for j, w in enumerate(envs):                          # eval.py resets once more after a few steps, with no done: start over
            if length[j] <= 1:
                self.rec[w] = {"frames": [], "start": None}
        pts = view.points_w[envs].cpu().numpy() - org[:, None]
        done = (terminated | truncated)[envs].cpu().numpy()
        if n_steps[0] % STRIDE == 0 or done.any():
            pose = {}
            for k, idx, _m in self.rec_idx:
                d = sc.assets[k][0].data
                pose[k] = torch.cat([d.body_pos_w[idx], d.body_quat_w[idx]], dim=-1).cpu().numpy()
            for j, w in enumerate(envs):
                f = {}
                for k, _idx, m in self.rec_idx:
                    root = sc.assets[k][1]
                    if root.startswith("FoldPool") and root != f"FoldPool{int(active[j])}":
                        continue
                    if w in m:
                        p = pose[k][m[w]].copy()
                        p[:, :3] -= org[j]
                        f[k] = p.astype(np.float32)
                self.rec[w]["frames"].append(f)
        for j, w in enumerate(envs):
            if self.rec[w]["start"] is None:
                self.rec[w]["start"] = pts[j]
                self.rec[w]["dir0"] = float(travel(self)[w]) % 360
            if length[j] == 12:
                self.rec[w]["start"], self.rec[w]["goal"] = pts[j], half_goal(self, w, pts[j], org[j])
        if done.any():
            goal = (task.goal_reference_w(view)[envs]).cpu().numpy() - org[:, None] if task.surface else [self.rec[w].get("goal") for w in envs]
            names = [s.name for s in self.backend.shapes]
            es = self.backend.family_assignment
            es = es.env_shape_t if hasattr(es, "env_shape_t") else torch.as_tensor(es.env_shape)
            for j, w in enumerate(envs):
                if not done[j]:
                    continue
                r = self.rec[w]
                if length[j] > 40 and goal[j] is not None:
                    root = f"FoldPool{int(active[j])}/"
                    shapes = [s for s in sc.shapes(w) if s.kind in ("robot", "table") or s.label.startswith(root)]
                    rec = {"shapes": [(s.key, s.label, s.verts, s.faces, s.kind, s.rgb) for s in shapes],
                           "frames": r["frames"], "start": r["start"], "goal": goal[j], "dir0": r["dir0"], "stride": STRIDE,
                           "shape": names[int(es[w])], "len": int(length[j]), "side": float(task.sheet_size()[w]),
                           "in_place": float(task.in_place_dist[w]), "aligned": float(task.aligned_dist[w]), "drift": float(task.drift[w]),
                           "pieces": int(pieces(self, w, int(es[w])).numel()),
                           "pieces150": int((pieces(self, w, int(es[w])) > 150).sum()),
                           "reason": [k for k, v in task.termination_reasons.items() if bool(v[w])]}
                    with open(f"{OUT}/{n_saved[0]:04d}.pkl", "wb") as h:
                        pickle.dump(rec, h)
                    n_saved[0] += 1
                    print(f"[rec] {n_saved[0]} {rec['shape']} dir {rec['dir0']:.0f} {rec['reason']} len {rec['len']} in_place {rec['in_place']:.3f}", flush=True)
                self.rec[w] = {"frames": [], "start": None}
        n_steps[0] += 1
        return terminated, truncated

    n_steps = [0]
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
MODULE = os.environ.get("REC_MODULE", "isaacsimenvs.scripts.training.train")
sys.argv = [MODULE.rsplit(".", 1)[-1]] + sys.argv[1:]
runpy.run_module(MODULE, run_name="__main__", alter_sys=True)
