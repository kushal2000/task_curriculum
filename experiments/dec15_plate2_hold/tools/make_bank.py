"""The bank of pinched start states for fold_pool.grasp_start_bank (backends/rigid/grasp_start.py).

Per env of a plate2 scene under the recipe's randomization (sheet size / place / heading, rest offset, mass,
hinge, table height): the moving plate lifted to a random angle with the hinge held by a stiff drive, a hand
pose solved for it (ik.py: thumb on the inner face opposite the middle and ring fingers, four fingers on the
outer face), the hand closed over 0.5 s, the hinge released, 2 s held. A state is kept when the thumb and at
least three of the four fingers still press the plate, the hinge moved < 15 deg and nothing the env would
end the episode on happened; what is stored is the simulator state at the end of the hold.

    .venv_isaacsim/bin/python experiments/dec15_plate2_hold/tools/make_bank.py --n 16384 --out <bank.npz>
"""
import argparse, re, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RECIPE = "experiments/nov25_better_rigidcloth/plate2/plate2.yaml"
TASK = "Isaacsimenvs-RigidCloth-Direct-v0"
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


class Contacts:
    """Per env, per finger, per plate: the contact force [N] (summed over the finger's links)."""
    def __init__(self, inner):
        import torch
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
        from isaacsimenvs.tasks.cloth.backends.rigid.penetration import finger_link_names
        self.torch = torch
        b = inner.backend; self.n, self.device = inner.num_envs, inner.device; self.dt = float(b.sim.get_physics_dt())
        links = finger_link_names(b)
        fol = [next(i for i, f in enumerate(FINGERS) if re.match(rf"r_{f}_", ln)) for ln in links]
        robot = b.robot.cfg.prim_path.rsplit("/", 1)[-1]
        physics = SimulationManager.get_physics_sim_view()
        self.plates = [[] for _ in range(self.n)]; self.views = []; self.max_plates = 2
        for s, art in enumerate(b.arts):
            bodies = [nm for nm in art.body_names if nm.startswith(fsa.BODY_PREFIX)]
            asset = art.cfg.prim_path.rsplit("/", 1)[-1]; sensors, filters = [], []
            for env in [int(e) for e in b.pool.members(s).tolist()]:
                self.plates[env] = [nm[len(fsa.BODY_PREFIX):] for nm in bodies]
                for ln in links:
                    sensors.append(f"/World/envs/env_{env}/{robot}/{ln}"); filters.append([f"/World/envs/env_{env}/{asset}/{nm}" for nm in bodies])
            if not sensors: continue
            view = physics.create_rigid_contact_view(sensors, filter_patterns=filters, max_contact_data_count=8 * len(sensors) * len(bodies))
            env_of = [int(re.search(r"/env_(\d+)/", p_).group(1)) for p_ in view.sensor_paths]
            link_of = [links.index(p_.rsplit("/", 1)[-1]) for p_ in view.sensor_paths]
            self.views.append((view, len(bodies), torch.tensor(env_of, device=self.device), torch.tensor([fol[i] for i in link_of], device=self.device)))
    def read(self):
        torch = self.torch
        out = torch.zeros(self.n, 5, self.max_plates, device=self.device)
        for view, npl, env_of, fin in self.views:
            f = view.get_contact_force_matrix(dt=self.dt).to(self.device).norm(dim=-1)
            out.view(self.n * 5, self.max_plates)[:, :npl].index_add_(0, env_of * 5 + fin, f)
        return out


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--n", type=int, default=16384); p.add_argument("--sq_f", type=float, default=0.008); p.add_argument("--sq_t", type=float, default=0.020)
    p.add_argument("--theta", type=float, nargs=2, default=[40.0, 100.0]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=14); p.add_argument("--recipe", default=RECIPE)
    AppLauncher.add_app_launcher_args(p); args = p.parse_args()
    args.headless = True; args.device = "cuda:0"
    sys.argv = [sys.argv[0]]
    app = AppLauncher(args).app
    import gymnasium as gym, torch
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import isaacsimenvs  # noqa
    from isaacsimenvs.tasks.loader import hydra_task_config_with_yaml
    from isaacsimenvs.scripts.evaluation.protocol import disable_randomization
    import ik
    n = args.n; out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    @hydra_task_config_with_yaml(TASK, "rl_games_sapg_cfg_entry_point", experiment=args.recipe)
    def run(cfg, _agent):
        cfg.scene.num_envs = n; cfg.sim.device = args.device; cfg.seed = args.seed
        keep = {k: getattr(cfg.reset, k) for k in ("reset_position_noise_x", "reset_position_noise_y", "table_reset_z_range", "fixed_start_pose")}
        disable_randomization(cfg)          # obs / action / robot DR off; the plates' physics DR stays the recipe's
        for k, v in keep.items(): setattr(cfg.reset, k, v)       # the sheet's place and the table height stay random too
        slab = float(cfg.fold_pool.thickness_range[0])
        cfg.fold_pool.init_fold_prob = 0.0; cfg.episode_length_s = 60.0
        cfg.fold_pool.size_seed = 1000 + args.seed               # sizes of its own (uniform over the range, 1 mm steps)
        env = gym.make(TASK, cfg=cfg)
        inner = env.unwrapped; rb = inner.backend; dev = inner.device; task = inner.task
        names = list(inner.robot_layout.joint_names); col = {k: i for i, k in enumerate(names)}
        assert names == list(inner.robot.joint_names), "robot_layout.joint_names is not the articulation's order"
        art = rb.arts[0]
        env.reset()                          # draws the physics and the table height of every env
        to_t = lambda v: v if isinstance(v, torch.Tensor) else torch.as_tensor(np.asarray(v), device=dev)
        margin = rb.physics_dr.sample["contact_margin"].clone()
        table_root_z = task.table_z.clone(); table_top = table_root_z + float(cfg.cloth.table_half_thickness)
        k_env = to_t(art.data.joint_stiffness).clone(); d_env = to_t(art.data.joint_damping).clone()
        print(f"[bank] {n} envs; rest offset {margin.min()*1e3:.1f}-{margin.max()*1e3:.1f} mm, table top {table_top.min():.3f}-{table_top.max():.3f}, "
              f"sizes {rb.env_size_np.min():.3f}-{rb.env_size_np.max():.3f}", flush=True)
        rb.physics_dr.draw = lambda ids: None
        table_pose = torch.zeros(n, 7, device=dev); table_pose[:, 2] = table_root_z; table_pose[:, 3] = 1.0
        task.sample_table = lambda ids, pinned_z=None: table_pose[ids]

        g = torch.Generator(device="cpu"); g.manual_seed(args.seed)
        ids_all = torch.arange(n, device=dev)
        r = cfg.reset
        noise = (torch.rand(n, 2, generator=g) * 2 - 1).to(dev) * torch.tensor([r.reset_position_noise_x, r.reset_position_noise_y], device=dev)
        yaw0 = ((torch.rand(n, generator=g) * 2 - 1) * np.pi).to(dev)
        xy_w, yaw_t = rb._fit_on_table(ids_all, inner.scene.env_origins[:, :2] + noise, yaw0)   # the env's own fit onto the table
        theta = torch.deg2rad(args.theta[0] + (args.theta[1] - args.theta[0]) * torch.rand(n, generator=g)).to(dev)
        centre = (xy_w - inner.scene.env_origins[:, :2] + rb.pool.centre_offset[:, :2]).cpu().numpy()     # env frame
        cz = (table_top + margin + 0.5 * slab + 0.0005).cpu().numpy()
        jobs = [dict(c=tuple(centre[e]), yaw=float(yaw_t[e]), size=float(rb.env_size_np[e]), theta=float(theta[e]), cz=float(cz[e]),
                     table_z=float(table_top[e]), clear=0.5 * slab + float(margin[e]) + 0.007, sq_f=args.sq_f, sq_t=args.sq_t, seed=e) for e in range(n)]
        t0 = time.time()
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            sols = []
            for i, s in enumerate(ex.map(ik.solve_env, jobs, chunksize=8)):
                sols.append(s)
                if (i + 1) % 2048 == 0: print(f"[bank] ik {i + 1}/{n} {time.time() - t0:.0f} s", flush=True)
        ik_err = np.array([s["err_mm"] for s in sols])
        print(f"[bank] ik {time.time() - t0:.0f} s; pad error mm: median {np.median(ik_err):.2f}; > 3 mm: {(ik_err > 3).sum()}", flush=True)
        Q = {k: np.zeros((n, len(names))) for k in ("open", "squeeze")}
        for e, s in enumerate(sols):
            for k in Q:
                for j, v in zip(ik.MOVED, s[k]): Q[k][e, col[j]] = v
        qo = torch.tensor(Q["open"], device=dev, dtype=torch.float32); qs = torch.tensor(Q["squeeze"], device=dev, dtype=torch.float32)

        ctrl = inner.controller
        ctrl.sample_reset = lambda ids: (qo[ids], torch.zeros_like(qo[ids]))
        ph = {"a": 0.0}
        def process(actions, start):
            a = ph["a"]; a = a * a * (3 - 2 * a); t_ = (1 - a) * qo + a * qs
            ctrl.targets[:] = t_; ctrl.prev_targets[:] = t_
        ctrl.process = process
        spawn_z = float(rb.pool._spawn_z)
        def write_sheet(env_ids, pose_w):
            rb.pool.set_start_joints(0, env_ids, theta[env_ids].unsqueeze(1))
            rb.pool.place(env_ids, xy_w[env_ids], yaw_t[env_ids])
        rb.write_sheet = write_sheet
        orig = inner._get_dones
        bad = torch.zeros(n, dtype=torch.bool, device=dev); watch = {"on": False}
        def dones():
            t, tr = orig()
            if watch["on"]:
                for k, v in task.termination_reasons.items():
                    if k in ("fall", "hand_far", "nonfinite", "finger_penetration", "off_table"): bad.__ior__(v)
            return torch.zeros_like(t), torch.zeros_like(tr)
        inner._get_dones = dones
        env.reset()
        # The sheet was placed at the pool's spawn height: move it down to rest on its own table, at its own rest offset.
        pose = torch.cat([to_t(art.data.root_pos_w), to_t(art.data.root_quat_w)], dim=1).clone()
        pose[:, 2] += torch.tensor(cz, device=dev, dtype=torch.float32) - spawn_z
        art.write_root_pose_to_sim(pose); art.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
        contacts = Contacts(inner)
        zeros = torch.zeros(n, int(inner.cfg.action_space), device=dev)
        art.write_joint_stiffness_to_sim(torch.full_like(k_env, 2.0)); art.write_joint_damping_to_sim(torch.full_like(d_env, 0.05))
        pl = rb.plasticity; y = pl.yield_angle.clone() if pl is not None and pl.enabled else torch.zeros(n, device=dev)
        def rest(v):
            if pl is not None and pl.enabled: pl.rest[0][:, 0] = v
            art.set_joint_position_target(v.unsqueeze(1))
        dt = float(inner.step_dt)
        for k in range(int(0.75 / dt)):
            ph["a"] = min(1.0, k * dt / 0.5); rest(theta); env.step(zeros)
        art.write_joint_stiffness_to_sim(k_env); art.write_joint_damping_to_sim(d_env)
        # Released: the plastic hinge's rest angle is the made angle less its yield; the elastic hinge's is flat.
        rest((theta - y).clamp(min=0.0) if pl is not None and pl.enabled else torch.zeros_like(theta)); env.step(zeros)
        a0 = to_t(art.data.joint_pos)[:, 0].clone()
        watch["on"] = True
        steps = int(round(args.hold / dt)); F = []
        for k in range(steps):
            env.step(zeros)
            if k >= steps // 2: F.append(contacts.read())
        F = torch.stack(F).mean(0)
        mv = contacts.plates[0].index("right")
        f = F[:, :, mv]                                            # (n, 5) on the moving plate
        a1 = to_t(art.data.joint_pos)[:, 0].clone()
        drift = torch.rad2deg(a1 - a0).abs()
        fingers = (f[:, 1:] > 0.05).sum(dim=1)
        ok = (f[:, 0] > 0.05) & (fingers >= 3) & (drift < 15.0) & ~bad
        okc = ok.cpu().numpy()
        print(f"[bank] kept {int(ok.sum())} of {n}: thumb off {(f[:, 0] <= 0.05).sum().item()}, < 3 fingers {(fingers < 3).sum().item()}, "
              f"hinge moved {(drift >= 15).sum().item()}, env failure {bad.sum().item()}; all four fingers {(ok & (fingers == 4)).sum().item()}", flush=True)
        ks = k_env.reshape(n, -1)[:, 0]; edges = torch.quantile(ks, torch.tensor([0.0, 1 / 3, 2 / 3, 1.0], device=dev))
        print("[bank] kept by hinge stiffness third: " + ", ".join(
            f"{float(edges[i]):.1e}-{float(edges[i + 1]):.1e}: {100 * float(ok[(ks >= edges[i]) & (ks <= edges[i + 1])].float().mean()):.0f}%" for i in range(3))
            + f"; hinge drift deg median {float(drift.median()):.1f}, 90% {float(drift.quantile(0.9)):.1f}", flush=True)
        root = torch.cat([to_t(art.data.root_pos_w) - inner.scene.env_origins, to_t(art.data.root_quat_w)], dim=1)
        c = lambda v: v.cpu().numpy()[okc]
        np.savez(out, shape=np.array(rb.shapes[0].name), joint_names=np.array(names),
                 size_mm=np.rint(rb.env_size_np * 1000.0).astype(np.int64)[okc],
                 joint_pos=c(to_t(inner.robot.data.joint_pos)).astype(np.float32), joint_target=c(qs),
                 sheet_root=c(root).astype(np.float32), hinge=c(a1).astype(np.float32),
                 table_z=c(table_root_z).astype(np.float32), contact_margin=c(margin).astype(np.float32),
                 finger_force=c(f).astype(np.float32), hinge_made=c(theta).astype(np.float32), hinge_stiffness=c(ks).astype(np.float32), yaw=c(yaw_t).astype(np.float32),
                 fingers=np.array(FINGERS))
        print("[bank] wrote", out, flush=True)
        env.close()
    run(); app.close()


if __name__ == "__main__":
    main()
