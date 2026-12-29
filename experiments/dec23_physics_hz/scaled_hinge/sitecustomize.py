"""Hinge values relative to each sheet's own weight and size (the range found in ../../dec23_hinge_bounce), without touching the
training code: with SCALED_HINGE=1 and this folder on PYTHONPATH, python loads this file at startup and it wraps
PlateRandomization.draw. After every reset's draw (mass included) each reset env gets, on all its hinges,

    stiffness = S G / pi    S   uniform 0-1            (spring torque at 180 deg / the piece's weight torque)
    damping   = tau G       tau log-uniform 0.15-0.5   [s/rad]
    armature  = JI I        JI  log-uniform 0.3-3      (/ the piece's own inertia about the crease)

for the mean moving piece: reach L = side / 2, width w = aspect side / (number of moving pieces), areal density rho:
G = rho g w L^2 / 2, I = rho w L^3 / 3. Two pieces of a square sheet: G = rho g side^3 / 16, I = rho side^4 / 48, as probed.
The recipe's own hinge draws must be off (launch.sh does that). SCALED_HINGE_CHECK=1 reads the first draw back from PhysX."""

import os
import sys

if os.environ.get("SCALED_HINGE") == "1":
    NAME = "isaacsimenvs.tasks.cloth.backends.rigid.randomization"

    def patch(module):
        import math

        import torch

        cls = module.PlateRandomization
        draw0 = cls.draw

        def draw(self, env_ids):
            draw0(self, env_ids)
            b = self.b
            rd = b.cfg.domain_randomization.cloth
            if tuple(rd.hinge_stiffness) != (0.0, 0.0) or tuple(rd.hinge_damping_scale) != (1.0, 1.0) or self.material:
                raise ValueError("SCALED_HINGE replaces the recipe's hinge draws: turn those off")
            ids = torch.as_tensor(env_ids, device=b.device, dtype=torch.long).reshape(-1)
            if ids.numel() == 0:
                return
            first = not hasattr(self, "_scaled_rng")
            if first:                                       # its own stream: every other draw of the run stays as it was
                self._scaled_rng = torch.Generator(device=b.device)
                self._scaled_rng.manual_seed(20261224 + int(getattr(b.cfg, "seed", 0) or 0))
            u = torch.rand(3, ids.numel(), device=b.device, generator=self._scaled_rng)
            log = lambda x, lo, hi: torch.exp(math.log(lo) + x * math.log(hi / lo))  # noqa: E731
            S, tau, JI = u[0], log(u[1], 0.15, 0.5), log(u[2], 0.3, 3.0)
            rho = float(b.cfg.rigid_cloth.density) * self.sample["mass"][ids]
            L = 0.5 * torch.as_tensor(b.env_size_np, device=b.device, dtype=torch.float32)[ids]
            for k in b.pool.shapes_in(ids):
                keep, local = b.pool_rows(k, ids)
                if local.numel() == 0:
                    continue
                sel = (lambda v: v) if keep is None else (lambda v: v[keep.to(v.device)])
                sh, art = b.shapes[k], b.arts[k]
                reach = sel(L)
                width = 2.0 * float(sh.aspect) * reach / len(sh.half_fold_moving())
                G = sel(rho) * 9.81 * width * reach**2 / 2
                inertia = sel(rho) * width * reach**3 / 3
                value = {"stiffness": sel(S) * G / math.pi, "damping": sel(tau) * G, "armature": sel(JI) * inertia}
                for name, v in value.items():
                    getattr(art, f"write_joint_{name}_to_sim")(v.unsqueeze(1).expand(-1, art.num_joints).contiguous(), env_ids=local)
                if first and os.environ.get("SCALED_HINGE_CHECK") == "1":
                    view = art.root_physx_view
                    got = {"stiffness": view.get_dof_stiffnesses(), "damping": view.get_dof_dampings(), "armature": view.get_dof_armatures()}
                    err = {n: float((got[n].to(b.device)[local] / value[n].clamp(min=1e-12).unsqueeze(1) - 1).abs().max()) for n in value}
                    mass = float(view.get_masses()[local.cpu()].sum(1)[0])
                    want = float(sel(rho)[0] * 4 * sh.aspect * reach[0] ** 2)
                    print(f"[scaled_hinge] {sh.name}: {local.numel()} envs, {len(sh.half_fold_moving())} moving pieces, read-back relative error {err}, "
                          f"sheet mass {mass:.5f} kg (rho x area {want:.5f})", flush=True)
                if first:
                    print(f"[scaled_hinge] {sh.name}: " + ", ".join(f"{n} {float(v.min()):.2g}..{float(v.max()):.2g}" for n, v in value.items()), flush=True)

        cls.draw = draw
        print("[scaled_hinge] hinge stiffness, damping and armature follow each sheet's weight and size", flush=True)

    class Finder:
        def find_spec(self, name, path, target=None):
            if name != NAME:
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

    sys.meta_path.insert(0, Finder())
