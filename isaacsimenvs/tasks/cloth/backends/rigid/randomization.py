"""The sheet's physics DR on the plates (``domain_randomization.cloth``), redrawn per env at every
reset: contact radius (and, with ``physx_chain.contact_offset_follows_rest``, the contact offset
with it), hinge damping and stiffness, mass. Friction (``cloth_min``) is drawn once at
startup, in ``contacts.py``."""

from __future__ import annotations

import math

import torch

from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
from isaacsimenvs.tasks.cloth.backends.rigid import contacts

__all__ = ["PlateRandomization"]


class PlateRandomization:
    """``sample`` holds each env's current draw (read by the viewer and the logs). Construction
    draws every env once."""

    def __init__(self, b) -> None:
        self.b = b
        n = b.num_envs
        self.mass_base = [a.root_physx_view.get_masses().clone() for a in b.arts]
        self.inertia_base = [a.root_physx_view.get_inertias().clone() for a in b.arts]
        # The masses / inertias as last written, kept here (PhysX's articulation mass API is CPU-side): a reset
        # edits its rows in place and writes them back, with no read-back and no GPU -> CPU copy.
        self.mass_cur = [m.clone() for m in self.mass_base]
        self.inertia_cur = [i.clone() for i in self.inertia_base]
        self.contact_radius = contacts.contact_radius(b)
        self.sample = {
            k: torch.ones(n, device=b.device) for k in ("slat_friction", "robot_friction", "hinge_damping", "mass")
        }
        if b.cfg.physx_chain.friction_model == "cloth_min":
            # Drawn once at startup (contacts.py); absolute values here, not factors.
            self.sample["slat_friction"] = b.friction_slat.to(b.device)
            self.sample["robot_friction"] = b.friction_robot.to(b.device)
            self.sample["table_friction"] = b.friction_table.to(b.device)
        self.sample["hinge_stiffness"] = torch.zeros(n, device=b.device)
        self.sample["bending_length"] = torch.zeros(n, device=b.device)
        self.sample["contact_radius"] = torch.full((n,), self.contact_radius, device=b.device)
        rd = b.cfg.domain_randomization.cloth
        if rd.hinge_stiffness_log and min(float(v) for v in rd.hinge_stiffness) <= 0.0:
            raise ValueError(f"hinge_stiffness_log needs hinge_stiffness > 0 at both ends, got {tuple(rd.hinge_stiffness)}")
        # Per articulation, per joint: material -> hinge factor (1 unless hinge_from_material).
        self.material = bool(rd.hinge_from_material)
        self.hinge_factor = []
        for sh, art in zip(b.shapes, b.arts):
            factors = []
            for name in art.joint_names:
                if not name.startswith(fsa.JOINT_PREFIX):
                    raise ValueError(f"[rigid_cloth] {sh.name}: unexpected joint {name!r} on a pool articulation")
                child = name[len(fsa.JOINT_PREFIX):]
                factors.append(sh.hinge_material_factor(child) if self.material else 1.0)
            self.hinge_factor.append(torch.tensor(factors, device=b.device, dtype=torch.float32))
        # rigid_cloth.hinge_{centre,flap}_{stiffness,damping}_scale: the centre crease (a hinge on the sheet's x = 0 line,
        # both ends) vs every other ("flap") crease, multiplying the material values. Per articulation, per joint.
        r_ = b.cfg.rigid_cloth
        sc = {k: float(getattr(r_, f"hinge_{k}_scale", 1.0) or 1.0)
              for k in ("centre_stiffness", "flap_stiffness", "centre_damping", "flap_damping")}
        self.hinge_k_scale, self.hinge_d_scale = [], []
        for sh, art in zip(b.shapes, b.arts):
            centre = []
            for name in art.joint_names:
                h = sh.hinge_of(name[len(fsa.JOINT_PREFIX):])
                centre.append(abs(float(h.a[0])) < 1e-6 and abs(float(h.b[0])) < 1e-6)
            c = torch.tensor(centre, device=b.device)
            self.hinge_k_scale.append(torch.where(c, sc["centre_stiffness"], sc["flap_stiffness"]).float())
            self.hinge_d_scale.append(torch.where(c, sc["centre_damping"], sc["flap_damping"]).float())
        # rigid_cloth.hinge_{stiffness,damping}_profile: factors across the sheet, by each hinge's place along x.
        for key, scales in (("hinge_stiffness_profile", self.hinge_k_scale), ("hinge_damping_profile", self.hinge_d_scale)):
            prof = getattr(r_, key, None)
            if not prof:
                continue
            import numpy as _np
            prof = _np.asarray([float(v) for v in prof])
            for i, (sh, art) in enumerate(zip(b.shapes, b.arts)):
                xs = []
                for name in art.joint_names:
                    h = sh.hinge_of(name[len(fsa.JOINT_PREFIX):])
                    xs.append(0.5 * (float(h.a[0]) + float(h.b[0])))
                rank = _np.argsort(_np.argsort(xs, kind="stable"), kind="stable")           # 0 = the -x most hinge
                pos = rank / max(len(xs) - 1, 1) if len(xs) > 1 else _np.asarray([0.5])
                f = _np.interp(pos, _np.linspace(0.0, 1.0, len(prof)), prof) if len(prof) > 1 else _np.full(len(xs), prof[0])
                scales[i] = scales[i] * torch.tensor(f, device=b.device, dtype=torch.float32)
                print(f"[dr] {key} on {sh.name}: " + ", ".join(
                    f"{art.joint_names[j][len(fsa.JOINT_PREFIX):]} x{f[j]:.2f}" for j in _np.argsort(xs, kind="stable")), flush=True)
        self.hinge_is_centre = []
        for sh, art in zip(b.shapes, b.arts):
            self.hinge_is_centre.append(torch.tensor(
                [abs(float(sh.hinge_of(nm[len(fsa.JOINT_PREFIX):]).a[0])) < 1e-6 and abs(float(sh.hinge_of(nm[len(fsa.JOINT_PREFIX):]).b[0])) < 1e-6
                 for nm in art.joint_names], device=b.device))
        rng_ = {k: getattr(r_, f"hinge_{k}_scale_range", None)
                for k in ("centre_stiffness", "flap_stiffness", "centre_damping", "flap_damping")}
        self.hinge_rand = {k: (float(v[0]), float(v[1])) for k, v in rng_.items() if v}
        for k in ("centre_stiffness", "flap_stiffness", "centre_damping", "flap_damping"):
            self.sample[f"hinge_{k}_scale"] = torch.ones(b.num_envs, device=b.device)
        if self.hinge_rand:
            print(f"[dr] per-env hinge scales (log-uniform): {self.hinge_rand}", flush=True)
        if any(v != 1.0 for v in sc.values()):
            print(f"[dr] hinge scales {sc}; centre creases per shape: "
                  f"{[int((k == sc['centre_stiffness']).sum()) if sc['centre_stiffness'] != sc['flap_stiffness'] else '-' for k in self.hinge_k_scale]}",
                  flush=True)
        # A rectangular sheet (fold_pool.width_range) scales x and y differently, which changes every hinge's
        # factor (crease length / distance across it): x ||S d||^2 / (sx sy) for a hinge along unit d.
        # Per env (N, J); 1 for square sheets.
        self.hinge_ratio = []
        xy = getattr(b, "xy_scale", None)
        variants = getattr(b, "variant_names", None) is not None
        for s, (sh, art) in enumerate(zip(b.shapes, b.arts)):
            n_env = int(b.num_envs)
            if not self.material:
                self.hinge_ratio.append(torch.ones(n_env, len(art.joint_names), device=b.device))
                continue
            sx = sy = None
            if xy is not None and xy.dim() == 2:
                sx, sy = xy[:, 0].to(b.device), xy[:, 1].to(b.device)
            if not variants and sx is None:
                self.hinge_ratio.append(torch.ones(n_env, len(art.joint_names), device=b.device))
                continue
            # Per design (variant groups: each env's own; else the shape): unit hinge direction and, against the
            # template's factor in hinge_factor, the design's own crease factor.
            dsgn = [d for d in range(len(b.designs)) if int(b.design_shape[d]) == s] if variants else [s]
            dirs = torch.zeros(len(b.designs), len(art.joint_names), 2)
            fac = torch.ones(len(b.designs), len(art.joint_names))
            for d in dsgn:
                shp = b.designs[d] if variants else sh
                for j, name in enumerate(art.joint_names):
                    child = name[len(fsa.JOINT_PREFIX):]
                    h = shp.hinge_of(child)
                    dx, dy = h.b[0] - h.a[0], h.b[1] - h.a[1]
                    nrm = math.hypot(dx, dy)
                    dirs[d, j] = torch.tensor([dx / nrm, dy / nrm])
                    if variants:
                        fac[d, j] = shp.hinge_material_factor(child) / sh.hinge_material_factor(child)
            env_d = (b.env_design_t if variants else torch.full((n_env,), s, dtype=torch.long)).to(b.device)
            dirs, fac = dirs.to(b.device)[env_d], fac.to(b.device)[env_d]                     # (N, J, 2), (N, J)
            if sx is None:
                self.hinge_ratio.append(fac)
                continue
            dx, dy = dirs[..., 0], dirs[..., 1]
            self.hinge_ratio.append(fac * ((sx[:, None] * dx) ** 2 + (sy[:, None] * dy) ** 2) / (sx * sy)[:, None])
        if self.material:
            print(
                "[rigid_cloth] hinge_from_material: hinge = material x factor per hinge; "
                + "; ".join(
                    f"{sh.name} " + ", ".join(f"{n.removeprefix(fsa.JOINT_PREFIX)} x{float(f):.2f}"
                                              for n, f in zip(art.joint_names, fac))
                    for sh, art, fac in zip(b.shapes, b.arts, self.hinge_factor)
                ),
                flush=True,
            )
        self.contact_offset_follows_rest = bool(b.cfg.physx_chain.contact_offset_follows_rest)
        self.contact_offset_margin = float(b.cfg.physx_chain.contact_offset_margin)
        if self.contact_offset_follows_rest and self.contact_offset_margin <= 0.0:
            raise ValueError("contact_offset_follows_rest needs physx_chain.contact_offset_margin > 0")
        self.draw(torch.arange(n, device=b.device))
        varies = [
            name for name in ("hinge_damping_scale", "hinge_stiffness", "contact_radius_offset", "mass_scale")
            if float(getattr(rd, name)[0]) != float(getattr(rd, name)[1])
        ]
        if varies:
            print(
                f"[rigid_cloth] physics DR per env at every reset"
                f"{' (hinge terms are the MATERIAL: bending viscosity / rigidity)' if self.material else ''}: hinge damping x"
                f"{tuple(rd.hinge_damping_scale)} (log), hinge stiffness {tuple(rd.hinge_stiffness)} "
                f"N m/rad{' (log)' if rd.hinge_stiffness_log else ''}, contact radius {self.contact_radius * 1e3:.1f}"
                f"{rd.contact_radius_offset[0] * 1e3:+.1f}..{rd.contact_radius_offset[1] * 1e3:+.1f} mm"
                f"{f' (contact offset +{self.contact_offset_margin * 1e3:.1f} mm each)' if self.contact_offset_follows_rest else ''}, "
                f"mass x{tuple(rd.mass_scale)} (friction: "
                f"{'per env at startup, see the cloth_min line' if b.cfg.physx_chain.friction_model == 'cloth_min' else 'fixed'})",
                flush=True,
            )


    def hinge_rand_draw(self, ids):
        """Draw (and record in ``sample``) each env's centre / flap stiffness / damping scale for this reset; ``{name:
        (N,)}`` over all envs (only ``ids`` redrawn). Unranged names stay 1."""
        out = {}
        for k in ("centre_stiffness", "flap_stiffness", "centre_damping", "flap_damping"):
            v = self.sample[f"hinge_{k}_scale"]
            if k in self.hinge_rand:
                lo, hi = (math.log(x) for x in self.hinge_rand[k])
                v[ids] = torch.exp(torch.empty(ids.numel(), device=v.device).uniform_(lo, hi))
            out[k] = v
        return out

    def draw(self, env_ids) -> None:
        """Re-draw the plates' physics for ``env_ids``: only the ranges that are not a point."""
        b = self.b
        rd = b.cfg.domain_randomization.cloth
        r = b.cfg.rigid_cloth
        ids = torch.as_tensor(env_ids, device=b.device, dtype=torch.long).reshape(-1)
        n = int(ids.numel())
        if n == 0:
            return

        def uni(lo_hi) -> torch.Tensor:
            return torch.empty(n, device=b.device).uniform_(float(lo_hi[0]), float(lo_hi[1]))

        def varies(lo_hi) -> bool:
            return float(lo_hi[0]) != float(lo_hi[1])

        arts = b.arts
        # Per articulation: which of `ids` it exists in, and its own instance rows for them -- on the GPU for the
        # joint writes, on the CPU for PhysX's CPU-side mass API. The CPU rows come from ONE copy of the reset's
        # ids and a cached CPU instance map, not a GPU -> CPU copy per design.
        ids_cpu = ids.cpu()
        if not hasattr(self, "_local_cpu"):
            b.pool.count(0)  # resolves the members / instance maps
            self._local_cpu = [None if b.pool._identity[k] else b.pool._local_of[k].cpu() for k in range(len(arts))]
        rows, rows_cpu = [], []
        for k in range(len(arts)):
            keep, local = b.pool_rows(k, ids)
            if self._local_cpu[k] is None:
                keep_c, local_c = None, ids_cpu
            else:
                lc = self._local_cpu[k][ids_cpu]
                keep_c, local_c = lc >= 0, lc[lc >= 0]
            rows.append((keep, local, local_c.to(torch.int32)))
            rows_cpu.append(keep_c)

        def sel(v: torch.Tensor, keep) -> torch.Tensor:
            return v if keep is None else v[keep.to(v.device)]

        if varies(rd.contact_radius_offset) and self.contact_radius > 0.0:
            margin = (self.contact_radius + uni(rd.contact_radius_offset)).clamp(min=0.0)
            m_cpu = margin.cpu().unsqueeze(1)
            for art, (keep, local, l_cpu) in zip(arts, rows):
                if local.numel() == 0:
                    continue
                view = art.root_physx_view
                rest = view.get_rest_offsets()
                instances = l_cpu.long()
                # The thin self_collision colliders keep their own offsets (rigid_cloth.self_collision).
                if not hasattr(self, "_self_masks"):
                    self._self_masks = {}
                if id(art) not in self._self_masks:
                    self._self_masks[id(art)] = contacts.self_collider_mask(self.b, view, rest)
                selfm = self._self_masks[id(art)]
                new_rest = torch.where(selfm.unsqueeze(0), rest[instances], sel(m_cpu, keep).expand(-1, rest.shape[1]))
                if not self.contact_offset_follows_rest:
                    # The contact offset is fixed above the whole range (`contacts.contact_offset`).
                    rest[instances] = new_rest
                    view.set_rest_offsets(rest, l_cpu)
                    continue
                # Contact offset = rest offset + margin, per env. PhysX keeps rest < contact at every
                # write, so: contact up to cover both the old and the new rest, rest, contact down.
                contact = view.get_contact_offsets()
                new_contact = torch.where(selfm.unsqueeze(0), contact[instances], new_rest + self.contact_offset_margin)
                contact[instances] = torch.maximum(contact[instances], new_contact)
                view.set_contact_offsets(contact, l_cpu)
                rest[instances] = new_rest
                view.set_rest_offsets(rest, l_cpu)
                contact[instances] = new_contact
                view.set_contact_offsets(contact, l_cpu)
            self.sample["contact_radius"][ids] = margin
        # Fabric mode (bending_length / bending_time): the hinges from a fabric -- its bending length c, its
        # areal density w (this episode's mass draw) and its bending relaxation time tau: B = w g c^3 x the
        # design's correction, every hinge's stiffness = B x its crease factor, damping = tau x stiffness.
        fabric = self.material and float(rd.bending_length[1]) > 0.0
        # Drawn on the CPU, where the mass write needs it; the GPU copy (fabric stiffness) is a host -> device
        # copy, which does not stall the stream the way a device -> host read does.
        # goal_random configurations fix the material (backend.material_fixed: (N,) bending length, mass scale,
        # bending time): those envs take their configuration's, the rest draw as usual.
        mf = getattr(b, "material_fixed", None)
        scale_cpu = (torch.empty(n).uniform_(float(rd.mass_scale[0]), float(rd.mass_scale[1]))
                     if varies(rd.mass_scale) else None)
        if mf is not None and scale_cpu is not None:
            scale_cpu = mf["mass"][ids].cpu()
        elif scale_cpu is not None and rd.mass_scale_log:
            scale_cpu = torch.exp(torch.empty(n).uniform_(math.log(float(rd.mass_scale[0])), math.log(float(rd.mass_scale[1]))))
        scale = scale_cpu.to(b.device, non_blocking=True) if scale_cpu is not None else None
        if fabric:
            def logu(lo_hi):
                lo, hi = (math.log(float(v)) for v in lo_hi)
                return torch.exp(torch.empty(n, device=b.device).uniform_(lo, hi))

            c_len = logu(rd.bending_length) if mf is None else mf["c"][ids]
            w = float(r.density) * (scale if scale is not None else torch.ones(n, device=b.device))
            bend = w * 9.81 * c_len**3
            tau = logu(rd.bending_time) if float(rd.bending_time[1]) > 0.0 else None
            if tau is not None and mf is not None:
                tau = mf["tau"][ids]
            corr = __import__("isaacsimenvs.tasks.cloth.mdp.geometry.fold_shapes", fromlist=["x"]).bending_corrections(rd.design_bending_correction)
            hr_all = self.hinge_rand_draw(ids) if self.hinge_rand else None   # ONE draw per reset, all articulations
            for ai, (sh, art, fac, ratio, (keep, local, _l)) in enumerate(zip(b.shapes, arts, self.hinge_factor, self.hinge_ratio, rows)):
                if not local.numel():
                    continue
                k_ = sel(bend, keep) * float(corr.get(sh.name, 1.0))
                r_ = sel(ratio[ids.to(ratio.device)], keep)
                k_hinge = k_.unsqueeze(1) * fac.unsqueeze(0) * r_
                emu = getattr(b, "emu", None)
                if emu is not None:   # emulated designs: each env's free hinges at its design's stiffness
                    pa = emu["per_art"][ai]
                    if "scale_env" in pa:   # design variants: each env's own design
                        k_hinge = k_hinge * sel(pa["scale_env"][ids, emu["design"][ids]], keep)
                    else:
                        k_hinge = k_hinge * sel(pa["scale"][emu["design"][ids]], keep)
                # per-env random centre / flap scales (rigid_cloth.hinge_*_scale_range, log-uniform): drawn this reset
                ks, ds_ = self.hinge_k_scale[ai].unsqueeze(0), self.hinge_d_scale[ai].unsqueeze(0)
                if self.hinge_rand:
                    isc = self.hinge_is_centre[ai].unsqueeze(0)
                    rs = {k: sel(v[ids], keep).unsqueeze(1) for k, v in hr_all.items()}
                    fk, fd = rs["flap_stiffness"], rs["flap_damping"]
                    if bool(getattr(b.cfg.rigid_cloth, "hinge_flap_scale_per_joint", False)):
                        # every flap crease its OWN draw (the per-env value is then only logged): differential flaps
                        J = isc.shape[1]
                        def _lu(k):
                            lo, hi = (math.log(x) for x in self.hinge_rand.get(k, (1.0, 1.0)))
                            return torch.exp(torch.empty(fk.shape[0], J, device=fk.device).uniform_(lo, hi))
                        fk, fd = _lu("flap_stiffness"), _lu("flap_damping")
                    ks = ks * torch.where(isc, rs["centre_stiffness"], fk)
                    ds_ = ds_ * torch.where(isc, rs["centre_damping"], fd)
                art.write_joint_stiffness_to_sim(k_hinge * ks, env_ids=local)
                if tau is not None:
                    art.write_joint_damping_to_sim(sel(tau, keep).unsqueeze(1) * k_hinge * ds_, env_ids=local)
            self.sample["hinge_stiffness"][ids] = bend
            self.sample["bending_length"][ids] = c_len
            if tau is not None:
                self.sample["hinge_damping"][ids] = tau * bend
        # With hinge_from_material every hinge is written even when a range is a point: its factor
        # still has to be applied.
        if (varies(rd.hinge_damping_scale) or self.material) and not (fabric and float(rd.bending_time[1]) > 0.0):
            lo, hi = math.log(float(rd.hinge_damping_scale[0])), math.log(float(rd.hinge_damping_scale[1]))
            damp = float(r.joint_damping) * torch.exp(torch.empty(n, device=b.device).uniform_(lo, hi))
            for art, fac, ratio, (keep, local, _l) in zip(arts, self.hinge_factor, self.hinge_ratio, rows):
                if local.numel():
                    d = sel(damp, keep)
                    r_ = sel(ratio[ids.to(ratio.device)], keep)
                    art.write_joint_damping_to_sim(d.unsqueeze(1) * fac.unsqueeze(0) * r_, env_ids=local)
            self.sample["hinge_damping"][ids] = damp
        if (varies(rd.hinge_stiffness) or (self.material and float(rd.hinge_stiffness[1]) > 0.0)) and not fabric:
            if rd.hinge_stiffness_log:
                log_lo, log_hi = (math.log(float(v)) for v in rd.hinge_stiffness)
                stiff = torch.exp(torch.empty(n, device=b.device).uniform_(log_lo, log_hi))
            else:
                stiff = uni(rd.hinge_stiffness)
            for art, fac, ratio, (keep, local, _l) in zip(arts, self.hinge_factor, self.hinge_ratio, rows):
                if local.numel():
                    k_ = sel(stiff, keep)
                    r_ = sel(ratio[ids.to(ratio.device)], keep)
                    art.write_joint_stiffness_to_sim(k_.unsqueeze(1) * fac.unsqueeze(0) * r_, env_ids=local)
            self.sample["hinge_stiffness"][ids] = stiff
        if scale is not None:
            s_cpu = scale_cpu
            for art, m0, i0, masses, inertias, keep_c, (keep, local, l_cpu) in zip(
                    arts, self.mass_base, self.inertia_base, self.mass_cur, self.inertia_cur, rows_cpu, rows):
                if l_cpu.numel() == 0:
                    continue
                view = art.root_physx_view
                sc = s_cpu if keep_c is None else s_cpu[keep_c]
                masses[l_cpu.long()] = m0[l_cpu.long()] * sc.unsqueeze(1)
                inertias[l_cpu.long()] = i0[l_cpu.long()] * sc.view(-1, 1, 1)
                view.set_masses(masses, l_cpu)
                view.set_inertias(inertias, l_cpu)
            self.sample["mass"][ids] = scale
