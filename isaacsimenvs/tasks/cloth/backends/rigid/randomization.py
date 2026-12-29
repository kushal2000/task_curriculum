"""The sheet's physics DR on the plates (``domain_randomization.cloth``), redrawn per env at every
reset: contact margin (and, with ``physx_chain.contact_offset_follows_rest``, the contact offset
with it), hinge damping and stiffness (or, with ``hinge_from_geometry``, every hinge's stiffness, damping
and armature from the weight it holds), mass. Friction (``cloth_min``) is drawn once at
startup, in ``contacts.py``."""

from __future__ import annotations

import math

import torch

from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
from isaacsimenvs.tasks.cloth.backends.rigid import contacts
from isaacsimenvs.tasks.cloth.mdp.geometry.fold_shapes import HALF_FOLD

#: The per-episode hinge factors: centre = the half-fold hinge(s), other = every other hinge. Each name
#: is also the cloth DR field ``<name>_scale`` (its log-uniform range) and a key of ``self.sample``.
CENTRE_AND_OTHER_HINGE_FACTORS = ("centre_hinge_stiffness", "centre_hinge_damping", "other_hinge_stiffness", "other_hinge_damping")

#: [m/s^2], as the simulation's.
GRAVITY = 9.81

__all__ = ["PlateRandomization"]


class PlateRandomization:
    """``sample`` holds each env's current draw (read by the viewer and the logs). Construction
    draws every env once."""

    def __init__(self, b) -> None:
        self.b = b
        n = b.num_envs
        self.mass_base = [a.root_physx_view.get_masses().clone() for a in b.arts]
        self.inertia_base = [a.root_physx_view.get_inertias().clone() for a in b.arts]
        # The full host tensors the mass draw hands the views: it changes the reset rows here instead of
        # reading every instance back from PhysX at each reset. ``set_masses`` / ``set_inertias`` apply
        # only the rows named by their indices, so the other rows' values do not matter (what PhysX
        # reads back differs from what was written by float round-off, up to ~1e-8 kg).
        self.mass_now = [m.clone() for m in self.mass_base]
        self.inertia_now = [i.clone() for i in self.inertia_base]
        # The same for the contact margin draw: nothing else writes these offsets, and reading them back
        # at every reset took 0.5 s of a 10 s epoch (24576 envs).
        self.rest_offsets_now = [a.root_physx_view.get_rest_offsets().clone() for a in b.arts]
        self.contact_offsets_now = [a.root_physx_view.get_contact_offsets().clone() for a in b.arts]
        self.contact_margin = contacts.contact_margin(b)
        self.sample = {
            k: torch.ones(n, device=b.device) for k in ("slat_friction", "robot_friction", "hinge_damping", "mass")
        }
        if b.cfg.physx_chain.friction_model == "cloth_min":
            # Drawn once at startup (contacts.py); absolute values here, not factors.
            self.sample["slat_friction"] = b.friction_slat.to(b.device)
            self.sample["robot_friction"] = b.friction_robot.to(b.device)
            self.sample["table_friction"] = b.friction_table.to(b.device)
        self.sample["hinge_stiffness"] = torch.zeros(n, device=b.device)
        self.sample["hinge_stiffness_ratio"] = torch.zeros(n, device=b.device)   # hinge_from_geometry only
        self.sample["hinge_damping_ratio"] = torch.zeros(n, device=b.device)
        for k in CENTRE_AND_OTHER_HINGE_FACTORS:
            self.sample[k] = torch.ones(n, device=b.device)
        # The per-episode centre / other hinge factors draw from a stream of their own: turning them
        # on leaves every other draw of the run (starts, the rest of the DR, noise) as it was, so
        # the same episode can be run with and without them.
        self._split_rng = torch.Generator(device=b.device)
        self._split_rng.manual_seed(20261201 + int(getattr(b.cfg, "seed", 0) or 0))
        self.sample["contact_margin"] = torch.full((n,), self.contact_margin, device=b.device)
        rd = b.cfg.domain_randomization.cloth
        if rd.hinge_stiffness_log and min(float(v) for v in rd.hinge_stiffness) <= 0.0:
            raise ValueError(f"hinge_stiffness_log needs hinge_stiffness > 0 at both ends, got {tuple(rd.hinge_stiffness)}")
        # Per articulation, per joint: material -> hinge factor (1 unless hinge_from_material).
        # Damping uses hinge_material_factor, stiffness hinge_stiffness_factor (= the same unless the
        # design sets its own per-hinge stiffness).
        self.material = bool(rd.hinge_from_material)
        self.hinge_factor, self.hinge_stiff_factor, self.centre = [], [], []
        for sh, art in zip(b.shapes, b.arts):
            if sh.stiffness_factor and not self.material:
                raise ValueError(
                    f"[rigid_cloth] {sh.name} sets hinge_stiffness_factor (multiples of the bending rigidity): "
                    "needs domain_randomization.cloth.hinge_from_material")
            damp_f, stiff_f = [], []
            for name in art.joint_names:
                if not name.startswith(fsa.JOINT_PREFIX):
                    raise ValueError(f"[rigid_cloth] {sh.name}: unexpected joint {name!r} on a pool articulation")
                child = name[len(fsa.JOINT_PREFIX):]
                damp_f.append(sh.hinge_material_factor(child) if self.material else 1.0)
                stiff_f.append(sh.hinge_stiffness_factor(child) if self.material else 1.0)
            half = set(sh.folds[HALF_FOLD][0])
            self.centre.append(torch.tensor([n[len(fsa.JOINT_PREFIX):] in half for n in art.joint_names], device=b.device))
            self.hinge_factor.append(torch.tensor(damp_f, device=b.device, dtype=torch.float32))
            self.hinge_stiff_factor.append(torch.tensor(stiff_f, device=b.device, dtype=torch.float32))
        if self.material:
            print(
                "[rigid_cloth] hinge_from_material: hinge = material x factor per hinge (damping / stiffness); "
                + "; ".join(
                    f"{sh.name} " + ", ".join(f"{n.removeprefix(fsa.JOINT_PREFIX)} x{float(f):.2f}"
                                              + (f"/x{float(k):.2f}" if float(k) != float(f) else "")
                                              for n, f, k in zip(art.joint_names, fac, kfac))
                    for sh, art, fac, kfac in zip(b.shapes, b.arts, self.hinge_factor, self.hinge_stiff_factor)
                ),
                flush=True,
            )
        # hinge_from_geometry: per articulation, what each joint carries at the shape's own size
        # (FoldShape.hinge_loads); draw() scales it to each env's sheet side and density.
        self.from_geometry = bool(rd.hinge_from_geometry)
        self.hinge_first_moment, self.hinge_second_moment = [], []      # per articulation: (J,) [m^3], [m^4]
        if self.from_geometry:
            replaced = dict(hinge_stiffness=(0.0, 0.0), hinge_damping_scale=(1.0, 1.0),
                            **{k + "_scale": (1.0, 1.0) for k in CENTRE_AND_OTHER_HINGE_FACTORS})
            not_default = [name for name, default in replaced.items()
                           if tuple(float(v) for v in getattr(rd, name)) != default]
            if self.material:
                not_default.append("hinge_from_material")
            if not_default:
                raise ValueError(f"hinge_from_geometry sets every hinge itself: leave {not_default} at the default")
            for sh, art in zip(b.shapes, b.arts):
                loads = sh.hinge_loads()
                per_joint = [loads[name[len(fsa.JOINT_PREFIX):]] for name in art.joint_names]
                self.hinge_first_moment.append(torch.tensor([ld.first_moment for ld in per_joint], device=b.device, dtype=torch.float32))
                self.hinge_second_moment.append(torch.tensor([ld.second_moment for ld in per_joint], device=b.device, dtype=torch.float32))
            print(f"[rigid_cloth] hinge_from_geometry, per hinge and env: stiffness = {tuple(rd.hinge_stiffness_ratio)} x "
                  f"lift-off stiffness, damping = {tuple(rd.hinge_damping_ratio)} x critical, armature = the carried "
                  "plates' inertia", flush=True)
        self.contact_offset_follows_rest = bool(b.cfg.physx_chain.contact_offset_follows_rest)
        self.contact_offset_margin = float(b.cfg.physx_chain.contact_offset_margin)
        if self.contact_offset_follows_rest and self.contact_offset_margin <= 0.0:
            raise ValueError("contact_offset_follows_rest needs physx_chain.contact_offset_margin > 0")
        self.draw(torch.arange(n, device=b.device))
        varies = [
            name for name in ("hinge_damping_scale", "hinge_stiffness", "contact_margin_offset", "mass_scale")
            if float(getattr(rd, name)[0]) != float(getattr(rd, name)[1])
        ]
        split = {k: tuple(getattr(rd, k + "_scale")) for k in CENTRE_AND_OTHER_HINGE_FACTORS}
        if any(v != (1.0, 1.0) for v in split.values()):
            print("[rigid_cloth] per-episode hinge factors (log-uniform, on top of the draw): "
                  + ", ".join(f"{k} x{v}" for k, v in split.items()), flush=True)
        if varies:
            print(
                f"[rigid_cloth] physics DR per env at every reset"
                f"{' (hinge terms are the MATERIAL: bending viscosity / rigidity)' if self.material else ''}: hinge damping x"
                f"{tuple(rd.hinge_damping_scale)} (log), hinge stiffness {tuple(rd.hinge_stiffness)} "
                f"N m/rad{' (log)' if rd.hinge_stiffness_log else ''}, contact margin {self.contact_margin * 1e3:.1f}"
                f"{rd.contact_margin_offset[0] * 1e3:+.1f}..{rd.contact_margin_offset[1] * 1e3:+.1f} mm"
                f"{f' (contact offset +{self.contact_offset_margin * 1e3:.1f} mm each)' if self.contact_offset_follows_rest else ''}, "
                f"mass x{tuple(rd.mass_scale)} (friction: "
                f"{'per env at startup, see the cloth_min line' if b.cfg.physx_chain.friction_model == 'cloth_min' else 'fixed'})",
                flush=True,
            )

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

        # The articulations `ids` carry (all of them unless one shape per env), and per articulation
        # which of `ids` it exists in and its own instance rows for them.
        todo = b.pool.shapes_in(ids)
        arts = [b.arts[k] for k in todo]
        hinge_factor = [self.hinge_factor[k] for k in todo]
        hinge_stiff_factor = [self.hinge_stiff_factor[k] for k in todo]
        centre = [self.centre[k] for k in todo]
        mass_base = [self.mass_base[k] for k in todo]
        inertia_base = [self.inertia_base[k] for k in todo]
        mass_now = [self.mass_now[k] for k in todo]
        inertia_now = [self.inertia_now[k] for k in todo]
        rest_offsets_now = [self.rest_offsets_now[k] for k in todo]
        contact_offsets_now = [self.contact_offsets_now[k] for k in todo]
        rows = []
        for k in todo:
            keep, local = b.pool_rows(k, ids)
            rows.append((keep, local, local.to("cpu", torch.int32)))

        def sel(v: torch.Tensor, keep) -> torch.Tensor:
            return v if keep is None else v[keep.to(v.device)]

        if varies(rd.contact_margin_offset) and self.contact_margin > 0.0:
            margin = (self.contact_margin + uni(rd.contact_margin_offset)).clamp(min=0.0)
            m_cpu = margin.cpu().unsqueeze(1)
            for art, rest, contact, (keep, local, l_cpu) in zip(arts, rest_offsets_now, contact_offsets_now, rows):
                if local.numel() == 0:
                    continue
                view = art.root_physx_view
                instances = l_cpu.long()
                new_rest = sel(m_cpu, keep).expand(-1, rest.shape[1])
                if not self.contact_offset_follows_rest:
                    # The contact offset is fixed above the whole range (`contacts.contact_offset`).
                    rest[instances] = new_rest
                    view.set_rest_offsets(rest, l_cpu)
                    continue
                # Contact offset = rest offset + margin, per env. PhysX keeps rest < contact at every
                # write, so: contact up to cover both the old and the new rest, rest, contact down.
                new_contact = new_rest + self.contact_offset_margin
                contact[instances] = torch.maximum(contact[instances], new_contact)
                view.set_contact_offsets(contact, l_cpu)
                rest[instances] = new_rest
                view.set_rest_offsets(rest, l_cpu)
                contact[instances] = new_contact
                view.set_contact_offsets(contact, l_cpu)
            self.sample["contact_margin"][ids] = margin
        # With hinge_from_material every hinge is written even when a range is a point: its factor
        # still has to be applied.
        def log_uni(lo_hi) -> torch.Tensor:
            lo, hi = math.log(float(lo_hi[0])), math.log(float(lo_hi[1]))
            return torch.exp(torch.empty(n, device=b.device).uniform_(lo, hi))

        # Per-episode factors on the half-fold hinge(s) vs the others (1 = off).
        split = {k: tuple(float(v) for v in getattr(rd, k + "_scale"))
                 for k in CENTRE_AND_OTHER_HINGE_FACTORS}
        split_on = {k: v != (1.0, 1.0) for k, v in split.items()}
        def split_draw(lo_hi) -> torch.Tensor:
            lo, hi = math.log(lo_hi[0]), math.log(lo_hi[1])
            return torch.exp(torch.empty(n, device=b.device).uniform_(lo, hi, generator=self._split_rng))

        draws = {k: split_draw(v) if split_on[k] else torch.ones(n, device=b.device) for k, v in split.items()}
        for k, v in draws.items():
            self.sample[k][ids] = v

        def per_hinge(fac, centre, keep, c_key, o_key):
            """(rows, J): the hinge factor x this episode's centre / other factor."""
            c = sel(draws[c_key], keep).unsqueeze(1) if c_key else 1.0
            o = sel(draws[o_key], keep).unsqueeze(1) if o_key else 1.0
            if rd.other_hinge_relative_to_centre:
                o = o * c   # the other hinges' factor on top of the centre's draw
            return fac.unsqueeze(0) * torch.where(centre.unsqueeze(0), c, o)

        if varies(rd.hinge_damping_scale) or self.material or split_on["centre_hinge_damping"] or split_on["other_hinge_damping"]:
            damp = float(r.joint_damping) * log_uni(rd.hinge_damping_scale)
            for art, fac, cen, (keep, local, _l) in zip(arts, hinge_factor, centre, rows):
                if local.numel():
                    d = sel(damp, keep)
                    f = per_hinge(fac, cen, keep, "centre_hinge_damping", "other_hinge_damping")
                    art.write_joint_damping_to_sim(d.unsqueeze(1) * f, env_ids=local)
            self.sample["hinge_damping"][ids] = damp
        if (varies(rd.hinge_stiffness) or (self.material and float(rd.hinge_stiffness[1]) > 0.0)
                or split_on["centre_hinge_stiffness"] or split_on["other_hinge_stiffness"]):
            if rd.hinge_stiffness_log:
                log_lo, log_hi = (math.log(float(v)) for v in rd.hinge_stiffness)
                stiff = torch.exp(torch.empty(n, device=b.device).uniform_(log_lo, log_hi))
            else:
                stiff = uni(rd.hinge_stiffness)
            for art, fac, cen, (keep, local, _l) in zip(arts, hinge_stiff_factor, centre, rows):
                if local.numel():
                    k_ = sel(stiff, keep)
                    f = per_hinge(fac, cen, keep, "centre_hinge_stiffness", "other_hinge_stiffness")
                    art.write_joint_stiffness_to_sim(k_.unsqueeze(1) * f, env_ids=local)
            self.sample["hinge_stiffness"][ids] = stiff
        mass_scale = torch.ones(n, device=b.device)
        if varies(rd.mass_scale):
            mass_scale = uni(rd.mass_scale)
            s_cpu = mass_scale.cpu()
            for art, m0, i0, masses, inertias, (keep, local, l_cpu) in zip(
                arts, mass_base, inertia_base, mass_now, inertia_now, rows
            ):
                if local.numel() == 0:
                    continue
                view = art.root_physx_view
                sc = sel(s_cpu, keep)
                masses[l_cpu.long()] = m0[l_cpu.long()] * sc.unsqueeze(1)
                inertias[l_cpu.long()] = i0[l_cpu.long()] * sc.view(-1, 1, 1)
                view.set_masses(masses, l_cpu)
                view.set_inertias(inertias, l_cpu)
            self.sample["mass"][ids] = mass_scale
        if self.from_geometry:
            stiffness_ratio = uni(rd.hinge_stiffness_ratio)     # x the lift-off stiffness
            damping_ratio = uni(rd.hinge_damping_ratio)         # x the critical damping
            density = float(r.density) * mass_scale                                   # (n,) [kg/m^2]
            for k, art, (keep, local, _l) in zip(todo, arts, rows):
                if local.numel() == 0:
                    continue
                # (rows, 1) per env x (1, J) per hinge -> (rows, J)
                side_ratio = (sel(b.env_size[ids], keep) / float(b.shapes[k].size)).unsqueeze(1)
                env_density = sel(density, keep).unsqueeze(1)
                first_moment = self.hinge_first_moment[k].unsqueeze(0) * side_ratio**3
                second_moment = self.hinge_second_moment[k].unsqueeze(0) * side_ratio**4
                liftoff_stiffness = env_density * GRAVITY * first_moment / math.pi     # holds the plates' weight at 180 deg
                inertia = env_density * second_moment
                armature = inertia
                stiffness = sel(stiffness_ratio, keep).unsqueeze(1) * liftoff_stiffness
                critical_damping = 2.0 * torch.sqrt(stiffness * (inertia + armature))
                damping = sel(damping_ratio, keep).unsqueeze(1) * critical_damping
                art.write_joint_stiffness_to_sim(stiffness, env_ids=local)
                art.write_joint_damping_to_sim(damping, env_ids=local)
                art.write_joint_armature_to_sim(armature, env_ids=local)
            self.sample["hinge_stiffness_ratio"][ids] = stiffness_ratio
            self.sample["hinge_damping_ratio"][ids] = damping_ratio
