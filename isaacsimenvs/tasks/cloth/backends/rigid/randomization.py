"""The sheet's physics DR on the plates (``domain_randomization.cloth``), redrawn per env at every
reset: contact margin (and, with ``physx_chain.contact_offset_follows_rest``, the contact offset
with it), hinge damping and stiffness (or, with ``hinge_from_geometry``, every hinge's stiffness, damping
and armature from the weight it holds), mass. Friction (``cloth_min``) is drawn once at
startup, in ``contacts.py``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from isaacsimenvs.tasks.cloth.backends.rigid import assets as fsa
from isaacsimenvs.tasks.cloth.backends.rigid import contacts
from isaacsimenvs.tasks.cloth.mdp.geometry.fold_shapes import HALF_FOLD

#: The per-episode hinge factors: centre = the half-fold hinge(s), other = every other hinge. Each name
#: is also the cloth DR field ``<name>_scale`` (its log-uniform range) and a key of ``self.sample``.
CENTRE_AND_OTHER_HINGE_FACTORS = ("centre_hinge_stiffness", "centre_hinge_damping", "other_hinge_stiffness", "other_hinge_damping")
NO_FACTOR = (1.0, 1.0)

#: [m/s^2], as the simulation's.
GRAVITY = 9.81

__all__ = ["PlateRandomization"]


def _varies(value_range) -> bool:
    return float(value_range[0]) != float(value_range[1])


@dataclass
class ShapeReset:
    """The part of one reset that falls on one pool shape: the reset envs that carry it."""

    index: int                      # of the shape in the pool
    art: object                     # the shape's articulation
    carries: torch.Tensor | None    # (n,) bool: which of the n reset envs carry the shape; None: all
    instances: torch.Tensor         # (m,) their rows in the articulation
    instances_cpu: torch.Tensor     # the same on the CPU, int32, as the PhysX views want them

    def pick(self, per_env: torch.Tensor) -> torch.Tensor:
        """(n, ..) one value per reset env -> (m, ..) those of the envs that carry the shape."""
        return per_env if self.carries is None else per_env[self.carries.to(per_env.device)]


class PlateRandomization:
    """``sample`` holds each env's current draw (read by the viewer and the logs). Construction
    draws every env once."""

    def __init__(self, b) -> None:
        self.b = b
        views = [art.root_physx_view for art in b.arts]
        self.mass_base = [view.get_masses().clone() for view in views]
        self.inertia_base = [view.get_inertias().clone() for view in views]
        # What PhysX holds now, one CPU tensor per articulation. draw() changes the reset envs' rows here
        # and hands the whole tensor to PhysX, which applies only those rows. Asking PhysX for the current
        # values at every reset instead is slow: 0.5 s of a 10 s epoch for the two offsets (24576 envs).
        # (A mass read back from PhysX differs from the one written by round-off, up to ~1e-8 kg.)
        self.mass_now = [mass.clone() for mass in self.mass_base]
        self.inertia_now = [inertia.clone() for inertia in self.inertia_base]
        self.rest_offsets_now = [view.get_rest_offsets().clone() for view in views]
        self.contact_offsets_now = [view.get_contact_offsets().clone() for view in views]

        self.contact_margin = contacts.contact_margin(b)
        self.contact_offset_follows_rest = bool(b.cfg.physx_chain.contact_offset_follows_rest)
        self.contact_offset_margin = float(b.cfg.physx_chain.contact_offset_margin)
        if self.contact_offset_follows_rest and self.contact_offset_margin <= 0.0:
            raise ValueError("contact_offset_follows_rest needs physx_chain.contact_offset_margin > 0")
        # The per-episode centre / other hinge factors draw from a stream of their own: turning them
        # on leaves every other draw of the run (starts, the rest of the DR, noise) as it was, so
        # the same episode can be run with and without them.
        self._split_rng = torch.Generator(device=b.device)
        self._split_rng.manual_seed(20261201 + int(getattr(b.cfg, "seed", 0) or 0))
        self._allocate_sample()

        ranges = b.cfg.domain_randomization.cloth
        if ranges.hinge_stiffness_log and min(float(v) for v in ranges.hinge_stiffness) <= 0.0:
            raise ValueError(f"hinge_stiffness_log needs hinge_stiffness > 0 at both ends, got {tuple(ranges.hinge_stiffness)}")
        self.material = bool(ranges.hinge_from_material)
        self.from_geometry = bool(ranges.hinge_from_geometry)
        self._load_hinge_factors()
        if self.from_geometry:
            self._load_hinge_loads(ranges)
        self.draw(torch.arange(b.num_envs, device=b.device))
        self._print_ranges(ranges)

    # ------------------------------------------------------------------ setup

    def _allocate_sample(self) -> None:
        b, n = self.b, self.b.num_envs
        ones = ("slat_friction", "robot_friction", "hinge_damping", "mass", *CENTRE_AND_OTHER_HINGE_FACTORS)
        zeros = ("hinge_stiffness", "hinge_stiffness_ratio", "hinge_damping_ratio")      # the ratios: hinge_from_geometry only
        self.sample = {name: torch.ones(n, device=b.device) for name in ones}
        self.sample.update({name: torch.zeros(n, device=b.device) for name in zeros})
        self.sample["contact_margin"] = torch.full((n,), self.contact_margin, device=b.device)
        if b.cfg.physx_chain.friction_model == "cloth_min":
            # Drawn once at startup (contacts.py); absolute values here, not factors.
            self.sample["slat_friction"] = b.friction_slat.to(b.device)
            self.sample["robot_friction"] = b.friction_robot.to(b.device)
            self.sample["table_friction"] = b.friction_table.to(b.device)

    def _load_hinge_factors(self) -> None:
        """Per articulation, per joint: ``hinge_factor`` on the damping and ``hinge_stiff_factor`` on the stiffness (material
        -> hinge; 1 unless ``hinge_from_material``; they differ only where the design sets its own stiffness per hinge), and
        ``centre``, whether the joint is a half-fold hinge."""
        device = self.b.device
        self.hinge_factor, self.hinge_stiff_factor, self.centre = [], [], []
        for shape, art in zip(self.b.shapes, self.b.arts):
            if shape.stiffness_factor and not self.material:
                raise ValueError(
                    f"[rigid_cloth] {shape.name} sets hinge_stiffness_factor (multiples of the bending rigidity): "
                    "needs domain_randomization.cloth.hinge_from_material")
            children = self._hinge_children(shape, art)
            damping = [shape.hinge_material_factor(child) if self.material else 1.0 for child in children]
            stiffness = [shape.hinge_stiffness_factor(child) if self.material else 1.0 for child in children]
            half_fold_children = set(shape.folds[HALF_FOLD][0])
            self.hinge_factor.append(torch.tensor(damping, device=device, dtype=torch.float32))
            self.hinge_stiff_factor.append(torch.tensor(stiffness, device=device, dtype=torch.float32))
            self.centre.append(torch.tensor([child in half_fold_children for child in children], device=device))
        if self.material:
            print(
                "[rigid_cloth] hinge_from_material: hinge = material x factor per hinge (damping / stiffness); "
                + "; ".join(
                    f"{sh.name} " + ", ".join(f"{n.removeprefix(fsa.JOINT_PREFIX)} x{float(f):.2f}"
                                              + (f"/x{float(k):.2f}" if float(k) != float(f) else "")
                                              for n, f, k in zip(art.joint_names, fac, kfac))
                    for sh, art, fac, kfac in zip(self.b.shapes, self.b.arts, self.hinge_factor, self.hinge_stiff_factor)
                ),
                flush=True,
            )

    @staticmethod
    def _hinge_children(shape, art) -> list[str]:
        """The plate each joint of ``art`` turns, in joint order."""
        for name in art.joint_names:
            if not name.startswith(fsa.JOINT_PREFIX):
                raise ValueError(f"[rigid_cloth] {shape.name}: unexpected joint {name!r} on a pool articulation")
        return [name.removeprefix(fsa.JOINT_PREFIX) for name in art.joint_names]

    def _load_hinge_loads(self, ranges) -> None:
        """``hinge_from_geometry``: per articulation, what each joint carries at the shape's own size
        (``FoldShape.hinge_loads``); the draw scales it to each env's sheet side and density."""
        replaced = dict(hinge_stiffness=(0.0, 0.0), hinge_damping_scale=NO_FACTOR,
                        **{name + "_scale": NO_FACTOR for name in CENTRE_AND_OTHER_HINGE_FACTORS})
        not_default = [name for name, default in replaced.items()
                       if tuple(float(v) for v in getattr(ranges, name)) != default]
        if self.material:
            not_default.append("hinge_from_material")
        if not_default:
            raise ValueError(f"hinge_from_geometry sets every hinge itself: leave {not_default} at the default")
        self.hinge_first_moment, self.hinge_second_moment = [], []      # (joints,) each, [m^3] and [m^4]
        for shape, art in zip(self.b.shapes, self.b.arts):
            load_of = shape.hinge_loads()
            loads = [load_of[child] for child in self._hinge_children(shape, art)]
            first_moments = [load.first_moment for load in loads]
            second_moments = [load.second_moment for load in loads]
            self.hinge_first_moment.append(torch.tensor(first_moments, device=self.b.device, dtype=torch.float32))
            self.hinge_second_moment.append(torch.tensor(second_moments, device=self.b.device, dtype=torch.float32))
        print(f"[rigid_cloth] hinge_from_geometry, per hinge and env: stiffness = {tuple(ranges.hinge_stiffness_ratio)} x "
              f"lift-off stiffness, damping = {tuple(ranges.hinge_damping_ratio)} x critical, armature = the carried "
              "plates' inertia", flush=True)

    def _print_ranges(self, ranges) -> None:
        b = self.b
        factors = {name: tuple(getattr(ranges, name + "_scale")) for name in CENTRE_AND_OTHER_HINGE_FACTORS}
        if any(factor != NO_FACTOR for factor in factors.values()):
            print("[rigid_cloth] per-episode hinge factors (log-uniform, on top of the draw): "
                  + ", ".join(f"{name} x{factor}" for name, factor in factors.items()), flush=True)
        if any(_varies(getattr(ranges, name)) for name in ("hinge_damping_scale", "hinge_stiffness", "contact_margin_offset", "mass_scale")):
            print(
                f"[rigid_cloth] physics DR per env at every reset"
                f"{' (hinge terms are the MATERIAL: bending viscosity / rigidity)' if self.material else ''}: hinge damping x"
                f"{tuple(ranges.hinge_damping_scale)} (log), hinge stiffness {tuple(ranges.hinge_stiffness)} "
                f"N m/rad{' (log)' if ranges.hinge_stiffness_log else ''}, contact margin {self.contact_margin * 1e3:.1f}"
                f"{ranges.contact_margin_offset[0] * 1e3:+.1f}..{ranges.contact_margin_offset[1] * 1e3:+.1f} mm"
                f"{f' (contact offset +{self.contact_offset_margin * 1e3:.1f} mm each)' if self.contact_offset_follows_rest else ''}, "
                f"mass x{tuple(ranges.mass_scale)} (friction: "
                f"{'per env at startup, see the cloth_min line' if b.cfg.physx_chain.friction_model == 'cloth_min' else 'fixed'})",
                flush=True,
            )

    # ------------------------------------------------------------------ the draw at a reset

    def draw(self, env_ids) -> None:
        """Re-draw the plates' physics for ``env_ids``: only the ranges that are not a point."""
        env_ids = torch.as_tensor(env_ids, device=self.b.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() == 0:
            return
        ranges = self.b.cfg.domain_randomization.cloth
        resets = self._split_by_shape(env_ids)
        # The order of the draws sets the run's random stream.
        self._draw_contact_margin(env_ids, resets, ranges)
        self._draw_hinges(env_ids, resets, ranges)
        self._draw_mass(env_ids, resets, ranges)
        if self.from_geometry:
            self._draw_hinges_from_geometry(env_ids, resets, ranges)

    def _split_by_shape(self, env_ids: torch.Tensor) -> list[ShapeReset]:
        resets = []
        for index in self.b.pool.shapes_in(env_ids):
            carries, instances = self.b.pool_rows(index, env_ids)
            if instances.numel() > 0:
                resets.append(ShapeReset(index, self.b.arts[index], carries, instances, instances.to("cpu", torch.int32)))
        return resets

    def _uniform(self, value_range, env_ids: torch.Tensor) -> torch.Tensor:
        """(n,) one draw per env."""
        return torch.empty(env_ids.numel(), device=self.b.device).uniform_(float(value_range[0]), float(value_range[1]))

    def _log_uniform(self, value_range, env_ids: torch.Tensor, generator=None) -> torch.Tensor:
        low, high = math.log(float(value_range[0])), math.log(float(value_range[1]))
        return torch.exp(torch.empty(env_ids.numel(), device=self.b.device).uniform_(low, high, generator=generator))

    def _draw_contact_margin(self, env_ids: torch.Tensor, resets: list[ShapeReset], ranges) -> None:
        if not _varies(ranges.contact_margin_offset) or self.contact_margin <= 0.0:
            return
        margin = (self.contact_margin + self._uniform(ranges.contact_margin_offset, env_ids)).clamp(min=0.0)
        self.sample["contact_margin"][env_ids] = margin
        margin_cpu = margin.cpu().unsqueeze(1)
        for reset in resets:
            view, instances = reset.art.root_physx_view, reset.instances_cpu.long()
            rest, contact = self.rest_offsets_now[reset.index], self.contact_offsets_now[reset.index]     # changed in place
            new_rest = reset.pick(margin_cpu).expand(-1, rest.shape[1])
            if not self.contact_offset_follows_rest:
                # The contact offset is fixed above the whole range (`contacts.contact_offset`).
                rest[instances] = new_rest
                view.set_rest_offsets(rest, reset.instances_cpu)
                continue
            # Contact offset = rest offset + margin, per env. PhysX keeps rest < contact at every
            # write, so: contact up to cover both the old and the new rest, rest, contact down.
            new_contact = new_rest + self.contact_offset_margin
            contact[instances] = torch.maximum(contact[instances], new_contact)
            view.set_contact_offsets(contact, reset.instances_cpu)
            rest[instances] = new_rest
            view.set_rest_offsets(rest, reset.instances_cpu)
            contact[instances] = new_contact
            view.set_contact_offsets(contact, reset.instances_cpu)

    def _draw_hinges(self, env_ids: torch.Tensor, resets: list[ShapeReset], ranges) -> None:
        """Damping and stiffness: one draw per env x the hinge's material factor x the episode's centre / other factor.
        With ``hinge_from_material`` every hinge is written even when a range is a point: its factor still has to be applied."""
        episode_factor, has_factor = {}, {}
        for name in CENTRE_AND_OTHER_HINGE_FACTORS:
            factor_range = tuple(float(v) for v in getattr(ranges, name + "_scale"))
            has_factor[name] = factor_range != NO_FACTOR
            if has_factor[name]:
                episode_factor[name] = self._log_uniform(factor_range, env_ids, self._split_rng)
            else:
                episode_factor[name] = torch.ones(env_ids.numel(), device=self.b.device)
            self.sample[name][env_ids] = episode_factor[name]

        def per_hinge(reset: ShapeReset, hinge_factor: torch.Tensor, centre_name: str, other_name: str) -> torch.Tensor:
            """(m, joints) the hinge's material factor x this episode's centre / other factor."""
            centre = reset.pick(episode_factor[centre_name]).unsqueeze(1)
            other = reset.pick(episode_factor[other_name]).unsqueeze(1)
            if ranges.other_hinge_relative_to_centre:
                other = other * centre
            return hinge_factor * torch.where(self.centre[reset.index], centre, other)

        if _varies(ranges.hinge_damping_scale) or self.material or has_factor["centre_hinge_damping"] or has_factor["other_hinge_damping"]:
            damping = float(self.b.cfg.rigid_cloth.joint_damping) * self._log_uniform(ranges.hinge_damping_scale, env_ids)
            self.sample["hinge_damping"][env_ids] = damping
            for reset in resets:
                factor = per_hinge(reset, self.hinge_factor[reset.index], "centre_hinge_damping", "other_hinge_damping")
                reset.art.write_joint_damping_to_sim(reset.pick(damping).unsqueeze(1) * factor, env_ids=reset.instances)
        if (_varies(ranges.hinge_stiffness) or (self.material and float(ranges.hinge_stiffness[1]) > 0.0)
                or has_factor["centre_hinge_stiffness"] or has_factor["other_hinge_stiffness"]):
            draw_stiffness = self._log_uniform if ranges.hinge_stiffness_log else self._uniform
            stiffness = draw_stiffness(ranges.hinge_stiffness, env_ids)
            self.sample["hinge_stiffness"][env_ids] = stiffness
            for reset in resets:
                factor = per_hinge(reset, self.hinge_stiff_factor[reset.index], "centre_hinge_stiffness", "other_hinge_stiffness")
                reset.art.write_joint_stiffness_to_sim(reset.pick(stiffness).unsqueeze(1) * factor, env_ids=reset.instances)

    def _draw_mass(self, env_ids: torch.Tensor, resets: list[ShapeReset], ranges) -> None:
        if not _varies(ranges.mass_scale):
            return
        mass_scale = self._uniform(ranges.mass_scale, env_ids)
        self.sample["mass"][env_ids] = mass_scale
        mass_scale_cpu = mass_scale.cpu()
        for reset in resets:
            view, instances = reset.art.root_physx_view, reset.instances_cpu.long()
            mass, inertia = self.mass_now[reset.index], self.inertia_now[reset.index]      # changed in place
            scale = reset.pick(mass_scale_cpu)
            mass[instances] = self.mass_base[reset.index][instances] * scale.unsqueeze(1)
            inertia[instances] = self.inertia_base[reset.index][instances] * scale.view(-1, 1, 1)
            view.set_masses(mass, reset.instances_cpu)
            view.set_inertias(inertia, reset.instances_cpu)

    def _draw_hinges_from_geometry(self, env_ids: torch.Tensor, resets: list[ShapeReset], ranges) -> None:
        """Every hinge's stiffness, damping and armature from the weight it carries (``ClothDRCfg.hinge_from_geometry``)."""
        stiffness_ratio = self._uniform(ranges.hinge_stiffness_ratio, env_ids)     # x the lift-off stiffness
        damping_ratio = self._uniform(ranges.hinge_damping_ratio, env_ids)         # x the critical damping
        self.sample["hinge_stiffness_ratio"][env_ids] = stiffness_ratio
        self.sample["hinge_damping_ratio"][env_ids] = damping_ratio
        density = float(self.b.cfg.rigid_cloth.density) * self.sample["mass"][env_ids]                       # [kg/m^2]
        for reset in resets:
            # (m, 1) per env x (joints,) per hinge -> (m, joints)
            env_density = reset.pick(density).unsqueeze(1)
            size_ratio = (reset.pick(self.b.env_size[env_ids]) / float(self.b.shapes[reset.index].size)).unsqueeze(1)
            first_moment = self.hinge_first_moment[reset.index] * size_ratio**3
            second_moment = self.hinge_second_moment[reset.index] * size_ratio**4
            liftoff_stiffness = env_density * GRAVITY * first_moment / math.pi     # holds the plates' weight at 180 deg
            inertia = env_density * second_moment
            armature = inertia
            stiffness = reset.pick(stiffness_ratio).unsqueeze(1) * liftoff_stiffness
            critical_damping = 2.0 * torch.sqrt(stiffness * (inertia + armature))
            damping = reset.pick(damping_ratio).unsqueeze(1) * critical_damping
            reset.art.write_joint_stiffness_to_sim(stiffness, env_ids=reset.instances)
            reset.art.write_joint_damping_to_sim(damping, env_ids=reset.instances)
            reset.art.write_joint_armature_to_sim(armature, env_ids=reset.instances)
