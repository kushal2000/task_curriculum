"""Cloth sysid scenes: the evaluation world's VBD sheet alone (no robot, no coupler) on a table, one test each.

The cloth is built from a resolved eval config (``ClothSpec.from_protocol``): the same size, grid and mesh
diagonals, particle thickness, material, contact and self-contact settings, VBD iteration count and cloth time
step (``sim.dt / newton.num_substeps / cloth.substeps``) as ``backends/vbd`` uses. A measured value therefore
calibrates the eval world itself -- VBD under-delivers stiffness and damping at a low iteration count, so a
calibration holds only at the iterations it was made at.

Tests (each returns a dict of metrics; see the test functions):

  cantilever   half the sheet pinned on the table, the other half over the table edge: the free edge's droop
               angle, and the Peirce bending length (ASTM D1388) it implies -> bending stiffness edge_ke
  flap         half the sheet pinned flat, the other half lifted to 80 deg about the centre line and released:
               the time to fall below 10 deg and the peak angular speed -> bending damping edge_kd
               (a rigid 5 cm flap with no damping falls in ~0.16 s)

Friction: Newton combines a particle-shape pair as sqrt(shape mu x soft_contact_mu); both are set to the
config's cloth-table friction, so the pair's friction is exactly that. (The two tests pin the sheet, so it
barely matters for them.)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

#: The tests' geometry.
TABLE_HALF = 0.15          # table half-extent [m] (x, y); its top is z = 0
FLAP_START_DEG = 80.0      # the flap test's initial lift
FLAP_DONE_DEG = 10.0       # ... and the angle the fall is timed to


@dataclass
class ClothSpec:
    """The VBD sheet of an eval world: everything the sysid scenes take from it."""

    size: float = 0.10
    resolution: int = 7
    mesh_diagonals: str = "alternate"
    thickness: float = 0.008
    density: float = 2.0
    tri_ke: float = 100.0
    tri_ka: float = 100.0
    tri_kd: float = 1.5e-6
    edge_ke: float = 8.0e-4
    edge_kd: float = 1.0e-3
    table_friction: float = 0.35355339
    cloth_friction: float = 0.25
    soft_contact_ke: float = 500.0
    soft_contact_kd: float = 5.0e-3
    enable_self_contact: bool = True
    self_contact_radius: float = 0.002
    self_contact_margin: float = 0.003
    conservative_bound_relaxation: float = 0.42
    rigid_avbd_beta: float = 5.0e5
    rigid_contact_k_start: float = 100.0
    vbd_iterations: int = 12
    plastic_yield_curvature: float = 0.0
    dt: float = 1.0 / 1440.0
    source: str = ""
    overrides: dict = field(default_factory=dict)

    @classmethod
    def from_protocol(cls, protocol: str, overrides: dict | None = None) -> "ClothSpec":
        """From an eval world (``isaacsimenvs/tasks/cloth/config/eval/<name>.yaml``, its ``base:`` chain
        resolved), then ``overrides`` (field name -> value, e.g. ``{"edge_ke": 3e-2}``)."""
        from isaacsimenvs.tasks.recipes import load_recipe

        env = load_recipe(protocol)["env"]
        c, sim, nw = env["cloth"], env.get("sim", {}), env.get("newton", {})
        spec = cls(
            size=float(c["size"]), resolution=int(c["resolution"]), mesh_diagonals=str(c["mesh_diagonals"]),
            thickness=float(c["thickness"]), density=float(c["density"]),
            tri_ke=float(c["tri_ke"]), tri_ka=float(c["tri_ka"]), tri_kd=float(c["tri_kd"]),
            edge_ke=float(c["edge_ke"]), edge_kd=float(c["edge_kd"]),
            table_friction=float(c.get("cloth_table_friction") or cls.table_friction),
            cloth_friction=float(c.get("cloth_cloth_friction") or cls.cloth_friction),
            soft_contact_ke=float(c["soft_contact_ke"]), soft_contact_kd=float(c["soft_contact_kd"]),
            enable_self_contact=bool(c["enable_self_contact"]), self_contact_radius=float(c["self_contact_radius"]),
            self_contact_margin=float(c["self_contact_margin"]),
            conservative_bound_relaxation=float(c["conservative_bound_relaxation"]),
            rigid_avbd_beta=float(c["rigid_avbd_beta"]), rigid_contact_k_start=float(c["rigid_contact_k_start"]),
            vbd_iterations=int(c["vbd_iterations"]),
            plastic_yield_curvature=float(c.get("plastic_yield_curvature") or 0.0),
            dt=float(sim["dt"]) / int(nw["num_substeps"]) / int(c["substeps"]),
            source=protocol,
        )
        return spec.with_overrides(overrides or {})

    def with_overrides(self, overrides: dict) -> "ClothSpec":
        types = {k: type(v) for k, v in vars(self).items()}
        clean = {k: types[k](v) for k, v in overrides.items()}
        return replace(self, **clean, overrides={**self.overrides, **clean})


def _build(spec: ClothSpec, z_offset: float, table_x: float, pin_left_half: bool, table: bool = True,
           pin_idx=None, extra_mass: dict | None = None):
    """The sheet flat at height ``r + z_offset`` over a table whose top is z = 0 and centre is at ``table_x``;
    ``pin_left_half`` fixes the particles at x <= 0. Returns ``(model, solver, rest positions)``."""
    import newton
    import warp as wp

    from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh

    b = newton.ModelBuilder()
    r = spec.thickness / 2.0
    cfg = b.default_shape_cfg.copy()
    cfg.mu = spec.table_friction
    if table:
        b.add_shape_box(body=-1, xform=wp.transform((table_x, 0.0, -0.05), wp.quat_identity()),
                        hx=TABLE_HALF, hy=TABLE_HALF, hz=0.05, cfg=cfg)
    verts, idx = grid_mesh(spec.size, spec.resolution, spec.mesh_diagonals)
    z0 = r + z_offset
    b.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, z0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                     vertices=[wp.vec3(*v) for v in verts], indices=list(idx), density=spec.density,
                     tri_ke=spec.tri_ke, tri_ka=spec.tri_ka, tri_kd=spec.tri_kd,
                     edge_ke=spec.edge_ke, edge_kd=spec.edge_kd, particle_radius=r)
    P = np.asarray(verts, float)
    for i, m in (extra_mass or {}).items():
        b.particle_mass[i] = float(b.particle_mass[i]) + float(m)
    pins = np.nonzero(P[:, 0] <= 1e-9)[0] if pin_left_half else np.asarray([] if pin_idx is None else pin_idx, int)
    if len(pins):
        for i in pins:
            b.particle_mass[i] = 0.0
            b.particle_flags[i] = int(b.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
    b.color(include_bending=True)
    model = b.finalize()
    model.soft_contact_ke, model.soft_contact_kd = spec.soft_contact_ke, spec.soft_contact_kd
    model.soft_contact_mu = spec.table_friction  # pair friction sqrt(shape mu x this) = the configured value
    solver = newton.solvers.SolverVBD(
        model, iterations=spec.vbd_iterations, particle_enable_self_contact=spec.enable_self_contact,
        particle_self_contact_radius=spec.self_contact_radius, particle_self_contact_margin=spec.self_contact_margin,
        particle_conservative_bound_relaxation=spec.conservative_bound_relaxation,
        rigid_avbd_beta=spec.rigid_avbd_beta, rigid_contact_k_start=spec.rigid_contact_k_start,
        particle_collision_detection_interval=-1)
    return model, solver, P + np.array([0.0, 0.0, z0])


class _Sim:
    """Steps a scene, ``chunk`` steps per CUDA-graph replay (the sheet is tiny: launches, not work, cost)."""

    def __init__(self, model, solver, dt: float, chunk: int):
        import newton
        import warp as wp

        self.wp, self.model, self.solver, self.dt, self.chunk = wp, model, solver, dt, chunk
        self.s0, self.s1, self.ctrl = model.state(), model.state(), model.control()
        self.pipe = newton.CollisionPipeline(model)
        self.contacts = self.pipe.contacts()
        self.graph = None

    def set_positions(self, q: np.ndarray) -> None:
        self.s0.particle_q.assign(q)
        self.s1.particle_q.assign(q)

    def _step(self) -> None:
        self.s0.clear_forces()
        self.pipe.collide(self.s0, self.contacts)
        self.solver.step(self.s0, self.s1, self.ctrl, self.contacts, self.dt)
        self.s0, self.s1 = self.s1, self.s0

    def advance(self) -> None:
        """``chunk`` steps (even, so the swapped states end where they started)."""
        wp = self.wp
        if self.graph is None:
            self._step()  # compile
            self._step()
            wp.synchronize()
            if wp.get_device().is_cuda:
                with wp.ScopedCapture() as cap:
                    for _ in range(self.chunk):
                        self._step()
                self.graph = cap.graph
                return
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            for _ in range(self.chunk):
                self._step()

    def q(self) -> np.ndarray:
        return self.s0.particle_q.numpy()

    def set_active(self, idx, active: bool) -> None:
        """Pin (inactive) or release particles ``idx`` at run time (the solver skips inactive particles)."""
        import newton

        flags = self.model.particle_flags.numpy()
        bit = int(newton.ParticleFlags.ACTIVE)
        flags[idx] = (flags[idx] | bit) if active else (flags[idx] & ~bit)
        self.model.particle_flags.assign(flags)

    def body_q(self) -> np.ndarray:
        return self.s0.body_q.numpy() if self.model.body_count else np.zeros((0, 7), np.float32)

    def speed(self) -> float:
        return float(np.linalg.norm(self.s0.particle_qd.numpy(), axis=1).mean())


def peirce_bending_length(overhang_m: float, droop_deg: float) -> float:
    """ASTM D1388 / Peirce: bending length c = l * (cos(theta/2) / (8 tan theta))^(1/3) [m]."""
    th = math.radians(max(droop_deg, 1e-3))
    return overhang_m * (math.cos(th / 2.0) / (8.0 * math.tan(th))) ** (1.0 / 3.0)


def cantilever(spec: ClothSpec, seconds: float = 3.0, record: list | None = None) -> dict:
    """Half the sheet pinned on the table, the other half (x > 0) over its edge (x = 0); after ``seconds`` the
    free edge's droop below the table top, its angle from the table edge and the Peirce bending length.
    A kitchen towel: bending length 2.5-4 cm, i.e. 14-43 deg on this 5 cm overhang."""
    model, solver, rest = _build(spec, z_offset=0.0005, table_x=-TABLE_HALF, pin_left_half=True)
    sim = _Sim(model, solver, spec.dt, chunk=24)
    n = int(round(seconds / spec.dt))
    if record is not None:
        record.append((0.0, sim.q().copy()))
    for k in range(0, n, sim.chunk):
        sim.advance()
        if record is not None:
            record.append(((k + sim.chunk) * spec.dt, sim.q().copy()))
    q = sim.q()
    free = np.isclose(rest[:, 0], rest[:, 0].max())
    droop = float(rest[free, 2].mean() - q[free, 2].mean())
    dx = max(float(q[free, 0].mean()), 1e-6)
    angle = math.degrees(math.atan2(droop, dx))
    overhang = float(rest[:, 0].max())
    return dict(test="cantilever", droop_mm=round(1000 * droop, 2), droop_deg=round(angle, 1),
                overhang_mm=round(1000 * overhang, 1),
                bending_length_cm=round(100 * peirce_bending_length(overhang, angle), 2),
                residual_speed_mm_s=round(1000 * sim.speed(), 3), finite=bool(np.isfinite(q).all()))


def flap(spec: ClothSpec, seconds: float = 2.0, record: list | None = None) -> dict:
    """Half the sheet (x <= 0) pinned flat on the table, the other half lifted to FLAP_START_DEG about the
    centre line and released at rest (its flat rest shape kept): the free edge's angle sampled every 6 steps;
    the time to fall below FLAP_DONE_DEG, the peak angular speed, the largest rebound after landing."""
    model, solver, rest = _build(spec, z_offset=0.0005, table_x=0.0, pin_left_half=True)
    sim = _Sim(model, solver, spec.dt, chunk=6)
    q0 = sim.q()
    a = math.radians(FLAP_START_DEG)
    free = rest[:, 0] > 1e-9
    q0[free, 0] = rest[free, 0] * math.cos(a)
    q0[free, 2] = rest[free, 2] + rest[free, 0] * math.sin(a)
    sim.set_positions(q0)
    edge = np.isclose(rest[:, 0], rest[:, 0].max())
    crease = np.isclose(rest[:, 0], 0.0)
    ts, angles = [], []
    n = int(round(seconds / spec.dt))
    k = 0
    if record is not None:
        record.append((0.0, sim.q().copy()))
    while k < n:
        sim.advance()
        k += sim.chunk
        q = sim.q()
        if record is not None:
            record.append((k * spec.dt, q.copy()))
        ts.append(k * spec.dt)
        angles.append(math.degrees(math.atan2(q[edge, 2].mean() - q[crease, 2].mean(),
                                              q[edge, 0].mean() - q[crease, 0].mean())))
    ts, angles = np.asarray(ts), np.asarray(angles)
    below = np.nonzero(angles < FLAP_DONE_DEG)[0]
    return dict(test="flap", start_deg=FLAP_START_DEG, done_deg=FLAP_DONE_DEG,
                fall_s=round(float(ts[below[0]]), 4) if len(below) else None,
                peak_rate_deg_s=round(float(np.abs(np.diff(angles) / np.diff(ts)).max()), 1),
                rebound_deg=round(float(angles[below[0]:].max()), 1) if len(below) else None,
                final_deg=round(float(angles[-1]), 1), finite=bool(np.isfinite(sim.q()).all()))


def _quat_y(angle: float) -> tuple[float, float, float, float]:
    """xyzw quaternion of a rotation by ``angle`` [rad] about +y."""
    return (0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0))


def _rot_y(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([c * v[..., 0] + s * v[..., 2], v[..., 1], -s * v[..., 0] + c * v[..., 2]], -1)


def _incline_once(spec: ClothSpec, angle_deg: float, seconds: float, record: list | None = None,
                  settle_s: float = 0.5) -> tuple[float, float]:
    """The sheet settles on the flat table for ``settle_s``, then gravity tilts by ``angle_deg`` (downhill = +x;
    the same physics as tilting the table, without a contact transient at the start). Returns how far the
    centroid slides downhill [m] over ``seconds`` and over its last half (still moving = sliding)."""
    import warp as wp

    model, solver, rest = _build(spec, z_offset=0.0005, table_x=0.0, pin_left_half=False)
    sim = _Sim(model, solver, spec.dt, chunk=24)
    n_settle = int(round(settle_s / spec.dt))
    for _ in range(0, n_settle, sim.chunk):
        sim.advance()
    a = math.radians(angle_deg)
    g = 9.81
    model.gravity.assign(np.array([[g * math.sin(a), 0.0, -g * math.cos(a)]], np.float32))
    c0 = sim.q().mean(0)
    if record is not None:
        record.append((0.0, sim.q().copy()))
    n = int(round(seconds / spec.dt))
    half = None
    for k in range(0, n, sim.chunk):
        sim.advance()
        if record is not None:
            record.append(((k + sim.chunk) * spec.dt, sim.q().copy()))
        if half is None and (k + sim.chunk) * spec.dt >= seconds / 2:
            half = float(sim.q().mean(0)[0] - c0[0])
    total = float(sim.q().mean(0)[0] - c0[0])
    return total, total - (half or 0.0)


def incline(spec: ClothSpec, seconds: float = 1.0, record: list | None = None, moving_mm: float = 2.0) -> dict:
    """Friction: the settled sheet under gravity tilted by an angle; it slides when tan(angle) > mu. The slip
    angle (by bisection) is the smallest angle at which the sheet still moves over the last half of ``seconds``
    (> ``moving_mm``): mu_effective = tan(slip angle), against the configured cloth-table friction. Also the
    creep below it (slide over ``seconds`` at 0.8 x the slip angle). ``record``: a run at 3 deg past the slip
    angle, for the video (the table drawn tilted, gravity straight down)."""
    lo, hi = 0.0, 75.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        _total, late = _incline_once(spec, mid, seconds)
        if 1000 * late > moving_mm:
            hi = mid
        else:
            lo = mid
    slip = 0.5 * (lo + hi)
    creep, _ = _incline_once(spec, 0.8 * slip, seconds)
    shown = min(slip + 3.0, 80.0)
    slide = None
    if record is not None:
        slide, _ = _incline_once(spec, shown, seconds, record)
        # draw it in the table's frame: rotate the recorded positions so gravity looks straight down
        a = math.radians(shown)
        for i, (t, q) in enumerate(record):
            record[i] = (t, _rot_y(q, a))
    return dict(test="incline", slip_angle_deg=round(slip, 1), mu_effective=round(math.tan(math.radians(slip)), 3),
                mu_configured=round(spec.table_friction, 3), creep_mm_at_0p8_slip=round(1000 * creep, 1),
                shown_angle_deg=round(shown, 1), shown_slide_mm=round(1000 * slide, 1) if slide is not None else None,
                scene=dict(table_angle_deg=shown), finite=True)


def press(spec: ClothSpec, seconds: float = 1.0, record: list | None = None,
          forces_n: tuple[float, ...] = (0.5, 1.0, 2.0)) -> dict:
    """Contact stiffness: a fingertip-sized rigid block (16 x 16 mm, 10 mm tall) set on the middle of the sheet
    and left to settle under its weight (``forces_n``, one run each): how far it sinks into the contact layer.
    The sheet's particles are ``thickness`` across, so an incompressible sheet holds the block's underside
    ``thickness`` above the table; sink = thickness - underside height. A towel compresses ~1-3 mm under a
    light (1-2 N) press. ``record``: the last force's run."""
    import newton
    import warp as wp

    out = {}
    hx = hy = 0.008
    hz = 0.005
    for i, f in enumerate(forces_n):
        model, solver, rest = None, None, None
        b = newton.ModelBuilder()
        r = spec.thickness / 2.0
        cfg = b.default_shape_cfg.copy()
        cfg.mu = spec.table_friction
        b.add_shape_box(body=-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()),
                        hx=TABLE_HALF, hy=TABLE_HALF, hz=0.05, cfg=cfg)
        from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh

        verts, idx = grid_mesh(spec.size, spec.resolution, spec.mesh_diagonals)
        b.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, r + 0.0005), rot=wp.quat_identity(), scale=1.0,
                         vel=wp.vec3(0.0, 0.0, 0.0), vertices=[wp.vec3(*v) for v in verts], indices=list(idx),
                         density=spec.density, tri_ke=spec.tri_ke, tri_ka=spec.tri_ka, tri_kd=spec.tri_kd,
                         edge_ke=spec.edge_ke, edge_kd=spec.edge_kd, particle_radius=r)
        mass = f / 9.81
        bcfg = b.default_shape_cfg.copy()
        bcfg.mu = spec.table_friction
        bcfg.density = mass / (8.0 * hx * hy * hz)
        body = b.add_body(xform=wp.transform((0.0, 0.0, 2 * r + hz + 0.001), wp.quat_identity()))
        b.add_shape_box(body=body, hx=hx, hy=hy, hz=hz, cfg=bcfg)
        b.color(include_bending=True)
        model = b.finalize()
        model.soft_contact_ke, model.soft_contact_kd = spec.soft_contact_ke, spec.soft_contact_kd
        model.soft_contact_mu = spec.table_friction
        solver = newton.solvers.SolverVBD(
            model, iterations=spec.vbd_iterations, particle_enable_self_contact=spec.enable_self_contact,
            particle_self_contact_radius=spec.self_contact_radius,
            particle_self_contact_margin=spec.self_contact_margin,
            particle_conservative_bound_relaxation=spec.conservative_bound_relaxation,
            rigid_avbd_beta=spec.rigid_avbd_beta, rigid_contact_k_start=spec.rigid_contact_k_start,
            particle_collision_detection_interval=-1)
        sim = _Sim(model, solver, spec.dt, chunk=24)
        rec = record if (record is not None and i == len(forces_n) - 1) else None
        if rec is not None:
            rec.append((0.0, sim.q().copy(), sim.body_q().copy()))
        n = int(round(seconds / spec.dt))
        for k in range(0, n, sim.chunk):
            sim.advance()
            if rec is not None:
                rec.append(((k + sim.chunk) * spec.dt, sim.q().copy(), sim.body_q().copy()))
        bq = sim.body_q()[0]
        underside = float(bq[2]) - hz
        out[f"sink_mm_{f:g}N"] = round(1000 * (spec.thickness - underside), 2)
    return dict(test="press", **out, block_mm=[16, 16, 10], contact_layer_mm=round(1000 * spec.thickness, 1),
                scene=dict(block_half=[hx, hy, hz]), finite=True)


def _rot_x(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([v[..., 0], c * v[..., 1] - s * v[..., 2], s * v[..., 1] + c * v[..., 2]], -1)


def stretch(spec: ClothSpec, seconds: float = 2.0, load_n: float = 1.0, record: list | None = None) -> dict:
    """Membrane: the sheet hung in its own plane from one edge (pinned), ``load_n`` spread over the opposite
    edge (gravity along the sheet). The rows' mean strain against the tension each carries gives the effective
    in-plane stiffness E [N/m] (tension per width / strain), against the isotropic membrane's
    E = 4 mu (mu + lambda) / (2 mu + lambda) from tri_ke = mu, tri_ka = lambda. Bending does not enter."""
    from isaacsimenvs.tasks.cloth.mdp.geometry.grid import grid_mesh

    verts, _ = grid_mesh(spec.size, spec.resolution, spec.mesh_diagonals)
    P = np.asarray(verts, float)
    top = np.nonzero(np.isclose(P[:, 0], P[:, 0].max()))[0]
    bottom = np.nonzero(np.isclose(P[:, 0], P[:, 0].min()))[0]
    g = 9.81
    extra = {int(i): load_n / g / len(bottom) for i in bottom}
    model, solver, rest = _build(spec, z_offset=0.0, table_x=0.0, pin_left_half=False, table=False,
                                 pin_idx=top, extra_mass=extra)
    model.gravity.assign(np.array([[-g, 0.0, 0.0]], np.float32))  # along the sheet, away from the pinned edge
    sim = _Sim(model, solver, spec.dt, chunk=24)
    n = int(round(seconds / spec.dt))
    tail = []
    for k in range(0, n, sim.chunk):
        sim.advance()
        q = sim.q()
        if record is not None:
            record.append(((k + sim.chunk) * spec.dt, _rot_y(q, -math.pi / 2) + np.array([0.0, 0.0, 0.12])))
        if (k + sim.chunk) * spec.dt > 0.75 * seconds:
            tail.append(q.copy())
    q = np.mean(tail, axis=0)
    res, sp = spec.resolution, spec.size / (spec.resolution - 1)
    rows = sorted(set(np.round(P[:, 0], 9)))
    G = q.reshape(res, res, 3)
    # rows run along x (grid index 0); strain of each band between consecutive rows, averaged across the width
    seg = np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1) / sp - 1.0
    m_part = model.particle_mass.numpy().reshape(res, res).sum(1)  # mass per row, the load in the bottom row
    order = np.argsort(rest.reshape(res, res, 3)[:, 0, 0])  # rows by rest x, bottom (smallest x) first
    seg = seg[np.argsort(order)[:-1]] if False else seg
    xs = rest.reshape(res, res, 3)[:, 0, 0]
    tension = np.array([g * m_part[xs < 0.5 * (xs[i] + xs[i + 1])].sum() for i in range(res - 1)])
    E = float(np.sum(tension * seg) / np.sum(seg * seg) / spec.size) if np.sum(seg * seg) > 0 else float("inf")
    mu, lam = spec.tri_ke, spec.tri_ka
    E_expected = 4 * mu * (mu + lam) / (2 * mu + lam)
    return dict(test="stretch", load_n=load_n, strain_mean_pct=round(100 * float(seg.mean()), 3),
                strain_max_pct=round(100 * float(seg.max()), 3), E_effective_n_m=round(E, 1),
                E_expected_n_m=round(E_expected, 1), scene=dict(no_table=True, cam_target=[0.0, 0.0, 0.08]),
                finite=bool(np.isfinite(q).all()))


def crease(spec: ClothSpec, hold_s: float = 0.5, release_s: float = 1.5, fold_deg: float = 170.0,
           record: list | None = None) -> dict:
    """Plasticity: the crease-recovery test (AATCC 66). Half the sheet pinned, the other half folded over to
    ``fold_deg`` and held there for ``hold_s`` (bending plasticity -- cloth.plastic_yield_curvature, the
    backend's BendingPlasticity -- sets the crease), then released with gravity along the crease (it neither
    opens nor closes the fold): the angle the fold opens back to after ``release_s``. Recovery angle = 180 -
    final fold angle: 180 = springs fully flat (elastic), small = holds the crease."""
    from isaacsimenvs.tasks.cloth.backends.vbd.plasticity import BendingPlasticity

    model, solver, rest = _build(spec, z_offset=0.0, table_x=0.0, pin_left_half=True, table=False)
    plast = None
    if spec.plastic_yield_curvature > 0:
        plast = BendingPlasticity(model, spec.plastic_yield_curvature)
        plast.wrap_solver(solver)
    sim = _Sim(model, solver, spec.dt, chunk=24)
    a = math.radians(fold_deg)
    free = np.nonzero(rest[:, 0] > 1e-9)[0]
    q0 = sim.q()
    q0[free, 0] = rest[free, 0] * math.cos(a)
    q0[free, 2] = rest[free, 2] + rest[free, 0] * math.sin(a)
    sim.set_positions(q0)
    model.gravity.assign(np.array([[0.0, 0.0, 0.0]], np.float32))
    sim.set_active(free, False)  # hold the fold
    edge = np.isclose(rest[:, 0], rest[:, 0].max())
    crease_ = np.isclose(rest[:, 0], 0.0)

    def fold_angle(q):
        return math.degrees(math.atan2(q[edge, 2].mean() - q[crease_, 2].mean(), q[edge, 0].mean() - q[crease_, 0].mean()))

    def show(q):  # gravity along -y drawn as down
        return _rot_x(q, math.pi / 2) + np.array([0.0, 0.0, 0.08])

    t = 0.0
    for _ in range(0, int(round(hold_s / spec.dt)), sim.chunk):
        sim.advance()
        t += sim.chunk * spec.dt
        if record is not None:
            record.append((t, show(sim.q())))
    sim.set_active(free, True)  # release
    model.gravity.assign(np.array([[0.0, -9.81, 0.0]], np.float32))
    for _ in range(0, int(round(release_s / spec.dt)), sim.chunk):
        sim.advance()
        t += sim.chunk * spec.dt
        if record is not None:
            record.append((t, show(sim.q())))
    final = fold_angle(sim.q())
    final = final if final >= 0 else final + 360.0
    return dict(test="crease", fold_deg=fold_deg, hold_s=hold_s, final_fold_deg=round(final, 1),
                recovery_deg=round(180.0 - final, 1), plastic_yield_curvature=spec.plastic_yield_curvature,
                scene=dict(no_table=True, cam_target=[0.0, 0.0, 0.08]), finite=bool(np.isfinite(sim.q()).all()))


def fold(spec: ClothSpec, start_deg: float = 135.0, seconds: float = 2.0, record: list | None = None) -> dict:
    """Fold-and-release on the table, normal gravity: half the sheet pinned flat, the other half held at
    ``start_deg`` about the centre line (past vertical, leaning over the pinned half) and released at rest. Its
    weight folds it over; its bending stiffness resists. Reports the fold angle it settles at (180 = lies flat on
    the other half, smaller = stands up as a loop) and the fold's height above the table (a flat two-layer stack
    is 2 x thickness). The case the policy meets when it lets go of a fold -- unlike ``crease``, where gravity is
    turned along the crease so only crease memory can hold the fold."""
    model, solver, rest = _build(spec, z_offset=0.0005, table_x=0.0, pin_left_half=True)
    if spec.plastic_yield_curvature > 0:  # crease memory, as the eval world wires it
        from isaacsimenvs.tasks.cloth.backends.vbd.plasticity import BendingPlasticity

        BendingPlasticity(model, spec.plastic_yield_curvature).wrap_solver(solver)
    sim = _Sim(model, solver, spec.dt, chunk=24)
    q0 = sim.q()
    a = math.radians(start_deg)
    free = rest[:, 0] > 1e-9
    q0[free, 0] = rest[free, 0] * math.cos(a)
    q0[free, 2] = rest[free, 2] + rest[free, 0] * math.sin(a)
    sim.set_positions(q0)
    edge = np.isclose(rest[:, 0], rest[:, 0].max())
    crease_ = np.isclose(rest[:, 0], 0.0)
    if record is not None:
        record.append((0.0, sim.q().copy()))
    n = int(round(seconds / spec.dt))
    for k in range(0, n, sim.chunk):
        sim.advance()
        if record is not None:
            record.append(((k + sim.chunk) * spec.dt, sim.q().copy()))
    q = sim.q()
    ang = math.degrees(math.atan2(q[edge, 2].mean() - q[crease_, 2].mean(), q[edge, 0].mean() - q[crease_, 0].mean()))
    ang = ang if ang >= 0 else ang + 360.0
    height = float(q[:, 2].max() + spec.thickness / 2.0)  # top of the cloth above the table top (z = 0)
    return dict(test="fold", start_deg=start_deg, final_fold_deg=round(ang, 1),
                fold_height_mm=round(1000 * height, 1), flat_stack_mm=round(2000 * spec.thickness, 1),
                residual_speed_mm_s=round(1000 * sim.speed(), 2), finite=bool(np.isfinite(q).all()))


def resolution(spec: ClothSpec, fine: int = 13, record: list | None = None) -> dict:
    """Mesh dependence: the cantilever and the flap at the sheet's resolution and at ``fine`` x ``fine``, the
    bending parameters scaled with the grid spacing (a bending edge's stiffness and damping per unit hinge width:
    edge_ke = B / w, so a w-times-finer grid takes edge_ke, edge_kd x w_coarse / w_fine). A mesh-independent
    material gives the same droop and fall time on both. ``record``: the fine flap."""
    k = (spec.resolution - 1) / (fine - 1)  # w_fine / w_coarse
    fine_spec = spec.with_overrides({"resolution": fine, "edge_ke": spec.edge_ke / k, "edge_kd": spec.edge_kd / k})
    c0, f0 = cantilever(spec), flap(spec)
    c1, f1 = cantilever(fine_spec), flap(fine_spec, record=record)
    return dict(test="resolution", coarse=spec.resolution, fine=fine,
                bending_length_cm=[c0["bending_length_cm"], c1["bending_length_cm"]],
                droop_deg=[c0["droop_deg"], c1["droop_deg"]], fall_s=[f0["fall_s"], f1["fall_s"]],
                fine_edge_ke=fine_spec.edge_ke, fine_edge_kd=fine_spec.edge_kd, resolution_shown=fine,
                finite=bool(c1["finite"] and f1["finite"]))


TESTS = {"cantilever": cantilever, "flap": flap, "incline": incline, "press": press, "stretch": stretch,
         "crease": crease, "fold": fold, "resolution": resolution}
#: Each test's table centre x (its top is z = 0, half-extent TABLE_HALF), for the renderer.
# The toolkit's order of application: each test fits (or checks) what the ones before it leave free, so a
# material is calibrated top to bottom; videos are numbered in this order.
ORDER = ["stretch", "cantilever", "flap", "crease", "incline", "press", "resolution"]
NUMBER = {"fold": "04b"}  # added after the numbering: fold-and-release, read with crease (04)
"""stretch: membrane (tri_ke, tri_ka); cantilever: bending stiffness (edge_ke); flap: bending damping (edge_kd;
then cantilever again); crease: plasticity (plastic_yield_curvature); incline: friction (cloth_table_friction);
press: contact (soft_contact_ke, thickness); resolution: check that the fit holds at another mesh."""

TABLE_X = {"cantilever": -TABLE_HALF, "flap": 0.0, "fold": 0.0, "incline": 0.0, "press": 0.0, "stretch": 0.0, "crease": 0.0,
           "resolution": 0.0}


def run_test(name: str, spec: ClothSpec, **kw) -> dict:
    t = time.perf_counter()
    out = TESTS[name](spec, **kw)
    out.update(source=spec.source, overrides=spec.overrides, edge_ke=spec.edge_ke, edge_kd=spec.edge_kd,
               density=spec.density, thickness=spec.thickness, vbd_iterations=spec.vbd_iterations,
               dt=spec.dt, wall_s=round(time.perf_counter() - t, 2))
    return out
