"""The arm and the hand in one MuJoCo world, under their real controllers (robot.arm=sim, robot.hand=sim).

What runs is the deploy code's own stack, with the hardware below it simulated:

    aioflexiv FlexivController (unchanged)  ->  SimArm: the Flexiv RT interface
    aiowuji WujiController (unchanged)      ->  SimHand: the wuji_sdk hand device
                                  both  ->  SimWorld: one MuJoCo model, stepped at 1 kHz in real time

The world (build_world) is
  - the Rizon 4s (aioflexiv's model), its joint ranges set to the real arm's (robot.sim.arm_limits_deg)
    and its rotor inertias given to the joints (the model leaves them on classes no joint uses);
  - the Wuji Hand 2 at the flange, mounted as in the deploy URDF (link7 -> flange -> r_mount -> r_wrist),
    with the joint dynamics fitted to THIS hand (aiowuji scripts/sysid_fit.py, robot.sim.hand_fit:
    rotor inertia, viscous and Coulomb friction, passive spring, torque constant per joint) and the
    PIP hard stops it has (robot.sim.pip_upper_deg); the URDF's r_mount part (0.069 kg) is added;
  - the table (the workspace config's), which the hand and the arm touch; arm links do not collide
    with each other or with the hand.

The arm, as the Flexiv: FlexivController's torques + gravity compensation (robot.sim.gravity_comp):
exact (for the arm + the hand as it is in this world, at home) or tool_payload (for the payload Flexiv
has, robot.sim.tool_payload, as if it were wrong about the hand); brakes (the joints held where they
are) until a controller runs and after it stops. exact matches the real arm: on 2026-12-08 it held home
within 0.12 deg, tool_payload sagged j6 1.0, j4 0.7 deg.
The hand, as its firmware: aiowuji.sim.firmware_effort (the measured law: ~1.97 x kp, ~1.94 x kd, the
target used 2 ms after it is sent, clipped to the effort limit) on the gains and effort limits the
controller writes, at every 1 ms step, only while enabled (limp before enable and after disable).

NOT simulated: the objects on the table; sensor noise (the real hand's qvel is noisy); the arm's joint
friction and Flexiv's own friction compensation (the vendor model, not identified); stiffening of a
joint since the hand's fit; faults and stalls.
"""
from __future__ import annotations

import atexit
import importlib.util
import json
import sys
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np

from deploy.utils.config import REPO, repo_path

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ARM_BODIES = ("base", *(f"link{i}" for i in range(1, 8)))
HAND = "hand/"                           # the hand's names in the world: hand/r_thumb_cmc_flex, ...
_READY, _ENABLED = 1, 2                  # wuji_sdk joint ext_state
CONTACT_HAND, CONTACT_ARM, CONTACT_SHEET = 1, 2, 4   # contype bits: the table's conaffinity has all three


# ------------------------------------------------------------------------------------------ the world
def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _quat_rpy(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy (fixed X, then Y, then Z) -> MuJoCo quat (w, x, y, z)."""
    axis = lambda a, i: np.r_[np.cos(a / 2), np.eye(3)[i] * np.sin(a / 2)]
    return _quat_mul(axis(y, 2), _quat_mul(axis(p, 1), axis(r, 0)))


def _sysid_fit_module():
    path = REPO / "third_party" / "aiowuji" / "scripts" / "sysid_fit.py"
    module_spec = importlib.util.spec_from_file_location("aiowuji_sysid_fit", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module            # its dataclasses look themselves up there
    module_spec.loader.exec_module(module)
    return module


def load_hand_fit(sc) -> dict:
    return json.loads(repo_path(sc.hand_fit).read_text())


def build_world(sc, wc):
    """The MjModel: arm + hand + table (module docstring). sc: robot.sim, wc: workspace."""
    import mujoco
    from aioflexiv.mujoco_model import default_mujoco_model_path
    from aiowuji import FINGERS

    fit = load_hand_fit(sc)
    sysid = _sysid_fit_module()
    hand = sysid.build_spec("right", FINGERS, gear={n: p["gear"] for n, p in fit["joints"].items()},
                            joints={n: {k: p[k] for k in sysid.PARAMS} for n, p in fit["joints"].items()},
                            contacts=True)
    for finger, deg in dict(sc.pip_upper_deg or {}).items():
        joint = hand.joint(f"r_{finger}_pip" if finger == "pinky" else f"r_{finger}_finger_pip")
        joint.range = [joint.range[0], np.radians(float(deg))]

    world = mujoco.MjSpec.from_file(str(default_mujoco_model_path("Rizon4s")))
    world.option.timestep = 1e-3
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # The hand's joint friction is a soft constraint: under a steady load (gravity, its springs) a joint
    # creeps through it, where the real one sticks. noslip_iterations > 0 removes the slip (MuJoCo's
    # noslip pass, on the friction rows); friction_solimp stiffens the constraint (null: the fit's).
    world.option.noslip_iterations = int(sc.get("noslip_iterations") or 0)
    solimp = sc.get("friction_solimp")
    if sc.sheet.enabled and sc.sheet.kind == "cloth":         # no noslip with the cloth (below): stiffer instead
        solimp = sc.sheet.cloth.friction_solimp
    if solimp is not None:
        for joint in hand.joints:
            joint.solimp_friction = [float(v) for v in solimp]
    for key in ("tolerance", "iterations", "jacobian"):       # the hand's solver settings, as in its fit
        setattr(world.option, key, getattr(hand.option, key))
    if sc.sheet.enabled and sc.sheet.kind == "cloth":
        # the cloth's hundreds of contact and edge rows: noslip's matrix over them costs ~1 ms a step, and
        # Newton's iterations refactor its ~270 dofs (up to 8 ms a step with the hand pressing on it): its
        # own noslip, solver, tolerance and iterations keep the step under 1 ms (real time)
        cl = sc.sheet.cloth
        world.option.noslip_iterations = int(cl.noslip_iterations or 0)
        world.option.solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG,
                               "pgs": mujoco.mjtSolver.mjSOL_PGS}[str(cl.solver).lower()]
        world.option.tolerance, world.option.iterations = float(cl.tolerance), int(cl.iterations)
    for actuator in list(world.actuators):     # the arm is torque driven (qfrc_applied), as aioflexiv's sim
        # The model gives each joint's rotor inertia to the class its MOTOR uses, which no joint uses:
        # the joints would have none (and j7, link7 + hand alone, goes unstable under the 1 kHz PD).
        world.joint(actuator.target).armature = world.find_default(actuator.classname.name).joint.armature
        world.delete(actuator)
    for name, (lo, hi) in zip(ARM_JOINTS, sc.arm_limits_deg):
        world.joint(name).range = np.radians([float(lo), float(hi)])
    for body in world.bodies:
        body.gravcomp = 0.0                    # gravity is compensated by SimArm, as by the Flexiv
    for name in ARM_BODIES:
        for geom in world.body(name).geoms:
            geom.contype, geom.conaffinity = CONTACT_ARM, 0

    # link7 -> flange (z 0.124, yaw pi) -> r_mount (rpy pi 0 pi) -> r_wrist: the deploy URDF's joints
    mount = world.body("link7").add_body(name="r_mount", pos=[0.0, 0.0, 0.124],
                                         quat=_quat_mul(_quat_rpy(0, 0, np.pi), _quat_rpy(np.pi, 0, np.pi)))
    mount.explicitinertial = True
    mount.mass = 0.069
    mount.ipos = [-0.00285955798828514, -0.00108266456258402, -0.0169824080918136]
    mount.fullinertia = [1.88383383719118e-05, 2.51546999610975e-05, 2.40566043667912e-05,
                         -4.89630318986146e-07, -3.62094690649355e-06, -6.20117672157845e-07]
    frame = mount.add_frame(pos=[0.003, 0.00025016, -0.0285], quat=_quat_rpy(0, 0, 1.6399e-05))
    frame.attach_body(hand.body("r_wrist"), HAND, "")

    (x0, x1), (y0, y1), top = map(float, wc.table_x), map(float, wc.table_y), float(wc.table_top_z)
    every = CONTACT_HAND | CONTACT_ARM | CONTACT_SHEET
    foam = sc.foam if sc.foam.enabled else None      # the black foam on the real table: its top is the table top
    under = top - (float(foam.thickness) if foam is not None else 0.0)
    world.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.025], pos=[(x0 + x1) / 2, (y0 + y1) / 2, under - 0.025],
                             contype=0, conaffinity=every, rgba=[0.55, 0.43, 0.33, 1.0])
    if foam is not None:                             # soft: a finger pressing on it sinks in (solref, solimp)
        h = float(foam.thickness) / 2
        world.worldbody.add_geom(name="foam", type=mujoco.mjtGeom.mjGEOM_BOX,
                                 size=[(x1 - x0) / 2, (y1 - y0) / 2, h], pos=[(x0 + x1) / 2, (y0 + y1) / 2, top - h],
                                 contype=0, conaffinity=every, rgba=[0.08, 0.08, 0.08, 1.0],
                                 solref=[float(v) for v in foam.solref], solimp=[float(v) for v in foam.solimp])
    if sc.sheet.enabled:
        if sc.sheet.kind not in ("plates", "cloth"):
            raise SystemExit(f"[sim] robot.sim.sheet.kind={sc.sheet.kind}: plates | cloth")
        (_add_sheet if sc.sheet.kind == "plates" else _add_cloth)(world, sc.sheet, top)

    # The vendor hand model + mount is lighter than the real hand (Flexiv's payload): the rest, as a
    # point mass at the model hand's centre of mass (fingers straight), on the mount.
    model = world.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    m_id = model.body("r_mount").id
    have = float(model.body_subtreemass[m_id])
    extra = float(sc.hand_mass_kg) - have
    if extra > 1e-3:
        rot, origin = data.xmat[m_id].reshape(3, 3), data.xpos[m_id]
        com = rot.T @ (data.subtree_com[m_id] - origin)
        mount.add_body(name="hand_rest_of_mass", pos=com.tolist(), mass=extra,
                       inertia=[1e-6, 1e-6, 1e-6], explicitinertial=True)
        model = world.compile()
    return model, fit["firmware_law"]


def _add_sheet(world, sh, table_top: float) -> None:
    """Training's rigid cloth, two plates (isaacsimenvs tasks/cloth, rigid backend; khai/dev task.yaml):
    a side x side*aspect sheet of two slab-thick plates, the stationary one (sheet/stationary, x < 0, free
    on the table) and the one that folds over (sheet/moving, x > 0) on a hinge along the crease at the
    mid-plane (sheet/hinge: + lifts it up and over; no spring, damping, armature as training's). Mass:
    areal density x area. Contact: training's PhysX rest offset as MuJoCo's margin (contacts held that far
    off the slab: it rests, and is touched, margin off its faces); friction training's priority model
    (the sheet 0.354 against the table and the arm, the fingertips 0.612); the plates do not collide with
    each other. Placed flat at sh.pose (x, y in the base frame, yaw deg of the fold direction)."""
    import mujoco
    half, width, slab = float(sh.size) / 2, float(sh.aspect) * float(sh.size) / 2, float(sh.thickness)
    x, y, yaw = (float(v) for v in sh.pose)
    mass = float(sh.density) * half * 2 * width                  # each plate: half the sheet
    look = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half / 2, width, slab / 2], mass=mass,
                contype=CONTACT_SHEET, conaffinity=CONTACT_HAND | CONTACT_ARM, condim=3, priority=1,
                friction=[float(sh.friction), 0.005, 0.0001], margin=float(sh.contact_margin), gap=0.0)
    root = world.worldbody.add_body(name="sheet/stationary", pos=[x, y, table_top + float(sh.contact_margin) + slab / 2],
                                    quat=_quat_rpy(0, 0, np.radians(yaw)))
    root.add_freejoint(name="sheet/free")
    root.add_geom(name="sheet/stationary", pos=[-half / 2, 0, 0], rgba=[0.2, 0.45, 0.85, 1.0], **look)
    moving = root.add_body(name="sheet/moving")
    moving.add_joint(name="sheet/hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], limited=True,
                     range=[-np.pi, np.pi], damping=float(sh.hinge_damping), armature=float(sh.hinge_armature))
    moving.add_geom(name="sheet/moving", pos=[half / 2, 0, 0], rgba=[0.95, 0.55, 0.15, 1.0], **look)
    for body in world.bodies:                                    # the fingertips: training's fingertip friction
        if body.name.startswith(HAND) and ("distal" in body.name or "tip" in body.name):
            for geom in body.geoms:
                if geom.contype:
                    geom.friction = [float(sh.fingertip_friction), 0.005, 0.0001]
                    geom.priority = 2


def _add_cloth(world, sh, table_top: float) -> None:
    """A deformable cloth (robot.sim.sheet.kind=cloth): MuJoCo's flex, a sh.cloth.count grid of vertices
    (each a body on three slide joints) over the same side x side*aspect sheet as the plates', its mass
    density x area, triangles between them; its edges held at length (equality constraints), no bending
    stiffness (MuJoCo 3.17: a 2-D flex's edges cannot be springs, and its elasticity integrates only with
    integrator=discrete, where the arm and hand need implicitfast). Built flat around (pose x, y), unrotated:
    the vertex bodies' rest positions; SimWorld._place_sheet lays it at the episode's pose. Contact: as the
    plates' (friction, priority over the table, the fingertips' over it), cloth.radius its half-thickness,
    contact_margin its margin; no self-collision."""
    import mujoco
    c = sh.cloth
    nx, ny = (int(v) for v in c.count)
    size, along = float(sh.size), float(sh.aspect) * float(sh.size)
    x, y, _ = (float(v) for v in sh.pose)
    r = float(c.radius)
    mass = float(sh.density) * size * along
    edge = '<edge equality="true" damping="{}"/>'.format(float(c.damping))
    xml = f"""<mujoco><worldbody>
      <flexcomp name="cloth" type="grid" dim="2" count="{nx} {ny} 1" spacing="{size / (nx - 1)} {along / (ny - 1)} 0.1"
                radius="{r}" mass="{mass}" rgba="0.95 0.55 0.15 1">
        <contact condim="3" friction="{float(sh.friction)} 0.005 0.0001" priority="1" selfcollide="none"
                 contype="{CONTACT_SHEET}" conaffinity="{CONTACT_HAND | CONTACT_ARM}" margin="{float(sh.contact_margin)}"
                 solref="{float(c.solref[0])} {float(c.solref[1])}"/>
        {edge}
      </flexcomp></worldbody></mujoco>"""
    frame = world.worldbody.add_frame(pos=[x, y, table_top + float(sh.contact_margin) + r])
    world.attach(mujoco.MjSpec.from_string(xml), frame=frame, prefix="sheet/")
    for body in world.bodies:                                    # the fingertips: training's fingertip friction
        if body.name.startswith(HAND) and ("distal" in body.name or "tip" in body.name):
            for geom in body.geoms:
                if geom.contype:
                    geom.friction = [float(sh.fingertip_friction), 0.005, 0.0001]
                    geom.priority = 2


def cloth_layout(model) -> SimpleNamespace:
    """The cloth's vertices (kind=cloth): vert_body (V,) bodies, slide (V, 3) qpos addresses (x, y, z),
    slide_v (V, 3) dof addresses, rest (V, 3) world rest positions, local (V, 2) rest x, y about the
    sheet's centre (x: across the fold, + = the half that folds over), centre (3,)."""
    import mujoco
    f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "sheet/cloth")
    start, n = model.flex_vertadr[f], model.flex_vertnum[f]
    vert_body = model.flex_vertbodyid[start:start + n].copy()
    slide, slide_v = np.zeros((n, 3), int), np.zeros((n, 3), int)
    for i, b in enumerate(vert_body):
        j0, nj = model.body_jntadr[b], model.body_jntnum[b]
        assert nj == 3, f"cloth vertex body {b}: {nj} joints"
        for k in range(3):
            axis = int(np.argmax(np.abs(model.jnt_axis[j0 + k])))
            slide[i, axis], slide_v[i, axis] = model.jnt_qposadr[j0 + k], model.jnt_dofadr[j0 + k]
    rest = model.body_pos[vert_body].copy()               # vertex bodies hang off the world
    centre = rest.mean(axis=0)
    return SimpleNamespace(vert_body=vert_body, slide=slide, slide_v=slide_v, rest=rest,
                           local=(rest - centre)[:, :2], centre=centre)


class SimWorld:
    """The model, stepped at 1 kHz in real time on its own thread. Commands in, snapshots out."""

    def __init__(self, sc, wc, q_arm: np.ndarray, q_hand: np.ndarray) -> None:
        import mujoco
        from aiowuji.sim import mjcf_joints

        self._mj = mujoco
        self.model, law = build_world(sc, wc)
        self.data = mujoco.MjData(self.model)
        m = self.model
        joint = lambda name: m.joint(name).id
        self.arm_q, self.arm_v = (np.array([a[joint(n)] for n in ARM_JOINTS]) for a in (m.jnt_qposadr, m.jnt_dofadr))
        hand_names = [HAND + n for n in mjcf_joints("right")]   # aiowuji order = spec hand order
        self.hand_q, self.hand_v = (np.array([a[joint(n)] for n in hand_names]) for a in (m.jnt_qposadr, m.jnt_dofadr))
        by_joint = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.hand_act = np.array([by_joint[joint(n)] for n in hand_names])
        self.kp_scale, self.kd_scale = float(law["kp_scale"]), float(law["kd_scale"])
        self.lag_steps = int(law["lag_steps"])
        self.realtime = bool(sc.realtime)

        self.data.qpos[self.arm_q], self.data.qpos[self.hand_q] = q_arm, q_hand
        # the sheet: where it lies (x, y, yaw deg), the episode it lies there for (reset_sheet)
        self.episode, self.sheet, self.sheet_pose = 0, None, None
        if sc.sheet.enabled:
            sh = sc.sheet
            self.sheet = SimpleNamespace(cfg=sh, rng=np.random.default_rng(sh.get("pose_seed")))
            if sh.kind == "plates":
                self.sheet.__dict__.update(free=m.jnt_qposadr[joint("sheet/free")], free_v=m.jnt_dofadr[joint("sheet/free")],
                                           hinge=m.jnt_qposadr[joint("sheet/hinge")], hinge_v=m.jnt_dofadr[joint("sheet/hinge")],
                                           z=float(m.body_pos[m.body("sheet/stationary").id][2]))
            else:
                self.sheet.cloth = cloth_layout(m)
            self._place_sheet(self._draw_sheet_pose())
        mujoco.mj_forward(self.model, self.data)
        self.lock = threading.Lock()
        self.tick = threading.Condition()
        self.seq = 0
        # the arm: None = brakes on, at brake_q
        self.arm_torque: np.ndarray | None = None
        self.brake_q = np.array(q_arm, float)
        # the hand's firmware registers and its in-flight commands
        n = len(hand_names)
        self.hand_enabled = np.zeros(n, bool)
        self.hand_kp, self.hand_kd = np.zeros(n), np.zeros(n)
        self.hand_effort_limit = np.full(n, 0.5)
        self.hand_target = (np.array(q_hand, float), np.zeros(n), np.zeros(n))
        self.hand_pending: deque = deque()
        self.hand_effort = np.zeros(n)
        self.stats = {"steps": 0, "late": 0, "max_step_ms": 0.0}
        self._snapshot()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sim-world", daemon=True)
        self._thread.start()
        if sc.sheet.enabled:                  # perception/pc_sim_node.py sees the sheet from this
            threading.Thread(target=self._publish_state, args=(int(sc.state_port), float(sc.state_hz)),
                             name="sim-state", daemon=True).start()
        atexit.register(self.close)

    # ---- physics thread
    def _run(self) -> None:
        dt = float(self.model.opt.timestep)
        deadline = time.perf_counter()
        while not self._stop.is_set():
            if self.realtime:
                now = time.perf_counter()
                if deadline > now:
                    time.sleep(deadline - now)
                elif now - deadline > 0.02:               # fell behind: slow down, never a catch-up burst
                    self.stats["late"] += 1
                    deadline = now
                deadline += dt
            t0 = time.perf_counter()
            with self.lock:
                self._step()
            self.stats["max_step_ms"] = max(self.stats["max_step_ms"], (time.perf_counter() - t0) * 1e3)
            with self.tick:
                self.tick.notify_all()

    def _step(self) -> None:
        d = self.data
        braked = self.arm_torque is None
        d.qfrc_applied[self.arm_v] = 0.0 if braked else self.arm_torque
        while self.hand_pending and self.hand_pending[0][0] <= self.seq:
            self.hand_target = self.hand_pending.popleft()[1]
        from aiowuji.sim import firmware_effort
        q_des, qd_des, ff = self.hand_target
        effort = firmware_effort(q_des, qd_des, d.qpos[self.hand_q], d.qvel[self.hand_v], self.hand_kp,
                                 self.hand_kd, self.hand_effort_limit, self.kp_scale, self.kd_scale, ff)
        self.hand_effort = np.where(self.hand_enabled, effort, 0.0)
        d.ctrl[self.hand_act] = self.hand_effort
        if braked:
            d.qpos[self.arm_q], d.qvel[self.arm_v] = self.brake_q, 0.0
        self._mj.mj_step(self.model, d)
        if braked:
            d.qpos[self.arm_q], d.qvel[self.arm_v] = self.brake_q, 0.0
        self.seq += 1
        self.stats["steps"] = self.seq
        self._snapshot()

    def _snapshot(self) -> None:
        d = self.data
        self.snap = SimpleNamespace(seq=self.seq, t=float(d.time),
                                    arm_q=d.qpos[self.arm_q].copy(), arm_qd=d.qvel[self.arm_v].copy(),
                                    hand_q=d.qpos[self.hand_q].copy(), hand_qd=d.qvel[self.hand_v].copy(),
                                    hand_effort=self.hand_effort.copy(), hand_enabled=self.hand_enabled.copy())

    # ---- the sheet
    def _draw_sheet_pose(self) -> tuple[float, float, float]:
        """sheet.pose, or (sheet.random) a draw around it: x, y +- random_xy_m, yaw +- random_yaw_deg."""
        sh = self.sheet.cfg
        x, y, yaw = (float(v) for v in sh.pose)
        if sh.random:
            g, r, a = self.sheet.rng, float(sh.random_xy_m), float(sh.random_yaw_deg)
            x, y, yaw = x + g.uniform(-r, r), y + g.uniform(-r, r), yaw + g.uniform(-a, a)
        return x, y, yaw

    def _place_sheet(self, pose) -> None:
        """The sheet flat and at rest at pose (x, y: the fold line's centre, base frame; yaw deg)."""
        s, d = self.sheet, self.data
        x, y, yaw = pose
        if s.cfg.kind == "plates":
            d.qpos[s.free:s.free + 7] = [x, y, s.z, *_quat_rpy(0.0, 0.0, np.radians(yaw))]
            d.qpos[s.hinge] = 0.0
            d.qvel[s.free_v:s.free_v + 6] = 0.0
            d.qvel[s.hinge_v] = 0.0
        else:                                     # each vertex: its rest offset turned by yaw, about (x, y)
            c, a = s.cloth, np.radians(yaw)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            want = np.c_[c.local @ rot.T + [x, y], c.rest[:, 2]]
            d.qpos[c.slide] = want - c.rest
            d.qvel[c.slide_v] = 0.0
        self.sheet_pose = [round(float(v), 4) for v in pose]

    def reset_sheet(self, episode: int) -> list[float]:
        """A new episode: the sheet flat at a new pose (_draw_sheet_pose). The robot must be clear of it."""
        pose = self._draw_sheet_pose()
        with self.lock:
            self._place_sheet(pose)
            self._mj.mj_forward(self.model, self.data)
            self.episode = int(episode)
        return self.sheet_pose

    def _publish_state(self, port: int, hz: float) -> None:
        """sim_state {seq, t, qpos (every joint of the world), episode, sheet_pose} at hz, for the sim's
        perception."""
        from deploy.utils.link import open_publisher, send
        pub = open_publisher(port)
        try:
            while not self._stop.wait(1.0 / hz):
                with self.lock:
                    msg = {"seq": self.seq, "t": float(self.data.time), "qpos": self.data.qpos.tolist(),
                           "episode": self.episode, "sheet_pose": self.sheet_pose}
                send(pub, "sim_state", msg)
        finally:
            pub.close(linger=0)

    # ---- the arm's side
    def set_arm_torque(self, tau: np.ndarray) -> None:
        with self.lock:
            self.arm_torque = np.asarray(tau, float).copy()

    def brake_arm(self) -> None:
        with self.lock:
            self.arm_torque = None
            self.brake_q = self.data.qpos[self.arm_q].copy()

    def wait_tick(self, seq: int, timeout_s: float = 0.01) -> None:
        """Until a physics step after `seq` (the RT interface's 1 kHz cadence)."""
        with self.tick:
            self.tick.wait_for(lambda: self.snap.seq > seq, timeout=timeout_s)

    # ---- the hand's side
    def send_hand(self, q, qd, ff) -> None:
        with self.lock:
            self.hand_pending.append((self.seq + self.lag_steps, (q, qd, ff)))

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)


_WORLD: SimWorld | None = None


def sim_world(rc, wc, spec) -> SimWorld:
    """The one world of this process (the arm and the hand share it); made at robot.sim.initial_q_deg
    (27, spec order), or at home (spec default_q) if that is null."""
    global _WORLD
    if _WORLD is None:
        start = rc.sim.get("initial_q_deg")
        q = spec["default_q"] if start is None else np.radians(np.asarray(start, float))
        _WORLD = SimWorld(rc.sim, wc, q[:7], q[7:])
    return _WORLD


# -------------------------------------------------------------------------------------------- the arm
def _true_payload(world: SimWorld) -> tuple[float, list[float]]:
    """The hand + mount in the world: its mass and centre of mass in the Flexiv flange frame (link7, z
    0.124, pi about z: aioflexiv's attachment_site), at the world's current pose."""
    import mujoco
    m, d = world.model, mujoco.MjData(world.model)
    with world.lock:
        d.qpos[:] = world.data.qpos
    mujoco.mj_forward(m, d)
    hand, link7 = m.body("r_mount").id, m.body("link7").id
    rot = d.xmat[link7].reshape(3, 3) @ np.diag([-1.0, -1.0, 1.0])     # pi about z
    origin = d.xpos[link7] + d.xmat[link7].reshape(3, 3) @ np.array([0.0, 0.0, 0.124])
    return float(m.body_subtreemass[hand]), (rot.T @ (d.subtree_com[hand] - origin)).tolist()


def _payload(sc, world: SimWorld) -> dict:
    p = sc.tool_payload
    mass, com = (float(p.mass), [float(v) for v in p.com])
    if sc.gravity_comp == "exact":
        mass, com = _true_payload(world)
    elif sc.gravity_comp != "tool_payload":
        raise SystemExit(f"robot.sim.gravity_comp={sc.gravity_comp}: exact | tool_payload")
    return {"name": str(p.name), "mass": mass, "com": com,
            # Flexiv's has zero inertia, MuJoCo needs some; gravity compensation does not use it
            "inertia": [1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0], "tcp_location": [0.0] * 6 + [1.0]}


def open_sim_arm(rc, wc, spec):
    """FlexivController over SimArm."""
    from aioflexiv import FlexivController
    from aioflexiv.mujoco_model import default_mujoco_model_path
    from aioflexiv.robot import MujocoRobotInterface

    class SimArm(MujocoRobotInterface):
        """aioflexiv's MuJoCo interface, its model the arm + tool payload as Flexiv knows it (gravity
        compensation, the flange pose); the motion is the shared world's."""

        def __init__(self, world: SimWorld) -> None:
            super().__init__(mujoco_model_path=default_mujoco_model_path("Rizon4s"), mujoco_viewer=False,
                             mujoco_realtime=False, mujoco_initial_qpos=world.snap.arm_q,
                             mujoco_tool_payload=_payload(rc.sim, world))
            self.world = world

        def start(self) -> None:
            super().start()
            lo, hi = np.radians(np.asarray(rc.sim.arm_limits_deg, float)).T
            self._info.update(serial_num="sim", model_name="Rizon4S", q_min=lo.tolist(), q_max=hi.tolist())

        def stop(self) -> None:
            self.world.brake_arm()
            super().stop()

        def state_minimal(self, timeout_ms: int = 1000) -> dict:
            s = self.world.snap
            tau = np.zeros(7) if self._last_total_torque is None else self._last_total_torque.copy()
            tau_des = np.zeros(7) if self._last_torque is None else self._last_torque.copy()
            seconds = int(s.t)
            return {"timestamp": (seconds, int((s.t - seconds) * 1e9)), "qpos": s.arm_q.copy(),
                    "qvel": s.arm_qd.copy(), "dq": s.arm_qd.copy(), "theta": s.arm_q.copy(),
                    "dtheta": s.arm_qd.copy(), "tau": tau, "tau_des": tau_des, "tau_ext": np.zeros(7),
                    "last_torque": tau_des.copy(), "sim_seq": s.seq}

        def step(self, torque) -> None:
            backend = self._require_started()
            tau = np.asarray(torque, float)
            s = self.world.snap
            total = tau + backend.gravity(s.arm_q) if self.enable_gravity_comp else tau.copy()
            self.world.set_arm_torque(total)
            self._last_torque, self._last_total_torque = tau.copy(), total
            self.world.wait_tick(s.seq)

    world = sim_world(rc, wc, spec)
    return FlexivController(SimArm(world))


# ------------------------------------------------------------------------------------------- the hand
class _Subscription:
    def __init__(self, world: SimWorld, frame) -> None:
        self.world, self.frame, self.last = world, frame, -1

    def recv(self):
        s = self.world.snap
        if s.seq == self.last:
            return None
        self.last = s.seq
        return self.frame(s)

    def close(self) -> None:
        pass


class _Publisher:
    def __init__(self, world: SimWorld) -> None:
        self.world = world

    def send(self, commands) -> None:
        self.world.send_hand(np.array([c.position for c in commands]), np.array([c.velocity for c in commands]),
                             np.array([c.effort for c in commands]))

    def close(self) -> None:
        pass


class _Register:
    def __init__(self, get, set_) -> None:
        self._get, self._set = get, set_

    def get(self):
        return self._get()

    def set(self, value) -> None:
        self._set(value)


class _Value:
    def __init__(self, value) -> None:
        self.value = value

    def get(self):
        return self.value


class SimHand:
    """The wuji_sdk hand device WujiController drives: the parts it uses (aiowuji controller.py,
    transport.py). Telemetry is the world's newest step; commands reach the firmware lag_steps later."""

    def __init__(self, world: SimWorld) -> None:
        from aiowuji.hand import JOINT_NIDS
        self.world, self.nids = world, JOINT_NIDS

    # resources
    def online_joints_count(self):
        return _Value(len(self.nids))

    def joint_states(self):
        def frame(s):
            joints = [SimpleNamespace(nid=n, position=float(q), velocity=float(v), effort=float(e))
                      for n, q, v, e in zip(self.nids, s.hand_q, s.hand_qd, s.hand_effort)]
            return SimpleNamespace(header=SimpleNamespace(seq=s.seq, timestamp_us=int(s.t * 1e6)), joints=joints)
        return SimpleNamespace(subscribe=lambda: _Subscription(self.world, frame))

    def joint_diagnostics(self):
        def frame(s):
            return SimpleNamespace(joints=[
                SimpleNamespace(nid=n, status_word=SimpleNamespace(ext_state=_ENABLED if on else _READY),
                                error_code_current=0) for n, on in zip(self.nids, s.hand_enabled)])
        return SimpleNamespace(subscribe=lambda: _Subscription(self.world, frame))

    def joint_command(self):
        return SimpleNamespace(publish=lambda: _Publisher(self.world))

    def effort_limit(self):
        w = self.world

        def set_(value):
            with w.lock:
                w.hand_effort_limit = np.broadcast_to(np.asarray(value, float), w.hand_effort_limit.shape).copy()
        return _Register(lambda: w.hand_effort_limit.tolist(), set_)

    def mit_params(self):
        w = self.world

        def set_(pairs):
            with w.lock:
                w.hand_kp, w.hand_kd = (np.array(v, float) for v in zip(*pairs))
        return _Register(lambda: [SimpleNamespace(kp=float(p), kd=float(d)) for p, d in zip(w.hand_kp, w.hand_kd)],
                         set_)

    # commands
    def enable(self, joints=None) -> None:
        w = self.world
        with w.lock:
            # as the hand: the firmware target is the measured pose when the motors engage
            q = w.data.qpos[w.hand_q].copy()
            w.hand_pending.clear()
            w.hand_target = (q, np.zeros_like(q), np.zeros_like(q))
            w.hand_enabled[:] = True if joints is None else np.isin(np.arange(len(q)), joints)

    def disable(self) -> None:
        with self.world.lock:
            self.world.hand_enabled[:] = False

    emergency_stop = disable

    def set_constant(self, mode) -> None:      # feed-forward tables: not modelled
        pass

    def set_position_table(self, on) -> None:
        pass


def open_sim_hand(rc, wc, spec, kp, kd, effort, dry_run: bool):
    """WujiController (the real one) over SimHand, in the arm's world."""
    from aiowuji import WujiController
    return WujiController(SimHand(sim_world(rc, wc, spec)), kp=kp, kd=kd, effort_limit=effort, dry_run=dry_run)
