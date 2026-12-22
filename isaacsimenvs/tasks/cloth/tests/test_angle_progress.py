"""``reward.fold_progress: angle`` and ``reward.approach_target: far_edge`` on ``ClothTask``.

Simulator-free: a nominal 7x7 sheet on the task's own geometry, its +x half turned about the crease by
hand; the crease hinges' angle (the backend's readout) is given directly.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from isaacsimenvs.tasks.cloth.mdp.geometry.grid import corner_indices, grid_mesh
from isaacsimenvs.tasks.cloth.mdp.robot import NUM_FINGERTIPS
from isaacsimenvs.tasks.cloth.mdp.state import SheetLayout
from isaacsimenvs.tasks.cloth.mdp.task import ClothTask

N, RES, SIZE, Z = 2, 7, 0.10, 0.40
THUMB = NUM_FINGERTIPS - 1


@pytest.fixture(scope="module")
def cfg():
    from isaacsimenvs.tasks.cloth.config import vbd_cloth_env_cfg

    c = vbd_cloth_env_cfg()
    c.reward.fingertip_distance_from_pad = False
    c.reward.kuka_actions_penalty_scale = c.reward.hand_actions_penalty_scale = 0.0
    return c


def _task(cfg) -> ClothTask:
    verts, _ = grid_mesh(SIZE, RES)
    layout = SheetLayout(
        rest_local=verts, keypoint_idx=corner_indices(RES, "x"), resolution=RES, fold_axis="x",
        size=SIZE, fold_lift=0.0, object_scale=torch.ones(N, 3), xy_scale=torch.ones(N), env_size=torch.full((N,), SIZE),
    )
    robot = SimpleNamespace(fingertip_body_ids=list(range(NUM_FINGERTIPS)), arm_joint_ids=[0], hand_joint_ids=[1])
    return ClothTask(
        cfg, layout, robot, num_envs=N, device="cpu", env_origins=torch.zeros(N, 3), extras={},
        observed_goal_quat=lambda r: torch.zeros(r.shape[0], 4),
    )


def _sheet(deg: float) -> torch.Tensor:
    """The flat sheet with its +x half turned ``deg`` up about the crease (the y axis)."""
    verts, _ = grid_mesh(SIZE, RES)
    p = torch.tensor(verts, dtype=torch.float32)
    a = math.radians(deg)
    x = p[:, 0]
    moved = torch.stack((x * math.cos(a), p[:, 1], x * math.sin(a)), dim=-1)
    p = torch.where((x > 0).unsqueeze(-1), moved, p) + torch.tensor([0.0, 0.0, Z])
    return p.unsqueeze(0).repeat(N, 1, 1)


def _step(task, deg: float, fingertips: torch.Tensor | None = None, crease: bool = True) -> torch.Tensor:
    """One step of dones then reward with the sheet at ``deg``; the fold progress term."""
    points = _sheet(deg)
    body = torch.zeros(N, NUM_FINGERTIPS, 13)
    body[..., 3] = 1.0
    body[..., :3] = torch.tensor([0.0, 0.0, Z + 0.3]) if fingertips is None else fingertips
    state = SimpleNamespace(points_w=points, points_vel_w=torch.zeros_like(points), body_state_w=body,
                            joint_vel=torch.zeros(N, 2))
    view = task.derive(state)
    task.update_goal(view)
    angle = torch.full((N,), math.radians(deg)) if crease else None
    task.compute_dones(state, view, torch.zeros(N, dtype=torch.long), 600, crease_angle=angle)
    task.compute_reward(state, view)
    return task.reward_terms["keypoint_rew"]


def test_defaults_are_the_keypoint_error_and_the_moving_centre(cfg):
    assert cfg.reward.fold_progress == "keypoint_error" and cfg.reward.approach_target == "moving_centre"
    task = _task(cfg)
    assert float(_step(task, 0.0).abs().max()) == 0.0
    # The fold error's first 10 deg are 0.4 % of the fold, its last 10 deg 8.7 %.
    r = SIZE / 2
    first = _step(task, 10.0)
    assert torch.allclose(first, torch.full((N,), 1500.0 * 2 * r * (1 - math.cos(math.radians(5.0)))), rtol=1e-3)
    _step(task, 170.0)
    last = _step(task, 180.0)
    assert float((last / first).min()) > 20.0
    # The crease angle is tracked for the logs in this mode too.
    assert torch.allclose(task.best_crease_angle, torch.full((N,), math.pi))


def test_angle_progress_pays_every_degree_the_same(cfg):
    c = copy.deepcopy(cfg)
    c.reward.fold_progress, c.reward.angle_rew = "angle", 180.0      # 1 per degree
    task = _task(c)
    paid = [float(_step(task, deg)[0]) for deg in (0.0, 10.0, 30.0, 20.0, 90.0, 170.0, 180.0)]
    assert paid == pytest.approx([0.0, 10.0, 20.0, 0.0, 60.0, 80.0, 10.0], abs=1e-3)   # 20: below the best, unpaid
    # A new episode starts from the angle it starts at (a partly folded start pays nothing for it).
    task.reset(torch.arange(N))
    assert float(_step(task, 45.0).abs().max()) == 0.0
    assert float(_step(task, 50.0)[0]) == pytest.approx(5.0, abs=1e-3)


def test_angle_progress_stops_at_the_goal_angle_and_takes_the_finger_weights(cfg):
    c = copy.deepcopy(cfg)
    c.reward.fold_progress, c.reward.angle_rew = "angle", 180.0
    c.cloth.goal_angle_deg = [160.0, 160.0]
    c.multi_finger.progress_weights = [0.0, 1.0]
    c.termination.max_finger_penetration = 0.005
    task = _task(c)
    task.draw_goal_angle(torch.arange(N), None)
    force = torch.zeros(N, NUM_FINGERTIPS, 2)
    force[0, 0, 0] = 1.0                                             # env 0: one finger on the moving half

    def step(deg):
        points = _sheet(deg)
        body = torch.zeros(N, NUM_FINGERTIPS, 13)
        body[..., 3] = 1.0
        state = SimpleNamespace(points_w=points, points_vel_w=torch.zeros_like(points), body_state_w=body,
                                joint_vel=torch.zeros(N, 2))
        view = task.derive(state)
        task.update_goal(view)
        task.compute_dones(state, view, torch.zeros(N, dtype=torch.long), 600, finger_force=force,
                           crease_angle=torch.full((N,), math.radians(deg)))
        task.compute_reward(state, view)
        return task.reward_terms["keypoint_rew"].tolist()

    assert step(0.0) == [0.0, 0.0]
    assert step(100.0) == pytest.approx([100.0, 0.0], abs=1e-3)      # env 1: no finger, weight 0
    assert step(175.0) == pytest.approx([60.0, 0.0], abs=1e-3)       # paid to the goal angle (160), not past it


def test_angle_progress_needs_the_backend_readout(cfg):
    c = copy.deepcopy(cfg)
    c.reward.fold_progress = "angle"
    with pytest.raises(RuntimeError, match="crease angle"):
        _step(_task(c), 0.0, crease=False)
    for field, value in (("fold_progress", "hinge"), ("approach_target", "edge"), ("angle_rew", -1.0)):
        bad = copy.deepcopy(cfg)
        setattr(bad.reward, field, value)
        with pytest.raises(ValueError, match=field):
            bad.reward.check()


def test_far_edge_approach_target(cfg):
    """``far_edge``: the four fingers are led to the middle of the moving half's far edge and the thumb is
    not paid; ``moving_centre`` leads all five to the moving half's centre."""
    c = copy.deepcopy(cfg)
    c.reward.approach_target = "far_edge"
    far, task = _task(c), _task(cfg)
    r = SIZE / 2
    verts, _ = grid_mesh(SIZE, RES)
    corner_x = torch.tensor(verts)[corner_indices(RES, "x"), 0]
    assert torch.allclose(corner_x[2:], torch.full((2,), r)) and float(corner_x[:2].max()) < r   # crease-near, crease-far
    start = torch.zeros(N, NUM_FINGERTIPS, 3)
    start[..., 0], start[..., 2] = r, Z + 0.10                       # every fingertip 10 cm above the far edge's middle
    tips = start.clone()
    tips[..., 2] = Z                                                 # ... then on it
    scale = float(cfg.reward.distance_delta_rew_scale)
    for t, paid_fingers in ((far, NUM_FINGERTIPS - 1), (task, NUM_FINGERTIPS)):
        _step(t, 0.0, start)
        _step(t, 0.0, tips)
        gain = t.reward_terms["fingertip_delta_rew"][0] / scale      # metres of approach paid, the fingers summed
        if t is far:
            assert float(t.curr_fingertip_distances[0].abs().max()) < 1e-6
            assert float(gain) == pytest.approx(0.10 * paid_fingers, abs=1e-5)   # the thumb unpaid
        else:
            d0 = math.hypot(r - float(corner_x.mean()), 0.10)
            assert float(gain) == pytest.approx((d0 - (r - float(corner_x.mean()))) * paid_fingers, abs=1e-5)
    # The target follows the edge as it is lifted.
    tips[..., 0], tips[..., 2] = r * math.cos(math.radians(60.0)), Z + r * math.sin(math.radians(60.0))
    _step(far, 60.0, tips)
    assert float(far.curr_fingertip_distances[0].abs().max()) < 1e-6


def test_angle_progress_pays_the_start_lift_on_the_crease_angle(cfg):
    """With ``fold_progress: angle`` the start lift reward reads the crease hinges too: 300 over the first
    30 deg, to the envs with a lifting finger."""
    c = copy.deepcopy(cfg)
    c.reward.fold_progress = "angle"
    c.multi_finger.progress_weights = [1.0]
    c.multi_finger.lift_weights = [0.0, 1.0]
    c.termination.max_finger_penetration = 0.005
    task = _task(c)
    force = torch.zeros(N, NUM_FINGERTIPS, 2)
    force[0, 0, 0] = 1.0                                             # env 0: one finger on the moving half,
    height = torch.zeros(N, NUM_FINGERTIPS)                          # at the plate (a lifting finger)

    def step(deg):
        points = _sheet(deg)
        body = torch.zeros(N, NUM_FINGERTIPS, 13)
        body[..., 3] = 1.0
        state = SimpleNamespace(points_w=points, points_vel_w=torch.zeros_like(points), body_state_w=body,
                                joint_vel=torch.zeros(N, 2))
        view = task.derive(state)
        task.update_goal(view)
        task.compute_dones(state, view, torch.zeros(N, dtype=torch.long), 600, finger_force=force,
                           finger_height=height, crease_angle=torch.full((N,), math.radians(deg)))
        task.compute_reward(state, view)
        return task.reward_terms["start_lift_rew"].tolist()

    assert step(0.0) == [0.0, 0.0]
    assert step(3.0) == pytest.approx([30.0, 0.0], abs=1e-3)         # 3 of 30 deg: a tenth of 300
    assert step(60.0) == pytest.approx([270.0, 0.0], abs=1e-3)       # the rest, capped at 30 deg
