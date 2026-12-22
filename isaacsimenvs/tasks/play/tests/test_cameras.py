"""The camera model of obs.mode=pointcloud: visibility (torch and Warp agree), occlusion, the crop
box, the noise-free cloud lying on the tool, and the cloud's delay."""

from __future__ import annotations

import pytest
import torch

from isaacsimenvs.tasks.play.perception.cameras import Cameras
from isaacsimenvs.tasks.play.perception.object_surface import (
    EnvShapes,
    ShapeBank,
    matrix_from_quat,
)
from isaacsimenvs.tasks.play.robots import ROBOT_ROOT_POS, ROBOTS, get_robot_spec

from .conftest import DEVICE, pc_cfg, random_quat

N, K = 128, 768
NO_POSE_ERROR = dict(calib_shift_m=0.0, calib_rot_deg=0.0)


def make_cameras(cfg, robot: str = "flexiv_right_wuji", n: int = N) -> Cameras:
    spec = get_robot_spec(robot)
    root = torch.tensor(ROBOT_ROOT_POS, device=DEVICE)
    cam_pos = torch.tensor([spec.cameras[c][0] for c in cfg.cameras], device=DEVICE) + root
    cam_rot = torch.tensor([spec.cameras[c][1] for c in cfg.cameras], device=DEVICE).view(2, 3, 3)
    # One robot "surface point", far away: these tests leave the robot out.
    return Cameras(cfg, n, cam_pos, cam_rot, torch.tensor(cfg.crop_min, device=DEVICE) + root,
                   torch.tensor(cfg.crop_max, device=DEVICE) + root, [0], [[0.0, 0.0, 0.0]], [1.0], DEVICE)


@pytest.fixture(scope="module")
def scene(tool_urdfs):
    """N envs, each a tool near the spawn point (env (0, 0.29), 7 cm above the pad)."""
    g = torch.Generator().manual_seed(0)
    shapes = EnvShapes(ShapeBank(tool_urdfs, DEVICE), torch.arange(N, device=DEVICE) % len(tool_urdfs))
    pos = (torch.tensor([0.0, 0.29, 0.40]) + (torch.rand(N, 3, generator=g) - 0.5) * torch.tensor([0.2, 0.2, 0.05])).to(DEVICE)
    quat = random_quat(N, g).to(DEVICE)
    pts = shapes.points_w(pos, quat, "pool", K)
    area = (shapes.area / K).view(N, 1).expand(-1, K)
    far_body = (torch.zeros(N, 1, 3, device=DEVICE) + 50.0, torch.tensor([1.0, 0, 0, 0], device=DEVICE).expand(N, 1, 4))
    return shapes, pos, quat, pts, area, far_body


def test_both_robots_have_the_configured_cameras():
    for robot in ROBOTS:
        spec = get_robot_spec(robot)
        for name in pc_cfg().cameras:
            pos, rot = spec.cameras[name]
            r = torch.tensor(rot).view(3, 3)
            assert torch.allclose(r @ r.T, torch.eye(3), atol=1e-4) and abs(torch.linalg.det(r) - 1) < 1e-4
            assert pos[2] > 0.5                                   # above the table


def test_both_cameras_see_the_spawn_area(scene):
    _, _, _, pts, _, _ = scene
    cams = make_cameras(pc_cfg())
    vis = cams.visible(pts, cams.cams, cams.rots)
    seen = vis.float().mean(dim=2)                              # (N, 2)
    # Every tool is in both views. A camera sees a fair share of it unless a long tool points end-on
    # at it (8-20% then), and then the other camera sees it side-on. (A tool thinner than depth_tol
    # shows nearly all of it: its far side passes the test. Hiding is test_an_occluder_hides_the_tool.)
    assert (seen > 0.05).all() and (seen.max(dim=1).values > 0.3).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp kernels run on the GPU")
def test_warp_matches_torch(scene):
    from isaacsimenvs.tasks.play.perception.visibility_warp import visible_warp

    _, _, _, pts, _, _ = scene
    cfg = pc_cfg()
    cams = make_cameras(cfg)
    vt = cams.visible(pts, cams.cams, cams.rots)
    vw = visible_warp(pts, cams.cams, cams.rots, cams.f, cams.w, cams.h, cfg.min_depth, cfg.depth_tol)
    assert (vt != vw).float().mean().item() < 1e-3              # float rounding at pixel edges only


def test_an_occluder_hides_the_tool(scene):
    _, pos, _, pts, _, _ = scene
    cams = make_cameras(pc_cfg())
    rot = cams.rots[:, 0]
    mid = 0.5 * (cams.cams[:, 0:1] + pos.unsqueeze(1))          # a sheet halfway to camera A, facing it
    g = torch.linspace(-0.2, 0.2, 60, device=DEVICE)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    sheet = mid + gx.reshape(1, -1, 1) * rot[:, :, 0].unsqueeze(1) + gy.reshape(1, -1, 1) * rot[:, :, 1].unsqueeze(1)
    vis = cams.visible(torch.cat((pts, sheet), dim=1), cams.cams, cams.rots)[:, :, :K]
    assert vis[:, 0].float().mean().item() < 0.01               # camera A sees nothing of the tool
    assert vis[:, 1].float().mean().item() > 0.2                # camera B still does


def test_clean_cloud_lies_on_the_tool(scene):
    shapes, pos, quat, pts, area, (bp, bq) = scene
    cfg = pc_cfg(**NO_POSE_ERROR, depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0), delay_max=0, use_warp=False)
    cams = make_cameras(cfg)
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    xyz, mask = cams.observe(pts, area, bp, bq)
    assert xyz.shape == (N, cfg.n_points, 3) and mask.float().sum(dim=1).min().item() == cfg.n_points
    local = torch.matmul(xyz - pos.unsqueeze(1), matrix_from_quat(quat))
    assert shapes.sdf(local)[mask].abs().max().item() < 1e-4
    # Gumbel top-k picks distinct candidates (the pool draw itself may repeat a point now and then)
    assert min(torch.unique(xyz[i], dim=0).shape[0] for i in range(16)) >= 0.85 * cfg.n_points


def test_crop_box_drops_points_outside(scene):
    _, _, _, pts, area, (bp, bq) = scene
    # A box whose upper face cuts through the tools: nothing above it comes through.
    cfg = pc_cfg(**NO_POSE_ERROR, crop_max=(0.5, -0.2, 0.40), depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0),
                        delay_max=0, use_warp=False)
    cams = make_cameras(cfg)
    xyz, mask = cams.observe(pts, area, bp, bq)
    assert (xyz[mask][:, 2] <= 0.40 + 1e-6).all()


def test_depth_noise_and_drops(scene):
    shapes, pos, quat, pts, area, (bp, bq) = scene
    cfg = pc_cfg(**NO_POSE_ERROR, depth_noise_std_range=(0.004, 0.004), drop_prob_range=(0.9, 0.9), delay_max=0, use_warp=False)
    cams = make_cameras(cfg)
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    xyz, mask = cams.observe(pts, area, bp, bq)
    local = torch.matmul(xyz - pos.unsqueeze(1), matrix_from_quat(quat))
    err = shapes.sdf(local)[mask].abs()
    assert 0.001 < err.mean().item() < 0.004                    # noise along the ray
    assert mask.float().mean().item() < 1.0                     # 90% dropped: some envs run short of points


def test_delay_returns_an_older_cloud(scene):
    _, _, _, pts, area, (bp, bq) = scene
    cfg = pc_cfg(**NO_POSE_ERROR, depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0), delay_max=3, use_warp=False)
    cams = make_cameras(cfg)
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    cams.lag[:] = 2
    first, _ = cams.observe(pts, area, bp, bq)                  # episode start: history filled with it
    shifted = pts + torch.tensor([0.0, 0.0, 0.01], device=DEVICE)
    second, _ = cams.observe(shifted, area, bp, bq)
    third, _ = cams.observe(shifted, area, bp, bq)
    fourth, _ = cams.observe(shifted, area, bp, bq)
    z = lambda x: x[..., 2].mean().item()
    assert abs(z(second) - z(first)) < 2e-3 and abs(z(third) - z(first)) < 2e-3   # still the first frame
    assert abs(z(fourth) - z(first) - 0.01) < 2e-3                                # two steps later


def test_snapshot_draw_knows_which_bit_of_the_tool_each_point_is(scene):
    """``snapshot_points``: each observe draws seen tool points, undelayed, each with its position in
    the tool's frame (that bit of the tool at the goal pose is the point's target)."""
    shapes, pos, quat, _, area, (bp, bq) = scene
    cfg = pc_cfg(**NO_POSE_ERROR, depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0), delay_max=3, use_warp=False)
    cams = make_cameras(cfg)
    cams.snapshot_points, cams.snapshot_min_points = 64, 16
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    cams.lag[:] = 2
    local0 = shapes.pool_local(K)
    moved = pos + torch.tensor([0.0, 0.0, 0.01], device=DEVICE)
    for p in (pos, moved):                                      # the draw is this frame's, not the delayed one
        cams.observe(shapes.to_world(local0, p, quat), area, bp, bq, tool_local=local0)
        ok = cams.draw_enough
        assert ok.float().mean().item() > 0.9
        assert (shapes.to_world(cams.draw_local, p, quat) - cams.draw_xyz)[ok].abs().max().item() < 1e-5


def test_camera_pose_error_turns_about_the_camera(scene):
    """With a pose error, each seen point is its true position as its own camera reports it
    (``reported``), and the error turns about the camera: 2 deg moves a point ~0.8 m away by cm."""
    shapes, pos, quat, _, area, (bp, bq) = scene
    cfg = pc_cfg(depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0), delay_max=2, use_warp=False,
                 calib_shift_m=0.0, calib_rot_deg=2.0)
    cams = make_cameras(cfg)
    cams.snapshot_points, cams.snapshot_min_points = 64, 16
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    local = shapes.pool_local(K)
    cams.observe(shapes.to_world(local, pos, quat), area, bp, bq, tool_local=local)
    ok = cams.draw_enough
    true = shapes.to_world(cams.draw_local, pos, quat)
    assert (cams.reported(true, cams.draw_cam) - cams.draw_xyz)[ok].abs().max().item() < 1e-5
    shift = (cams.draw_xyz - true)[ok].norm(dim=-1)
    assert shift.max().item() > 0.01                            # about the camera, not about the cloud
    assert set(cams.draw_cam[ok].unique().tolist()) == {False, True}  # both cameras contribute


def test_camera_pose_error_is_bounded_in_total():
    """calib_shift_m / calib_rot_deg bound each camera's error in total (any direction), not per axis."""
    cams = make_cameras(pc_cfg(calib_shift_m=0.01, calib_rot_deg=1.0))
    cams.reset_mask(torch.ones(N, dtype=torch.bool, device=DEVICE))
    tr = cams.calib_r.diagonal(dim1=-2, dim2=-1).sum(-1)
    ang = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
    assert ang.max().item() <= 1.0 + 1e-3 and ang.max().item() > 0.8
    assert torch.allclose(cams.calib_r @ cams.calib_r.transpose(-1, -2), torch.eye(3, device=DEVICE).expand_as(cams.calib_r), atol=1e-5)
    shift = cams.calib_t.norm(dim=-1)
    assert shift.max().item() <= 0.01 + 1e-6 and shift.max().item() > 0.008


@pytest.mark.parametrize("use_warp", [False, pytest.param(True, marks=pytest.mark.skipif(DEVICE == "cpu", reason="Warp: CUDA"))])
@pytest.mark.parametrize("detect", [("tool",), ("tool", "hand"), ("tool", "hand", "arm"), ("hand",)])
def test_detect_keeps_points_of_the_listed_parts(scene, detect, use_warp):
    """``detect``: the cloud keeps points of the tool, the hand and the arm only as listed."""
    shapes, pos, quat, pts, area, _ = scene
    cfg = pc_cfg(**NO_POSE_ERROR, detect=detect, depth_noise_std_range=(0.0, 0.0), drop_prob_range=(0.0, 0.0),
                 delay_max=0, use_warp=use_warp, n_points=K + 2)
    spec = get_robot_spec("flexiv_right_wuji")
    root = torch.tensor(ROBOT_ROOT_POS, device=DEVICE)
    cam_pos = torch.tensor([spec.cameras[c][0] for c in cfg.cameras], device=DEVICE) + root
    cam_rot = torch.tensor([spec.cameras[c][1] for c in cfg.cameras], device=DEVICE).view(2, 3, 3)
    # two robot samples beside the tools, one on the hand and one on the arm
    cams = Cameras(cfg, N, cam_pos, cam_rot, torch.tensor(cfg.crop_min, device=DEVICE) + root,
                   torch.tensor(cfg.crop_max, device=DEVICE) + root, [0, 1], [[0.0, 0.0, 0.0]] * 2, [1.0, 1.0], DEVICE,
                   pool_hand=[True, False])
    body_pos = torch.tensor([[0.25, 0.25, 0.45], [-0.25, 0.25, 0.45]], device=DEVICE).expand(N, 2, 3)
    body_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).expand(N, 2, 4)
    xyz, mask = cams.observe(pts, area, body_pos, body_quat)
    tool = cams.last_is_tool
    assert tool.any().item() == ("tool" in detect)
    robot = mask & ~tool
    near = lambda b: (xyz - body_pos[:, b:b + 1]).norm(dim=-1) < 1e-4    # noqa: E731
    assert (robot & near(0)).any().item() == ("hand" in detect)
    assert (robot & near(1)).any().item() == ("arm" in detect)


def test_delay_line_matches_rewriting_the_history():
    """DelayLine reads, flushes included, equal those of a buffer whose history is set to the value at a flush."""
    from isaacsimenvs.tasks.play.perception.delay import DelayLine

    g = torch.Generator().manual_seed(0)
    n, size = 64, 4
    line = DelayLine(n, size - 1, 2, "cpu")
    hist = torch.zeros(size, n, 2)
    for _ in range(40):
        v = torch.randn(n, 2, generator=g)
        flush = torch.rand(n, generator=g) < 0.15
        lag = torch.randint(0, size, (n,), generator=g)
        hist = torch.cat((v.unsqueeze(0), hist[:-1]))
        hist = torch.where(flush.view(1, n, 1), v.unsqueeze(0), hist)
        assert line.push_and_read(v, flush, lag).equal(hist[lag, torch.arange(n)])
