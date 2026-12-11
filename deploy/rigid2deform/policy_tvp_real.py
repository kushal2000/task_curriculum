"""The TinyVP plate-fold student on the real inputs: policy.py's place on the bus (joint_state + point_cloud in,
joint_target + goal_pose out, 60 Hz; 46.5 Hz with TVP_CHIP=usb), the int8 network on the Crazyflie's STM32 (or the chip runtime's host build).

    TVP_BUNDLE=deploy/rigid2deform/policy/tvp/fold_cam_a_mem8 TVP_CHIP=usb \
        .venv_deploy/bin/python deploy/rigid2deform/run_tvp_real.py mode=pc_goal ...

Started by run_tvp_real.py (run.py with this node). Each step:
  1. the newest joint_state and point_cloud (perception/pc_node.py on the robot: FoundationStereo depth of the D415s
     -> the cloth alone, base frame, at most 1024 points; in the sim pc_sim_node.py's cloud of the plates)
  2. tvp_fold_real.CloudImage: the cloud -> the 64 x 48 depth image of training's cam_a crop (z-buffer + splat; the
     perception node sends no dense depth or cloth mask on the bus, so the image is built from the cloud), redone
     only when a new cloud has come
  3. build_proprio (103, the deploy code's own) + the 8 fed-back memory values -> int8 frame -> the chip, through
     tvp_fold_real.FoldStep (a worker thread; the output used is the previous tick's, one tick late)
  4. action_to_targets (the teacher's action filter: arm velocity x dof_speed_scale, hand absolute, moving average
     0.1 / 0.9, joint limits) on the host -> joint_target
Safety as policy.py's run_fold_cloud: stop on a robot safety trip, a stale joint_state or point_cloud
(policy.joint_state_max_age_s, perception.max_age_s), the episode timeout, the sim's fold test; refuse a cloud that
is not the cloth alone (perception.pointcloud.manipuland_only). Added: no chip output for 3 ticks in a row (or none
yet, at an episode's first tick): hold, i.e. send the last targets again; 30 ticks (0.5 s, about 1 s on USB): stop. When this node
stops it stops publishing and robot.py holds its last target. Memory and the chip's frame cache are reset at every
episode start (the multi-episode sim: robot.py's sim_reset between episodes).

Env: TVP_BUNDLE (the bundle dir), TVP_CHIP = usb[:<serial port>] (the Crazyflie) | tcp[:<port>] (chip_server.py: the
host runtime, sim) | float:<student.pth> (the float network in this process, sim only: needs torch and
tvp_fold/src), TVP_SYNC=1 (use this tick's output if it comes within 12 ms, instead of one tick late),
TVP_STEP_S (the loop period with TVP_CHIP=usb, default 0.0215), TVP_SPLAT_M / TVP_FILL_MIN (CloudImage), TVP_LOG (per-step timing, .npz), TVP_COMPARE=1 (sim only: also the
ray-cast image of the plates from sim_state, and how far the cloud image is from it, in TVP_LOG),
TVP_TINYVP (tinyvp src, for tinyvp.hil), TVP_SRC (tvp_fold/src, float only).
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
if os.environ.get("TVP_TINYVP"):
    sys.path.insert(0, os.environ["TVP_TINYVP"])

from deploy.rigid2deform.policy import wait_for_sim_reset  # noqa: E402
from deploy.utils.config import load_config, repo_path  # noqa: E402
from deploy.utils.link import CLOUD_PORT, CLOUD_TOPIC, age, open_publisher, open_subscriber, recv_cloud, recv_latest, send  # noqa: E402
from deploy.utils.observation import build_proprio  # noqa: E402
from deploy.utils.policy_net import action_to_targets, wait_for_inputs, wait_step  # noqa: E402
from deploy.utils.robot_model import load_robot_model  # noqa: E402
from deploy.utils.spec import load_spec  # noqa: E402
from tvp_fold_real import N_ACT, CloudImage, FoldStep, GrayQuantizer, LinkChip, load_bundle  # noqa: E402

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
STOP_MISS = 30
# Crazyflie over USB, measured 2026-12-11 with the fast-runtime firmware (TVP_FOLD_RUNSHEET.md): 10.2 ms on the chip,
# 14.5 ms per reply in this node (99th percentile 15.4), inside the 16.7 ms step. Each request needs the last reply's
# memory values, so a reply slower than a step falls behind for good: with the older firmware (20 ms) set
# TVP_STEP_S=0.0215. Wait past the link's 30 ms timeout, so that a lost reply costs one step and the loop recovers.
USB_STEP_S = 0.0   # 0: the policy's own step, 60 Hz
USB_WAIT_S = 0.010


class FloatChip:
    """The float student in this process (sim only), on the same image and values the chip gets: separates the
    loss of the input path from the loss of int8."""

    def __init__(self, ckpt: str):
        sys.path.insert(0, os.environ.get("TVP_SRC", "/data/pulkitag/users/khain/tvp_fold/src"))
        sys.path.insert(0, os.environ.get("TVP_PYLIB", "/data/pulkitag/users/khain/tvp_fold/pylib"))  # gymnasium
        import torch
        import student as S
        torch.set_num_threads(1)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = S.build(ck["cfg"]).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.S, self.torch, self.hist = S, torch, S.History(1, "cpu")
        self.kind = "float"

    def infer(self, req: dict):
        S, torch = self.S, self.torch
        t0 = time.perf_counter()
        with torch.no_grad():
            stack = self.hist.push(torch.from_numpy(req["img"])[None], torch.tensor([bool(req["reset"])]))
            cmd = self.net.command(S.frames_to_input(stack))
            y = S.mlp(self.net, cmd, torch.from_numpy(req["prop"])[None])[0].numpy()
        return y, (time.perf_counter() - t0) * 1e3


def make_chip(meta: dict):
    spec = os.environ.get("TVP_CHIP", "usb")
    if spec.startswith("float:"):
        return FloatChip(spec.split(":", 1)[1])
    return LinkChip(spec, meta)


def main() -> None:
    cfg = load_config(path=HERE / "config.yaml")
    pub = open_publisher(cfg.bus.policy_port)
    spec = load_spec(repo_path(cfg.spec_path))
    model = load_robot_model(spec)
    meta, _blob = load_bundle(repo_path(os.environ["TVP_BUNDLE"]))
    if abs(float(spec["policy_dt"]) - float(meta["policy_dt"])) > 1e-6:
        raise SystemExit(f"[policy_tvp] spec policy_dt {spec['policy_dt']} != the bundle's {meta['policy_dt']}")
    # TVP_Z_OFFSET_M: added to the cloud's z before the image (real only). The real plates lie on the table while
    # training's (and the deploy sim's) rest ~7 mm above it (contact margin), so the real image is ~8 mm deeper.
    z_offset = float(os.environ.get("TVP_Z_OFFSET_M") or 0.0)
    if z_offset:
        print(f"[policy_tvp] cloud z offset {z_offset * 1e3:+.1f} mm before the image (TVP_Z_OFFSET_M)", flush=True)
    imager = CloudImage(meta, float(os.environ["TVP_SPLAT_M"]) if os.environ.get("TVP_SPLAT_M") else None,
                        int(os.environ["TVP_FILL_MIN"]) if os.environ.get("TVP_FILL_MIN") else None)
    chip = make_chip(meta)
    usb = chip.kind == "usb"
    if usb:  # the USB thread gets the GIL at once, not after Python's 5 ms switch interval
        sys.setswitchinterval(1e-4)
    fs = FoldStep(meta, chip, GrayQuantizer(meta["quant"]), max_miss=3, sync=os.environ.get("TVP_SYNC") == "1",
                  wait_s=USB_WAIT_S if usb else 0.006)

    # the loop's period; the action filter keeps policy_dt's step sizes, so a longer period only slows the arm down
    dt = max(spec["policy_dt"], float(os.environ.get("TVP_STEP_S", USB_STEP_S))) if usb else spec["policy_dt"]
    max_steps = int(round(cfg.run.duration_s / dt))
    timeout_steps = cfg.fold.timeout_steps or spec["episode_length_steps"]
    sim = cfg.robot.arm == "sim"
    max_age = max(0.5, float(cfg.perception.max_age_s)) if sim else float(cfg.perception.max_age_s)
    max_state_age = (max(0.5, float(cfg.policy.joint_state_max_age_s)) if sim
                     else float(cfg.policy.joint_state_max_age_s))
    bus = cfg.bus
    sub_state = open_subscriber(bus.host, bus.joint_state_port, "joint_state")
    sub_cloud = open_subscriber(bus.host, bus[CLOUD_PORT], CLOUD_TOPIC, latest_only=False)
    sim_sheet = sim and cfg.robot.sim.sheet.enabled
    episodes = int(cfg.run.get("episodes") or 1) if sim_sheet else 1

    compare = None
    if os.environ.get("TVP_COMPARE") == "1":          # sim only: the ray-cast image of the plates, as policy_tvp.py
        from deploy.rigid2deform.perception.pc_sim_node import STATE_TOPIC, SheetCloud
        from policy_tvp import Camera, plate_triangles
        cam0 = meta["camera"]
        ray = Camera(cam0["crop"], np.asarray(cam0["pos_base"]) + np.asarray(meta["root_pos_env"]), cam0["rot"], 0.0, 0.0)
        compare = {"sheet": SheetCloud(cfg), "cam": ray, "tri": plate_triangles,
                   "sub": open_subscriber(bus.host, int(cfg.robot.sim.state_port), STATE_TOPIC), "state": None}
    log = {k: [] for k in ("ep", "step", "cloud_n", "new_cloud", "img_ms", "quant_ms", "chip_ms", "trip_ms",
                           "misses", "loop_ms", "hold", "iou", "dz_mm",
                           # per step, for replaying what the network saw and said: wall time (as the recording's
                           # joint_target t), the image it was given, the 103 proprio, the memory fed back next
                           # step, the raw chip action (NaN on a hold tick) before action_to_targets
                           "t", "img", "proprio", "mem", "action")}
    settings = {"bundle": os.environ["TVP_BUNDLE"], "blob": meta["blob"], "chip_crc32": meta["chip_crc32"],
                "chip": chip.kind, "sync": fs.sync, "step_s": dt, "z_offset_m": z_offset, "splat_m": imager.splat_m,
                "fill_min": imager.fill_min, "image_mode": imager.mode, "argv": sys.argv[1:]}
    imgs, clouds = [], []
    print(f"[policy_tvp] {meta['blob']} (chip crc {meta['chip_crc32']}, {meta['macs']} MACs), chip {chip.kind}, "
          f"{'sync' if fs.sync else 'one tick late'}, image from the cloud (splat {imager.splat_m * 1e3:.1f} mm, "
          f"fill {imager.fill_min}), {episodes} episode(s)", flush=True)

    def play(ep: int, joints: dict, cloud: dict):
        if not cloud.get("manipuland_only", False):
            raise SystemExit(f"[policy_tvp] {CLOUD_TOPIC} is not the cloth alone (perception.pointcloud."
                             "manipuland_only=true): the robot's points would enter the image")
        fs.reset()
        prev = joints["q"].copy()
        stop, step, seq, img = "duration", 0, None, None
        t_next = time.perf_counter()
        while step < max_steps:
            t_loop = time.perf_counter()
            joints = recv_latest(sub_state) or joints
            cloud = recv_cloud(sub_cloud, newest=True) or cloud
            if age(joints) > max_state_age:
                stop = f"joint_state {1000 * age(joints):.0f} ms old"
                break
            if age(cloud) > max_age:
                stop = f"{CLOUD_TOPIC} {1000 * age(cloud):.0f} ms old"
                break
            if joints.get("tripped"):
                stop = f"robot safety trip: {joints['tripped']}"
                break
            if step >= timeout_steps:
                stop = "episode timeout"
                break
            if cloud.get("sim_folded"):
                stop = (f"folded: the sim sheet's corners {100 * cloud['sim_fold_error']:.1f} cm from "
                        f"their targets, footprint {cloud['sim_footprint']:.2f}")
                break
            if fs.misses >= STOP_MISS:
                stop = f"chip: no output for {fs.misses} ticks"
                break
            new = cloud["seq"] != seq
            t0 = time.perf_counter()
            if new:
                xyz = np.asarray(cloud["xyz"])
                if z_offset:
                    xyz = xyz + np.array([0.0, 0.0, z_offset], dtype=xyz.dtype)
                img, seq = imager(xyz), cloud["seq"]
            img_ms = (time.perf_counter() - t0) * 1e3
            proprio = build_proprio(spec, model, joints["q"], joints["dq"], prev)
            a, info = fs.step(img, proprio)
            if a is None:                                  # no chip output yet / 3 ticks missed: hold
                targets = prev
            else:
                targets = action_to_targets(spec, prev, a.astype(np.float64))
            prev = targets
            now = time.time()
            send(pub, "joint_target", {"seq": step, "t": now, "targets": targets})
            send(pub, "goal_pose", {
                "seq": step, "t": now, "goal_index": 0, "pos": np.zeros(3), "quat_wxyz": IDENTITY,
                "status": (f"tvp student ({chip.kind}) · cloud {len(cloud['xyz'])} points, {1000 * age(cloud):.0f} ms old"
                           f" · chip {info['trip_ms']:.1f} ms" + (" · **HOLD** (chip)" if a is None and step else "")
                           + (f" · sim sheet: corners {100 * cloud['sim_fold_error']:.1f} cm off"
                              if "sim_fold_error" in cloud else ""))})
            iou = dz = np.nan
            if compare is not None and new:
                compare["state"] = recv_latest(compare["sub"]) or compare["state"]
                if compare["state"] is not None:
                    sh = compare["sheet"]
                    sh.set_state(np.asarray(compare["state"]["qpos"], float))
                    ref = compare["cam"].image(compare["tri"](sh))
                    a_hit, b_hit = img > 0, ref > 0
                    iou = (a_hit & b_hit).sum() / max(1, (a_hit | b_hit).sum())
                    both = a_hit & b_hit
                    span = (meta["camera"]["crop"]["z_far"] - meta["camera"]["crop"]["z_near"]) / 255.0
                    dz = float(np.abs(img[both].astype(float) - ref[both]).mean() * span * 1e3) if both.any() else np.nan
                    if step % 30 == 0 and len(imgs) < 300:
                        imgs.append(np.stack([img, ref]))
                        if os.environ.get("TVP_CLOUDS"):
                            clouds.append(np.asarray(cloud["xyz"], np.float32))
            for k, v in (("ep", ep), ("step", step), ("cloud_n", len(cloud["xyz"])), ("new_cloud", new),
                         ("img_ms", img_ms), ("quant_ms", info["quant_ms"]), ("chip_ms", info["chip_ms"]),
                         ("trip_ms", info["trip_ms"]), ("misses", info["misses"]),
                         ("loop_ms", (time.perf_counter() - t_loop) * 1e3), ("hold", a is None), ("iou", iou),
                         ("dz_mm", dz), ("t", now), ("img", img.copy()),
                         ("proprio", np.asarray(proprio, np.float32)), ("mem", fs.m.copy()),
                         ("action", np.full(N_ACT, np.nan, np.float32) if a is None else np.asarray(a, np.float32))):
                log[k].append(v)
            t_next = wait_step(t_next, dt, step)
            step += 1
        return stop, step

    results = []
    try:
        for ep in range(episodes):
            if ep == 0:
                joints, cloud = wait_for_inputs(sub_state, sub_cloud, recv_object=lambda s: recv_cloud(s, newest=True),
                                                what=CLOUD_TOPIC)
            else:
                joints, cloud = wait_for_sim_reset(sub_state, sub_cloud, pub, ep)
            stop, step = play(ep, joints, cloud)
            results.append((stop, step * dt))
            sel = np.asarray(log["ep"]) == ep
            tr = np.asarray(log["trip_ms"], float)[sel]
            print(f"[policy] episode {ep + 1} of {episodes} stopped ({stop}) after {step * dt:.1f} s; chip round trip "
                  f"{np.nanmedian(tr) if np.isfinite(tr).any() else float('nan'):.2f} ms median, "
                  f"{int(np.asarray(log['hold'])[sel].sum())} hold ticks", flush=True)
            if stop.startswith(("joint_state", CLOUD_TOPIC, "chip")):
                break
    except KeyboardInterrupt:
        print("[policy] stopped (Ctrl-C)", flush=True)
    finally:
        pub.close(linger=0)
        if os.environ.get("TVP_LOG"):
            np.savez_compressed(os.environ["TVP_LOG"], **{k: np.asarray(v) for k, v in log.items()},
                                settings=np.array(json.dumps(settings)),
                                **({"img_vs_ray": np.stack(imgs)} if imgs else {}))
        if clouds:
            np.savez_compressed(os.environ["TVP_CLOUDS"], img_vs_ray=np.stack(imgs), n=np.array([len(c) for c in clouds]),
                                xyz=np.concatenate(clouds))
    folded = [t for why, t in results if why.startswith("folded")]
    print(f"[policy] {len(folded)} of {len(results)} episodes folded"
          + (f", in {np.mean(folded):.1f} s on average" if folded else "") + "; the others: "
          + (", ".join(why.split(":")[0] for why, _ in results if not why.startswith("folded")) or "none"), flush=True)


if __name__ == "__main__":
    main()
