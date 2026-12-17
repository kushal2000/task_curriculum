# 2026-12-11: TinyVP fold on the Crazyflie STM32, and the SimToolReal eraser on the real robot and in the MuJoCo deploy sim

Robot PC (the lab workstation), Flexiv Rizon 4s `Rizon4s-063533` + right Wuji Hand 2 `WH2KA01260825022`, two D415s.
Branch `khai/dev` (commits `618e02a2` … this one). Everything needed to redo the day is in git, on CSAIL, or listed
below as a machine setup step.

## Results

| what | result |
|---|---|
| TinyVP plate-fold student (`fold_cam_a_mem8`, int8 on the Crazyflie STM32) on the real arm | folded (`try6`) once the image was matched to training's: cloud +6 mm, splat 8 mm, fill 4. Without: the hand never reached the plates (the image was 8 mm too deep, IoU 0.76 vs the deploy sim) |
| Crazyflie USB round trip | 14.0 ms (chip 10.19 ms) on a CPU-attached AMD xHCI port; 23 ms (too slow for 60 Hz) on the chipset's |
| SimToolReal eraser, `nov8_friction1p5_dr`, real, easy relative goals (lift 10 cm, ±5 cm, …) | all 4 in 5.2 s |
| … medium (lift 12, ±8 cm, 5 cm away, ±15° yaw) | best 5 of 6 in 7.2 s; some runs lose the eraser in the first 2 goals; ±12 cm / 10 cm away tripped arm tracking once (joint5 27° > 25°) |
| … the Nov 9 9-goal rollout sequence, real | lifted to ~1 cm of goal 0 |
| eraser in the MuJoCo deploy sim, closed loop | easy goals 3/3, medium 3/3 (6 goals, 9–18 s); the 9-goal rollout: when the first grasp holds 8–9 goals, but the first grasp holds in only ~4 of 14 runs (friction / contact stiffness sweeps do not change that) |

## Artifacts

In git (`git ls-files`; some force-added past `.gitignore`): the deploy code, specs, the hand fit, the eraser mesh,
the camera extrinsics (`left_camera_nov7`, `right_camera_nov14`, `right_camera_nov30_4pm`), the fold teacher
`policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth`, the TinyVP bundle
`deploy/rigid2deform/policy/tvp/fold_cam_a_mem8/` (sha256 of the `.tvp`: `10013996…`, chip crc `74d6d2fc`), the
Nov 9 goal rollout `docs/results/simtoolreal/lift_nov9_cam/nov8_friction1p5_dr_train/top1/openloop.npz`, and
`pretrained_policy/config.yaml`.

On CSAIL (`/data/pulkitag/users/khain/`):

| path | what | sha256 |
|---|---|---|
| `tvp_fold/ckpt/play/nov8_friction1p5_dr.pth` → `pretrained_policy/` | the eraser policy (Play, 134 obs, 27 actions) | `d996b4a56a70f7d0…` |
| `tvp_fold/ckpt/play/config.yaml` | its rl_games network config (= `pretrained_policy/config.yaml`) | `147717cfdf1d19c0…` |
| `tvp_fold/tinyvp/src` | tinyvp (`tinyvp.hil` for the Crazyflie link): `TVP_TINYVP` | |
| `tvp_fold/deploy/tvp-fast/` | Crazyflie fwC firmware `hw/app_policy/build/compute/cf2.bin` (`56158484…`), `hw/cf_flash_radio.py`, `hw/cf_flash_warm.py`, `hw/99-crazyflie.rules`, the G1 blob `g1_restore/…stepg.tvp` (crc `c0983a7f`) | `SHA256SUMS` there |
| `task_curriculum_tvp2/deploy/rigid2deform/policy/tvp/fold_cam_a_mem8/` | the TinyVP bundle (also in git) | |

The day's recordings (`deploy/simtoolreal/recordings/2026-12-11/`, `deploy/rigid2deform/recordings/2026-12-11/`,
`deploy/rigid2deform/recordings/tvp_logs/`) are on the robot PC only (gitignored); see the copy command at the end.

## Machine setup (beyond `docs/installation/`)

- `.venv_deploy`: `uv pip install --python .venv_deploy/bin/python pyserial` (the Crazyflie link). Keep
  `wuji-sdk` 2026.10.26 (2026.12.7 reports Stall as Info; aiowuji treats it as a fault).
- `third_party/aioflexiv`: `git -C third_party/aioflexiv apply ../patches/aioflexiv_mujoco_safe_inertia.patch`
  (MuJoCo accepts a Flexiv tool payload whose float32 inertia is a few ulps outside A + B >= C).
- udev, so the user can reach the Crazyflie and the Crazyradio (`/etc/udev/rules.d/`):
  ```
  SUBSYSTEM=="usb", ATTRS{idVendor}=="1915", ATTRS{idProduct}=="7777", MODE="0664", GROUP="plugdev"
  SUBSYSTEM=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="5740", MODE="0664", GROUP="plugdev"
  SUBSYSTEM=="tty", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="5740", MODE="0660", GROUP="plugdev"
  ```
- USB ports (this PC: AMD chipset xHCI `1022:43fd` at 12:00 / 14:00, CPU xHCI at 7a:00.3 / 7a:00.4, ASMedia 78:00):
  the Crazyflie on a CPU-attached port (its 3 KB frames: 3.5 ms to write there, 12.4 ms on the chipset's, which
  retries NAKed full-speed bulk OUT a frame later); both D415s on USB 3 (5 Gb/s; a USB-2 port drops frames).
- Network: arm via the USB NIC `enx6c1ff763de38` (NM "Wired connection 1", 192.168.100.10 ↔ arm 192.168.100.1);
  hand via `enx7cc2c63051cd` (NM "Wired connection 2", 192.168.1.5 ↔ hand 192.168.1.111).
- `source deploy/rigid2deform/tvp_run.sh` for `tvp_run`.

## TinyVP fold on the Crazyflie

1. The chip runs the fwC compute firmware (check: `tinyvp.hil` `info` and the same frame twice: 10.2 ms then
   1.87 ms). Put the fold blob on it over the Crazyradio, only if the chip still holds the expected blob (a guard
   read of page 768), e.g. `tvp-fast/hw/cf_flash_warm.py --guard <blob now on the chip> --blob
   deploy/rigid2deform/policy/tvp/fold_cam_a_mem8/tvp_fold_m8.tvp` (`uv run --no-project --with cflib`).
2. Sim dry run with the real chip: `TVP_FOLD_RUNSHEET.md` section 3.
3. Real: perception `deform_perception pc_goal perception.pointcloud.depth=raw` (accept the goal), the ~11.3 cm
   plates within ±3 cm / ±10° of the fold line centre (0.015, −0.514), fold direction −92°
   (`deploy/rigid2deform/checks/place_check.py`, with robot.py in watch mode for the cloud), then `tvp_run tryN`.
4. `deploy/rigid2deform/checks/mcu_video.py <recording>.jsonl <tvp_log>.npz`: the real scene with the chip's input
   and output each step.

The training plates float on PhysX's 7 ± 3 mm rest offset (`isaacsimenvs/tasks/cloth/config/task.yaml`
`contact_margin`, standing in for 16 mm cloth); the real ones lie on the foam. Hence the +6 mm.

**Restore** the Crazyflie's G1 policy for Khai when done: guarded flash of
`tvp-fast/g1_restore/g1e2e32hold3_tvpSgap_r32_d08_stepg.tvp` with `--guard` = the fold blob, then `info` must show
crc `c0983a7f`.

## SimToolReal eraser, real robot

```bash
~/miniconda3/envs/foundationpose/bin/python deploy/simtoolreal/perception.py        # click the 4 corners
.venv_deploy/bin/python deploy/simtoolreal/run.py robot.arm=Rizon4s-063533 robot.hand=WH2KA01260825022 \
  goals.timeout_steps=1200 "goals.relative=[[0,0,0.12],[0.08,0,0.12],[-0.08,0,0.12],[0,-0.05,0.15],[0,0,0.10,15],[0,0,0.10,-15],[0,0,0.02]]" \
  run.on_done=home record.camera=true record.name=eraser_medium_N
```

- `goals.relative`: goals from the eraser's start pose, `[dx, dy, dz]` (m, base frame: x sideways, −y away from the
  robot), orientation kept, or with `yaw` / `roll, pitch, yaw` (deg). `goals.from_rollout=…openloop.npz` for the
  Nov 9 sequence. `goals.success_tolerance=0.015` loosens the reach test (training: 0.01).
- `run.on_done=home`: after a normal end the hand lets go where it is, then the arm goes home (straight joint-space
  line, no table avoidance) and holds; not after a safety trip.
- The eraser lies on the foam pad, 5 cm above training's table (0.28): the policy copes (it was trained without the
  foam).

## SimToolReal eraser, MuJoCo deploy sim (closed loop)

```bash
.venv_deploy/bin/python deploy/simtoolreal/perception.py perception.source=sim
.venv_deploy/bin/python deploy/simtoolreal/run.py robot.arm=sim robot.hand=sim "goals.relative=[[0,0,0.10],[0.05,0,0.10],[-0.05,0,0.10],[0,0,0.15]]"
```

Viewer `http://localhost:8091`, panel **Sim eraser**: Reset scene (robot home, eraser at the start or the sliders'
pose; the policy starts over: LSTM cleared, goal 0), move the eraser only, friction / mass. In the sim the run does
not end with an episode; it waits for Reset scene (Ctrl-C ends it).

The world (`deploy/simtoolreal/config.yaml` `robot.sim`): the fold sim's hand fit (2026-12-08) and controllers; the
real table (top 0.291) with the foam pad measured from both D415s: 57 × 39 cm at (0.018, −0.512), top 0.327, 3.6 cm,
foam solref 0.008 (fingers sink 0.9 mm median, 2.3 mm p95); the eraser a free 70 g box of the DexToolBench mesh's
bounds (training: object / table friction 0.5, fingertips 1.5).

## Open

- The sim's first grasp on the eraser holds in ~30% of runs where the real one held: the sim hand pushes the eraser
  at ~0.8 s where the real hand pinches it; friction, contact stiffness, foam depth and shape are ruled out.
- The SimToolReal teacher's training recipe (object set, DR) is not recorded here; the TinyVP distillation on CSAIL
  needs it.
- Copy the day's recordings to CSAIL (from the robot PC, with a `khain` login):
  `rsync -a deploy/simtoolreal/recordings/2026-12-11 deploy/rigid2deform/recordings/2026-12-11 deploy/rigid2deform/recordings/tvp_logs khain@slurm-login.csail.mit.edu:/data/pulkitag/users/khain/task_curriculum_artifacts/2026-12-11/`

## 2026-12-16: the TinyVP eraser student on the real robot (CPU), and homing

- **Student**: `deploy/simtoolreal/policy/tvp_student/student_last.pth` (sha256 `a813ebf4…`, from CSAIL
  `tvp_fold/out/dag_r2_ft/`: DAgger round 2 in the MuJoCo deploy sim of the eraser distillation of
  `nov8_friction1p5_dr`), run in float on the robot PC by `deploy/simtoolreal/policy_tvp.py` (from the tinyvp
  session, sha256 `4158a48b…`) through `run_tvp.py`. Task: lift the eraser 10 cm at base (0.12, −0.51), set it down
  at (−0.12, −0.51), open the hand. Its image is ray-cast from FoundationPose's eraser pose (not camera pixels).
  Needs from CSAIL `tvp_fold/`: `src` (`TVP_SRC`), `tinyvp_v2/src` (`TVP_TINYVP`), `pylib` (`TVP_PYLIB`), and for the
  teacher `pylib_rlg` (`TVP_PYLIB_RLG`).
  ```bash
  C=/data/pulkitag/users/khain/tvp_fold
  TVP_POSE=object_pose TVP_CKPT=deploy/simtoolreal/policy/tvp_student/student_last.pth TVP_SRC=$C/src \
  TVP_TINYVP=$C/tinyvp_v2/src TVP_PYLIB=$C/pylib .venv_deploy/bin/python deploy/simtoolreal/run_tvp.py \
    robot.arm=Rizon4s-063533 robot.hand=WH2KA01260825022 policy.checkpoint=pretrained_policy/nov8_friction1p5_dr.pth \
    policy.config=pretrained_policy/config.yaml goals.timeout_steps=1200 record.camera=true record.name=<name>
  ```
  Teacher on the same task: `TVP_CKPT=teacher TVP_STUDENT_FOR_CAM=<student.pth> TVP_PYLIB_RLG=$C/pylib_rlg`; student
  driving with the teacher in shadow: add `TVP_DRIVER=student TVP_TRACE=<file>.npz`.
- **Real results**: teacher 1 of 2 runs placed (3.3 cm from the spot). Student run 1: lifted, then held ~4 cm (mostly
  height) off goal 1 until the timeout. Shadow run 1: the teacher's arm actions drive the palm at the remaining error
  (cosine +0.97), the student's do not (+0.04); student/teacher action gap 0.36 on the approach and ~0.8 once lifted
  (MuJoCo: 0.20–0.23). Shadow run 2: the student did both goals in 5.2 s. Its most out-of-training inputs:
  `r_middle_finger_mcp_abd` (pos and prev target, ~2.7 sd), palm rot x, index fingertip x, index abduction.
  Traces `trace_shadow{1,2}.npz` (recordings/2026-12-16; copied to CSAIL `tvp_fold/out/real/`).
- **Homing** (`deploy/simtoolreal/config.yaml` `run:`, real robot only): `home_at_start: true` (policy / openloop go
  home first instead of refusing away from it), `on_done: home` (after a normal end the hand lets go, the arm goes
  home; `policy_tvp.py` sends `policy_done` too), `on_interrupt: home` (Ctrl-C: the hand lets go where it is, the arm
  goes home, then stop; run.py waits up to 30 s). Not after a safety trip. `go_home` skips the arm when it is already
  within 0.2° (ruckig rejects a zero-length move).
- **Two-camera FoundationPose** (`deploy/nodes/perception.py`, `perception.extrinsics_second`, on by default in the
  SimToolReal config with `right_camera_nov14.json`): FoundationPose on both D415s (one box click per camera), the
  base-frame poses fused (position mean, rotation mean; disagreement > `fuse_max_mm` 20 / `fuse_max_deg` 20: the
  left camera's alone), the cameras' offset and the fallback count printed every 5 s. At rest: 0.47 mm / 0.50° per
  step and 0.20–0.26 mm std at 44 Hz (one camera: 0.71 mm per step, 60 Hz). `perception.extrinsics_second=null`: one
  camera. Offline replay (tinyvp) showed pose jitter is not what separates the student from the teacher on real states.
- **Zero-shot only**: real runs are evaluation, never training data (decided 2026-12-16). `deploy/simtoolreal/dag_run.sh
  <NN>` runs the student with the teacher in shadow and keeps its per-step data and trace (refuses to overwrite); the
  held-out real traces are on CSAIL `tvp_fold/out/real/` (`trace_shadow{1,2}`, `ep_real_01` / `trace_real_01`:
  both goals in 11.4 s).
- `policy_tvp.py` sends `goal_pose` in the mesh frame (display only: drawn lying flat, centred on the goal).
- **Evaluation protocol** (2026-12-16): the 10 fixed eraser start spots are `deploy/simtoolreal/checks/eval_starts.py`
  (`eval_starts.py NN` with perception running says how to move / turn the eraser onto spot NN). Success stays
  training's strict test (1 cm x keypoint_scale 1.5, 10 steps; Kushal's Nov 9 runs used the same); report also the
  best distance per goal. `policy_tvp.py` (sha256 `9539f224…`) adds `TVP_REPLAY` (open-loop replay of a trace's
  targets, refused unless `robot.arm=sim`).
- **Sim first**: no more real runs until a checkpoint passes a MuJoCo deploy-sim gate (proposed: >= 60 fixed starts
  with realistic perception noise and lag, both goals >= 85-90 %, placed >= 70 %, no trips, held-out real replay gap
  no worse), the teacher first. MuJoCo, 60 starts: teacher both goals 62 % / placed 28 %, student 48 % / 27 %.
  tinyvp's open-loop check: the sim hand matches the real one in free space (arm 0.13–0.19°, hand 0.8–1.1° rms); the
  differences start at contact.
- **The real eraser weighs 11 g** (measured 2026-12-16) and has low friction (not measured). Isaac Play training gives
  eraser cuboids `handle_density` 400 kg/m^3 (`generate_objects.py`), about 70 g at this size, with no mass DR
  (`set_masses` fails in this Isaac Lab) and no friction DR in nov8 (object 0.5, fingertip 1.5); the MuJoCo deploy
  sim uses 70 g and 0.8 (`robot.sim.object.mass=0.011` for the real one). So the teacher never saw an object this
  light; that may explain the sim teacher's in-hand rotations and the real placements sliding 6–9 cm on release.
  Next (tinyvp): MuJoCo teacher eval at 11 g / friction ~0.4, the Isaac eraser's density set to ~63 kg/m^3 (or a
  spread) for the teacher fine-tune, contact DR around the real values (mass 8–20 g, friction 0.2–0.6).
- `tinyvp`'s release fix (`TVP_RELEASE=lift`, policy_tvp.py sha256 `a926d4c7…`, on CSAIL only until a checkpoint
  passes the gate): lower 8 mm, open over 1 s with the arm holding, lift 7 cm straight up, settle, score, home.
