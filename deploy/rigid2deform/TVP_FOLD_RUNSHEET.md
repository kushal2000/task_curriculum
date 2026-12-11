# TinyVP plate fold on the real Flexiv + Wuji rig, int8 on a Crazyflie STM32

The student `fold_cam_a_mem8` (TinyVP-Net, 158,282 B int8 blob, 648,448 MACs) folds a two-half rigid hinged sheet. Object limit: a two-half hinged sheet about 12 cm across the fold (trained on 11.5 to 12.5 cm, box2-mid), placed near the real pose and fold direction (-92 ± 10 deg, ± 3 cm). Plate thickness: 2 to 4 mm tested in sim (the student within a point of its 2 mm rate); thinner than 2 mm drops it 6 to 8 points from missed lifts in PhysX, so avoid it. It was trained on rigid plates only and has never seen cloth; do not run it on cloth or on other sizes.

It runs as `policy_tvp_real.py` in policy.py's place on the bus: `joint_state` and `point_cloud` in, `joint_target` out to robot.py at 60 Hz (this needs the fast-runtime firmware, section 1). The network runs on the Crazyflie's STM32 over USB; the image building, the input quantization, the memory feedback and the teacher's action filter run on the robot PC.

## What runs where

| machine | what |
|---|---|
| robot PC | robot.py (Flexiv + Wuji), the perception node (`perception/main.py`, FoundationStereo on the GPU, foundationstereo env), `run_tvp_real.py` with `policy_tvp_real.py` (`.venv_deploy` + pyserial), the viewer and the recorder |
| Crazyflie 2.1 on the robot PC's USB | `hw/app_policy` firmware, compute profile, with `tvp_fold_m8.tvp` in its blob sector. USB only: no battery, no Crazyradio, no decks |
| any machine with the ARM toolchain (`tvp-g1e2e/hw/env.sh`) | building and flashing the firmware and the blob (the blob stays in flash across power cycles) |

Files on the robot PC, in the task_curriculum checkout (khai/dev 800e17b or later):

- `deploy/rigid2deform/policy_tvp_real.py`, `tvp_fold_real.py`, `run_tvp_real.py` (from `tvp_fold/deploy/`)
- `deploy/rigid2deform/policy/tvp/fold_cam_a_mem8/`: `tvp_fold_m8.tvp`, `tvp_fold_m8.crc`, `meta.json` (camera crop and intrinsics, proprio layout and scales, input quantization, action filter constants, memory size, the bundle's checks)
- a tinyvp checkout (tvp-g1e2e) for `tinyvp.hil`: `TVP_TINYVP=<checkout>/src`; `pip install pyserial` into `.venv_deploy`

## 1. Flash the Crazyflie (once)

On the machine with the toolchain, in the tvp-g1e2e checkout, Crazyflie on USB (udev rule `hw/99-crazyflie.rules`):

    source hw/env.sh
    make -C hw/app_policy flash PROFILE=compute          # or: python -m tinyvp.hil firmware --profile compute
    python -m tinyvp.hil deploy <bundle>/tvp_fold_m8.tvp
    python -m tinyvp.hil info

`info` must say firmware profile compute and the model with crc `74d6d2fc` (the chip header crc; the file's zlib crc32 is `2c9544c6`, both in `tvp_fold_m8.crc`). The compute profile is the one to use: 10.2 ms per inference measured on it (fast-runtime firmware, 2026-12-11; 12.7 ms with the older one); the flight profile is estimated at 17.5 to 23 ms, too slow. The blob needs 11 KB of CCM only, so it loads on either.

The firmware must be the fast-runtime build (laptop: `~/research/robotics/tvp-fast`, image `hw/app_policy/build/compute/cf2.bin`): faster int8 kernels and USB transfers. The one built from `tvp-g1e2e` is too slow for 60 Hz.

If the USB flash fails (on the first Crazyflie the reboot into flash mode failed 3 of 3 times), use a Crazyradio instead: `uv run --no-project --with cflib python hw/cf_flash_radio.py --fw hw/app_policy/build/compute/cf2.bin --blob <bundle>/tvp_fold_m8.tvp` (about 20 s). It writes to whatever Crazyflie answers at radio://0/80/2M, so switch the others off, or give `--uri`. The firmware build needs `hw/app_policy/csrc/go2/policy.c` (from go2-mcu); the image flashed on 2026-12-10 has a stub there, so do not use that Crazyflie on the Go2.

Check the bytes on the robot PC before every session: `sha256sum` is not needed, the node checks the file's crc32 against meta.json at start and the USB chip checks the header crc against the chip (`the chip holds another model ... flash it first`).

## 2. Chip timing

    python -m tinyvp.hil --port /dev/ttyACM0 profile <bundle>/tvp_fold_m8.tvp --n 200

Gives the per-inference time on the chip (and per op; appended to `experiments/hil/latency.jsonl`): 10.2 ms expected. USB adds about 4 ms (the 3,184 B frame), so a reply takes 14 to 16 ms, inside the 16.7 ms step, and the node runs at 60 Hz. Each request carries the previous reply's memory values, so a reply slower than a step falls behind for good. If `profile` says more than 11.5 ms mean, the Crazyflie has the older firmware: flash the fast one, or set `TVP_STEP_S=0.0215` (46.5 Hz).

## 3. Dry run with the real chip in the MuJoCo deploy sim (robot PC, no robot)

The same node and chip, the sim world in place of the robot and the cameras:

    TVP_BUNDLE=deploy/rigid2deform/policy/tvp/fold_cam_a_mem8 TVP_CHIP=usb TVP_TINYVP=<tinyvp>/src TVP_LOG=/tmp/tvp_hil.npz \
    .venv_deploy/bin/python deploy/rigid2deform/perception/main.py perception.source=sim mode=pc_goal robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true robot.sim.sheet.kind=plates &
    TVP_BUNDLE=... TVP_CHIP=usb TVP_TINYVP=... .venv_deploy/bin/python deploy/rigid2deform/run_tvp_real.py perception.source=sim mode=pc_goal robot.arm=sim robot.hand=sim robot.sim.sheet.enabled=true robot.sim.sheet.kind=plates run.episodes=5

Expect most episodes to end with `folded`, and in the policy's log a chip round trip of about 14.5 ms, 1 hold tick per episode (the first) and no `ms late` lines. Laptop, 2026-12-11, 2 mm plates at the real pose: 20 of 20 folded, 3.8 s on average, 1 missed tick of 4,610 (46.5 Hz on 2026-12-10: 20 of 20, 3.4 s). `/tmp/tvp_hil.npz` has the per-step timing (`trip_ms`, `chip_ms`, `img_ms`, `misses`).

## 4. The object and where it goes

The rigid hinged plates (two plates taped along one edge, the ones of the 2026-12-08 runs: 11.3 x 12.6 cm; the student was trained on 11.5 to 12.5 cm across the fold), not cloth. Flat on the foam pad, the fold line's centre at base (0.015, -0.514), the moving plate away from the robot (fold direction yaw -92 deg), within ± 3 cm and ± 10 deg of that. No other object in the cameras' box: the perception keeps the largest cluster, and the student's image is the cloud as seen from training's cam_a pose.

## 5. Start order (robot PC)

1. Crazyflie plugged in, `python -m tinyvp.hil info` shows the model (step 1).
2. Robot at home (`run.py robot.mode=home` if not).
3. Perception, in the foundationstereo env: `~/miniconda3/envs/foundationstereo/bin/python deploy/rigid2deform/perception/main.py mode=pc_goal`. Its window: plates flat, SPACE, click the moving plate, SPACE. (The student does not use the goal, but the node sends nothing before it is accepted.) `perception.pointcloud.manipuland_only` must stay true (the default): the node refuses a cloud with the robot in it.
4. The policy and the robot nodes:

       TVP_BUNDLE=deploy/rigid2deform/policy/tvp/fold_cam_a_mem8 TVP_CHIP=usb TVP_TINYVP=<tinyvp>/src TVP_LOG=runs/tvp_fold_try1.npz \
       .venv_deploy/bin/python deploy/rigid2deform/run_tvp_real.py mode=pc_goal record.name=tvp_fold_try1

   run.py's hardware confirmation comes first; the policy waits for robot.py's ready joint_state and the first point_cloud. Its first line names the blob, its chip crc and `one tick late`.
5. Watch the viewer's status line: `chip <ms>`, `**HOLD** (chip)` when the chip misses.

## 6. Stop and fallback

- Stop: Ctrl-C in the run terminal stops the policy and robot.py (the robot holds, then the hand goes limp), the recorder and the viewer. The Flexiv e-stop stays in reach of the operator for the whole run.
- The episode ends by itself at `fold.timeout_steps` (3600 steps = 60 s at 60 Hz; there is no fold test on the real rig, so stop it yourself once folded), on a robot safety trip (workspace), on a stale joint_state (> `policy.joint_state_max_age_s`, 50 ms) or point_cloud (> `perception.max_age_s`, 200 ms). Then robot.py holds the last target.
- Chip: no output for 3 ticks in a row, the node sends the last targets again (hold) until the chip answers; no output for 30 ticks (about 1 s), it stops. Unplugging the Crazyflie does the same. Before the first output of an episode it holds too.
- Fallback network: the teacher (`stage4_sixfamilies`) on the same perception, `run.py` instead of `run_tvp_real.py`: `.venv_deploy/bin/python deploy/rigid2deform/run.py mode=pc_goal policy.checkpoint=deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth`.

## Sim results behind this

Khai's deploy MuJoCo sim (khai/dev 800e17b, with the calibrated plates and the LSTM-reset fix), plates at the real pose (fold line centre (0.015, -0.514), -92 deg), 20 episodes each, real time, sheet depth noise and dropout 0:

| policy and input path | folded | mean time to fold |
|---|---|---|
| teacher stage4_sixfamilies (policy.py, point cloud) | 20/20 | 2.7 s |
| student float, image ray cast from the sim's plates (policy_tvp.py) | 20/20 | 3.8 s |
| student float, image from pc_sim_node's point_cloud (this node, TVP_CHIP=float) | 20/20 | 3.6 s |
| student int8 on the host runtime over TCP, image from the point_cloud (this node, TVP_CHIP=tcp) | 20/20 | 3.8 s |

(On khai/dev 765f58f, before the calibrated sheets, the ray-cast float student folded 17/20.) The cloud image against the ray-cast image of the same state: IoU 0.91 median, depth difference 2.2 mm median. Per step (10 episodes, no comparison running): image from the cloud 0.77 ms median (1.26 ms p99), quantization 0.05 ms, TCP round trip with the host runtime 0.77 ms (runtime 0.55 ms), 1.5 ms in all; 0 missed ticks, 1 hold tick per episode (the first, before any output). With the real chip the round trip is about 14.5 ms (section 2).

int8 against float on the same inputs (make_bundle.py, 64 calibration sequences x 16 steps, memory fed back on each side): action difference 0.020 mean, 0.11 p99. The quantizer here gives the same bytes as tinyvp's on 1024 of 1024 frames, and the host runtime passes the blob's self-check.
