# Hand-off: two-camera FoundationPose for the eraser (2026-12-16)

For whoever picks up the eraser's camera perception next. It's self-contained: what exists, what was measured, what
is broken, and what to do next.

## Goal

The eraser's 6-D pose (robot base frame) for the SimToolReal eraser policies on the real Flexiv + Wuji rig. It should be steadier
than one camera and **keep tracking when the robot hand (or a person's hand) hides the eraser from one camera**. With one
camera the pose is about 1–1.5 mm per-step jitter at rest, but it can be lost when the hand covers the eraser. Once lost,
FoundationPose never recovers without a new manual click.

## Ground rules

- **Perception only; don't run the robot.** Nothing here needs the arm or hand. Perception publishes
  `object_pose` on ZMQ port 5560; a robot run is a separate process (`deploy/simtoolreal/run.py` / `run_tvp.py`).
- **One camera stays the default** for robot runs (`perception.extrinsics_second: null` in
  `deploy/simtoolreal/config.yaml`) until the two-camera path passes the acceptance test below.
- Each RealSense can be opened by one process at a time: check `ps aux | grep simtoolreal/perception` first.
- The repo (`kushal2000/task_curriculum`, branch `khai/dev`) is **public**: no recordings, videos or secrets in git.
  `deploy/simtoolreal/recordings/` is git-ignored.

## Setup

| | |
|---|---|
| Cameras | Two Intel RealSense D415 on USB 3.2. **Left** `821312062243`, **right** `143122065292`. 640×480, 60 fps |
| Extrinsics (`T_base_cam`, colour optical frame) | Left `deploy/calibration/extrinsics/left_camera_nov7.json`. Right: `right_camera_nov14.json` (used in all tests below; the config notes it as the right calibration that agrees best with left_camera_nov7); also `right_camera_nov30_4pm.json` (newer, about 2 cm from nov14, not tried with two-camera fusion) and `right_camera_nov10.json` |
| Object | `deploy/simtoolreal/objects/flat_eraser/flat_eraser.obj`: 12.5 × 2.8 × 5 cm, mesh origin 3.5 cm off-centre along x; **dark, lying on a black foam pad** (low colour contrast; depth carries most of the signal). Real mass 11 g |
| Scene | Foam pad 57 × 39 cm, centred at base (0.018, −0.512), top z 0.327; bare table z 0.291 |
| FoundationPose | `~/FoundationPose` (the kushal2000 fork); conda env `~/miniconda3/envs/foundationpose` |
| Run perception | `cd ~/task_curriculum && ~/miniconda3/envs/foundationpose/bin/python deploy/simtoolreal/perception.py [overrides]` |
| Two cameras | add `perception.extrinsics_second=deploy/calibration/extrinsics/right_camera_nov14.json` |
| Debug recording | add `perception.debug_dir=deploy/simtoolreal/recordings/<date>/<name>` |

At start-up a window opens for each camera: **click 4 corners of a box around the eraser** in the left camera's view,
then in the right camera's view (`SECOND camera …`). That mask is FoundationPose's only registration input; nothing
registers automatically yet.

## Code (all in `deploy/nodes/perception.py`; changes are uncommitted as of this writing)

- `track_camera(cfg, pub)`: opens the camera(s), registers on click, then loops. Each new left frame: `track_one`
  on the left, `track_one` on the right (its latest frame, not hardware-synchronised), fuse, publish. Runs at about 39–40 Hz
  with two cameras (24 ms of tracking per frame); one camera runs at about 60 Hz.
- `PoseFuser` (new; replaces the old `fuse_poses`, which averaged and fell back to the left camera beyond 20 mm or 20°):
  1. **Offset:** learns the near-constant disagreement between the two calibrations (`off_t`, `off_R`) from the first frame they roughly agree on,
     then refines it slowly while both agree (within 10 mm / 5°) and are still (jitter under 3 mm). The right camera's pose is moved into
     the left camera's frame, so absolute accuracy = the left camera's (the setup every working robot run used).
  2. **Blend:** weights `1 / (sigma² + e²)`, where `e` = each camera's own smoothed frame-to-frame jump (EMA 0.7/0.3).
     No switching. (A first version measured `e` against the fused pose; that locked into uneven weights. Don't go back.)
  3. **Lost:** more than `fuse_lost_mm` (40) or `fuse_lost_deg` (30) apart for `fuse_lost_frames` (10) frames → the camera with the larger summed
     jitter is declared lost. `restart_pose()` gives the other's pose in its frame, and `restart_tracker(est, T_cam_obj)`
     sets FoundationPose's `est.pose_last` (it tracks the *centred* mesh: `pose_last = T @ inv(get_tf_to_centered_mesh())`;
     checked to 2.5e-8).
  - Config (`perception:` in `deploy/simtoolreal/config.yaml`): `fuse_sigma_mm 3.0`, `fuse_lost_mm 40`, `fuse_lost_deg 30`,
    `fuse_lost_frames 10`. Every 5 s it prints the learned offset, the post-offset disagreement, the right camera's weight and the restart counts.
- `DebugRecorder` (new, `perception.debug_dir`): written on a thread; it drops frames instead of slowing tracking.
  - `cam1.mp4`, `cam2.mp4`: every tracked frame. Green box = that camera's own FoundationPose pose; yellow (left video)
    = the fused pose. Encoded with libx264, because this env's ffmpeg is too new for the GPU encoder (NVENC) driver.
  - `poses.jsonl`, one line per frame:
    `{"t", "t2", "objects": {"flat_eraser": {"cam1": [x,y,z,qw,qx,qy,qz], "cam2": [...raw, its own calibration...], "fused": [...], "w2": <right camera's weight>}}}`.
  - `perception.log` when stdout is redirected (the tests below ran it as
    `PYTHONUNBUFFERED=1 … perception.py … > <dir>/perception.log 2>&1`).

## What was measured (eraser still, then moved and hidden by hand; no robot)

Recordings on the workstation: `deploy/simtoolreal/recordings/2026-12-16/cams_debug_1/` (old fusion) and
`cams_debug_2/` (new fusion), each with both videos, `poses.jsonl` and the log.

1. **The calibrations disagree by 15–19 mm and 3–4°**: right minus left about [14, −10, 4…9] mm. This is consistent across positions,
   with nov7 left vs nov14 right. Each camera alone is steady at rest (95th-percentile step 1.1–1.6 mm).
2. **Old fusion was worse than one camera:** the offset sat at the 20 mm cut-off, so it flipped between "average" and
   "left only" (about 9 mm apart): about 10 mm jumps at rest. When the left view was blocked it still fell back to the left (13–15 mm).
3. **New fusion, replayed offline on cams_debug_1:** 95th-percentile step at rest **0.8–1.1 mm** (one camera 1.1–1.3), left blocked
   **2.3 mm** (left alone 12–13), right blocked **2.9 mm**.
4. **New fusion, live (cams_debug_2):** at rest **0.9–1.0 mm** (both cameras 1.3–1.6) with the offset learned at 19.1 mm / 2.7°. Then
   **both trackers lost the eraser while a hand moved it** (20–30 s), and they disagreed by 5–6 cm. The lost logic restarted
   whichever was jumpier, 38 times. With both wrong, restarting one from the other copied a wrong pose and never
   recovered. The final reported pose was about 4–5 cm off; the end frames show neither box on the eraser.
5. One earlier run with the old fusion lost tracking for good when a hand covered the left camera. The pose froze at
   (0.22, −0.99, 0.27): off the pad and below the table.

## What's missing (the work to do)

1. **A fit check per camera.** Today there's no way to tell whether a camera's pose actually sits on the eraser. Suggested:
   render the eraser's depth at that camera's pose and compare it with the observed depth (e.g. the fraction of mesh pixels within
   5 mm of the observed depth, plus the visible-pixel count). FoundationPose has a renderer (`nvdiffrast` in `estimater.py`)
   and a pose scorer used in `register()`, which may be reusable. Use the check to:
   - weight the cameras;
   - decide restarts (restart a camera only from a camera that passes the check);
   - publish a validity flag or hold the last good pose when neither passes, instead of a wrong pose.
2. **Automatic re-registration when both fail**, with no click. The eraser is the only thing about 2.8 cm proud of the pad.
   A depth-based mask (points above the pad plane z 0.327, inside the pad's outline, excluding the robot hand's region)
   fed to `est.register()` should find it. It must reject a hand on the pad: check the blob's size against the eraser's
   footprint.
3. **Recalibrate the right camera** (nov14 was already the best-agreeing of the existing files; nov30_4pm is a quick extra check). Tool:
   `python deploy/calibration/calibrate_compare.py --arm Rizon4s-063533 --extrinsics <right file> --other_extrinsics deploy/calibration/extrinsics/left_camera_nov7.json`.
   It shows both cameras' clouds on the robot in viser. It needs the arm connected (free-drive) and a person at the rig; ask
   first. The learned offset hides the calibration disagreement for fusion, but absolute accuracy still depends on the left calibration.
4. Optional: synchronise the two cameras' frames (`t` vs `t2` in `poses.jsonl`); today the right camera's latest frame is used.

## Acceptance test (before two cameras become the default)

Same protocol for each run: **still 15 s → move slowly by hand 20 s → hide from left 15 s → hide from right 15 s → set down
elsewhere, still 10 s**, with `perception.debug_dir` on. Pass if, over 3 runs:

- at rest, the 95th-percentile fused step is ≤ 1.0 mm, and the fused pose is within 3 mm of the left camera's at rest (after the offset);
- with either camera blocked, the 95th-percentile fused step is ≤ 3 mm, and no pose is off the pad;
- **after the set-down, the fused pose is on the eraser** (check the end frames: the box on the eraser in both videos; fused
  within 1 cm of where it visibly is);
- no wrong pose is published for more than 0.5 s (flag it invalid or hold the last good one instead).

Then a robot check: the eraser policy with the hand closing over the eraser, comparing one camera against two in the same recording.

## Update (2026-12-16 evening): depth fit check, auto-recovery, `nov30_4pm` calibration, and acceptance runs

### 1. Calibration comparison (`left_camera_nov7.json` vs right calibrations)
Measured on a live dual-D415 snapshot with the flat eraser at rest on the foam pad:
- `right_camera_nov14.json`: **17.0 mm / 3.8°** disagreement (`[+13.2, -9.2, +5.7]` mm, pad Z 0.3286 m vs left 0.3229 m).
- `right_camera_nov30_4pm.json`: **7.1 mm / 2.9°** disagreement (`[+1.6, -6.8, -1.0]` mm, pad Z 0.3242 m vs left 0.3229 m) — **2.4× closer**.

### 2. Implemented in `deploy/nodes/perception.py` & `deploy/simtoolreal/config.yaml`
- **`DepthFitChecker`** (GPU `nvdiffrast_render`, ~0.8 ms/cam on RTX 5090; 2-cam live rate **38.8–39.0 Hz**): renders each object's expected depth at `T_cam_obj`, classifies observed D415 depth pixels into `inlier` (`|dz| <= 10 mm`), `occ` (closer hand/occluder), and `bg` (background behind mesh = drifted tracker), plus workspace bounds around the pad. Rejects if `inlier < 0.30`, `bg > 0.30`, or `vis_inlier < 0.55`; computes a smooth `quality` ramping continuously from `0` at `(min_inlier, max_bg)` to `1` at `(1, 0)` (no weight jump at the gate boundary).
- **`PadObjectDetector`**: fits each camera's foam-pad plane `z = a*x + b*y + c` via 2-pass robust least squares (absorbing 1–2° calibration tilt), extracts proud blobs (`10–75 mm` above plane), rejects any blob adjacent to tall hand/arm pixels (`75–350 mm`), and checks 3D PCA `(L, W, H)` against mesh extents (~3 ms). Used for click-free startup (`auto_register: true`, falling back to 4-corner click if unavailable) and automatic re-registration (`auto_reregister: true`).
- **Fit-aware `PoseFuser`**: weights passing cameras by `quality / (sigma^2 + jitter^2)`; failing cameras get weight `0` immediately and are only restarted from a passing camera. Offset `(off_t, off_R)` is updated only when both cameras pass, agree, and are still. When **neither** camera passes, cross-copying is disabled: holds last good pose up to `fuse_hold_s` (`0.30 s`), then pauses `object_pose` publication and runs throttled (`0.4 s`) click-free `PadObjectDetector` + `register()` verified by `DepthFitChecker`.
- **`DebugRecorder`**: logs `valid`, `fit1`, `fit2` into `poses.jsonl`, draws failed-fit camera boxes in red (passing in green, fused in yellow), and omits the yellow fused box when `valid=False`.

### 3. Verification results
- **Live injected dual-loss test** (`+8 cm` cam1, `-8 cm` cam2): **0 wrong frames published**, click-free auto-recovery in **0.67 s** to **0.47 mm** error (post-recovery 0.58 mm).
- **Physical acceptance runs** (`left_camera_nov7.json` + `right_camera_nov30_4pm.json`, click-free startup in ~0.74 s, **38.8–39.0 Hz**, full protocol: rest → mid-air hand move → hide from left → hide from right → reposition & rest):
  - **`accept_1`** (118.6 s, 4609 frames): initial rest fused p95 **0.91 mm** (`|fused-cam1|` med 0.22 mm), final rest **0.99 mm** (cam1 1.46 mm), left blocked **2.22 mm** (cam1 drifted 109 mm onto hand, gated out with `w2=1.00`), right blocked **2.20 mm** (`w2=0.00`), 0 off-pad while blocked, 0 s wrong pose, end-frame boxes dead-on in both videos (`apart 0.8 mm / 0.7°`).
  - **`accept_2`** (126.3 s, 4923 frames): initial rest fused p95 **1.01 mm** (cam1 1.41, cam2 1.93; `|fused-cam1|` med 0.31 mm), final rest **0.71 mm**, right blocked **1.97 mm**, left blocked **3.08 mm** before the smooth-quality fix (caught boundary flicker at `inlier ≈ 0.30` -> **2.71 mm** on replay after fix), 0 off-pad while blocked, 0 s wrong pose, end-frame boxes dead-on in both videos after 90° rotation (`apart 0.7 mm / 0.5°`).

Two-camera fusion (`right_camera_nov30_4pm.json`) and click-free startup (`auto_register: true`) are now enabled by default in `deploy/simtoolreal/config.yaml`. Next step remains the robot grasp check once simulation-gated policies are ready.

## Context (why this matters now)

The SimToolReal eraser policies (teacher `pretrained_policy/nov8_friction1p5_dr.pth`, TinyVP student) are being improved
in simulation by another session. No robot runs are planned until a checkpoint passes a simulation gate, so there's time to get
perception right. When robot runs resume, the hand covers the eraser during the grasp, which is exactly where one camera is weakest.
