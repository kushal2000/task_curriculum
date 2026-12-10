# Deploy MuJoCo sim: deformable cloth physics, contact audit, and zero-shot folding

**Date:** 2026-12-09  
**Branch:** `khai/dev`  
**Policy tested:** `deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth` (`mode=pc_goal`, trained on rigid plates, evaluated zero-shot)  
**Simulator:** `deploy/sim/robot_sim.py` (MuJoCo 3.17, 1 kHz real time under the real `aioflexiv` / `aiowuji` controllers) + `deploy/rigid2deform/perception/pc_sim_node.py`

## Summary

Starting from the initial 7×7 MuJoCo `flexcomp` cloth (0% fold rate, no bending stiffness, no self-collision, 7 mm floating contact cushion, occasional `QACC NaN` blowups), we audited every contact pair, fixed multi-episode reset/bus bugs, added isotropic woven shear and elastoplastic bending, and calibrated cloth physics to real measured fabric bounds (`towel.yaml` / `vbd.yaml`) with **flush 0.3 mm contact margin and active self-collision**.

Zero-shot with `intersect_from_v18_seg7_ep11700.pth` on the calibrated cloth:
- **Fixed real-layout pose (`[0.015, -0.514, -92°]`):** **11 / 16 episodes folded** (`4/5`, `5/6`, `2/5`) in **3.7 s** on average (corners `1.2–1.5 cm`, footprint `0.46–0.50`), **0 NaN / QACC warnings**.
- **Contact realism (measured over 6 episodes, 4,511 hand–cloth and 650 hand–table contact samples):**
  - `hand ↔ table`: median **`-0.15 mm`** (min `-0.52 mm`)
  - `hand ↔ cloth`: median **`-0.89 mm`** (max `+0.30 mm`, flush `0.3 mm` margin)
  - `cloth ↔ cloth`: up to **66 active self-contacts** when folded
- **Random poses (`±10 cm`, `±25°` yaw, seed 3):** **0 / 5 folded** (expected zero-shot ceiling of a rigid-trained policy).
- **Rigid `plates` regression:** **2 / 2 folded** in **3.3 s** avg (corners `0.4 cm`, 0 warnings/trips); `plates` defaults are unchanged.

---

## Bugs found and fixed along the way

1. **Missing LSTM reset between episodes (`deploy/rigid2deform/policy.py`).** `net.warm_up()` only called `net.reset()` on episode 0, so episodes ≥ 1 ran with stale LSTM hidden state from the previous episode (explaining both poor post-reset performance and earlier 0-contact cloth episodes). Calling `net.reset()` at the start of `play()` made consecutive `plates` episodes match identically (`2.6 s`, `0.4 cm`, footprint `0.47` on both).
2. **Stale `joint_state` on reset & slow home trajectories (`policy.py`, `robot.py`, `robot_sim.py`).**
   - `wait_for_sim_reset()` could return a `joint_state` > 50 ms old if `point_cloud` arrived later; it now waits until both are fresh.
   - Replaced slow trajectory resets with instant kinematic `SimWorld.reset_all()` (calling `mj_resetData`, zeroing velocities/queues, restoring flat crease rest lengths) and cleared `publish_joint_state`'s finite-difference hand velocity memo on episode change (2-episode wall time dropped from `13 s` to `6.6 s`).
3. **Self-collision silently blocked by bitmask (`deploy/sim/robot_sim.py`).** `sheet/cloth` had `contype=4` (`CONTACT_SHEET`) and `conaffinity=3` (`CONTACT_HAND | CONTACT_ARM`). MuJoCo checks `(contype & conaffinity) != 0` for flex self-collision too, so `4 & 3 == 0` produced **0 self-contacts** even with `selfcollide="auto"`. Setting `conaffinity=7` (`HAND | ARM | SHEET`) when `selfcollide != "none"` restored full self-collision (`156` contacts when folded, `5.0 mm` layer separation for a 5 mm slab vs `0.0 mm` before).
4. **Fingertip `priority=2` overriding cloth and foam `solref` (`robot_sim.py`).** Setting `priority=2` on distal/tip meshes (to win fingertip friction `0.612–1.10`) caused MuJoCo to use the fingertip's default `solref=[0.02, 1.0]` against both the cloth (16× softer stiffness, letting fingertips sink `-3.88 mm` into the cloth) and the foam pad (10× stiffer, defeating the soft foam). Fixed via `_configure_fingertips()` (matching cloth `solref`/`solimp` on fingertips + 10 explicit `tip ↔ foam` `<pair>` entries).
5. **Hand DOF `QACC NaN` blowups under stiff `solimp` / `impratio > 1`.**
   - `solref=[0.003, 1.0]` + `solimp=[0.96, 0.995]` (`1/(1-d_max) = 200` vs `20` default) destabilized lightweight hand DOF 8 (`QACC NaN`).
   - `impratio=3.0` + `iterations=60` + `shear_stiffness=100` destabilized hand DOFs 19 & 21.
   - Settling on `solref=[0.005, 1.0]`, `solimp=[0.9, 0.95, 0.001, 0.5, 2.0]`, `impratio=1.0`, `iterations=100`, `shear_stiffness=40` eliminated all NaN/QACC warnings across all 16 final episodes.
6. **False `target jump` safety trips in sim (`robot.py`, `policy.py`).** `robot.py`'s `0.1 s` `target_timeout_s` briefly triggered `hold()` on sim hiccups (snapping `commanded` to compliant `measured q`, 35° behind target), and ZMQ `CONFLATE` coalesced 2–4 policy packets during busy steps (true 1-step policy delta was ≤ `10.3°`). In `robot.arm=sim` only (real hardware untouched), bumped `target_timeout` / staleness to `0.5 s` and checked per-tick rate across coalesced sim packets.
7. **Live physics slider staleness (`robot_sim.py`).** Increasing `thickness` or `contact_margin` live expanded `flex_radius` while vertices stayed at their old `z`, briefly embedding all 49 vertices into the table. `set_scene_params()` now lifts sheet `z` by positive radius/margin deltas.

---

## Physics findings & calibration sweeps

### Why the initial cloth didn't fold
1. **No bending coherence or plasticity:** 2D `flexcomp` under `implicitfast` has no built-in bending stiffness, and default edge equality `solref=[0.02, 1.0]` stretched like rubber. We tightened `edge_solref=[0.005, 1.0]` and added 70 passive 2-hop spatial bending tendons `(i,j) ↔ (i+2,j)` and `(i,j+2)` (`~0.04 ms/step`), plus elastoplastic crease relaxation in `SimWorld._step()` (`bend_plasticity`, `bend_yield_frac`) so folds hold instead of springing open.
   - Fold-hold calibration (`5 mm` cloth, `density 2.0`, no plasticity): `bend_k = 0 → 180°`, `5 → 177.6°`, `10 → 160.6°`, `20 → 19.6°`, `80 → 1.4°`.
   - With plasticity (`15 /s`, `yield 0.03`, `bend_k 4.0`): holds **`174.4°`** cleanly after release (crease rest-length yield `23 mm`), restored to flat on reset.
2. **Asymmetric diagonal skew:** `flexcomp` `type="grid"` only triangulates one diagonal per quad (`(i,j)-(i+1,j+1)`), missing all 36 opposite diagonals `(i+1,j)-(i,j+1)`. Adding 36 passive opposite-diagonal shear tendons (`shear_stiffness: 40 N/m`) makes the woven cloth isotropic.
3. **4-pair real-world friction without table snagging:** Giving `cloth` `priority=0` (`self_friction: 0.25`, from `vbd.yaml`), `table` `priority=0` (`friction: 0.58`, measured `towel.yaml` $\tan 30^\circ$), non-tip hand `priority=0` (`0.354`, `vbd.yaml`), and fingertips `priority=2` (`1.10`) uses MuJoCo's `max(f1, f2)` for equal priority so folded layers slide smoothly (`0.25`) instead of sticking like Velcro, while the table anchors the stationary half (`0.58`) without snagging the palm.
4. **Cloth thickness & finish tolerance:** Training's rigid sheet midplane sat at `z = 0.3375 m` (`7 mm` margin) and `vbd.yaml` uses `8 mm` cloth (`towel.yaml`: `3.7 mm` pile = `7.4 mm`). With flush `0.3 mm` margin, thinner 3–5 mm cloths sat too low for the rigid-trained policy's sweep height and rarely folded, while `7 mm` (`radius: 0.0035`) matched the policy's reach. Two stacked 7 mm self-colliding layers also sit 7 mm apart in `z`, making a `0.5 cm` 3D corner tolerance geometrically impossible; `cloth.success_tolerance_m: 0.015` matches training's `1.5 cm` `keypoint_tolerance`.

### Key ablation (fixed pose, 5 episodes each, `7 mm`, `density 1.2`, `friction 0.58`, `tip 1.10`, `bend_k 3.0`)

| Variant | Warnings / trips | Folded (5 eps) | Avg fold time |
|---|---:|---:|---:|
| `iterations=100, impratio=1.0, shear=40, solimp=[0.9, 0.95]` | **0** | **4 / 5** | **3.6 s** |
| `iterations=100, impratio=2.0, shear=40, solimp=[0.9, 0.95]` | 0 | 2 / 5 | 4.7 s |
| `iterations=80,  impratio=1.0, shear=60, solimp=[0.9, 0.95]` | 2 | 2 / 5 | 3.4 s |
| `iterations=100, impratio=3.0, shear=40, solimp=[0.9, 0.95]` | 2 | 0 / 5 | — |

### Final defaults (`deploy/rigid2deform/config.yaml` → `robot.sim.sheet.cloth`)

| Parameter | Value | Basis / note |
|---|---|---|
| `count` | `[7, 7]` | Finest grid keeping 1 kHz real time with 100 CG iters |
| `radius` | `0.0035 m` | 7 mm thick terry towel (`towel.yaml` pile `3.7 mm`; `vbd.yaml` `8 mm`) |
| `contact_margin` | `0.0003 m` | 0.3 mm flush contact (no floating cushion) |
| `selfcollide` | `auto` | `conaffinity=7`; active layer stacking |
| `density` | `1.2 kg/m²` | Thick woven mat/cloth (within `task.yaml` `0.06–2.0`) |
| `friction` / `self_friction` / `fingertip_friction` | `0.58 / 0.25 / 1.10` | `towel.yaml` table / `vbd.yaml` cloth-cloth / silicone tips |
| `edge_solref` / `shear_stiffness` | `[0.005, 1.0]` / `40.0 N/m` | Crisp inextensible isotropic woven mesh |
| `bend_stiffness` / `bend_damping` / `bend_plasticity` | `3.0 N/m` / `0.08` / `15.0 /s` | Structured fabric with elastoplastic creasing (`yield_frac: 0.03`) |
| `solref` / `solimp` / `iterations` / `impratio` | `[0.005, 1.0]` / `[0.9, 0.95, 0.001, 0.5, 2.0]` / `100` / `1.0` | Stable on lightweight hand DOFs, 0 NaNs |
| `robot.sim.foam.enabled` | `false` | Rigid table (`solref=[0.005, 1]`) so hand rests cleanly on table (`-0.15 mm` median) |
| `success_tolerance_m` | `0.015 m` | Training's `keypoint_tolerance` (`plates` keeps `0.005 m`) |

---

## Interactive Viser viewer & exact physics rendering (`deploy/nodes/viewer.py`)

- **Exact physics mesh:** `kind=cloth` reads `sim_model.flex_elem` directly and extrudes each exact MuJoCo triangle by `±flex_radius` along its own face normal (no pinching at 180° creases, `0.0 m` vertex error vs `d.xpos`). `kind=plates` draws exact `slab` height (`1e-17 m` center error).
- **Clean defaults:** in sim-sheet mode, only the robot and live 3D sheet mesh are shown by default (`point cloud`, `goal / reference`, `joint targets`, `target pose gizmo`, and `coordinate axes` all toggleable under **Display** / **Sim Scene**).
- **Interactive `Sim Scene` controls (`robot.sim.control_port: 5569`):** sheet `(x, y, yaw)` sliders synced with a draggable 3D gizmo, `Reset & Run`, `Random Pose & Run`, `Place Sheet Only (Pause)`, `pause policy`, `auto-repeat`, live physics sliders (`thickness`, `contact margin`, `bend stiffness`, `bend plasticity`, `sheet/fingertip friction`, `foam`, `damping`), and live sim perception noise/drop sliders. `run.episodes=0` keeps the policy alive in `IDLE` between runs.

## Commands to run

Terminal 1 (sim perception):
```bash
.venv_deploy/bin/python deploy/rigid2deform/perception/main.py \
  perception.source=sim mode=pc_goal \
  robot.sim.sheet.enabled=true robot.sim.sheet.kind=cloth
```

Terminal 2 (sim robot + interactive policy + Viser on `http://localhost:8091`):
```bash
.venv_deploy/bin/python deploy/rigid2deform/run.py \
  mode=pc_goal robot.arm=sim robot.hand=sim \
  robot.sim.sheet.enabled=true robot.sim.sheet.kind=cloth \
  run.episodes=0 \
  policy.checkpoint=deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth
```
