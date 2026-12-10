# Real-to-Sim 3D Deformable Objects (Wool Beanie & Green Washcloth) + Firm Foam Backing

**Date:** 2026-12-09  
**Branch:** `khai/dev` (commits `b1b61d9d`, `fcff3149`)  
**Policy tested:** `deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth` (`mode=pc_goal`, zero-shot)  
**Cameras used:** Dual RealSense D415 (`left: 821312062243`, `right: 143122065292`) with FoundationStereo (`fs_11-33-40_384x512_it4_md128.plan`) and calibrated extrinsics (`left_camera_nov7.json`, `right_camera_nov14.json`)

---

## Summary

Extended the 1 kHz MuJoCo 3.17 deploy simulator (`deploy/sim/robot_sim.py`), Viser live viewer (`deploy/nodes/viewer.py`), and sim point-cloud node (`deploy/rigid2deform/perception/pc_sim_node.py`) from 2D planar cloths (`plates`, `cloth`) to **real-to-sim 3D volumetric deformable objects** reconstructed directly from the workstation's dual RealSense cameras, plus a calibrated **firm EVA foam pad with a 5 mm rigid backing stop**.

| Object (`robot.sim.sheet.kind`) | Scanned 3D dimensions (L × W × H) | Step rate | 1.5 N squish → rebound | Zero-shot folding (`5 cm` tol) | Contacts (`hand↔foam` / `hand↔obj` / self) |
|---|---|---:|---|---|---|
| `beanie` (mustard ribbed wool) | `198 × 197 mm`, `31 mm` cuff / `14–22 mm` dome | `3,000 Hz` (`0.333 ms`) | `-9.0 mm → 29.5 mm` | **4 / 6** in `3.9 s` avg (`2 / 6` at `3.5 cm`), `0` trips | `-0.86 mm` med / `-0.11 mm` med / `55` self |
| `washcloth` (olive waffle cotton) | `256 × 174 mm`, `11.7 mm` med / `15–20 mm` spine | `2,910 Hz` (`0.344 ms`) | `-3.0 mm → 11.8 mm` | **2 / 6** in `5.5–6.0 s` avg (`5 / 6` > `173°`) | `-0.55 mm` med / `-0.38 mm` med / `78–95` self |
| `cloth` (2D `7×7` terry towel) | `115 × 126 mm`, `7 mm` thick | `4,740 Hz` (`0.211 ms`) | — | **2 / 3** regression (`5.0 s` avg, `0` trips) | `-0.45 mm` med (firm foam) |
| `plates` (rigid baseline) | `115 × 126 mm`, `1 mm` slab | >`5,000 Hz` | — | **2 / 2** regression (`2.8 s` avg, `0` trips) | unchanged |

---

## 1. Real-to-Sim Dual-Camera Reconstruction Pipeline

For each physical object placed on the black foam pad:

1. **Dual-camera RGB + FoundationStereo capture:** captured `640×480` color + rectified IR1/IR2 pairs from both D415s, ran FoundationStereo disparity → metric depth, backprojected into the robot base frame via `T_base_cam @ T_color_depth`.
2. **Per-camera foam-plane leveling + ICP fusion:** fitted each camera's own foam plane (`resid_std ≈ 1.0–1.7 mm`) to eliminate the ~10 mm camera-to-camera Z offset, segmented the object by RGB chroma + height above foam, removed statistical outliers, and registered `right → left` via 3D translation ICP:
   - **Wool beanie:** `2.16 mm` median L↔R NN distance; left/right heights agree within `1 mm` (`left: med 18.6 mm / p98 31.0 mm`, `right: med 20.1 mm / p98 29.0 mm`).
   - **Green washcloth:** `1.40 mm` median L↔R NN distance (`left: med 11.6 mm / p98 17.1 mm`, `right: med 9.9 mm / p98 17.4 mm`).
3. **Conformal `7×5×2` 3D tetrahedral mesh fitting:**
   - Odd `nx = 7` places row `i = 3` directly on the midline fold crease; each hexahedral cell is split into 5 positively oriented tetrahedra with alternating parity so all shared faces are conformal (`70` vertices, `120` tetrahedra, `136` watertight boundary triangles).
   - A finer `9×7×2` mesh (`126` verts, `240` tets, `677` tendons) ran at `0.68 ms/step` resting and exceeded `1 ms/step` under hand contact, causing `arm tracking` trips; `7×5×2` stays at `0.33–0.35 ms/step` (`~2,900–3,000 Hz`) with `0` sliver tetrahedra (`min_vol ≥ 1,053 mm³`).
   - Verified alignment by projecting the reconstructed 3D wireframe back onto the calibrated left/right camera RGB images.
   - Saved compact assets (force-added to git for offline laptop replay):
     - `deploy/rigid2deform/objects/wool_beanie/{beanie_scan.npz, wool_beanie.obj}` (`pose = [+0.0375, -0.5052, -79.0°]`, `5.0 mm` median surface fit)
     - `deploy/rigid2deform/objects/green_washcloth/{washcloth_scan.npz, green_washcloth.obj}` (`pose = [+0.0404, -0.5258, -88.4°]`, `4.79 mm` median surface fit)

---

## 2. 3D Volumetric Physics in MuJoCo 3.17 (`implicitfast`)

MuJoCo 3.17 disallows `<elasticity>` under `integrator="implicitfast"` (required by the arm + hand controllers) and restricts `<edge stiffness>` to `dim=1`. Instead, `_add_beanie()` in `deploy/sim/robot_sim.py` (shared across `kind=beanie` and `kind=washcloth`) builds a `dim="3"` `type="direct"` `flexcomp` (`selfcollide="auto"`, `conaffinity=7`) coupled with structured passive spatial tendons:

- **In-plane membrane (`sheet/mem_*`):** fabric stretch along top and bottom skins.
- **Through-thickness compression (`sheet/comp_*`):** vertical struts controlling wool/cotton squishiness.
- **Cross-layer diagonals (`sheet/shear_*`):** prevents sideways Euler buckling under downward fingertip load.
- **2-hop bending (`sheet/bend_*`):** controls fold stiffness.
- **Elastoplastic creasing (`SimWorld._step()`):** relaxes `bend_tendons` past `3%` strain and volumetric `shear_tendons` past `8%` strain (clamped to `[0.65 L0, 1.35 L0]`, reset cleanly on `reset_all()`). This preserves 100% elastic rebound for gentle vertical squishing while allowing deep folds (`> 90°`) to stay flat after the hand releases.

### Squish/rebound buckling boundary (critical realism finding)
- On the `31 mm` tall beanie, `shear_stiffness < 7 N/m` allowed vertical compression to buckle sideways (`-27 mm` pancake → `3 mm` rebound). Setting `compress_stiffness = 25 N/m`, `shear_stiffness = 8 N/m` gave realistic `-9.0 mm` squish with full `29.5 mm` rebound.
- On the flatter `11.7 mm` washcloth (wider horizontal-to-vertical aspect ratio), `compress = 25, shear = 8` pancaked (`-9.9 mm → 1.9 mm`), whereas `compress = 75 N/m`, `shear = 26 N/m` gave crisp `-3.0 mm` squish with full `11.8 mm` rebound.

### Final calibrated defaults (`deploy/rigid2deform/config.yaml`)

| Parameter | `beanie` | `washcloth` |
|---|---:|---:|
| `pose` `[x, y, yaw]` | `[0.0375, -0.5052, -79.0]` | `[0.0404, -0.5258, -88.4]` |
| `mass` | `0.075 kg` | `0.065 kg` |
| `radius` / `contact_margin` | `2.0 mm` / `0.5 mm` | `1.5 mm` / `0.4 mm` |
| `friction` / `self_friction` / `fingertip_friction` | `0.72 / 0.25 / 1.15` | `0.78 / 0.22 / 1.22` |
| `membrane` / `compress` / `shear` stiffness | `50 / 25 / 8 N/m` | `75 / 75 / 26 N/m` |
| `bend_stiffness` / `bend_plasticity` / `damping` | `1.5 N/m` / `18 /s` / `0.10` | `1.8 N/m` / `20 /s` / `0.11` |
| `iterations` / `solref` / `success_tolerance_m` | `80` / `[0.006, 1.0]` / `0.05 m` | `80` / `[0.006, 1.0]` / `0.05 m` |

---

## 3. Firm EVA Foam Pad with 5 mm Hard Stop

To model the real firm black EVA foam pad without letting fingers sink 15–20 mm into the table:
- Enabled `robot.sim.foam.enabled: true` by default with firm compliance (`solref: [0.015, 1.0]`, `solimp: [0.9, 0.95, 0.001, 0.5, 2.0]`).
- Added `robot.sim.foam.max_indent_m: 0.005` (`5 mm`): `robot_sim.py` places the rigid `table` backing `max_indent_m` beneath `table_top_z` (`0.325 m`), with `conaffinity = CONTACT_HAND | CONTACT_ARM` (excluding `CONTACT_SHEET` when foam is active so the sheet never creates duplicate floor contacts).
- **Measured `hand ↔ foam` indentation:** `-0.45 mm` to `-0.55 mm` median, `-1.59 mm` p95, `-1.75` to `-2.51 mm` min (firm real-foam feel, well inside the 5 mm hard stop).

---

## 4. Perception & Success-Criterion Bugs Diagnosed and Fixed (`pc_sim_node.py`)

1. **Elevated 3D `goal_xyz` OOD bug (root cause of initial 0% beanie fold rate):**
   - Initially, `taken_fields()` sampled `goal_xyz` from the beanie's 3D cuff + vertical side walls (`z = 0.334–0.365 m`). Because `pc_obs.py` scales `(z - 0.33) * 10`, this fed `z ≈ +0.35` into the goal PointNet (where training always has flat goals at `z ≈ +0.03`), causing the policy to reverse `joint1` (`+1.0 → -0.24`) on step 12 and drive `r_mount` into the table.
   - Matching real-world `pc_ref_goal.py` (flattening `goal_xyz[:, 2]` to the bottom table-plane height while keeping the **live cloud** 100% the true 3D scanned surface) immediately restored normal folding (`10° → 167°`, `0` trips).
   - *Note for real-robot runs on thick objects:* `pc_ref_goal.py` filters `table_height(..., ref_plane_m=0.015)` and sets `goal_xyz.z = median(cloth_xyz.z)`. Thin cloths are unaffected, but thick 3D objects (`> 15 mm`) on the real robot would need `goal_xyz` flattened near table height too.
2. **Folded keypoint `z` landing height (`kp_target`):**
   - Mirroring moving keypoints across `x = 0` at their unfolded `z` placed the crown's target buried inside the `31 mm` cuff (`+21 mm` vs `+36.3 mm` actual landing height). Interpolating `kp_target[2:, 2]` onto the stationary top surface profile `+ 2 * flex_radius` fixed the artificial `~15 mm` Z-error.
   - *(Note: `kind=cloth` still has `kp_target[:, 2] = 0.0` despite its `7 mm` self-colliding stacking thickness, handled via `cloth.success_tolerance_m: 0.015`.)*

---

## 5. Offline Laptop Replay Setup & Launch Commands

All runtime assets (policy checkpoint + JSON, robot URDF/meshes/surface samples, hand sysid fit, camera extrinsics `left_camera_nov7.json` / `right_camera_nov14.json`, and both 3D scans) are committed on `origin/khai/dev` (`fcff3149`).

```bash
git pull origin khai/dev
git submodule update --init third_party/aioflexiv third_party/aiowuji
```

Launch any object (`kind=plates | cloth | beanie | washcloth`) in Viser (`http://localhost:8091`):
```bash
# Terminal 1 (sim point-cloud perception):
.venv_deploy/bin/python deploy/rigid2deform/perception/main.py \
  mode=pc_goal perception.source=sim \
  robot.sim.sheet.enabled=true robot.sim.sheet.kind=beanie

# Terminal 2 (sim robot + viewer + policy):
.venv_deploy/bin/python deploy/rigid2deform/run.py \
  mode=pc_goal robot.arm=sim robot.hand=sim \
  robot.sim.sheet.enabled=true robot.sim.sheet.kind=beanie \
  policy.checkpoint=deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth \
  run.episodes=0
```
*(Swap `kind=beanie` with `kind=washcloth`, `kind=cloth`, or `kind=plates`.)*
