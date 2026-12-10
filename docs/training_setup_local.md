# Local Training Setup & RL Pipeline Guide (`kushal` Workstation)

*Audited 2026-12-09 on workstation `kushal` against `/home/kushal/task_curriculum` (`khai/dev` @ `3701e26b`), `/home/kushal/task_curriculum_train` (detached @ `a4f27262`), and `origin/kushal/2026-12-03_finalize_sim_experiments` (`76d5f9eb`).*

---

## 1. Workstation Hardware & Directory Map

| Resource | Specification | Training Implication |
|---|---|---|
| **Host / OS** | `kushal` — Ubuntu 24.04.5 LTS | Local dev + deploy + single-GPU training |
| **GPU** | 1× NVIDIA GeForce **RTX 5090** (`32,607 MiB` VRAM, driver `595.99.02`) | Blackwell (`sm_120`) **requires PyTorch `cu128`** (`cu126` lacks `sm_120` kernels). Single-GPU 32 GB VRAM means cluster recipes (`24,576` envs / ~74 GB VRAM) must be scaled down locally. |
| **CPU / RAM** | AMD Ryzen 7 9800X3D (8C/16T), **60 GiB RAM** (~54 GiB available) | PhysX pins host memory for GPU buffers; keep local `num_envs <= 6144` (cluster `24,576` uses ~83 GB host RAM). |
| **Storage** | 3.6 TB NVMe (**3.1 TB free**, 12% used) | Plenty of room for checkpoints, USD caches, and Isaac Sim venvs (~15 GB). |

### Related Directories on This Computer

| Path | Git Branch / State | Purpose |
|---|---|---|
| `/home/kushal/task_curriculum` | `khai/dev` (`3701e26b`) | Main repo: real-robot deploy, MuJoCo real2sim (`deploy/rigid2deform/`), Newton VBD venv (`.venv_isaaclab3`), deploy venv (`.venv_deploy`), local checkpoints. |
| `/home/kushal/task_curriculum_train` | Git worktree of `task_curriculum`, detached HEAD `a4f27262` (Nov 20, 2026) | **Holds the working RTX 5090 PhysX venv (`.venv_isaacsim`)!** Used for local PhysX testing/training in Nov 2026. |
| `/home/kushal/isaac_newton` | `2026-08-14-deformable-exploration` | Earlier Isaac Lab 3.0 / Newton checkout. **Note:** `task_curriculum/.venv_isaaclab3` editable-imports `isaaclab` and `rl_games` from here (see §2). |
| `/home/kushal/simtoolreal` | `main` | Upstream SimToolReal reference repo. |
| `/home/kushal/tc_left_deployment` | `joy_left_deployment` | Separate left-arm deployment checkout. |
| `~/FoundationStereo`, `~/FoundationPose`, `~/co-tracker` | Conda envs under `~/miniconda3/envs/` | Perception stacks (deployment / 3D reconstruction, not RL training). |
| `slurm-login.csail.mit.edu` (`~/.ssh/config`) | Remote CSAIL Slurm cluster | Where large 1–4 GPU (`24,576`–`49,152` env) runs and overnight sweeps execute. |

---

## 2. Python Environments & Local Gotchas

The codebase uses a **two-stack simulation architecture** (PhysX on Python 3.11 + Isaac Sim 5.1, and Newton VBD cloth on Python 3.12 + Isaac Lab 3.0), plus a CPU-only deploy venv.

| Venv Path | Python | PyTorch / CUDA | Sim Stack | Key Editable Paths | Status on RTX 5090 |
|---|---|---|---|---|---|
| `task_curriculum_train/.venv_isaacsim` | 3.11.15 | **`2.7.0+cu128`** (`sm_120` OK) | **Isaac Sim `5.1.0.0`**, **Isaac Lab `2.3.2.post1`**, `warp 1.19.0`, `wandb 0.31.0`, `hydra 1.3.8` | `task_curriculum_train/{isaacsimenvs,rl_games}` | **Working GPU PhysX stack** (needs `OMNI_KIT_ACCEPT_EULA=YES`) |
| `task_curriculum/.venv_isaaclab3` | 3.12.3 | **`2.11.0+cu128`** (`sm_120` OK) | **Isaac Lab `16.0.1` (3.0 dev)**, **Newton `1.5.0`**, `warp 1.16.0`, `mujoco 3.11.0`, `mujoco-warp 3.11.0`, `wandb 0.28.2` | `isaacsimenvs` → `task_curriculum`; **`isaaclab` & `rl_games` → `~/isaac_newton/third_party/...`** | **Working GPU Newton VBD stack** (invoke via `experiments/newton_py`) |
| `task_curriculum/.venv_deploy` | 3.12.3 | `2.14.1+cpu` (CPU only) | `mujoco 3.17.0`, `viser 1.1.1` | `aioflexiv`, `aiowuji` | Real robot + MuJoCo sim deploy only (no CUDA) |
| `task_curriculum/.venv` | 3.11.15 | *None* | `viser 1.1.1`, `wandb 0.31.0`, `hydra 1.3.8` | — | Lightweight utility venv only (no torch / no sim) |
| `task_curriculum/.venv_isaacsim` | — | — | **NOT PRESENT** | — | Missing in main worktree (exists in `task_curriculum_train/.venv_isaacsim`) |

### Five Critical Local Gotchas

1. **No `.venv_isaacsim` in `/home/kushal/task_curriculum`:**
   `experiments/_common.sh` routes `Isaacsimenvs-Cloth*` to `experiments/newton_py` (`.venv_isaaclab3`) and **every other task** (`RigidCloth`, `Play*`) to `$REPO/.venv_isaacsim/bin/python`. Running `experiments/train.sh` for PhysX directly inside `/home/kushal/task_curriculum` fails unless you either:
   - **Option A (fastest — zero reinstall):** Train from the `/home/kushal/task_curriculum_train` worktree (after checking out your desired branch there, e.g., `git checkout origin/kushal/2026-12-03_finalize_sim_experiments`), since its `.venv_isaacsim` already has working `torch 2.7.0+cu128` + `isaacsim 5.1.0.0` + `isaaclab 2.3.2.post1` editable-installed against `task_curriculum_train`.
   - **Option B (fresh install in `/home/kushal/task_curriculum`):** Run `docs/installation/install_isaacsim.sh`, **changing `cu126` → `cu128`** on line 23 (`--index-url https://download.pytorch.org/whl/cu128`). The unmodified script installs `cu126`, which does **not** support RTX 5090 (`sm_120`).
   - *Avoid blindly symlinking `task_curriculum_train/.venv_isaacsim` into `task_curriculum`*, because its editable installs (`isaacsimenvs` and `rl_games`) point to `/home/kushal/task_curriculum_train/` unless re-pointed with `uv pip install -e ./rl_games -e . --no-deps`.

2. **`.venv_isaaclab3` points `rl_games` to `~/isaac_newton`:**
   In `task_curriculum/.venv_isaaclab3`, `isaacsimenvs` resolves to `/home/kushal/task_curriculum/isaacsimenvs`, but `rl_games` resolves to `/home/kushal/isaac_newton/third_party/simtoolreal/rl_games` (August 2026). Before running Newton VBD *training* (as opposed to eval), refresh the editable install:
   ```bash
   uv pip install --python .venv_isaaclab3/bin/python -e ./rl_games --no-deps
   ```
   Always invoke Newton Python via `experiments/newton_py` (which `LD_PRELOAD`s `/usr/lib/x86_64-linux-gnu/libstdc++.so.6` so `omni.client` finds `GLIBCXX_3.4.30` and sets `OMNI_KIT_ACCEPT_EULA=YES`).

3. **Omniverse EULA & WandB Auth:**
   - PhysX/Isaac Sim prompts interactively for the EULA and crashes non-interactively unless `OMNI_KIT_ACCEPT_EULA=YES` is set (`experiments/_common.sh` sets it automatically).
   - Neither `~/.netrc` nor `~/.config/wandb` exists on this computer right now. Pass `WANDB=0` for offline local runs, or run `wandb login` first.

4. **USD Cache for Kit-less Newton Runs (`.usd_cache/`):**
   Newton VBD (`Isaacsimenvs-Cloth-Direct-v0`) runs kit-less and reads pre-baked robot USDs from `.usd_cache/` (100 cached entries currently exist in `task_curriculum/.usd_cache` from Aug 2026). If you change the robot URDF or `robot_self_collision`, re-bake with a PhysX/Kit venv:
   ```bash
   SC=false experiments/bake_robot.sh
   ```

5. **PhysX Viser Viewer WebSockets Overlay:**
   Isaac Sim pins `websockets==12.0`, while `viser` needs `>=13.1`. `experiments/viewer.sh` looks for `third_party/viser_websockets` (created by `install_isaacsim.sh`). Note `task_curriculum_train/.venv_isaacsim` currently does not have `viser` installed; install `viser` + `--target third_party/viser_websockets websockets==16.0` if you want to run `experiments/viewer.sh rigidbody_flat` locally.

---

## 3. Git Branch Map (Deploy vs Latest Training Code)

The active local branch `khai/dev` and the latest cluster RL training branch diverged on **2026-11-25** at merge-base `7e772652`:

```text
7e772652 (2026-11-25: 2vert+hinge & 2flaps+hinge shape groups)
 ├── khai/dev (3701e26b, 2026-12-09)
 │     • Real-robot deploy stack, FoundationStereo dual-cam pc_node,
 │       MuJoCo 3.17 deformable cloth + firm foam + 3D scanned beanie/washcloth
 │     • Stage-4 checkpoint tracked: deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth
 │     • Training recipes up through experiments/nov25_better_rigidcloth/
 │
 └── origin/kushal/2026-12-03_finalize_sim_experiments (76d5f9eb, 2026-12-03)
       (also pointed to by origin/kushal/2026-12-01_finetune_with_dr & origin/kushal/2026-12-03_paper_writing)
       • Material DR finetuning + goal_random + Self-Generated-Sampling (SGS) bucket curriculum
       • Unified rigid-body cloth models & 7 design families × 200 sheets (28,000 geometries)
       • Hold-limit tables (filters physically impossible folds)
       • experiments/{nov27_controlled_evals, nov27_material_finetune, nov28_fold_hold,
         nov29_bucket_eval, nov29_cloth_model_unification, dec01_finetune_with_dr,
         dec01_realworld_failure_approximations, dec01_v18_redteam,
         dec02_overnight_families, dec03_physics_stability}
```

**Takeaway:**
- To finetune or reproduce **the latest Dec 2026 multi-family / material-DR training recipes** (`six_families`, `v18`–`v20`, `dec02_overnight_families`), check out `origin/kushal/2026-12-03_finalize_sim_experiments` (for example inside `/home/kushal/task_curriculum_train`).
- To train/finetune on the **`nov24`–`nov25` rigid-cloth point-cloud RL or DAgger recipes**, `khai/dev` already has the full training code (`train.py`, `distill_pc.py`, `pc_rl.py`, `experiments/nov10_*` through `experiments/nov25_better_rigidcloth/`).

---

## 4. Simulation Backends & Registered Tasks

| Gym Task ID | Backend | Simulator / Venv | Manipuland | Default Learner |
|---|---|---|---|---|
| `Isaacsimenvs-PlayFlexivWujiRightHumanLike-Direct-v0` | PhysX | Isaac Sim 5.1 (`.venv_isaacsim`) | Rigid objects (SimToolReal / Play prior) | `PlaySAPG.yaml` (`rl_games_sapg_cfg_entry_point`) |
| `Isaacsimenvs-RigidCloth-Direct-v0` | `backends/rigid` (PhysX) | Isaac Sim 5.1 (`.venv_isaacsim`) | Hinged-plate rigid-cloth pool (10–20× faster than VBD) | `ClothSAPG.yaml` (`rl_games_sapg_cfg_entry_point`) |
| `Isaacsimenvs-Cloth-Direct-v0` | `backends/vbd` (Newton) | Isaac Lab 3.0 + Newton + MJWarp (`.venv_isaaclab3`) | Deformable VBD particle cloth (7×7 checkerboard, coupled MJWarp) | `ClothSAPG.yaml` (`rl_games_sapg_cfg_entry_point`) |

**Shared task code (`isaacsimenvs/tasks/cloth/`):**
- Both `RigidCloth` and `Cloth` share `ClothEnv` (`cloth_env.py`), `mdp/` (controller, fold geometry, goal tasks, rewards, DR, observation builder), and `perception/` (proprioception, keypoints, simulated two-camera Warp point cloud).
- **Robot:** Flexiv Rizon 4s (7 DOF) + right Wuji Hand 2 (20 DOF) = **27 DOF** (`assets/flexiv_wuji/rizon4s_right_wuji_real_limits.urdf`), 60 Hz policy (`dt=1/120 s`, `decimation=2`). Setting `env.hand_sysid=true` enables the identified real hand dynamics.
- **Two actor modalities (`env.obs.object`):**
  1. `keypoints` (state policy): `134-D` obs (`103-D` proprio + sheet moving-half rigid-object pose/vel + 4 keypoints + goal pose), encoded to match the Play prior.
  2. `pointcloud` (`pc_actor_critic` / `StudentNet` / `SplitStudentNet`): `[proprio (103-D) | points (M × D) | mask (M)]`. Current deploy architecture (`stage3`–`stage5`) uses **split PointNets** (`widths=[32, 64, 128]`, `out_dim=64` each → `128-D` cloud feature) over **`64` live cloth-only XYZ points** (`manipuland_only=true`, two cameras `ab`, Warp occlusion) + **`64` goal XYZ points** (`goal_fixed`, frozen at `ref_step=12`), followed by `LSTM(1024) -> LayerNorm -> MLP[1024, 1024, 512, 512] -> mu(27)`.
- **Asymmetric critic:** Always receives privileged state (`central_value_config`), including three clean `7×7` sheet surface grids (`critic_grid_side: 7`) in point-cloud RL recipes.

---

## 5. End-to-End Training Pipeline (Stages 0 → 5)

All cloth folding policies follow a progressive transfer pipeline (RL from scratch on cloth gets 0%):

| Stage | Goal | Script & Task | Starting Point | Typical Output |
|---|---|---|---|---|
| **Stage 0: Play Prior** | General dexterous rigid-object manipulation (state or point-cloud) | `train.sh` on `PlayFlexivWujiRightHumanLike` (or Play PC DAgger/RL on cluster) | Scratch | State priors in `pretrained_policy/nov8_dr_friction_0p5.pth` (`134-D`, `27` DOF) or Play PC student (`play_pc_real_dagger_it5400_fp16.pth`, cluster) |
| **Stage 1: RigidCloth State RL** | Fast multi-shape cloth folding with privileged keypoints | `train.sh` on `RigidCloth` (`rigid_cloth_right_wuji` + DR) | Stage-0 state Play prior (`--checkpoint_load_mode weights`) | Keypoint teacher (`flat7RW_*`, `box2RW_*`) |
| **Stage 2: Point-Cloud DAgger** | Online imitation (`beta` annealed 1→0) with truncated BPTT + auxiliary keypoint head | `distill.sh` → `isaacsimenvs/scripts/distillation/distill_pc.py` | Stage-1 keypoint teacher (`--teacher`) | Distilled student (`outputs/distill/<run>/student_last.pth`, `stage1_dagger_pc/`, `stage2_realisticDR/`) |
| **Stage 3: Point-Cloud SAPG RL** | Direct RL fine-tuning of the `pc_actor_critic` actor on rigid cloth pools with surface fold reward (`termination.success: surface`) | `train.sh` on `RigidCloth` with `env.obs.object=pointcloud` (`pc_rl.py`) | Either Stage-2 student **or** Play PC student via `--pc_init_student`, `--pc_init_sigma`, **`--pc_actor_freeze_epochs 50`** | `stage3_betterRigidCloth/` (`plate2`, `2vert`, `2flaps` + in-place gate curriculum) |
| **Stage 4: Multi-Family + Material DR** | Scale to 6–7 design families × 200 sheets (`ov1_*`), material/hinge plasticity DR, hold-limit filtering, SGS curriculum, multi-GPU (`--distributed`) | `train.sh` / `dec02_overnight_families/train_staged.sbatch` on `origin/kushal/2026-12-03_finalize_sim_experiments` | Stage-3 or `v18` checkpoint | `stage4_sixfamilies/` (including current deploy policy **`intersect_from_v18_seg7_ep11700.pth`**) |
| **Stage 5: Deploy Perception DR** | Fine-tune with real-world FoundationStereo artifacts (`flying_frac_range: [0, 0.03]`, `wrinkle_std_range: [0, 0.005]`, camera latency) | `train.sh` on `RigidCloth` with real-cloth PC DR | Stage-4 (`v18` / `strip_split`) checkpoint | `stage5_deploy_perception_dr/` |
| **Eval & Transfer** | Zero-shot evaluation on PhysX (`rigidbody_flat`, `rigidbody_folded`), Newton VBD cloth (`vbd:pinned`, `vbd:rand`, 7 fabrics), MuJoCo real2sim, and real Flexiv+Wuji | `experiments/eval.sh`, `experiments/viewer.sh`, `deploy/rigid2deform/run.py --sim` | Any `.pth` + sidecar `.json` (`student_env.json`) | `docs/results/px_matrix/*.json` |

### Critical RL Fine-Tuning Rules (Hard-Won Lessons)

- **Critic warm-up (`--pc_actor_freeze_epochs 50`):** Required whenever starting `pc_rl` with a fresh critic (`--pc_init_student` without `--critic_checkpoint`). Without it, fresh critic advantages cause KL ~67–134 on epoch 1 and destroy the student immediately.
- **Fine-tuning learning rate (`8.8e-6`, NOT `1e-4`):** When fine-tuning a converged policy (e.g., `rigidcloth_pc_dagger_rl.yaml`), start actor `learning_rate` at `8.8e-6` (the converged adaptive LR); at `1e-4` the policy collapses in a few updates.
- **SAPG constraints (`ClothSAPG.yaml`):**
  - `a2c_network.sigma` has shape `(6, 27)` (6 exploration blocks baked into checkpoints). Therefore **`env.scene.num_envs` MUST be divisible by 6**, and **`agent.params.config.expl_coef_block_size = num_envs / 6`**.
  - `batch_size = horizon_length * num_envs` (with `horizon_length=32`, `seq_length=16`). **`minibatch_size` must divide `batch_size` cleanly and be divisible by `seq_length=16`** (upstream assert is commented out, so a mismatch silently drops samples).
  - `agent.params.config.name` **must start with `<int>_`** (vendored `rl_games` parses `policy_idx` from the prefix and computes rendezvous port `23400 + md5(name[3:]) % 500`).
- **Best vs Last checkpoints:** `nn/<name>.pth` is the best-reward checkpoint. During fine-tuning on harder DR/shapes, reward can peak at epoch 1–10 before adapting, so inspect `nn/last_*_ep_<N>.pth` or `nn/snap_*_ep_<N>.pth` rather than blindly trusting `best`.
- **Exporting for deploy:** Every point-cloud RL run writes `student_env.json` alongside its checkpoints. Deploy (`deploy/rigid2deform/policy/pc/...`) expects `<name>.pth` paired with `<name>.json` (the renamed `student_env.json`). `pc_rl.load_student_any()` / `deploy` reads both distilled students and `rl_games` `pc_actor_critic` checkpoints directly (folding SAPG block `-1` / coef 0 embedding into the LSTM bias).

---

## 6. Configuration Layering & DR Blocks

Config composition order (`isaacsimenvs/tasks/loader.py`, `isaacsimenvs/tasks/recipes.py`):
1. **Task defaults:** `isaacsimenvs/tasks/cloth/config/schema/*.py` + `config/task.yaml` (`common` + `rigid` or `vbd`).
2. **Run recipe (`--experiment`):** Resolves `base:` recursively (first beside the YAML, then in `config/runs/`), applies `dr: [...]` blocks in order, then applies the recipe's own `env:` / `agent:` overrides.
3. **Hydra CLI overrides:** e.g. `env.scene.num_envs=4096 agent.params.config.max_epochs=500`.

### Available DR Blocks (`isaacsimenvs/tasks/cloth/config/dr/`)

| Block | What It Randomizes | Notes |
|---|---|---|
| `proprio` | Proprio lag `0–3` steps (at 60 Hz), joint pos/vel noise | Used by both state & point-cloud policies |
| `keypoints` | Sheet pose lag `0–5` steps, `1 cm / 5°` noise, per-episode bias | Mutually exclusive with `pointcloud` |
| `pointcloud` | Cloud lag `0–6` steps, camera pose/calib noise, depth noise `1–4 mm`, `0–30%` drops | Mutually exclusive with `keypoints` |
| `pointcloud_real` | Adds real-world stereo artifacts (flying points, near-table drops, wrinkles, height offset) | Used in Stage-5 / real-cloth DR |
| `action` | Action delay `0–3` steps, Gaussian action noise (`0.05`) | |
| `robot` | PD gains `×0.7–1.3`, hand joint friction `×0.7–1.3`, torque limit `×0.85–1.15` | Requires `env.hand_sysid=true` |
| `cloth` | Plate/robot/table friction, hinge damping/stiffness/yield, plate mass, contact shell | PhysX rigid cloth; requires `friction_model: cloth_min` |

---

## 7. Local Checkpoint Inventory on This Computer

### State / Play Priors (`pretrained_policy/`)

| File | Obs Dim | Action / Sigma | Epoch | Role |
|---|---|---|---|---|
| `pretrained_policy/nov8_dr_friction_0p5.pth` | `134` | `(6, 27)` | `128,000` | Standard Flexiv+Right-Wuji Play prior (with DR, fingertip friction 0.5) — also used for `--pc_init_sigma` |
| `pretrained_policy/nov6_dr.pth` | `134` | `(6, 27)` | `125,400` | Flexiv+Right-Wuji Play prior (DR) — used by SimToolReal deploy |
| `pretrained_policy/nov6_nodr.pth` | `134` | `(6, 27)` | `123,800` | Flexiv+Right-Wuji Play prior (no DR) |
| `pretrained_policy/nov8_friction1p5_dr.pth` | `134` | `(6, 27)` | `148,677` | Flexiv+Right-Wuji Play prior (friction 1.5, DR) |
| `pretrained_policy/model.pth` | `140` | `(6, 29)` | `218,836` | Original 29-DOF Kuka/generic SimToolReal prior (legacy) |
| `pretrained_policy/periodic_0_jr_v6smooth_s1_229814_ep_4500.pth` | `108` | `(6, 27)` | `4,500` | Resumable checkpoint (`jr_v6smooth`) |

*Note:* The Play point-cloud DAgger student (`pretrained_policy/play_pc_real_dagger/play_pc_real_dagger_it5400_fp16.pth`) referenced in `nov24`/`nov25` recipes lives on the CSAIL Slurm cluster, not locally. For local point-cloud RL fine-tuning, start directly from any local `stage3`/`stage4`/`stage5` checkpoint below (`--checkpoint ... --checkpoint_load_mode weights` or `--pc_init_student`).

### Fold Policies (`deploy/rigid2deform/policy/`)

- **State / Keypoint policies (7 files):** `box2RW_allDR.pth`, `flat7RW_base.pth`, `flat7RW_allDR.pth`, `flat7RW_fricition.pth`, `flat7RW_sysid.pth`, `flat7RW_DR_obsDelay_s{1,2}.pth`.
- **Point-cloud policies (`deploy/rigid2deform/policy/pc/`):**
  - `stage1_dagger_pc/` (6 `.pth`): early `1024`-pt label/goal DAgger & DAgger+RL students.
  - `stage2_realisticDR/` (3 `.pth`): single-cam `512`/`1024`-pt realistic-DR DAgger students.
  - `plate2/` (3 `.pth` + `.json`): `box2_ep2989`, `box2_inplace_ep2983`, `plate2_ep2923` (`64+64` split PointNet `32-64-128`).
  - `stage3_betterRigidCloth/` (3 `.pth` + `.json` + `v18_randomflaps_ep4200_fp16.zip`): `play_pc_rigidclothRL_plate2_2vert_inplace`, `intersect_from_2flapsInplace`, `intersect_from_v18_seg0_ep1500`.
  - `stage4_sixfamilies/` (10 `.pth` + `.json`):
    - **`intersect_from_v18_seg7_ep11700.pth`** *(git-tracked on `khai/dev`; default deploy & MuJoCo sim policy — `64` live + `64` goal, cameras `ab`, `split_goal=true`, `widths=[32,64,128]`, depth noise `1–4 mm`, drop `0–30%`, delay `6`)*
    - `intersect_from_2flapsInplace_seg6_ep9100`, `intersect_from_2vertInplace_seg6_ep9000`, `intersect_from_rlDagger_realclothpc_seg1_ep1200`
    - `six_families_from_2flapsInplace_4gpu_ep7600`, `six_families_play_4gpu_ep15000`, `snap_0_ov1_D_v18_uniform_designs_tol20mm_ep_1300`
    - `strip_all_ep4700`, `strip_split_ep9400`, `strip_split_realcloth_pc_ep10600` (with real-cloth `flying=[0,0.03]` & `wrinkle=[0,0.005]`)
  - `stage5_deploy_perception_dr/` (3 `.pth` + `.json`, all with real-cloth perception DR `flying=[0,0.03]`, `wrinkle=[0,0.005]`):
    - `intersect_from_v18_deployfilter_seg1_ep2000.pth`
    - `six_families_from_v18_deployDR_4GPU_ep7200.pth`
    - `strip_split_realcloth_pc_deploy_filter_ep14900.pth`

*(Note: `outputs/` in both `task_curriculum` and `task_curriculum_train` only contain Hydra logs from eval/viewer runs plus 3 copied viewer checkpoints under `outputs/viewer_ckpt/`; actual cluster training runs live on Slurm.)*

---

## 8. Commands: Running Training, Distillation & Eval Locally on `kushal`

### One-Time Prep for Local PhysX Training

Choose **either**:
- **Fast path (reuse existing RTX 5090 PhysX venv in `task_curriculum_train`):**
  ```bash
  cd /home/kushal/task_curriculum_train
  # Check out whichever training branch you want (e.g., latest Dec 2026 training branch or a new local branch):
  git fetch origin
  git checkout -b local_train origin/kushal/2026-12-03_finalize_sim_experiments
  ```
- **Or install `.venv_isaacsim` directly inside `/home/kushal/task_curriculum` (RTX 5090 `cu128`):**
  Edit `cu126` → `cu128` in `docs/installation/install_isaacsim.sh`, then run `bash docs/installation/install_isaacsim.sh`.

### A. 5-Epoch Smoke Test (PhysX RigidCloth, ~1 min, Safe on 32 GB RTX 5090)

```bash
SMOKE=1 WANDB=0 VIEWER=0 experiments/train.sh \
  --task Isaacsimenvs-RigidCloth-Direct-v0 \
  --experiment rigid_cloth_right_wuji \
  --checkpoint /home/kushal/task_curriculum/pretrained_policy/nov8_dr_friction_0p5.pth
```
(`SMOKE=1` overrides to `num_envs=192`, `max_epochs=5`, `minibatch_size=6144`, `expl_coef_block_size=32`, `WANDB=0`.)

### B. Full Local PhysX Training (Scaled for 1× RTX 5090 32 GB / 60 GB RAM)

Scale `num_envs` to `4096` or `6144` (must be divisible by 6; `expl_coef_block_size = num_envs / 6`; keep `minibatch_size` dividing `32 * num_envs` and divisible by 16). Example at `4098` (`6 × 683`) or **`3072` (`6 × 512`) / `6144` (`6 × 1024`)**:

```bash
# State (keypoint) RigidCloth SAPG from Play prior (6144 envs = 6 x 1024)
RUN_TAG=local_flat7 WANDB=0 VIEWER=0 experiments/train.sh \
  --task Isaacsimenvs-RigidCloth-Direct-v0 \
  --experiment experiments/nov15_dr_delay/flat7RW_DR_delay_friction_sysid.yaml \
  --checkpoint /home/kushal/task_curriculum/pretrained_policy/nov8_dr_friction_0p5.pth \
  env.scene.num_envs=6144 \
  agent.params.config.expl_coef_block_size=1024 \
  agent.params.config.minibatch_size=24576 \
  agent.params.config.central_value_config.minibatch_size=24576
```

### C. Local Point-Cloud RL Fine-Tuning (From a Local Stage-4/5 Checkpoint)

To fine-tune `intersect_from_v18_seg7_ep11700.pth` locally with SAPG (remember `learning_rate=8.8e-6` and `--pc_actor_freeze_epochs 50` if initializing a fresh critic):

```bash
# Weights-only fine-tune of a point-cloud RL checkpoint (3072 envs = 6 x 512, safe VRAM/RAM)
RUN_TAG=local_pc_ft WANDB=0 VIEWER=0 experiments/train.sh \
  --task Isaacsimenvs-RigidCloth-Direct-v0 \
  --experiment experiments/nov25_better_rigidcloth/mix/play_pc_rigidclothRL_plate2_2vert_2flaps_inplace.yaml \
  --pc_init_student /home/kushal/task_curriculum/deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth \
  --pc_init_sigma /home/kushal/task_curriculum/pretrained_policy/nov8_dr_friction_0p5.pth \
  --pc_actor_freeze_epochs 50 \
  env.scene.num_envs=3072 \
  agent.params.config.expl_coef_block_size=512 \
  agent.params.config.minibatch_size=24576 \
  agent.params.config.central_value_config.minibatch_size=24576 \
  agent.params.config.learning_rate=8.8e-6 \
  agent.params.config.max_epochs=1000
```
To **resume** an interrupted full checkpoint (restoring optimizer + epoch counter), pass `LOAD_MODE=resume --checkpoint outputs/<date>/<time>/<run>/nn/periodic_<run>_ep_<N>.pth` (or set `TRAIN_AUTO_RESUME=1`).

### D. Point-Cloud DAgger Distillation (PhysX)

```bash
# Smoke test (256 envs, 30 iters)
TEACHER=/home/kushal/task_curriculum/deploy/rigid2deform/policy/flat7RW_allDR.pth \
  MODE=smoke experiments/distill.sh

# Full local distillation (2048 envs for 32 GB VRAM)
TEACHER=/home/kushal/task_curriculum/deploy/rigid2deform/policy/flat7RW_allDR.pth \
  NAME=local_pc_dagger ENVS=2048 ITERS=2000 \
  EXPERIMENT=experiments/nov17_goal_pointcloud/rigidcloth_pc_half_fold.yaml \
  experiments/distill.sh
```

### E. Newton VBD Deformable Cloth Training & Evaluation (Works Directly in `/home/kushal/task_curriculum`)

Runs in `.venv_isaaclab3` via `experiments/newton_py` (kit-less, CUDA `sm_120` verified).

```bash
cd /home/kushal/task_curriculum

# First ensure .venv_isaaclab3 uses this repo's rl_games (not ~/isaac_newton's):
uv pip install --python .venv_isaaclab3/bin/python -e ./rl_games --no-deps

# VBD cloth eval (zero-shot on 32 envs, pinned & rand)
CKPT=deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth \
  TAG=v18_seg7 CELLS="vbd:pinned vbd:rand" INDEX=0 experiments/eval.sh
# (Add FABRIC=towel / silk / cotton / chiffon / denim / napkin / big_napkin to test specific fabrics)

# VBD cloth fine-tuning (keep robot_self_collision=false; scale num_envs down to 384 or 768 on 32 GB VRAM)
SMOKE=1 WANDB=0 VIEWER=0 experiments/train.sh \
  --task Isaacsimenvs-Cloth-Direct-v0 \
  --checkpoint pretrained_policy/nov8_dr_friction_0p5.pth \
  env.robot_self_collision=false env.newton.njmax=32768
```

### F. Live Policy Viewer (Viser)

```bash
# Newton VBD cloth live viewer (port 8080)
experiments/viewer.sh vbd \
  --policy deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth \
  --start pinned --port 8080

# PhysX rigid-cloth live viewer (port 8081; requires .venv_isaacsim + third_party/viser_websockets)
experiments/viewer.sh rigidbody_flat \
  --policy deploy/rigid2deform/policy/pc/stage4_sixfamilies/intersect_from_v18_seg7_ep11700.pth \
  --port 8081
```

### G. Cluster (CSAIL Slurm) Training Notes

The launchers in `experiments/` are scheduler-agnostic and read `SLURM_ARRAY_TASK_ID` (`INDEX` → `seed = INDEX + 1`) and `SLURM_ARRAY_JOB_ID` (`JOB_ID`). Keep cluster-specific wrappers in a git-ignored `cluster/` folder.
- **Multi-GPU (same node):** `torchrun --standalone --nnodes=1 --nproc_per_node=4 -m isaacsimenvs.scripts.training.train --distributed ...` (see `experiments/dec02_overnight_families/train_4gpu.sbatch` on `origin/kushal/2026-12-03_finalize_sim_experiments`).
- **Multi-node over Ethernet:** Set `PC_PARAM_AVERAGE=1` (`pc_rl.py`) to average network weights/normalizers once per epoch instead of per-minibatch gradient all-reduce (which is 25–60× slower over Ethernet).
- **PhysX startup retries:** `experiments/_common.sh` watches logs for intermittent PhysX GPU init hangs (`Fetching GPU Narrowphase failed`, `PxgCudaMemoryAllocator`) and auto-retries up to `PX_TRIES=3` times, paired with `TRAIN_AUTO_RESUME=1`.
- **Staged curriculum runs (`dec02_overnight_families/train_staged.sbatch`):** Loops over stages (`1,000`-epoch chunks), recomputes per-design sampling weights via `make_weights.py`, and tightens fold tolerance automatically once own-design fold success clears `TOL_ADVANCE`.
