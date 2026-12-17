# Setting up a new machine (deploy: SimToolReal eraser, rigid2deform fold)

Everything needed is in git, in two submodule forks, or in one CSAIL folder with checksums.

## 1. Code (git)

```bash
git clone https://github.com/kushal2000/task_curriculum && cd task_curriculum
git checkout khai/dev
git submodule update --init third_party/aioflexiv third_party/aiowuji
```

- `third_party/aioflexiv` → `xkhainguyen/aioflexiv`, branch `mujoco_safe_inertia` (v0.3.0 + the MuJoCo deploy-sim inertia
  fix; the same fix is also `third_party/patches/aioflexiv_mujoco_safe_inertia.patch`).
- `third_party/aiowuji` → `xkhainguyen/aiowuji`.
- In git: configs, robot specs and URDFs, camera calibrations (`deploy/calibration/extrinsics/*_camera_*.json`), object
  meshes, the TinyVP students (`deploy/simtoolreal/policy/tvp_student/`, `deploy/rigid2deform/policy/tvp/`), reports.

## 2. Files not in git (weights, result data, hand-off bundles)

188 files, 6.2 GB, listed with sha256 in `deploy/large_files.sha256`. The CSAIL copies are in
`/data/pulkitag/users/khain/task_curriculum_large_files/`.

```bash
deploy/fetch_large_files.sh                                  # /data/pulkitag mounted: copies; else rsync as $USER
deploy/fetch_large_files.sh <you>@slurm-login.csail.mit.edu  # rsync from a CSAIL login
ONLY='nov8|tvp' deploy/fetch_large_files.sh                  # only matching paths
```

The script checks every file's sha256 and skips files already present.

What's there:

- `pretrained_policy/*.pth`: SimToolReal teachers (`nov8_friction1p5_dr.pth` is the eraser default) and the legacy priors.
- `deploy/rigid2deform/policy/**`: fold policies (state, point-cloud stages 1–5).
- `docs/results/**`: result data and videos that the reports cite.
- `pc_deploy_handoff.zip`, `wuji_hand2_sysid_data_2026-10-14.zip`: the point-cloud student hand-off and the Wuji hand
  sysid data.
- `~/FoundationPose/weights/**`: FoundationPose's networks (they go into the FoundationPose checkout, below).

## 3. Outside this repo

- **FoundationPose** (eraser perception): `git clone https://github.com/kushal2000/FoundationPose ~/FoundationPose`. Build
  it per its README into a conda env (this workstation: `~/miniconda3/envs/foundationpose`). Its `weights/` come from
  step 2. `perception.foundationpose_dir` defaults to `~/FoundationPose`.
- **TinyVP eraser student runner** (`deploy/simtoolreal/policy_tvp.py`, `run_tvp.py`): needs the TinyVP training code
  (`TVP_SRC`, `TVP_TINYVP`, `TVP_PYLIB`, `TVP_PYLIB_RLG`). It's on CSAIL under `/data/pulkitag/users/khain/tvp_fold/`
  and in the private repo `xkhainguyen/tvp_fold`. Commands: `docs/reports/5_deploy_mujoco/2026-12-11_crazyflie_fold_and_eraser.md`.
- **Python environments** (`.venv_deploy`, Isaac Lab, Newton): `docs/training_setup_local.md`.
- **Hardware**: robot, hand and camera serials, network and USB notes are in the deploy READMEs and the 2026-12-11 report.
  Camera calibrations are per rig: recalibrate on a different rig with `deploy/calibration/calibrate_compare.py`.
