# Experiments

Launchers that run on any GPU machine, and the recipes of past studies.

| Script | Runs |
| --- | --- |
| `train.sh` | `isaacsimenvs/scripts/training/train.py` (any task; seed, run name, SAPG by default) |
| `eval.sh` | fold evaluation: checkpoints x targets (PhysX pool, VBD cloth) x starts x cutoffs |
| `distill.sh` | point-cloud student distillation and its evaluations |
| `viewer.sh` | the live policy viewer (`isaacsimenvs/scripts/visualization/live_viser/`), one target per viewer |
| `bake_robot.sh` | a robot's URDF -> USD cache for the kit-less Newton runs |
| `newton_py` | the Newton venv's python (with the C++ runtime it needs) |

Each script picks the interpreter from `--task` (`Isaacsimenvs-Cloth*` -> Newton, `.venv_isaaclab3`;
every other id -> PhysX, `.venv_isaacsim`), logs where it ran (host, commit, uncommitted changes,
GPU) and its peak GPU / host memory, and on PhysX retries a run whose simulator fails to start.
Their headers list the options.

```bash
experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment rigid_cloth_right_wuji \
    --checkpoint <prior.pth>
SMOKE=1 experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 \
    --experiment experiments/nov15_dr_delay/flat7RW_DR_delay.yaml --checkpoint <prior.pth>
CKPT=<pth> TAG=mypolicy INDEX=2 experiments/eval.sh
```

## On a cluster

The scripts know nothing about a particular cluster. A batch system only has to run one of them on a
GPU node from the repository root; arrays work through the index:

- `INDEX` (else `SLURM_ARRAY_TASK_ID`, else 0) picks the seed (`train.sh`: seed = index + 1) or the
  evaluation cell (`eval.sh`);
- `JOB_ID` (else `SLURM_ARRAY_JOB_ID` / `SLURM_JOB_ID`) goes into run names.

For example, three seeds with Slurm:

```bash
sbatch --array=0-2 --gres=gpu:1 --output=slurm_logs/px_train_%A_%a.out --wrap \
    "experiments/train.sh --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment rigid_cloth_right_wuji --checkpoint <prior.pth>"
```

Keep a cluster's own settings (partition, GPU type, nodes to avoid, chained submissions) in a local
`cluster/` directory at the repository root; it is git-ignored.

## Studies

`<date>_<study>/` holds the recipes and scripts of one study. Its README has the results. Pass a recipe with
`--experiment <path>` (format: `isaacsimenvs/tasks/cloth/config/README.md`).

| Study | Question | Outcome | Main result |
| --- | --- | --- | --- |
| [nov10_right_wuji_obs_dr](nov10_right_wuji_obs_dr/README.md) | base fold on the real setup's values | no result left | |
| [nov11_right_wuji_dr_ablation](nov11_right_wuji_dr_ablation/README.md) | which DR hurts training? | worked | each alone 96-99 %, observation DR 79 %, all together 40-60 % |
| [nov15_dr_delay](nov15_dr_delay/README.md) | delays and noise | worked | 78-99 % |
| [nov16_pointcloud_dagger](nov16_pointcloud_dagger/README.md) | point-cloud student by DAgger | used | start of the nov17 finetunes |
| [nov17_goal_pointcloud](nov17_goal_pointcloud/README.md) | goal as a point cloud | mixed | keypoint teacher 95 %, point-cloud RL from scratch at most 39 % |
| [nov17_pointcloud_rl](nov17_pointcloud_rl/README.md) | point-cloud RL | worked from a student | finetuned 96 %, from scratch at most 26 % |
| [nov21_pointcloud_real_dr](nov21_pointcloud_real_dr/README.md) | one real camera, DAgger | not evaluated | |
| [nov24_play_pc_rl](nov24_play_pc_rl/README.md) | RL straight from the Play student | worked | 97 % in place, 7 shapes |
| [nov25_better_rigidcloth](nov25_better_rigidcloth/README.md) | thin plastic plates, more creases | worked | 76-81 % after 18000-24000 epochs |
| [dec2_fold_families](dec2_fold_families/README.md) | six fold families, one policy | partly | 63 % overall, some families 2-4 % |
| [dec15_plate2_hold](dec15_plate2_hold/README.md) | hold a stiff plate with many fingers | failed | more fingers, fewer folds |
| [dec19_split_multifinger](dec19_split_multifinger/README.md) | pay progress by finger count | failed | no extra fingers |
| [dec19_pc_6families](dec19_pc_6families/README.md) | six families, the asked fold only | failed | 9-15 %, many folds from the wrong side |
| [dec20_pc_6families](dec20_pc_6families/README.md) | progress to a goal frozen on the table | failed | 0 % |
| [dec20_split_all_pc](dec20_split_all_pc/README.md) | all split designs, point cloud | failed | 0 % |
| [dec20_split_startlift](dec20_split_startlift/README.md) | extra reward for the first 30 deg | failed | 0 % from the prior |
| [dec21_angle_progress](dec21_angle_progress/README.md) | pay progress by crease angle | **worked** | split full fold 29-40 %, not every seed |
| [dec21_nothumb_lift](dec21_nothumb_lift/README.md) | scripted lift without the thumb | failed | reachable, but 0 lifts |
| [dec21_progress_goal](dec21_progress_goal/README.md) | box2 + split in place | **worked, part of the directions** | split 87 % at 2 cm within +- 60 deg |
| [dec22_goal180_angle_pc](dec22_goal180_angle_pc/README.md) | `goal180_angle` as a point-cloud policy, DAgger | **worked** | 48 % against the teacher's 49 % (6 cm), 3 % within 2 cm |
| [dec22_multifinger_finetune](dec22_multifinger_finetune/README.md) | more fingers by finetuning | not finished | |
| [dec22_reset_bank](dec22_reset_bank/README.md) | scripted states to start episodes from: hand at the sheet's edge, or the half lifted | used | the starts of dec27_agentReset |
| [dec23_hinge_bounce](dec23_hinge_bounce/README.md) | why do the plates spring around? | **solved** | the hinge spring was far too strong for the light sheets; hinges are now set from the weight they carry |
| [dec23_physics_hz](dec23_physics_hz/README.md) | physics at 480 instead of 120 Hz | failed | 120 Hz: 50 % folds after 15-16 h; 480 Hz: 4-11 % after 23 h |
| [dec26_new_plate_physics](dec26_new_plate_physics/README.md) | point-cloud RL on the new hinges | **worked** | epoch 12000, every piece folded: towards the robot 83 %, every direction 56 % |
| [dec27_agentReset](dec27_agentReset/README.md) | keypoint policy, episodes started from the reset bank | worked from the Play prior | at a 12 cm gate, from home: diag 75 %, strips 56 % |

Fold rates are training rates unless a README says otherwise: `episode_final/done_fold`, mean of the last 20 logged
points. Studies differ in success criterion and gate, so rates compare only within one table.

Some failed features were removed from the code on 2026-12-22. The code as it was then is on the local branch
`yiboc/2026-12-22_snapshot_before_cleanup`. On 2026-12-28 the fixed-sheet curriculum (`reset.fixed_sheet_curriculum`, dec26 and dec27) and
the velocity hand (`action.hand_speed_scale`, dec27) followed; that code is on `yiboc/2026-12-28_snapshot_before_cleanup`.
