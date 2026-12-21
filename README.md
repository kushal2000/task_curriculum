# realworld_rl: Play pretraining

Pretrains Play, goal-pose object manipulation, on a Flexiv Rizon 4s with a left or right Wuji
Hand 2, in Isaac Sim (Isaac Lab) with the vendored `rl_games` PPO / SAPG.

| Task | id |
|------|----|
| Play, left hand | `Isaacsimenvs-PlayFlexivLeftWuji-Direct-v0` |
| Play, right hand | `Isaacsimenvs-PlayFlexivRightWuji-Direct-v0` |

## The robots

Everything about a robot is in two files under `assets/flexiv_wuji/`:

- `flexiv_{left,right}_wuji.urdf`: links, joint limits, collision geometry
- `flexiv_{left,right}_wuji.yaml`: PD gains, identified hand dynamics (torque constants, armature,
  friction, passive spring), home pose, palm and fingertip points

`isaacsimenvs/tasks/play/robots.py` loads them. `table.urdf` is the table: the foam pad on the real
lab table, one box. Both tasks share `cfg/task/Play.yaml`, which places the table.

The left hand's dynamics are provisional: its torque constants are its own, the rest is copied from
the right hand.

## Layout

```
isaacsimenvs/
├── train.py            # training entry point
├── cfg/{task,train}/   # Play.yaml; PlayPPO.yaml, PlaySAPG.yaml
├── tasks/play/         # the env
├── eval/               # score (episodes, dextoolbench) and view (viser_play) checkpoints
└── utils/
rl_games/               # vendored fork (PPO + SAPG)
assets/flexiv_wuji/     # the two robots: a URDF and a YAML each, plus meshes
assets/urdf/            # the real lab table
experiments/            # task registration check
```

## Installation

See [docs/isaacsim_installation.md](docs/isaacsim_installation.md). Keep the pins exact.

## Running

```bash
export OMNI_KIT_ACCEPT_EULA=YES

.venv_isaacsim/bin/python isaacsimenvs/train.py \
  --task Isaacsimenvs-PlayFlexivRightWuji-Direct-v0 \
  --agent rl_games_sapg_cfg_entry_point --headless --exp_name right_dr \
  env.scene.num_envs=8192
```

`--exp_name` defaults to the task (`PlayFlexivRightWuji`).

The policy sees the tool one of two ways, `env.obs.mode`:

- `keypoints` (default): the tool's 4 keypoints, rotation and scale, relative to the palm and the goal.
- `pointcloud`: what the two real D415 depth cameras see of the tool (`isaacsimenvs/tasks/play/perception/`:
  occlusion by the robot and the tool itself, depth noise, drops, delay, a crop box over the table),
  plus clean points on the tool at the goal pose, each encoded by a PointNet in front of the LSTM.
  Success is then the two-sided (Hausdorff) distance between the tool's surface and its goal surface,
  so a goal reached through a symmetry of the tool counts. The camera extrinsics are in each robot's
  YAML (`cameras:`); the options are `env.obs.pointcloud.*` (`cfg/task/Play.yaml`).

## Logs

Everything a run writes goes under `train_dir/` (not in git):

```
train_dir/rl_training/<date>_<exp_name>/<time>/   training: config, checkpoints (0_<name>/nn), tensorboard, viewers
train_dir/tests/<date>_<exp_name>/<time>/         train.py --log_group tests: smoke runs, safe to delete
train_dir/eval/<tool>/<date>/<time>/              episodes.py, dextoolbench.py, viser_play.py and their results
```

The interactive viewer fetches the robot's URDF and meshes from GitHub, so push the branch before
training with `--capture_viewer`.

## Checks

Unit tests of the Play task's Kit-free parts (the point-cloud camera model, tool and robot surfaces,
the point-cloud network), a few seconds:

```bash
OMNI_KIT_ACCEPT_EULA=YES .venv_isaacsim/bin/python -m pytest isaacsimenvs/tasks/play/tests
```

After changing a robot file or the task, check that both tasks still build:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
.venv_isaacsim/bin/python experiments/check_registration.py          # task ids resolve
.venv_isaacsim/bin/python experiments/check_registration.py --make   # + build each scene
```

`./format.sh` runs ruff, and xmllint over the URDFs.

## Cluster

`experiments/common_scripts/` has Slurm submit files for training and evaluation on the portal
cluster (its README has examples).

## Acknowledgements

Environment scaffolding, the `rl_games` SAPG fork, and Play come from
[play2perfect](https://github.com/kushal2000/play2perfect).
