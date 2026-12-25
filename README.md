# task_curriculum (left-hand deployment branch)

This branch holds what the real Flexiv Rizon 4s + Wuji Hand 2 deployment needs. That is the Play (SimToolReal) training task in Isaac Sim (Isaac Lab), the joint-reach test task, and the deploy code that runs their policies on the robot. Play is the tool-manipulation task from [play2perfect](https://github.com/kushal2000/play2perfect), in which a hand moves a tool through a sequence of goal poses. Policies are trained on a training branch (for the left hand, `joy_left_train`) and run here.

## Tasks

| Task | id | What it is |
|------|----|-----------|
| Play | `Isaacsimenvs-Play-Direct-v0` | play2perfect's base env on the Kuka + Sharpa robot, kept so the released checkpoints load unchanged |
| Play on Flexiv + Wuji | `Isaacsimenvs-PlayFlexivWuji-Direct-v0`, `Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0` | Play on the deployment robot, with vendor or human-like hand joint limits |
| Play variants | `Isaacsimenvs-PlayFlexivSharpa-Direct-v0`, `Isaacsimenvs-PlaySelfCollision-Direct-v0` | Play on the Flexiv arm with the Sharpa hand, and Play with robot self-collision on |
| Joint reach | `Isaacsimenvs-JointReachFlexivWujiHumanLike-Direct-v0` | A deployment test that drives the robot to commanded joint configurations through the Play action pipeline |

## Project structure

```
task_curriculum/
├── isaacsimenvs/
│   ├── train.py              # single training entry point
│   ├── cfg/{task,train,experiment,robot}/   # task YAMLs, rl_games configs, run recipes, robot overlays
│   ├── eval/                 # episodes.py (goals per episode), viser_play.py, joint-reach eval and spec export
│   └── tasks/
│       ├── play/             # play2perfect base env and its robots
│       └── joint_reach/      # the joint-reach test task
├── deploy/                   # real-robot code: simtoolreal/, joint_reach/, perception/, calibration/, nodes/, utils/
├── rl_games/                 # vendored fork (PPO + SAPG)
├── assets/                   # Flexiv + Wuji and Kuka + Sharpa robots, tables
├── scripts/flexiv_wuji/      # robot asset fetch and offline robot checks
├── third_party/              # aioflexiv, aiowuji (robot drivers, git submodules)
├── experiments/check_registration.py
├── tests/                    # Kit-free unit tests
└── docs/
```

The deploy side starts at [deploy/simtoolreal/README.md](deploy/simtoolreal/README.md).

## Installation

Simulation needs the setup in [docs/isaacsim_installation.md](docs/isaacsim_installation.md). That is Python 3.11, `uv`, a `.venv_isaacsim/`, `isaaclab[isaacsim,all]==2.3.2.post1`, `-e ./rl_games/`, then `-e . --no-deps`. Keep the pins exact.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
```

The deploy code runs in its own `.venv_deploy/` (requirements in `deploy_reqs.txt`) and needs no Isaac Sim.

## Running

```bash
.venv_isaacsim/bin/python isaacsimenvs/train.py \
  --task Isaacsimenvs-PlayFlexivWujiHumanLike-Direct-v0 \
  --agent rl_games_sapg_cfg_entry_point --headless \
  env.scene.num_envs=8192
```

For a smoke test at small scale, shrink `num_envs` and `minibatch_size` together, because `num_actors * horizon_length` must be divisible by `minibatch_size`.

```bash
.venv_isaacsim/bin/python isaacsimenvs/train.py \
  --task Isaacsimenvs-Play-Direct-v0 --headless \
  env.scene.num_envs=64 \
  agent.params.config.minibatch_size=256 \
  agent.params.config.max_epochs=2
```

## Tests

```bash
.venv_isaacsim/bin/python -m pytest tests/ -q     # no Kit, no GPU
```

The modules under test are free of Isaac imports, and `tests/conftest.py` loads them by file path so the package `__init__` chain (which needs a booted Kit) never runs. `test_config_overlays.py` checks statically that every key in every task YAML and run recipe names a real config field. Without it, a typo would only surface after Kit has booted.

Registration and scene setup need Kit and have their own check.

```bash
.venv_isaacsim/bin/python experiments/check_registration.py          # ids resolve
.venv_isaacsim/bin/python experiments/check_registration.py --make   # + build each scene
```

## Formatting

```bash
./format.sh     # ruff check --fix + ruff format, then xmllint over assets/**/*.urdf
```

## Acknowledgements

Environment scaffolding, the `rl_games` SAPG fork, and the Kuka + Sharpa assets come from [play2perfect](https://github.com/kushal2000/play2perfect).
