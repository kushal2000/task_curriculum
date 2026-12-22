# Physics stability tests

Does the simulated sheet stay still, keep fingers on the right side, and survive a pinch, and which physics setting decides that?
Every test is one command, on any physics setup.

```bash
cp physics_tests/site.env.example physics_tests/site.env                 # once: your Python / container, SLURM partition, checkpoint
python3 physics_tests/run.py --list                                      # tests, groups, setups
python3 physics_tests/run.py --test strike_flap --setup yibo --quick     # first check that it runs (on a GPU node)
python3 physics_tests/run.py --group contact,rest --setup yibo,kushal --submit     # SLURM, one job per test
python3 physics_tests/run.py --report                                    # tables of everything finished
```

| flag | |
|---|---|
| `--test`, `--group` | comma lists; `--group all` is everything |
| `--setup` | comma list of setups (default `yibo,kushal`); `yibo__all` = yibo and its ten one-setting variants; or a path to your own `.yaml` |
| `--quick` | few envs: does it run. Too few for conclusions; kept apart as `+quick` |
| `--submit` / nothing | SLURM / run here, one after another |
| `--tag NAME -- ...` | pass anything to the test itself, e.g. Hydra overrides, and name the result |
| `--force` | redo results that exist (otherwise skipped, so a preempted job continues) |
| `--dry-run` | print the commands |

Results: `outputs/physics_tests/<test>/<setup>.json` or `.npz`, with the full log beside it.

## Tests

| group | test | question | script |
|---|---|---|---|
| params | `params` | what does PhysX really hold? run this first for a new setup | `rigid/dump_params.py` |
| contact | `strike_table`, `strike_flap`, `press` | does a scripted fingertip pass through a plate, how deep does it sink? | `rigid/finger_scenes.py` |
| rest | `flat`, `folded` | does a sheet left alone lie still and stay shut? | `isaacsimenvs/tasks/cloth/tests/rest_jitter_check.py` |
| rest | `stack` | does it fold both ways, does the folded ply lie one slab up? | `isaacsimenvs/tasks/cloth/tests/hinge_collision_check.py` |
| grasp | `pinch` | can the Wuji hand hold an edge pinch, no policy? | `experiments/dec03_physics_stability/pinch_test.py` |
| policy | `policy` | while a trained policy folds: do fingers go through or into the plates, how hard do the fingertips press, how often do hand joints jump (> 5° in a policy step, uncommanded)? needs a checkpoint | `experiments/dec03_physics_stability/stability_probe.py` |
| vbd | `vbd_press`, `vbd_pinch`, `vbd_fold`, `vbd_foldline`, `vbd_droop` | deformable VBD cloth with scripted pads, no robot | `vbd/` |
| mujoco | `mujoco3`, `mujoco4` | the contact scenes in plain MuJoCo Warp 3.11 and 4.1 | `mujoco/` ([results so far](mujoco/README.md)) |

Each script's docstring defines its measurements. There are no pass / fail thresholds: compare a setup with its base.
`ok` from the runner means the test finished and wrote its result, not that the physics is good.

## Setups (groups params to policy)

`setups/yibo.yaml` and `setups/kushal.yaml` are the two physics we train with; everything that is not cloth physics (hand, task,
success rule) is shared, in `setups/common.yaml`. `setups/arms/<base>__<x>.yaml` changes one setting to the other side's value:

| setting | yibo | kushal |
|---|---|---|
| `timestep` | 120 Hz | 480 Hz |
| `density` | 1-10 kg/m^2 | 0.06-1.5 kg/m^2 |
| `shell` (contact radius) | 0-10 mm | none |
| `margin` (contact offset beyond the shell) | 2 mm | 0.5 mm |
| `thickness` | 1 mm | 1, 3, 5 mm |
| `damping`, `yield` | damped, armature 1e-3, creases yield at 20-45 deg | light damping, no yield |
| `layer` / `nolayer` | hinged plates do not collide | they collide |
| `friction`, `hingeplace` | see the files | see the files |

`*_trained.yaml` are the two setups with their own hand, sheets and task settings, as trained.

**Try your own**: copy an arm, edit it, pass its path. Or override in place:

```bash
python3 physics_tests/run.py --group rest,grasp --setup kushal --tag dt960 --submit -- env.sim.dt=0.00104166667 env.decimation=16
```

Keep `dt x decimation` at 1/60 s. `contact` builds its own small scene and does not read recipes: it knows the named setups, skips
settings that do not exist there, and takes flags instead (`--tag hz960 -- --hz 960`; also `--margin --shells --thick --weights`).

## Needs

- Isaac Sim 5.1 for params, contact, rest, grasp, policy; the Newton venv (`docs/installation/install_isaaclab3.sh`) for vbd and
  mujoco; its MuJoCo 4.1 overlay for `mujoco4` (`mujoco/README.md`).
- Not in git: the policy checkpoint (`PHYS_POLICY_CKPT`, with its `student_env.json`). Every other group runs without one.
- Some cluster nodes list a GPU that does not start, and the simulator then crawls on the CPU. The runner checks and stops; add
  such nodes to `--exclude` in `PHYS_SBATCH_ARGS`.

## Not here

- Robot + VBD cloth probes (thumb jumps, finger force, pierces): they need the VBD backend of branch `cloth-physics`
  (`isaacsimenvs/tasks/cloth/tools/`, sweeps in `experiments/nov24_thumb_drive_swap/`; the newest edits are not pushed yet). `vbd/` here is copied from there and stands alone.
- MuJoCo with the robot and a policy, including the finger-force test (force on every finger link and its sudden jumps, each
  solver step; `robot_eval_force.py`, not pushed yet), and the engine speed runs.
