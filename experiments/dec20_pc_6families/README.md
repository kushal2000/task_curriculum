# dec20_pc_6families: the six families and box2+split with the fold progress reward on the frozen goal

Task `Isaacsimenvs-RigidCloth-Direct-v0`, Flexiv Rizon 4s + right Wuji hand, point-cloud observations (64 live +
64 goal points), SAPG, one seed. Start: the Play point-cloud prior `play_pc_real_rl_from_dagger_ep55000_fp16.pth`
(from `outputs/intersect_start/rlDagger/`, with our `student_env.json`), actor frozen 50 epochs.

## Why

The dec19 runs (`dec19_pc_6families`) reached about 10% folds in 3000 epochs. A probe of what `surface_ordered`
rejects found that 41% of the folds the policy made were the wrong side: the stationary half folded over the moving
one. The fold progress reward was the designated fold error, whose frame follows the stationary half even when it is
turned over, so it paid those folds in full. It also measured only the moving half's 4 corners, so split's middle
strip was never asked to fold.

## Environment (pc_6families.yaml)

`dec19_pc_6families/pc_6families.yaml` with two changes:

- Fold progress reward (`task.py` `ClothTask.progress_error`, on with `success: surface_ordered`): 1500 x the drop
  of the best-so-far distance to the frozen goal (`termination.surface.ref_step` 12), without alignment: the
  farthest particle of the moving piece from its own place there plus the farthest of the rest. The wrong side's
  fold stays twice as far as the flat sheet, and no rigid move of the flat sheet gets closer than it.
  Nothing is paid before the goal is frozen.
- No epoch cap. A run ends once every family folds at >= 60% over the last 200 epochs (rank 0's envs) AND the gate
  and off-table curricula are at their last stage (2 cm, 0 cm): `train.py --stop_at_last_stage`.

Unchanged: success `surface_ordered` held 10 steps, airborne end at 1 cm, camera DR without extrinsic errors, plate2
material, hinge DR, gate 12 -> 2 cm and off-table inf -> 0 cm from their loosest stage, lr 8.8e-6.

## Runs

Local folders carry a leading `0_` (SAPG reads it as the policy index); wandb names do not. wandb group
`dec20_pc_6families`.

| run | pool | hardware |
|---|---|---|
| `pc_6families_joint` | all six, equal shares | 1 x RTX PRO 6000, 24576 envs |
| `pc_box2split` | box2, split | 4 x RTX 5090, 6144 envs per rank (`PC_PARAM_AVERAGE=1`), curricula windows per rank |

`pc_6families_joint` has the same name as the dec19 run; the wandb group tells them apart.

```bash
RUN=joint     experiments/dec20_pc_6families/launch.sh
RUN=box2split experiments/dec20_pc_6families/launch.sh
SMOKE=1 RUN=... experiments/dec20_pc_6families/launch.sh
RESUME=outputs/<date>/<time>/0_<name> RUN=... experiments/dec20_pc_6families/launch.sh   # past the 7-day limit
```

## Results

**First attempt (jobs 457145 joint, 457146 box2split; cancelled at epochs 465 / 1152).** The progress distance
was the farthest particle of the whole sheet. Sliding the flat sheet half its length towards the goal halves it,
and the policies took that: at epoch 1000 box2split earned 106 per episode from fold progress (dec19 at the same
epoch: 14) with box2 folding 0.7% and split 0%, and the stationary half ended episodes 13 cm from its start (dec19:
9 cm); joint, 93 per episode and 0 folds. Fixed by measuring the two halves separately and adding them.

**Second attempt (jobs 457343 joint, 457344 box2split)**, with the two-half distance.
Cancelled after 19 h, at epochs 5075 (joint) and 13500 (box2split), both curricula still at stage 0.
The slide exploit is gone, but so is the progress: the Play prior pushes the sheet ~6 cm at the start, the
stationary half's share of the sum grows by that much, and lifting the flap no longer beats the best error
yet. Fold progress fell to 0.03 per episode (dec19: 7.3). With only the fold bonus left, the policies learned
to hold the sheet without folding it:

| run | epochs | folds (every family) | fall | timeout |
|---|---|---|---|---|
| joint | 0-200 | 0.01-0.15% | 9.3% | 90.7% |
| joint | last 250 before 5075 | <= 0.005% | 0.4% | 99.6% |
| box2split | 0-200 | box2 0.16%, split 0.01% | 11% | 89% |
| box2split | last 250 before 13500 | 0 | 0.3% | 99.7% |

Nothing changed after epoch ~1000. Proposed next: progress back on the designated fold error (moving-half
particles), paid only while the stationary half tilts less than ~30 deg.
