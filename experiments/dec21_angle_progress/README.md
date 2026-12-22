# dec21_angle_progress

Fold a split sheet (designs d0, d1) all the way from a flat start, from the nov8 prior. Follows
`dec20_split_startlift`: every run there that started from the prior stayed at 0 folds for 4800 epochs (lift
angle about 1 deg), while dec19's `ungated`, with goals of 150 deg up, started folding at epoch ~1200. With a
goal near 180 deg the keypoint fold error hardly drops at the start of the fold: its first 10 deg are 0.4 % of
it. Recipe: `split_angle.yaml` (dec20's world as it ran: contact shell 5 +- 5 mm).

## What changed in the task

- `reward.fold_progress: angle`: the fold progress is paid per degree of the crease hinges' angle, read from
  the simulator (`RigidBackend.crease_angle`, the lagging hinge), `reward.angle_rew` (250) in all from flat to
  180 deg. `keypoint_error` (the default) is the fold error as before. Both x `multi_finger.progress_weights`.
- `reward.approach_target: far_edge`: the fingertip approach reward leads the four fingers to the middle of the
  moving half's far edge, instead of all five to the moving half's centre; the thumb gets no approach
  reward (far edge to the stationary half's centre is 0.83 x the side: 21 cm on a 25 cm sheet, and the hand
  spans 14 cm in 95 % of its flat poses, 20 cm at most).
- `episode_final/fold_angle_deg`: the episode's largest crease angle, logged in every mode.
- The goal angle with a contact shell. `closable_fold_angle` assumed the shells stop the fold short of 180 deg
  and set the goal there (157 - 180 deg by shell and size). Plate-plate contact is off whenever the shell is
  > 0, so nothing stops it: fixed, `[180, 180]` is now 180 deg at every shell.

## Checked in the simulator (`closure_probe.py`, 600 envs, no policy)

| | shell 5 +- 5 mm, before the fix | after the fix | shell 0 (plate-plate contact on) |
|---|---|---|---|
| goal angle | 157 - 180 deg | 180 deg | 180 deg |
| where a fold driven to 180 deg rests (median) | 180.0 deg | 180.0 deg | 180.0 deg |
| closed sheet within the goal's tolerance | 40 % (shell 0-2.5 mm: 98 %, 2.5-5: 52 %, 5-7.5: 1 %, 7.5-10: 0 %) | 99.5 % | 99.7 % |

The crease angle read from the joints against the angle of the grid points, hinges pinned at 30 / 90 / 150 /
180 deg: median difference under 0.002 deg; a positive joint angle folds up on all six shapes.
Results: `results/*.json`. A 5-epoch smoke of run 5's settings + `far_edge` ran through (job 457428).

## Runs (not submitted)

Two seeds each (`launch.sh`: ten jobs), 6000 epochs, 24576 envs, about 21 h (2000 epochs: 7 h). Hold: >= 3 fingers
for 120 steps, every run. A run whose `episode_final/fold_angle_deg` is still about 1 deg at epoch 2000 is stopped.

| run (wandb name) | goal | fold progress | paid with | approach target |
|---|---|---|---|---|
| `split_d0d1_goal150to180_keypointerr` | 150 - 180 deg | keypoint error | any finger count | moving half's centre |
| `split_d0d1_goal180_keypointerr` | 180 deg | keypoint error | any finger count | moving half's centre |
| `split_d0d1_goal180_angle` | 180 deg | angle | any finger count | moving half's centre |
| `split_d0d1_goal180_angle_faredge` | 180 deg | angle | any finger count | far edge (four fingers) |
| `split_d0d1_goal180_angle_graded3f_nothumb` | 180 deg | angle | x [0, 0.2, 0.5, 1] by the four other fingers on the moving half | moving half's centre |

```bash
cluster/submit.sh --time=28:00:00 env RUN_TAG=split_d0d1_goal180_angle_faredge experiments/train.sh \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec21_angle_progress/split_angle.yaml \
    --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth \
    env.reward.fold_progress=angle env.reward.approach_target=far_edge
```

The others: `'env.cloth.goal_angle_deg=[150,180]'` alone (goal150to180); nothing (goal180_keypointerr); drop
`approach_target` (angle: differs from goal180_keypointerr in the fold progress only); `env.reward.fold_progress=angle
'env.multi_finger.progress_weights=[0,0.2,0.5,1]' env.multi_finger.progress_thumb=false` (graded3f_nothumb).

A finger counted = pressing >= 0.1 N on the moving half, or the thumb on the stationary half.
`goal150to180` is not dec19's `ungated`: there the goal was drawn up to the formula's angle (157 - 180 deg).

## Results

Submitted 2026-12-21 20:31 UTC, seeds 1 and 2 as array tasks `_0` and `_1`:

| run | job |
|---|---|
| split_d0d1_goal150to180_keypointerr | 457743 |
| split_d0d1_goal180_keypointerr | 457744 |
| split_d0d1_goal180_angle | 457745 |
| split_d0d1_goal180_angle_faredge | 457746 |
| split_d0d1_goal180_angle_graded3f_nothumb | 457747 |

Results: (pending)
