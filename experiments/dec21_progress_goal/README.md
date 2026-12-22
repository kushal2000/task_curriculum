# dec21_progress_goal

Get box2 and split to fold to the goal in place with a point-cloud policy, after dec20's reward failed.

**Outcome: worked, for part of the directions.** The best split policy folds all five designs in place (2 cm) at **87 %**, for goals within 60 deg of the direction it folds best (230 deg). Folds towards the robot (0-90 deg) are still unsolved.

**Best checkpoints**

| policy | goals | gate | fold rate | file |
|---|---|---|---|---|
| split only (round 5) | 230 +- 60 deg | 2 cm | 87 % | `outputs/2026-12-22/04-02-52/0_pc_split_angle_meanpieces_sector120_from_r4/nn/last_*_ep_4000_*.pth` |
| box2 + split (round 9) | 230 +- 150 deg | 9 cm | box2 61 %, split 54 % | `outputs/2026-12-22/09-58-04/0_pc_box2split_angle_meanpieces_sector300_gate9_from_r8_4gpu/nn/periodic_*_ep_1100.pth` |

Directions are where the moving half travels, in the env frame: 270 = away from the robot, 180 = to its right, 0 = to its left, 90 = towards it.

## What worked

1. **Pay by crease angle** (`fold_progress: angle`), only while the stationary half tilts less than 30 deg.
2. **Start from a policy that folds** (dec19 box2split), and train only on directions it can fold. Then widen the range step by step.
3. **Average the angle over split's pieces** (`angle_pieces: mean`). With the lagging piece only, a fold with one piece left behind earned nothing.
4. **Train split without box2 first.** At the same gate split was about 2 x better than with box2.

## What failed

- `follow` and `follow_upright`: progress towards a goal that follows the stationary half. 0 folds at 1000 epochs. The first stops moving the sheet, the second pushes it off the table. Both are removed from the code.
- Training on every direction at once: split stays at 5 % (round 2).

## Rounds

All with one seed. Fold rates are for box2 / split at the gate shown.

| round | run | from | goals | result |
|---|---|---|---|---|
| 0 | `progress_follow_tilt30`, `_upright` | Play prior | all | 0 % |
| 1 | `angle_tilt30_offtable10cm` | Play prior | all | 4.4 / 0.2 % at epoch 1000, better than dec19 at that epoch |
| 2 | `..._from_dec19` | dec19 ep 3000 | all | 27 / 5 %, 12 cm, flat |
| 3 | `..._sector120_from_dec19` | dec19 ep 3000 | +- 60 deg | 67 / 12 %, 12 cm |
| 4 | `meanpieces_sector120_from_r3` | round 3 ep 500 | +- 60 deg | 54 / 22 %, 3 cm |
| 5 | `split_..._sector120_from_r4` | round 4 ep 800 | +- 60 deg | split 87 %, 2 cm, epoch 4000 |
| 6 | `meanpieces_sector180_from_r4` | round 4 ep 1700 | +- 90 deg | 46 / 21 %, 4 cm |
| 7 | `meanpieces_sector180_from_r5` | round 5 ep 900 | +- 90 deg | 38 / 31 %, 2 cm, flat |
| 8 | `sector240_gate9_from_r7` | round 7 ep 200 | +- 120 deg | 69 / 61 %, gate held at 9 cm |
| 9 | `sector300_gate9_from_r8` | round 8 ep 700 | +- 150 deg | 61 / 54 %, gate held at 9 cm |

Round 10 (`finger_side.sh`: the finger policy of `dec21_angle_progress` on directions around 50 deg) was never launched.

## Fold rate by direction

Every direction tested, whatever the training range. Round 5 at the 12 cm gate, round 9 (epoch 600) at 9 cm.

| direction (deg) | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| round 5, box2 | 0 | 0 | 0 | 1 | 8 | 43 | 82 | 95 | 96 | 86 | 18 | 0 |
| round 5, split | 0 | 0 | 0 | 0 | 8 | 39 | 74 | 86 | 85 | 62 | 11 | 0 |
| round 9, box2 | 0 | 0 | 2 | 13 | 39 | 79 | 95 | 97 | 97 | 94 | 77 | 24 |
| round 9, split | 0 | 0 | 2 | 10 | 31 | 67 | 85 | 91 | 90 | 83 | 63 | 15 |

- In its bad directions round 5 still closes the sheet, but from the wrong side.
- Widening in steps moves the edge outwards on both sides. Holding the gate at 9 cm costs precision: 10-13 % of round 8's good folds are within 2 cm, against 28-35 % for round 5.

## Which finger turns the plates

Share of the work on the plates, and fold rate by direction seen from the robot (`probe_turning.py`, 2048 episodes):

| policy | thumb | index | middle | little | away | right | left | towards |
|---|---|---|---|---|---|---|---|---|
| round 9 (epoch 900) | 99 % | 0 | 0 | 0 | 89 % | 76 % | 15 % | 8 % |
| `goal180_angle` seed 2 (dec21_angle_progress) | 2 % | 25 % | 50 % | 23 % | 3 % | 12 % | 36 % | 57 % |

The thumb policy and the finger policy fold opposite directions, and neither changes fingers in its bad ones. Widening the thumb policy is therefore unlikely to cover the rest. The two rows' levels do not compare: different gates and sheets.

## Hardware

4 x RTX 5090 takes 5.1 s per epoch, 1 x RTX PRO 6000 takes 10.9 s. The 4-GPU run needed about 2 x the epochs for the same result (round 9, one seed each), so neither is clearly faster.

## Run

```bash
RUN=<case in run.sh> [HW=pro6000] experiments/dec21_progress_goal/launch.sh
TAG=<name> CKPT=<pth> experiments/dec21_progress_goal/probe_attempts.sh   # why episodes fail, by direction
TAG=<name> CKPT=<pth> experiments/dec21_progress_goal/probe_turning.sh    # which finger turns the plates
TAG=<name> CKPT=<pth> experiments/dec21_progress_goal/record_episodes.sh  # then render_episode.py for a video
```

Round 0 and round 10 run only from branch `yiboc/2026-12-22_snapshot_before_cleanup`.
