# dec20_split_all_pc: every split design, full fold, point-cloud actor

Fold a split sheet all the way from a flat start, in place, on all five split designs (d0-d4), with a
point-cloud actor. `dec20_split_startlift`'s ungated task (stiff elastic hinges, 3-finger hold for 120 steps)
with `dec19_pc_6families`' observation, success criterion (`surface_ordered`, 1 cm) and trainer. One run, one seed. Recipe: `split_all_pc.yaml`
(the settings are in its header).

| run (wandb name) | pool | starts from | fold progress reward | hold |
|---|---|---|---|---|
| `pc_split_d0to4_fullfold_hold3f_ungated` | split d0-d4 | Play point-cloud prior, actor frozen 50 epochs | any finger count | >= 3 fingers, 120 steps |

Prior: `outputs/intersect_start/rlDagger/play_pc_real_rl_from_dagger_ep55000_fp16.pth`. SAPG, 4 x gpu_5090
nodes, 6144 envs per rank (24576 in all), `PC_PARAM_AVERAGE=1`, 6000 epochs. Local folder `0_<name>`.

```bash
experiments/dec20_split_all_pc/launch.sh
SMOKE=1 experiments/dec20_split_all_pc/launch.sh   # 1536 envs per rank, 10 epochs
```

## What is new against the earlier split runs

- **Success is `surface_ordered`, 1 cm**: each of the 49 particles within 1 cm of its own place in the goal sheet
  (the 180 deg fold, frozen at step 12). The split runs before asked the moving half's four corners to be within
  the chord of 5 deg of a goal at the angle the contact shells close to (156-180 deg).
- **The fold progress reward measures the same frozen goal**: the farthest of the 49 particles from its own
  place there, as the sheet lies (`task.py progress_error`, 12-20). The split runs before paid on the moving
  half's four corners, which are on the two outer pieces: d2 and d4's middle piece (three moving pieces) was
  not paid for. The logged designated fold error is over the moving half's 21 particles
  (`cloth.fold_error_points: moving_half`).
- **d2, d3, d4 are in the pool** (d2, d4: three moving pieces; d3, d4: three stationary pieces).
- **Point-cloud observation** instead of keypoints: 64 live + 64 goal points (the folded goal
  sheet). The slits have no width: a flat split sheet's cloud is a plain sheet's.

## What to look at

- Per design: `<run>/shape_stats.jsonl` (every 25 epochs). In the dec19 point-cloud runs (soft hinges, 10-step
  hold) d2 and d4 folded 3-8x less often than d0.
- First rollouts (wandb, epoch 0 and every 500): d3 / d4's left pieces hang off right pieces only; whether they
  lift when the right ones fold is not checked.
- The count behind the hold is per half, not per piece: three fingers on one piece count.

## Results

(pending)
