# dec21_progress_goal: the fold progress reward on a goal that follows the stationary half

`dec20_pc_6families`' box2split stopped folding: its progress reward measured both halves on a goal frozen on the
table, so any push of the sheet raised the error and the reward was never paid (0.01 per episode after 13500 epochs,
0 folds). `dec19_pc_6families`' reward (the four corners against a goal on the stationary half's live pose) did fold
(box2 20 %, split 2.4 % at epoch 2975), but paid the fold made from the wrong side in full.

Same recipe, prior, seed and hardware (4 x RTX 5090, 6144 envs per rank) as those two; 3000 epochs like dec19.
Both runs score every particle of the moving half, against the goal carried on the stationary half.

| run | `reward.progress_goal` | wrong-side fold earns (of a full fold, by hand-made geometry, `test_progress_goal.py`) |
|---|---|---|
| `pc_box2split_progress_follow_tilt30` | `follow`, paid only while the stationary half tilts < 30 deg | under 4 % |
| `pc_box2split_progress_follow_upright` | `follow_upright`: follows its position and heading, stays horizontal | 50 % |

    RUN=tilt30 experiments/dec21_progress_goal/launch.sh
    RUN=upright experiments/dec21_progress_goal/launch.sh

Compare with dec19's box2split at the same epoch: `segment/fold_rate_box2`, `_split`, `episode_cumulative/keypoint_rew`,
and `episode_final/done_fold_designated` minus `done_fold` (folds the old criterion takes and `surface_ordered` does not:
mostly the wrong side).

## Results

Jobs 458130 (tilt30) and 458136 (upright), one seed each. (458122, upright, hung at start: a PhysX GPU crash on one rank.)
Neither folds at epoch 1000 (means over 50 epochs):

| at epoch 1000 | dec19 box2split | tilt30 | upright |
|---|---|---|---|
| fold (`done_fold`) | 0.69 % | 0 | 0.01 % |
| fold progress reward per episode | 14.9 | 0.8 | 60.6 |
| episode ends | timeout 92 % | timeout 99 % | sheet off the table (`done_fall`) 98 % |

tilt30 stops moving the sheet, as dec20 did. upright pushes the sheet off the table: the progress reward pays for it.
Both cancelled 2026-12-21 at Yibo's request.

### Third run: `pc_box2split_angle_tilt30_offtable10cm` (RUN=angle_tilt30, job 458740)

`fold_progress: angle` (every degree of the crease pays the same, 250 for 180 deg), paid only while the stationary half
tilts < 30 deg and the moving half does not droop below its plane; the sheet may reach 10 cm past the table's edge from the
start (dec19 / dec20: no limit at stage 0). By hand-made geometry: wrong side 17 % at most, a tipped flat sheet 0, a
half hanging over the edge 0. Results so far, epochs 900-1000
(from `shape_stats.jsonl`, rank 0): box2 folds 4.4 % (dec19 at the same epochs: 1.6 %), split 0.19 % (0.085 %), off the table
about 2 %. Still rising; the final comparison is at epoch 3000 (dec19: box2 20 %, split 2.4 %).

458740 was stopped at epoch 1471 (overall fold rate 4.5 %, crease angle 15.6 deg) to free its nodes.

## Why most episodes fail: the policy folds one way only (`probe_attempts.py`, 2026-12-22)

Folds by the direction the goal carries the moving half (env frame, 30 deg bins, `fold %`; ~8000 box2 and ~7500 split episodes of
dec19's epoch-3000 policy, gate 12 cm):

| direction | 0-150 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|
| box2 | 0 | 10 | 58 | 78 | 71 | 41 | 5 | 0 |
| split | 0 | 1 | 8 | 13 | 9 | 5 | 1 | 0 |

Elsewhere it closes box2 all the same (66-88 % reach 150 deg for 0-120 deg), from the wrong side. Round 1's policy has the same pattern.
Size, mass, stiffness, start position matter little; thin contact shells (< 2 mm) and sheets over 22 cm are somewhat harder.
Folds end a median 5 cm from in place, 4 % within 2 cm.

| run | start | goals | job |
|---|---|---|---|
| `..._offtable10cm_from_dec19` | dec19 box2split ep 3000 | every direction | 459142 (1 x PRO 6000) |
| `..._sector120_from_dec19` | dec19 box2split ep 3000 | 230 +- 60 deg | 459171 |

Plan: get the in-place gate to 2 cm inside the sector, then widen it.

### Rounds 2-4 (2026-12-22)

459142 (every direction), epoch 350-400: box2 24.8 %, split 4.8 %. 459171 (sector), epoch 450-500: box2 67 %, split 11.6 %, gate still at
12 cm; stopped at ~epoch 590 for round 4. Its off-table limit had tightened to 0 cm by epoch ~150 (fold rate > 30 %), and 40 % of the
episodes then ended there (split 47-73 %, sheets over 20 cm most). Split: some piece passes 90 deg in 67-79 % of the episodes, all of
them in 10-40 %; the lagging-piece angle paid nothing for the others.

Round 4, `pc_box2split_angle_meanpieces_sector120_from_r3` (459413, from 459171's epoch 500): `reward.angle_pieces: mean`, off-table
allowance 10 cm throughout, box2 : split = 1 : 2, the gate advances at 40 %.
Epoch 300-450: box2 66.0 %, split 15.3 %, gate at 9 cm since epoch ~50. Overall fold rate 35 %, off-table 14 %, timeout 47 %.

459142 (every direction) at epoch 600-750: box2 27.2 %, split 4.8 %; split flat since epoch 450.

Round 4 continued: gate at 6 cm since epoch ~560; epoch 700-800 (6 cm gate) box2 50.5 %, split 12.8 %, both rising again after the drop
the tighter gate caused; mean drift 8.6 cm (11.6 at the start), off-table 9 %.

459142 (every direction) stopped at ~epoch 850: flat at box2 27 %, split 5 %.

Probe of round 4 at epoch 500 (12 cm gate, no off-table end, so not comparable with the training rates): box2 85 %; split d0 47,
d1 24, d2 9, d3 25, d4 19 %. Split time-outs: 82 % never have every piece past 150 deg at once; only 16 % ever get the shape right.
Box2 time-outs: 57 % get the shape right but more than 12 cm from in place. Folds at the 12 cm gate end 6-7 cm from in place (median);
2-3 % are within 2 cm. Split over 22 cm folds 8 %, under 16 cm 32-40 %.

Round 5, `pc_split_angle_meanpieces_sector120_from_r4` (459725, 1 x PRO 6000, from round 4's epoch 800): split only, everything else as
round 4 (its gate restarts at 12 cm). Question: can all the pieces be learned when box2 does not compete? Round 4 keeps running beside it.

Round 4 at epoch 1000-1200 (6 cm gate): box2 61.9 %, split 19.8 %; gate at 4 cm since epoch ~1215; epoch 1400-1600 (4 cm): box2 49.7 %,
split 16.4 %. Mean drift 4.7 cm, off-table 2 %.

Round 5 (split only) at the same 6 cm gate, epoch 400-425: 40.4 % (d0-d4: 53 / 42 / 28 / 42 / 35), about 2 x round 4's split. Gate at 4 cm
from epoch ~450: 26.8 % in the first window. One seed each, training rollouts, not an independent evaluation.

Round 6, `pc_box2split_angle_meanpieces_sector180_from_r4` (460011, 1 x PRO 6000, from round 4's epoch 1700): goals within 230 +- 90 deg.

11:40 UTC: round 4 gate at 3 cm since epoch ~2085 (4 cm at epoch 2000: box2 58.9 %, split 23.5 %; 3 cm at 2200: 47.7 / 18.8 %).
Round 5 gate at 3 cm since epoch ~660, epoch 775: split 32.0 %. Round 6 (230 +- 90 deg) epoch 200, 6 cm gate: box2 55.4 %, split 28.3 %.

12:10 UTC: round 5 reached the last gate (2 cm) at epoch ~875: 40.3 % at 3 cm just before (epoch 850), 28.8 % at 2 cm (epoch 950; d0-d4:
34 / 32 / 21 / 32 / 25). Round 4 at 3 cm, epoch 2550: box2 54.4 %, split 22.1 %; stopped there to free its nodes (`round4_last.pth`, ep 2500).
Round 6 at 4 cm, epoch 375: box2 40.3 %, split 17.6 %.

Round 7, `pc_box2split_angle_meanpieces_sector180_from_r5` (460030, 4 x 5090, from round 5's epoch 900): box2 back, box2 : split = 1 : 5,
goals within 230 +- 90 deg, gate from 12 cm.

12:30 UTC: round 7 keeps box2 (epoch 25, 12 cm: box2 78.9 %, split 65.6 %); at 4 cm, epoch 150: 39.9 / 38.1 %. Round 6 at 4 cm, epoch 475:
46.0 / 20.8 %, stopped (460011). Round 5 at 2 cm, epoch 1050: split 33.3 %.

Probe of round 5's epoch 900 over every direction (12 cm gate, episodes > 30 steps), fold %:

| direction | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box2 | 0 | 0 | 0 | 1 | 8 | 43 | 82 | 95 | 96 | 86 | 18 | 0 |
| split | 0 | 0 | 0 | 0 | 8 | 39 | 74 | 86 | 85 | 62 | 11 | 0 |

At 0-90 deg it still closes every piece (box2 69-92 % at 0-60 deg, split 50-70 %), from the opposite side. 28-35 % of the folds at
210-270 deg are within 2 cm, 0-9 % towards the edges (split 17 % at 180).

Round 8, `pc_box2split_angle_meanpieces_sector240_gate9_from_r7` (460051, 1 x PRO 6000, from round 7's epoch 200): 230 +- 120 deg,
gate held at 9 cm.

13:25 UTC: round 5 at 2 cm, epoch 1350: split 42.4 %. Round 7 at 3 cm, epoch 600: box2 41.7 %, split 39.4 %; at 2 cm since epoch ~650-700.
Round 8 (9 cm gate, 230 +- 120 deg) epoch 200: box2 58.8 %, split 49.2 %.

Probe of round 8's epoch 300, same settings as round 5's above, fold %:

| direction | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box2 | 1 | 2 | 0 | 5 | 44 | 78 | 95 | 98 | 98 | 98 | 55 | 1 |
| split | 0 | 0 | 0 | 5 | 28 | 63 | 86 | 92 | 90 | 83 | 41 | 1 |

The edge moved outward on both sides: widening in steps works. The 9 cm gate costs precision (10-13 % of the 210-240 deg folds within
2 cm, round 5: 28-35 %).

14:56 UTC: round 5 at 2 cm, epoch 1850: split 56.6 %. Round 7 at 2 cm, epoch 1600: box2 38.4 %, split 30.6 %, flat since ~1400; stopped
(`round7_last.pth`). Round 8 at 9 cm, epoch 700: box2 69.0 %, split 61.0 %; stopped (`round8_ep700.pth`).

The 4 x 5090 runs (4, 7: local optimizer steps, ranks averaged once per epoch) learned slower per epoch than the 1-GPU ones (5, 8); the
adaptive learning rate also settles at about half (7e-6 against 1.3e-5). Shapes and directions differ too, so not shown to be the cause.

Round 9, `pc_box2split_angle_meanpieces_sector300_gate9_from_r8_{1gpu,4gpu}` (460432 / 460433): 230 +- 150 deg from round 8's epoch 700, the same
settings on both kinds of hardware.

Videos: `record_episodes.sh` (whole episodes of one checkpoint) then `render_episode.py` (mp4, MuJoCo's renderer). In round 7's recordings at the
2 cm gate, 61 of 93 box2 time-outs and 50 of 95 split time-outs have the right shape but are not in place: precision is now as large a
loss as missing pieces. Goals at 0-90 deg ask for a fold towards the robot; the policies turn the near half away from it instead.

16:10 UTC, probe of round 9 (4gpu) at epoch 600, every direction, 9 cm gate, fold % (in brackets: right shape at any time):

| direction | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box2 | 0 (2) | 0 (0) | 2 (14) | 13 (56) | 39 (84) | 79 (97) | 95 (98) | 97 (99) | 97 (99) | 94 (98) | 77 (94) | 24 (51) |
| split | 0 (1) | 0 (0) | 2 (14) | 10 (36) | 31 (68) | 67 (86) | 85 (92) | 91 (93) | 90 (94) | 83 (89) | 63 (79) | 15 (37) |

At 90-150 deg the shape is learned well before the place. Round 9 so far: 4gpu epoch 825 box2 61.3 %, split 51.7 %; 1gpu epoch 300
59.6 / 50.7 % (4gpu epoch 300: 57.9 / 50.5 %): per epoch about equal, so the averaged ranks are not clearly slower. Round 5, 2 cm, epoch 2350: 69.9 %.

## Which finger turns the plates (2026-12-22)

`probe_turning.py/.sh`: per finger, the work its contact force does on the plates' tilting about the crease; 2048 deterministic episodes each, first
episode per env (`outputs/probe_attempts/turning_<TAG>.jsonl`). Directions from the robot's view, +-45 deg: away = 270, right = 180, left = 0,
towards = 90.

| policy | thumb | index | middle | little | ring | away | to its right | to its left | towards |
|---|---|---|---|---|---|---|---|---|---|
| round 9 (4gpu ep 900; PC, box2 + split, 9 cm in-place gate) | 99 % | 0 | 0 | 0 | 0 | 89 % | 76 % | 15 % | 8 % |
| dec21 goal180_angle seed 2 (ep 5700; keypoints, split d0/d1, 6 cm drift gate) | 2 % | 25 % | 50 % | 23 % | 0 | 3 % | 12 % | 36 % | 57 % |

Neither changes fingers in its bad directions. The thumb policy's preference predates the sectors: dec19's, trained on every direction, has it too.
One policy per way of folding, different gates and sheets: the two rows' levels do not compare.
Widening the thumb policy's sector is therefore unlikely to fill the other half.

Round 10 (NOT launched: Yibo asked to hold new trainings, 2026-12-22 12:00; its trial 460508 was cancelled before the first epoch), `finger_side.sh` (`split_d0d1_goal180_angle_fingerside_sector180`): seed 2 resumed from its epoch 6000 (full checkpoint) on goals within
50 +- 90 deg, everything else unchanged; then box2 and the other designs, 2 cm, and one student from both policies. Needed
`goal_task.sector_deg` with `mode: off` (scene.goal_task_yaw).

Round 9 stopped 2026-12-22 12:08 (Yibo), after 2 h 9 min each: 4gpu ep 1175 box2 61.0 / split 54.0 %, 5.1 s/epoch; 1gpu ep 525 62.7 / 55.1 %, 10.9 s/epoch.
The 1-GPU run at epoch 500 (62.1 / 53.6) matches the 4-GPU run at 1100 (61.8 / 54.3): the averaged ranks are 2.1 x faster per epoch and learned about
half as much per epoch, one seed each. Untested guess: parameters are averaged once per epoch, each rank updating on 1/4 of the data.
