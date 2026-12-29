# dec22_goal180_angle_pc

Distil the keypoint policy `goal180_angle` seed 2 (`dec21_angle_progress`, epoch 7200) into a point-cloud policy (DAgger), on folds towards the robot (90 +- 60 deg). First step to a deployable multi-finger fold.

**Outcome: worked.** The student folds as often as its teacher (48 / 49 %), with the same fingers. It also moves the sheet as much: only 3 % of episodes fold within 2 cm.

- Student: 64 live + 64 goal points (goal frozen on the table), one PointNet each, LSTM and MLP copied from the teacher.
- Success as the teacher's: folded within 5 deg, stationary half moved less than 6 cm, 3 fingers, held 120 steps.
- Sheets, hand and frictions as the teacher's. DR: block `pointcloud`, proprioception 0-3 and actions 0-2 steps late.

| 4096 episodes each, deterministic (`compare.sh`) | teacher | student |
|---|---|---|
| success (6 cm) | 48.9 % | 47.6 % |
| success and drift under 2 / 3 / 4 cm | 3 / 10 / 23 % | 3 / 11 / 23 % |
| folded and held 10 steps, wherever the sheet is | 86 % | 84 % |
| drift and turn of the successes (median) | 4.1 cm, 22 deg | 4.1 cm, 23 deg |
| share of the fold with index / middle / ring / little / thumb on the moving half | 58 / 74 / 0 / 75 / 53 % | 58 / 73 / 0 / 76 / 52 % |

One seed, 3000 iterations, 70 minutes. The action delay costs the teacher 8 points (59 % without it, `launch.sh teacher_nodelay`).

**Run**

```bash
experiments/dec22_goal180_angle_pc/launch.sh            # the student, 3000 iterations
cluster/submit.sh experiments/dec22_goal180_angle_pc/compare.sh <student .pth>   # then compare_table.py
# live viewer of student and teacher: the command is at the top of viewer.yml
```

Checkpoint: `outputs/distill/goal180_angle_pc_s1_460623/student_last.pth`.

## RL on the point cloud, without a teacher

Can `goal180_angle` be learned directly on the point cloud, from the point-cloud Play prior (`play_pc_real_rl_from_dagger_ep55000`)?

**Outcome: failed, stopped at about epoch 2000.** Every run folds with the thumb; the 90 +- 60 deg runs turn over the wrong half.

| `launch_rl.sh` | goal directions | hold reward | held | fingers | seeds |
|---|---|---|---|---|---|
| `sector120` | 90 +- 60 deg | 5 per step | 120 steps | 3 | 1, 2 |
| `alldirs` | all | 5 per step | 120 steps | 3 | 1, 2 |
| `sector120_nohold` | 90 +- 60 deg | none | 30 steps | any | 1 |
| `alldirs_nohold` | all | none | 30 steps | any | 1 |
| `sector120_from_student` | 90 +- 60 deg | 5 per step | 120 steps | 3 | 1, 2 |

- Recipe `goal180_angle_pc_rl.yaml`: `goal180_angle`'s rewards, hinges, hand and frictions, gate 12 -> 2 cm; observation, DR and delays as the student above. All five split designs (d0-d4), where the teacher has d0 and d1.
- 24576 envs, 3000 epochs. The actor stays frozen for 50 epochs while a fresh critic warms up.
- `sector120_from_student` is `sector120` from the distilled student above instead of the Play prior; critic and exploration noise start from its teacher. Question: does RL bring the drift under 2 cm (gate 12 -> 2 cm)?
  - First try (460675 / 460676) stopped folding during the frozen epochs: the proprioception normaliser kept moving. Fixed with `--pc_freeze_norm`.
  - Second try (460683) lost the fold within 20 epochs of unfreezing: the exploration noise was too large for the student (table below).
  - Third try, half the noise (`SIGMA=0.5`): seed 2 (460717) improves; seed 1 lost the fold after the unfreezing, also with a first learning rate of 1e-6 (460716, 460724). The actor's own value head starts at random and shares the LSTM and MLP with the policy; seed 1's was far off (loss 2.4, seed 2: 0.7). With it off (`use_experimental_cv=False`), seeds 1 and 3 keep the fold and improve (460730, 460729).
  - **Works.** 4096 deterministic episodes each, d0 / d1 (`NAME=<name> compare.sh <snap .pth>`), same fingers as the teacher; the gate reached its last stage, 2 cm:

| | teacher | student | seed 1 (460730) ep 2000 / 3000 | seed 2 (460717, value head on) ep 500 / 1000 / 2500 / 3000 | seed 3 (460729) ep 2000 / 3000 |
|---|---|---|---|---|---|
| success (6 cm) | 48.9 % | 47.6 % | 73.0 / 79.2 % | 65.6 / 66.0 / 75.5 / 74.1 % | 78.7 / 74.1 % |
| success and drift under 3 cm | 10 % | 11 % | 43 / 63 % | 22 / 28 / 53 / 52 % | 59 / 58 % |
| success and drift under 2 cm | 3 % | 3 % | 21 / 46 % | 7 / 10 / 32 / 32 % | 37 / 40 % |

  Epoch 4000 (success / drift under 3 cm / under 2 cm): seed 1 79.1 / 66 / 47 %, seed 2 69.7 / 52 / 31 %, seed 3 77.2 / 62 / 43 %. Epoch 4500: seed 1 78.7 / 65 / 47 % (stopped, flat since 3000), seed 2 73.9 / 58 / 39 % (epoch 5000: 70.5 / 59 / 41 %, stopped), seed 3 79.6 / 66 / 49 % (epoch 5000: **79.9 / 70 / 51 %, the best**, stopped). Copies for the robot: `deploy/rigid2deform/policy/pc/stage7_goal180_angle_studentRL/`.

  Weakest: directions 120-150 deg (60-68 % at epoch 3000) and sheets over 22 cm (61-68 %). Continued past 3000 with `CONTINUE=6000` (460901, 460881, 460893), each stopped once an evaluation gained no more than 3 points.


| success with action noise, x the teacher's sigma (`noise_probe.sh`, 4096 episodes each) | 0 | 0.3 | 0.5 | 1 |
|---|---|---|---|---|
| student | 47.6 % | 49.8 % | 42.4 % | 4.6 % |
| teacher | 48.9 % | 53.6 % | 45.9 % | 12.7 % |

- Check at epoch 1500: fold angle, which fingers work, and which half turns over (the angle reward also pays for turning the stationary half).
- The no-hold runs change three things at once, so they do not show the effect of the hold reward alone.

**Epoch 1500**, 2048 deterministic episodes each (`probe_rl.sh`, `probe_table.py`; `sector120` seed 2's epoch 1400 is the same):

| run | folded | best angle, mean | right half past 90 deg | wrong half past 90 deg | thumb's share of the work |
|---|---|---|---|---|---|
| `sector120` seed 1 | 0 % | 51 deg | 0 % | 13 % | 93 % |
| `sector120` seed 2 | 0 % | 56 deg | 0 % | 16 % | 95 % |
| `alldirs` seed 1 | 0 % | 38 deg | 3 % | 6 % | 92 % |
| `alldirs` seed 2 | 0 % | 38 deg | 3 % | 8 % | 95 % |
| `sector120_nohold` | 0 % | 59 deg | 0 % | 23 % | 97 % |
| `alldirs_nohold` | 0.1 % | 51 deg | 4 % | 15 % | 94 % |

Epoch 2000: more of the same. Wrong half past 90 deg in 29-37 % of the `sector120*` episodes, right half 0 %. `sector120_nohold` counts 6.7 % as folded, and all 137 of those are the wrong half: without the finger rule it passes the 12 cm gate.

Right half: the stationary half within 30 deg of flat. Wrong half: the stationary half turned past 90 deg.

**Why the thumb:** the reward does not ask who turns the half, so the seed decides. Same probe on the keypoint `goal180_angle` (`dec21_angle_progress`), thumb's share of the work:

| keypoint policy | epoch 500 | 1500 | last | folded at the last (12 cm gate) |
|---|---|---|---|---|
| seed 1 | 92 % | 98 % | 95 % (epoch 5800) | 60 % |
| seed 2 | 52 % | 2 % | 4 % (epoch 6000) | 59 % |
| `faredge` seed 1 | | | 38 % (epoch 6000) | 55 % |

The two point-cloud runs probed at epoch 500 were at 77 and 82 %. The wrong half is only a point-cloud problem: at most 1 % in the keypoint policies, also in the thumb one. Untested guess: keypoints say which half moves, the cloud shows it only by comparison with the goal cloud.

**Round 2 (works, ended at epoch 9000; started 2026-12-23):** make the thumb's way unpaid. 90 +- 60 deg, all five designs, original hold reward, 120 steps and 3 fingers, plus `progress_max_tilt_deg: 30` (a wrong-half fold earns no progress) and `approach_target: far_edge` (the four fingers led to the moving half's far edge, the thumb not).

| `launch_rl.sh` | progress on | seeds | jobs |
|---|---|---|---|
| `sector120_tilt30_faredge_mean` | the pieces' mean angle | 1, 2 | 460719, 460720 |
| `sector120_tilt30_faredge_lagging` | the lagging piece | 1, 2 | 460721, 460722 |

At epoch 3000 (`probe_rl.sh 3000 ...`, 2048 episodes, 12 cm gate, 120 steps held with 3 fingers): the right half is turned, by the index finger.

| run | fold | past 90 deg, right half | wrong half | index / ring / thumb share of the work | sheet off the table |
|---|---|---|---|---|---|
| mean pieces, seed 1 | 10 % | 63 % | 1 % | 96 / 1 / 2 % | 65 % |
| mean pieces, seed 2 | 20 % | 71 % | 3 % | 97 / 1 / 2 % | 39 % |
| lagging piece, seed 1 | 15 % | 31 % | 1 % | 78 / 17 / 4 % | 48 % |
| lagging piece, seed 2 | 27 % | 48 % | 1 % | 79 / 13 / 3 % | 37 % |

The fold rate was 2-4 % at epoch 2000 and still rises, so each run goes on to epoch 6000 from its full checkpoint (jobs 460865-460868, `CONTINUE=6000 SEEDS=<seed> RUN_DIR=<run folder> launch_rl.sh <run>`). The gate was still at 12 cm (it tightens at 50 % folds).

At epoch 4500 (same probe, 12 cm gate): fold 43 / 54 % (mean pieces, seeds 1 / 2) and 52 / 53 % (lagging); right half past 90 deg 83 / 89 / 69 / 76 %, wrong half <= 1 %, thumb 1-2 %; index 91 / 90 / 66 / 69 % of the work (lagging: ring 32 % in seed 1, little 17 % + ring 12 % in seed 2); off the table 38 / 22 / 22 / 20 %. Three runs passed 50 % in training around epoch 4500 and their gate started to tighten (9-6 cm).

At epoch 6000 (same probe, still at the 12 cm gate): fold 57 / 53 % (mean pieces) and 62 / 63 % (lagging); right half past 90 deg 80-88 %, wrong half <= 1 %, thumb 1-2 %; index 80 / 85 / 56 / 68 % with a second finger (ring 16 / 12 / 42 %; seed 2 lagging: little 22 %); off the table 18 / 12 / 12 / 9 %, timeout 20-29 %. In training the gate is at 6 / 4 / 4 / 4 cm with 49 / 38 / 45 / 48 % folds. Continued to epoch 9000 (the gate's stage is passed on).

At epoch 7500 (same probe, 12 cm gate): fold 51 / 41 % (mean pieces) and 56 / 55 % (lagging), lower than at 6000, with more timeouts (28-39 %, from 20-29 %) and fewer sheets off the table (8-15 %). Fingers as before (thumb 1-3 %, wrong half 0 %). In training the gate is at 4 / 4 / 2 / 3 cm with 44 / 44 / 36 / 48 % folds: the tighter gate is met at about the same rate, but the policies take longer.

At epoch 9000, the end (same probe, 12 cm gate): fold 58 / 44 % (mean pieces) and 55 / 54 % (lagging); timeout 24-31 %, off the table 8-12 %, finger penetration 6-12 %; right half past 90 deg 81-91 %, wrong half 0 %, thumb 2-3 %; the second finger does 24 / 15 % (ring; mean pieces) and 41 % (ring) / 22 % (little; lagging). In training the gate ended at 3 / 4 / 2 / 2 cm with 47 / 47 / 45 / 36 % folds. **Outcome: works (the right half, with the fingers, no teacher), but the fold rate levelled at about 45-58 % from epoch 6000 on.** Checkpoints: `outputs/2026-12-23/{20-26-28,21-03-38,20-27-53,20-34-32}/*/nn/snap_*_ep_9000.pth` (mean s1, mean s2, lagging s1, lagging s2). Open: the sheet leaving the table is the main failure, and one finger does almost all the turning.

```bash
experiments/dec22_goal180_angle_pc/launch_rl.sh <run>
```
