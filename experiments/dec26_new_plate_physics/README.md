# dec26_new_plate_physics

Point-cloud RL of the full split fold (180 deg) on the new plate physics (`dec23_hinge_bounce`, "Final parameters"), from the
point-cloud Play prior. Two questions: does the policy still press down on the folded sheet, and can one policy fold in all
four directions?

**Outcome: with `approach_target: far_edge` it folds; top-to-bottom 84-85 %, all directions 51-55 %.** First launch (moving_centre): 469145-469150 in table order (seeds 1 and 2), fixed sheet 469152, 469153.

- **Final (epoch 15000, both ended there; no more training).** Every crease piece > 175 deg, 12 cm gate, 2048 episodes; then with drift < 4 cm:
  `top2bottom` far_edge s2 (475998) 83.8 / 82.3 % (epoch 13200: 85.1 / 82.6 %); `alldirs` far_edge s1 (476033) 51.0 / 25.2 % (epoch 12500: 55.3 / 15.7 %; by
  direction 0 / 90 / 180 / 270: 66 / 72 / 41 / 24 %). Its gate went 6 -> 4 cm at ~13400: less drift, but 41 % timeouts, 9 in 10 of them with the sheet never raised past 20 deg.
  Deployed: `policy/pc/stage8_newPlates/` (top2bottom epoch 13200, alldirs epoch 12500).
- **Fold rates below are too high.** The success check reads only the moving half's four corners, so on d2 / d4 (three moving pieces) a fold
  with the middle piece left flat counts. With every crease piece folded, epoch 12000: `top2bottom` far_edge 91.9 -> 83.3 %, `alldirs` far_edge
  63.0 -> 55.8 %, `alldirs` moving_centre 45.8 -> 40.2 % (probe files: `fold` and `angle` >= 90).
- Epoch 1500 (`probe_rl.sh`, 2048 deterministic episodes; one seed of each group, both of `alldirs_anyfinger_hold30`): fold rate 0-0.2 %,
  largest angle 0-3 deg on average. Free sheets leave the table in 38-58 % of the episodes; the fixed sheet never left its first stage.
- Recorded episodes: the hand stays on top of the moving half. It pushes a free sheet around; over a fixed one it waits until the timeout.
- Seven runs stopped at epoch 2100-2300, their mean angle flat at 0.1-0.4 deg. `alldirs_anyfinger_hold30` seed 2 (469150) goes on: mean angle
  0.5 deg at epoch 1000, 2.7 at 2100; still no folds at 2000.
- Untested guess: `approach_target: moving_centre` together with the 30 deg tilt limit leaves no paid way to start turning the half. Runs with
  similar hinges but `far_edge` (461922, 461923) were at 4 and 10 deg at epoch 1500.
- **Rerun with `far_edge` (running since 12-27):** `<run>_faredge` = the same with only `approach_target: far_edge` (four fingers led to the
  moving half's far edge, the thumb not): `top2bottom_anyfinger_hold30` 470551 / 470552, `alldirs_anyfinger_hold30` 470553 / 470554,
  `alldirs_anyfinger_hold30_fixedsheet` 470555 / 470556 (seeds 1 / 2).
  Epoch 1500, same probe, fold rate seed 1 / 2: 0 / 4.7 %, 0.1 / 0.2 %, 0.5 / 0 %; the right half is turned. Free sheets leave the table in
  83-98 % (top2bottom) and 52-64 % (alldirs) of the episodes. Fixed sheet seed 1 folds almost only at 180 deg.
  Epoch 2000: 0 / 7.4 %, 0.3 / 0.3 %, 1.9 / 0 %. Fixed sheet seed 2 (470556) stopped at epoch 2200, flat.
  Top2bottom seed 1 (470551) stopped at epoch 2640: no folds, 97 % of the sheets off the table.
  Epoch 3000, fold rate and at 0 / 90 / 180 / 270 deg: top2bottom seed 2 17.7 % (23 / 20 / 0 / -), alldirs 2.4 % (6 / 4 / 0 / 0) and
  1.7 % (3 / 4 / 0 / 0), fixed sheet seed 1 5.8 % (0 / 7 / 16 / 0; still 100 % fixed).
  Epoch 4000: top2bottom seed 2 41.1 % (47 / 45 / 13 / -), alldirs 3.4 % (7 / 7 / 0 / 0) and 5.3 % (8 / 14 / 0 / 0; `moving_centre` seed 2 at the
  same epoch: 5.5 %), fixed sheet seed 1 11.0 % (1 / 28 / 16 / 0; still 100 % fixed).
  Epoch 6000: fixed sheet seed 1 30.1 % (21 / 58 / 41 / 0.4; still 100 % fixed); top2bottom seed 2 60.8 % (56 / 66 / 37 / -; 12 cm gate; with
  drift under 6 / 4 / 3 / 2 cm: 38 / 21 / 12 / 4 %; 12 % off the table). Both still rising, continued to 9000
  (472885 and 473053).
  Alldirs seed 2 at epoch 5000 / 5500 / 6000: 8.7 / 9.1 / 9.0 % (at 6000: 14 / 22 / 0.5 / 0.2 % by direction): flat, ended at 6000.
  Alldirs seed 1 at epoch 5000 / 5500 / 6000: 8.4 / 8.6 / 10.6 % (at 6000: 22 / 20 / 0.5 / 0.8 % by direction), continued to 9000 (473062).
  **Epoch 9000** (probe with the 12 cm gate, start_stage=0; folds by direction 0 / 90 / 180 / 270 deg). All continued to 12000:
  - top2bottom seed 2: 71.5 % (71 / 74 / 55 / -); with drift under 6 / 4 / 3 / 2 cm: 69 / 64 / 59 / 47 %; median drift of the folds 1.6 cm (474414).
    **Epoch 12000: 91.9 %** (89 / 93 / 87 / -); under 6 / 4 / 3 / 2 cm: 91 / 89 / 85 / 75 %; by sheet side 97 / 96 / 91 / 84 %. Training 78 -> 85 % over
    the last 1000 epochs, continued to 15000 (475998).
  - alldirs seed 1: 32.9 % (45 / 39 / 33 / 14); under 4 cm drift 0.4 %, median drift 8.9 cm; 25 % off the table (474438).
    **Epoch 12000: 63.0 %** (76 / 83 / 57 / 35); under 6 / 4 / 3 / 2 cm: 38 / 17 / 7 / 2 %; by sheet side 86 / 76 / 56 / 33 %; gate at 6 cm since
    10200. Better than moving_centre at the same epoch (45.8 %) except at 270 deg (35 vs 46 %); one seed each. Continued to 15000 (476002 tightened to 4 cm in its first window, a restart artifact, and stuck at 26 %; restarted from 12000 with longer windows: 476033).
  - fixed sheet seed 1: 53.2 % (44 / 81 / 65 / 22) with the sheet fixed, **0 % with a free sheet** (`fixed_share=[0.0]`, 12 cm gate): the crease
    never passes a few degrees, the hand pushes the flat sheet away (median drift 6.6 cm, 45 % off the table). Still stage 0 (474313).
  - fixed sheet seed 1 afterwards: 25 % of the sheets freed at epoch 10440. In the 1150 epochs after it practically no free sheet was folded
    (0.00-0.01 %), fixed ones level at 76 %: stopped at 11600. Probe at 11500: 79.0 % fixed (82 / 94 / 82 / 58), 0 % free (largest crease angle
    0.6 deg at the 90th percentile; 83 % timeout).
- 469150 (`moving_centre`) at epoch 4000, same probe: fold rate 5.5 %; 0 / 5.6 / 12.8 / 2.1 % at 0 / 90 / 180 / 270 deg. In training 3-5 % from
  epoch 3900 to 4450.
  Epoch 5000: 8.1 %; 0.4 / 9.8 / 16.1 / 4.2 %.
  Epoch 5500: 12.1 %; 0.4 / 13.7 / 24.6 / 7.3 %. Epoch 5900: 14.8 %; 0.8 / 18.5 / 27.5 / 9.8 %. Ended at epoch 5995 by a GPU error; last full
  checkpoint `periodic_*_ep_5900.pth`. Still rising, so
  continued to epoch 9000 from there (472154, `CONTINUE=9000`).
  Epoch 7000: 19.9 %; 4.8 / 25.5 / 30.7 / 16.1 %.
  Epoch 9000: 38.2 %; 29.5 / 45.6 / 43.3 / 33.1 %, 50 % off the table, drift under 4 cm: 5 %. Still rising, continued to 12000 (473742).
  By sheet side at 9000 (10-13.6 / -17.4 / -21.2 / -24.5 cm): fold 66 / 51 / 30 / 8 %, `off_table` 19 / 37 / 60 / 81 %. `off_table` ends the episode when any
  point of the sheet passes the table edge (60 x 40 cm, no overhang allowed); in the recorded cases the sheet still lies flat on the table.
  Epoch 12000 (ended there; in-place gate at 6 cm since 10900, training success 37 -> 39 % since): 45.8 %; 33 / 50 / 54 / 46 %; under 6 / 4 / 3 / 2 cm:
  31 / 17 / 10 / 4 %. By sheet side: 87 / 61 / 31 / 5 %. `off_table` fell to 5 %, but 80 % of the largest sheets now time out, moved < 1 cm: the hand
  hovers over the moving half. Same sides at epoch 9000: top2bottom far_edge 80 / 79 / 73 / 54 %, alldirs far_edge 53 / 47 / 23 / 9 %.

| `launch.sh` | directions | fold counted when held | sheet at the start of training | compare with |
|---|---|---|---|---|
| `top2bottom_3fingers_hold120` | 90 +- 60 deg (towards the robot) | 120 steps, 3 fingers with 0.1 N each | free | `goal180_angle` point-cloud RL (old physics) |
| `top2bottom_anyfinger_hold30` | 90 +- 60 deg | 30 steps, any finger | free | the run above: pressing |
| `alldirs_anyfinger_hold30` | all | 30 steps, any finger | free | |
| `alldirs_anyfinger_hold30_fixedsheet` | all | 30 steps, any finger | fixed, then freed by stages | the run above: directions |

Two seeds each, 6000 epochs, one RTX PRO 6000 per seed; first look at epoch 1500.

The same in every run (`split_goal180_pcrl_newplates.yaml`):

- Split sheets d0-d4, side 10-25 cm, 1-10 kg/m^2, 120 Hz. Per hinge: stiffness 0.5-1.5 x lift-off, damping 1.5-3 x critical,
  armature = the carried plates' inertia.
- Reward: 250 for the crease angle up to 180 deg, not paid while the stationary half is tilted over 30 deg; 1000 for the fold;
  5 per step of the hold; fingertips led to the moving half's centre (all five); joint-speed and slide penalties.
- In-place gate 12 -> 2 cm by stages, slide penalty 0 -> 1000 per m with it. In the fixed-sheet run 2 cm and 1000 from the start.

**Fixed sheet** (`reset.fixed_sheet_curriculum`, off by default). The stationary piece is fixed in 100 % of the episodes, then in
75 / 50 / 25 / 0 %; the other sheets are free, and the policy is not told which it has. The next stage comes when each of the
four fold directions folds in 50 % of its episodes (fixed and free together, windows of 50000 episodes). A fixed piece weighs
1000 kg, so nothing the hand does moves it. There is no penalty on pushing a fixed sheet (Yibo, 12-26). `check_fixed_sheet.py` tests it.

```bash
experiments/dec26_new_plate_physics/launch.sh <run>            # SMOKE=1: 8 epochs, seed 1
CONTINUE=9000 SEEDS=<seed> RUN_DIR=<a run's folder> experiments/dec26_new_plate_physics/launch.sh <run>    # run on from its newest full checkpoint
```
