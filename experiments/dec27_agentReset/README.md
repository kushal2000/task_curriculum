# dec27_agentReset: keypoint folding from scratch, most episodes started from the scripted reset bank

Does starting episodes at a sheet edge or with the moving part already lifted (the bank of `dec22_reset_bank`, restored by
`reset.bank`, `mdp/reset_bank.py`) let a policy learn the full fold from scratch? World: `bank_keypoint.yaml` (square split
sheet d0, 10-25 cm, new plate physics, four directions, goal 180 deg, success = fold held 30 steps, no finger condition;
25 % of the resets from home, the rest from the bank's families by their fold rates).

Runs (`launch.sh <data>_<setting>`, 1 seed each, wandb group dec27_agentReset, run tag `bank_<data>_<setting>`):

| data | what the bank part holds |
|---|---|
| pinch | poses with a digit on top of the moving part |
| lift | poses that only lift (nothing on top) |
| mix | half of each |

| setting | hand action | approach reward |
|---|---|---|
| hand_velocity_scratch | velocity, at most 0.03 rad per step | yes (moving half's centre) |
| hand_absolute_scratch | absolute position | yes |
| hand_velocity_scratch_no_approach | velocity | no |

Round 1 (jobs_round1_no_low_states.txt, bank without low states, stopped at 1000-1500 epochs): from the lifted starts every run
folds 74-86 %, from the flat-stage starts and from home 0 %. `probe_policy.py` on the mix velocity run at epoch 900: from a flat
start the sheet never lifts (largest angle 0.1 deg): the policy cannot get a finger under the edge, and the bank had no state
between "fingers outside the edge, sheet flat" and "sheet held at 8 deg or more". Settings barely differ (approach reward a
little ahead).

Round 2 (jobs.txt, run tags `..._lowstates`, launched 2026-12-27 06:00 ET): the bank with 86 000 low states added
(`gen_multi.py --withdraw`: a lifted state's hand moved part of the way out from under the sheet; a digit still carries the
edge, 1-24 deg; family type "low"). Restored in the training world 50-75 % of them still carry the sheet after 45 steps.

Outcome: round 2 running.


## Strips and center_precise_diag from pinched starts (2026-12-28)

Can a sheet whose halves bend be folded from home? `strips_diag_keypoint.yaml`, `launch_strips_diag.sh`; 1 seed and 1 GPU per run, at most 9000 epochs.
The same in every run: keypoint observation, absolute hand action, four directions, new plate physics, the fold held 30 steps; starts 25 % home,
25 % flat, 50 % lifted pinches (no low states); both curricula count home starts only.

| run (`strips_` and `diag_`) | start | curriculum | pinch reward | approach target | batch |
|---|---|---|---|---|---|
| `prior_fixed_pinch` | Play prior | sheet fixed 100 / 75 / 50 / 25 / 0 % | yes | outside the far edge | 1 |
| `prior_fixed_nopinch` | Play prior | fixed | no | outside | 1 |
| `prior_gate_pinch` | Play prior | free sheet, gate 12 -> 2 cm | yes | outside | 1 |
| `prior_gate_nopinch` | Play prior | gate | no | outside | 1 |
| `scratch_fixed_pinch` | none | fixed | yes | outside | 1 |
| `prior_fixed_pinch_centre` | Play prior | fixed | yes | moving half's centre | 1 |
| `scratch_fixed_nopinch`, `scratch_gate_pinch`, `scratch_gate_nopinch` | none | | | outside | 2, once `scratch_fixed_pinch` folds from home |

- Fixed: next step at 30 % folds from home; free sheets may slide 12 cm without a penalty; the gate starts to tighten when every sheet is free.
- Gate: tightens at 50 % folds from home.
- Pinch reward: 25, once per episode, for the thumb and two fingers on opposite faces of the moving half (0.1 N each, 5 steps); not from lifted starts.
- Judged by the fold rate from home on a free sheet at epoch 1000 / 2000 / 3000 and on. Not stopped for lack of progress before 3000;
  stopped at 4500 if home is still at 0 % and the angle is not rising.

- Checked before the launch (`probe_start_hold.py`, no policy, every env holds its own targets for 90 steps; `results/start_hold/`): the
  lifted states hold (85-96 % still touched, 50-60 % pinched by the reward's test at rest). The fixed sheet is 20 kg spread over the whole
  stationary half (`whole_half`): at the default, 1000 kg on the root plate only, 15 % of diag's untouched home episodes ended early, some
  as folds; at 20 kg under 1 %, and the half does not move.

Outcome: launched 2026-12-28 00:56 ET, jobs 473880-473891 (`jobs_strips_diag.txt`, `watch_runs.py`); running. `diag_prior_gate_nopinch` stopped
at epoch 1546 (05:53 ET; last checkpoint 1500): 0 % from home, 32 % from lifted starts and slowing, while the same run with the pinch reward was at 35 % from home at
epoch 1427 (1 seed each).

Evaluated at epochs 3100-3900 (job 475955; sheet free, 12 cm gate, ~4000 episodes, 1 seed; `results/batch1/`), fold rate:

| run | epoch | home | flat | lifted |
|---|---|---|---|---|
| `diag_prior_fixed_pinch` | 3800 | 78.5 % | 60.5 % | 50.3 % |
| `diag_prior_fixed_pinch_centre` | 3600 | 76.8 % | 54.3 % | 59.5 % |
| `diag_prior_gate_pinch` | 3500 | 75.3 % | 49.6 % | 52.9 % |
| `diag_prior_fixed_nopinch` | 3900 | 68.0 % | 46.9 % | 63.8 % |
| `diag_scratch_fixed_pinch` | 3300 | 0.1 % | 3.5 % | 41.8 % |
| `strips_prior_gate_nopinch` | 3200 | 31.3 % | 23.2 % | 43.7 % |
| `strips_prior_gate_pinch` | 3100 | 10.9 % | 9.0 % | 41.6 % |
| `strips_prior_fixed_pinch_centre` | 3600 | 9.6 % | 1.7 % | 20.3 % |
| `strips_scratch_fixed_pinch` | 3100 | 0.0 % | 0.0 % | 46.0 % |

Most failures on strips push the sheet off the table (49 % of home episodes in the best run, 95 % from scratch).

Again at epochs 4400-5000 (job 476007, same setting):

| run | epoch | home | flat | lifted |
|---|---|---|---|---|
| `strips_prior_fixed_pinch_centre` | 4900 | 66.1 % | 41.0 % | 54.5 % |
| `strips_prior_gate_nopinch` | 4400 | 58.5 % | 42.3 % | 56.4 % |
| `strips_prior_gate_pinch` | 4400 | 56.4 % | 41.5 % | 55.4 % |
| `strips_prior_fixed_pinch` | 4800 | 39.1 % | 28.7 % | 44.2 % |
| `strips_prior_fixed_nopinch` | 5000 | 15.9 % | 4.7 % | 32.4 % |
| `strips_scratch_fixed_pinch` | 4500 | 0.0 % | 0.0 % | 66.9 % |
| `diag_scratch_fixed_pinch` | 4500 | 57.1 % | 41.3 % | 61.4 % |

Both scratch runs were stopped on 2026-12-28 ~17:35 ET at Yibo's word (epochs ~4697 and ~4855); checkpoints kept.
On 2026-12-28 ~19:00 ET Yibo kept only the two `prior_gate_pinch` runs; both ended at epoch 9000. Final evaluation (jobs 477255 / 477372 / 477373; 1 seed,
~4000 episodes a row; code of 2026-12-28 evening: every grid point of the moving half must be folded, slide counted from the first step, so not comparable with the tables above):

| run | may slide | home | flat | lifted |
|---|---|---|---|---|
| `diag_prior_gate_pinch` | 12 cm | 83.6 % | 64.0 % | 60.0 % |
| | 2 cm | 57.4 % | 52.9 % | 16.9 % |
| `strips_prior_gate_pinch` | 12 cm | 72.0 % | 52.1 % | 66.9 % |
| | 2 cm | 26.5 % | 41.7 % | 18.1 % |

Lifted at 2 cm: trained with the slide not counted in the first 30 steps. Flat is weakest at 180 / 270 deg (2 cm: diag 23 / 33 %, strips 5 / 37 %).


## Round 2: start from the policy that folds split (2026-12-28)

Hypothesis: the Play prior's hard step is getting the flat sheet off the table. dec21's `goal180_angle` seed 2 (epoch 7200, keypoint, old plate
physics, `moving_centre`) already does that on split, so strips and diag may only need finetuning from it.

Untrained on these sheets (`probe_split_policy.sh`, job 473827; new plate physics, sheet free, 12 cm gate, deterministic, one episode per env;
results and videos in `results/untrained/goal180_angle_s2_ep7200/`):

| sheet | home | home at 0 / 90 / 180 / 270 deg | flat | lifted | home: crease ever over 10 / 45 deg | pressing down on the finished fold, mean |
|---|---|---|---|---|---|---|
| split d0 | 59.4 % | 64 / 88 / 56 / 29 % | 30.3 % | 17.0 % | 78 / 77 % | 15 N |
| diag d1 | 3.9 % | 3.9 / 3.4 / 7.2 / 1.2 % | 1.0 % | 0 % | 80 / 26 % | 25 N |
| strips d2 | 0.1 % | 0 / 0 / 0 / 0.3 % | 0.1 % | 0 % | 37 / 8 % | 9 N (2 folds only) |

On strips the outer strips roll up near the edge and the middle crease hardly turns (one recorded episode).

Risk: its fingers press hard on the finished fold, as seen on the robot. So it is a comparison group, not the new default: every report gives the
pressing force next to the Play-prior run's, and Yibo decides whether to use it.

Runs (`launch_strips_diag.sh strips_splitpolicy_gate_nopinch diag_splitpolicy_gate_nopinch`): `strips_splitpolicy_gate_nopinch`, `diag_splitpolicy_gate_nopinch`. Compare with batch 1's `<sheet>_prior_gate_nopinch`: only
the start policy differs.

Outcome: running since 2026-12-28 00:58 ET, jobs 473878 (strips) and 473879 (diag), `jobs_round2.txt`. **From home on a free sheet they fold where the
Play-prior twins do not**, 1 seed each. Fold rate in training from home / flat / lifted, 12 cm gate:

| run | epoch 480 | 750 | 1000 | Play-prior twin, epoch 1030-1190 |
|---|---|---|---|---|
| diag | 11.0 / 2.4 / 3.5 % | 29.2 / 13.8 / 11.3 % | 40.4 / 22.2 / 19.0 % | 0 / 0 / 28.1 % |
| strips | 1.3 / 0.1 / 2.7 % | 2.9 / 0.6 / 6.9 % | 9.2 / 1.9 / 13.4 % | 0 / 0 / 5.8 % |

Epoch 800, deterministic (job 474294, `results/batch1/*splitpolicy*`, videos in `results/batch1/videos/`): diag from home 29.9 %, at 0 / 90 / 180 / 270 deg
35.6 / 58.2 / 22.4 / 3.6 %, 39 % off the table; about 38 % on the smallest and 14 % on the largest size bin. Strips from home 2.1 %, 49 % pass 45 deg, 70 % off the
table. In the recordings the hand slides and turns the whole sheet while it folds.
**Pressing on the finished fold: 22 N (diag), 19 N (strips; few folds), against 8-10 N for the Play-prior runs with a fixed sheet.**

270 deg (folding away from the robot): the start policy is weakest there on split too (29 % against 56-88 %), while the Play-prior runs on a fixed diag sheet fold it best
(76-77 %, epoch 900-1000). So the hand can do it; the weakness probably comes with the start policy. Not tested on a free sheet.

## Round 3: the pinch reward on top of round 2 (planned)

Hypothesis: holding the moving half between thumb and fingers keeps the sheet from being shoved off the table. On diag from the Play prior the pinch reward is the only
difference between 8.6 % and 0 % from home (`diag_prior_gate_pinch` / `_nopinch`, epoch 1100-1190, 1 seed each).
Runs: `launch_strips_diag.sh diag_splitpolicy_gate_pinch strips_splitpolicy_gate_pinch`. Compare with round 2 at the same epoch; also the pressing force.
Update, 05:50 ET: `diag_prior_gate_pinch` is at 33.4 % from home on a free sheet (epoch 1417), its twin without the pinch reward at 0 % (1546); round 2 without it: diag
47.5 % (1325), strips 21.5 % (1274). Every Play-prior strips run stays at 0 % on free sheets. So strips goes first, in this order:
1. `strips_diagpolicy_gate_pinch`: from `diag_prior_gate_pinch`, which comes from the Play prior and not from the hard-pressing split policy. Does lifting
   learnt on diag carry over to strips? Compare with `strips_prior_gate_pinch` (0 %).
2. `strips_splitpolicy_gate_pinch`. 3. `diag_splitpolicy_gate_pinch`.

Not tried: split policy with the fixed sheet, because the batch 1 policies that fold a fixed sheet (22-63 %) fold 0-0.6 % of the free ones.

Outcome: 1 is running since 2026-12-28 05:54 ET, job 474574 (`jobs_round3.txt`), from epoch 1400 of `diag_prior_gate_pinch`; at epoch 523 it folds 0.6 % from home, its
Play-prior twin 0.1 % at 1868. 2 submitted 07:55 ET, job 474751. 3 dropped: diag folds as well from the Play prior with the pinch reward.
Round 2's diag run (473879) was stopped at epoch ~1925 to make room: 44 % at the 9 cm gate, 29.5 % just after the step to 6 cm, the same as the Play-prior diag runs
(31-49 % at 6 cm). Last full checkpoint `periodic_*_ep_1900.pth`. Round 2's strips run goes on: 41.1 % from home at epoch 1836.

**Check at epoch 1700-2100** (job 474671, `results/batch1/<run>_ep<epoch>_free/`, 1 seed, deterministic, free sheet, 12 cm gate, 4096 envs):

| run | home | at 0 / 90 / 180 / 270 deg | flat | lifted | off the table | pressing on the fold, mean |
|---|---|---|---|---|---|---|
| diag_prior_fixed_pinch_centre ep 2000 | 64.3 % | 69 / 86 / 59 / 42 % | 47.6 % | 48.4 % | 18 % | 12 N |
| diag_prior_fixed_pinch ep 2100 | 63.3 % | 84 / 58 / 36 / 77 % | 44.4 % | 39.2 % | 29 % | 17 N |
| diag_prior_gate_pinch ep 1900 | 61.5 % | 55 / 87 / 63 / 40 % | 40.8 % | 44.4 % | 22 % | 17 N |
| diag_splitpolicy_gate_nopinch ep 1800 | 56.3 % | 62 / 82 / 55 / 25 % | 39.8 % | 23.7 % | 21 % | 15 N |
| strips_splitpolicy_gate_nopinch ep 1700 | 32.8 % | 29 / 61 / 34 / 7 % | 10.7 % | 18.8 % | 44 % | 10 N |
| strips_prior_gate_pinch ep 1700, strips_prior_fixed_pinch_centre ep 2000 | 0 % | | 0 % | | 93-97 % | |

Correction: on a free sheet the split-policy start does NOT press harder than the Play-prior start (15 N against 12-17 N). At epoch 800 it was 22 N and was compared with
runs on a fixed sheet. For the round 2 runs the force fell with training (diag 22 -> 15 N, strips 19 -> 10 N). All of them still press with 10 N or more.


## Round 4: a second seed of the best strips run (2026-12-28 10:25 ET)

`strips_splitpolicy_gate_nopinch` is the only strips run that folds from home on a free sheet (32.8 % at epoch 1700), with one seed; earlier studies often had one seed learn
and the other stay at 0 %. The same run with seed 2: `SEED=2 launch_strips_diag.sh strips_splitpolicy_gate_nopinch`, job 475590 (`jobs_round4.txt`). Compare at the same epoch.
Outcome: running.

### Correction, 12-28 11:51 ET: strips also learn from the Play prior, only later

The 0 % for the Play prior strips runs held at epoch 1700-2100 only. Training rates from home on the free sheet, 12 cm gate:

| run | epoch | home | flat | lifted |
|---|---|---|---|---|
| `strips_prior_gate_nopinch` | 2754 / 3035 | 9.6 / 23.3 % | 11.4 / 22.1 % | 37.6 / 41.8 % |
| `strips_prior_gate_pinch` | 2720 / 3001 | 2.7 / 8.4 % | 1.9 / 10.1 % | 36.3 / 43.1 % |
| `strips_splitpolicy_gate_nopinch` (9 cm gate) | 2716 / 3012 | 41.3 / 39.7 % | 31.3 / 30.3 % | 39.1 / 43.0 % |

So the split policy start is faster on strips; whether it also ends higher is open.

## Round 5: the slide penalty from the start (2026-12-28 14:56 ET)

Hypothesis: the strips policies push the sheet off the table (44 % of the free episodes at epoch 1700) because sliding costs nothing at the 12 cm gate; they first learn to
fold by pushing and must unlearn it later. Change against `strips_splitpolicy_gate_nopinch` (round 2), nothing else: `slide_penalty_scale` is 200 per m at the 12 cm gate too
(was 0). Run `strips_splitpolicy_gate_nopinch_slide`, seed 1, job in `jobs_round5.txt`. Smoke 475985 passed. Risk: the penalty may keep the policy from touching the sheet.
Compare home rate, off_table and end angle with round 2 at the same epoch (seed 1: 9.6 % at ~1000, 21.5 % at 1274; seed 2: 4.8 % at 1190).

At the same time job 475986 (`probe_strips`) tests six strips policies at the 12 cm and at the 6 cm gate (`MAX_SLIDE=0.06` of run_probe_batch1.sh).
Outcome: stopped at 16:48 ET on Yibo's word to free a node, too early to tell (0 % from home at epoch 185). The test is below.

**Six strips policies, epoch 1700-4300** (job 475986, `results/batch1/<run>_ep<epoch>_free[_slide0.06]/`, 1 seed, deterministic, free sheet, 4096 envs; from home unless named):

| run | 12 cm gate | 6 cm gate | 12 cm at 0 / 90 / 180 / 270 deg | flat, 12 cm | lifted, 12 cm | off the table, 12 cm | pressing, mean |
|---|---|---|---|---|---|---|---|
| strips_prior_fixed_pinch_centre ep 4300 | 60.3 % | 41.5 % | 68 / 44 / 53 / 76 % | 36.1 % | 49.3 % | 25 % | 11 N |
| strips_splitpolicy_gate_nopinch ep 3900 | 57.1 % | 36.6 % | 66 / 75 / 52 / 35 % | 37.3 % | 42.1 % | 15 % | 10 N |
| strips_prior_gate_nopinch ep 3900 | 56.4 % | 27.9 % | 76 / 59 / 36 / 54 % | 39.8 % | 57.2 % | 22 % | 11 N |
| strips_prior_gate_pinch ep 3800 | 53.3 % | 28.0 % | 49 / 68 / 43 / 56 % | 35.3 % | 50.8 % | 22 % | 10 N |
| strips_diagpolicy_gate_pinch ep 2500 | 47.7 % | 15.9 % | 37 / 67 / 44 / 42 % | 31.8 % | 38.9 % | 27 % | 10 N |
| strips_splitpolicy_gate_pinch ep 1700 | 25.8 % | 4.5 % | 20 / 46 / 29 / 6 % | 11.1 % | 15.7 % | 51 % | 18 N |

- By epoch 3800-4300 every start learns strips to 53-60 %. The fixed-sheet curriculum helps after all: 9.6 % at epoch 3600 with 25 % of the sheets fixed, 60.3 % at 4300 once all are free.
- The pinch reward shows no gain and no loss (53.3 against 56.4 %, one seed each).
- Folding is not the problem now, staying in place is: 74-86 % of the home episodes pass 45 deg; in the recordings at 6 cm several failures reach 180 deg first and then slide on, off the table.
- Seen once in the recordings (`strips_prior_gate_pinch_ep3800_free/episodes/home_007.pkl`): the sheet glides ~12 cm by itself in the first 0.5 s after the reset, before the
  drift anchor is latched. Not looked into.

**12-28 16:37 ET: Yibo stopped the iteration.** The running jobs go on, nothing new is launched.

`view_modes.sh` / `view_modes.py`: live viewer of the two runs from scratch (diag port 8080, strips 8081); start, fixed or free sheet, direction, size and snapshot are picked in the browser.

**12-28 17:35 ET: the two runs from scratch stopped** (`strips_scratch_fixed_pinch` 473888, `diag_scratch_fixed_pinch` 473889) on Yibo's word: no longer informative next to the Play prior runs.
At 16:37 ET: diag 34.7 % from home at the 6 cm gate (epoch 4562), learnt once every sheet was free; strips 21.8 % at epoch 4414 with 25 % of the sheets still fixed, i.e. about 0 % on free sheets.

**12-28 18:59 ET: only `diag_prior_gate_pinch` (473885) and `strips_prior_gate_pinch` (473906) go on;** Yibo had every other run of this study stopped (checkpoints kept).
The five Play prior settings end up alike (1 seed each). Last training rates, free sheets:

| run | epoch | gate | home | flat | lifted |
|---|---|---|---|---|---|
| `diag_prior_gate_pinch` (goes on) | 5652 | 2 cm | 35.6 % | 50.6 % | 49.5 % |
| `diag_prior_fixed_pinch_centre` | 5746 | 2 cm | 44.3 % | 55.9 % | 63.2 % |
| `diag_prior_fixed_pinch` | 6043 | 3 cm | 46.4 % | 68.9 % | 61.3 % |
| `diag_prior_fixed_nopinch` | 6102 | 3 cm | 43.8 % | 56.7 % | 66.7 % |
| `strips_prior_gate_pinch` (goes on) | 5094 | 4 cm | 38.9 % | 42.2 % | 60.7 % |
| `strips_prior_gate_nopinch` | 5144 | 4 cm | 32.7 % | 39.5 % | 61.5 % |
| `strips_prior_fixed_pinch_centre` | 5675 | 3 cm | 39.4 % | 39.9 % | 54.3 % |
| `strips_prior_fixed_pinch` | 5568 | 6 cm | 46.6 % | 38.5 % | 60.2 % |
| `strips_prior_fixed_nopinch` | 5760 | 6 cm | 41.3 % | 42.1 % | 52.9 % |
| `strips_splitpolicy_gate_nopinch` s1 / s2 | 5148 / 2360 | 4 / 12 cm | 32.2 / 19.6 % | 39.4 / 11.9 % | 47.6 / 35.1 % |
| `strips_diagpolicy_gate_pinch` | 3740 | 6 cm | 37.5 % | 31.6 % | 55.7 % |
| `strips_splitpolicy_gate_pinch` | 2886 | 9 cm | 48.8 % | 41.0 % | 39.1 % |

The logged pinch share needs the thumb and TWO fingers; a pinch of thumb and one finger is not counted.

## How long the pinch lasts (2026-12-28, `probe_pinch.py`, `run_probe_pinch.sh`, `render_pinch.py`)

Question: does the pinch reward only buy a short pinch? First episodes of 4096 envs, free sheets, 4 cm slide limit, the stricter success test of 8e369ed7
(rates not comparable with the tables above). Pinched = the reward's test with the thumb against at least one finger (in brackets: at least two).
Home starts that fold; share of the steps pinched, by crease angle:

| run | folds from home | 10-30 deg | 30-60 | 60-90 | 90-120 | 120-150 | longest pinch (median) |
|---|---|---|---|---|---|---|---|
| `strips_prior_gate_pinch` ep 5500 | 40.6 % | 93 (41) % | 91 (41) % | 83 (37) % | 49 (18) % | 11 (1) % | 0.67 (0.22) s |
| `strips_prior_gate_nopinch` ep 5100 | 26.1 % | 79 (52) % | 85 (47) % | 73 (34) % | 41 (13) % | 23 (3) % | 0.50 (0.25) s |
| `diag_prior_gate_pinch` ep 6100 | 69.5 % | 79 (40) % | 66 (42) % | 34 (19) % | 23 (8) % | 15 (2) % | 0.37 (0.18) s |
| `diag_prior_fixed_nopinch` ep 6100 | 57.8 % | 24 (1) % | 12 (0) % | 9 (0) % | 8 (1) % | 2 (0) % | 0.18 (0.10) s |

Outcome: on strips the policy pinches up to ~100 deg with or without the reward. On diag the reward creates the pinch (79 against 24 % at 10-30 deg) but it is
let go early: half the episodes lose it by 73 deg, and only 40 % of the fold's angle is gained while pinched (strips 51 %). Three fingers against the thumb: under 1 % of the steps everywhere.
Home episodes by the largest angle still pinched (diag with the reward): 30-90 deg fold 86.1 %, slide 5.4 cm; over 90 deg 86.0 %, 4.0 cm. Strips: 45.3 %, 10.1 cm and 50.8 %, 7.2 cm.
So a longer pinch goes with a little less slide, not with more folds (observational). 11-14 % of the home episodes never pinch and never fold.
Numbers in `results/pinch/<run>/pinch.json`, videos with the pinch marked in `results/pinch/videos/`.

## pinchHold reward (2026-12-28)

Hypothesis: paying the fold progress more while the half is pinched makes the policy keep the pinch while it folds (on diag it lets go by ~73 deg) and use more fingers.
Change against `<sheet>_prior_gate_pinch`, nothing else: `reward.pinch_hold_weights: [1.0, 1.5, 2.0, 2.5]` (fold progress times this with 0 / 1 / 2 / 3+ fingers
against the thumb, below 120 deg; every start). The runs use the code of 8e369ed7 (stricter success test, starts 25 / 25 / 50 %), the old runs the code before it, so compare
with `probe_pinch.py` at equal epochs, not by the training logs. Yibo chose two runs, no control on the new code.
Runs (`launch_strips_diag.sh strips_prior_gate_pinchHold diag_prior_gate_pinchHold`, `jobs_pinchHold.txt`): `keypoint_strips_agentReset_inplace_pinchHold`, `keypoint_diag_agentReset_inplace_pinchHold`, seed 1.
Outcome: running.

## Without the reset bank: every start from home (2026-12-28)

Question (Yibo): do strips and center_precise_diag need AgentReset, or does direct RL from home do as well? The two pinchHold runs above against the same runs
with `reset.bank.path: null` and nothing else changed (`strips_diag_home_only.yaml`; Play prior, seed 1, at most 9000 epochs):

| sheet | home 25 %, flat 25 %, lifted 50 % | home 100 % |
|---|---|---|
| strips d2 | `keypoint_strips_agentReset_inplace_pinchHold` (476170) | `keypoint_strips_inplace_pinchHold` |
| center_precise_diag d1 | `keypoint_diag_agentReset_inplace_pinchHold` (476210; 476171 failed on node 082) | `keypoint_diag_inplace_pinchHold` |

Runs: `launch_strips_diag_home_only.sh`, jobs in `jobs_strips_diag_home_only.txt`. Judged by the fold rate from home at equal epochs (1500, 3000, 6000), at the 12 cm and
the 4 cm gate, per direction. The home-only runs see four times as many home starts per epoch. Not called a failure before epoch 6000: strips folded only 8-23 % from
home at epoch ~3000 even with the bank. One seed shows only large differences; a second seed on both sides needs Yibo's word.
Outcome: running (strips 476170; diag 476210 after 476171 hung on node 082).
Epoch 1500 (`results/pinch/*_ep1500`, 4 cm limit; the training gate is still 12 cm), pinchHold against the old `prior_gate_pinch` run at 1500:
- From home neither folds yet (strips 0.0 / 0.0 %, diag 0.1 / 5.9 %); home episodes that pass 150 deg: diag 2 % against 44 %, strips 0 % against 4 %. The old runs
  had twice the home starts (50 % against 25 %), so this is not the reward alone.
- From lifted starts on strips pinchHold holds more: pinched 31 % of the steps against 19 %, thumb against two fingers 17 % against 6 %, 69 % of the angle gained
  while pinched against 47 %; folds 8.5 against 5.6 %. On diag no gain: pinched 7 % against 17 %, folds 11.1 against 19.0 %.
Epoch 3000 (`results/pinch/*_ep3000`, 4 cm limit), pinchHold against the old run at 3000:
- diag from home folds 21.5 % against 39.1 % (flat 30.8 / 33.5 %, lifted 44.5 / 28.9 %). The pinch is NOT kept longer: folded home episodes are pinched 79 / 65 / 14 %
  of the steps at 10-30 / 30-60 / 60-90 deg against 90 / 78 / 19 %. More fingers for a moment: 34 % of the home episodes pinch with three fingers against the thumb, old 5 %.
- strips from home: neither folds yet (0.3 / 1.5 %). From lifted starts pinchHold keeps the pinch: half the episodes past 91 deg (old 26 deg), thumb against two fingers
  14 % of the steps against 5 %, 63 % of the angle gained while pinched against 30 %; fold rate equal (18.1 / 19.2 %).
- Home starts are 25 % of the resets here and 50 % in the old runs, so the lower home rate is not the reward alone. Both go on; next probe at 6000.


Epochs 900-3700 of that comparison (12-29, `run_probe_batch1.sh`, jobs 477990-477997 and 478006-478009, `results/batch1/*_{agentReset,homeOnly}_pinchHold_ep*`; deterministic, free
sheet, ~2000 home episodes each, 1 seed, seed 1; videos in `results/reset_vs_home_videos/`). Fold rate from home, bank / home only:

| sheet, slide limit | epoch 1500 | 3000 | 3700 |
|---|---|---|---|
| strips, 12 cm | 0.0 / 22.2 % | 1.2 / 53.5 % | 14.6 / 61.4 % |
| strips, 4 cm | 0.0 / 3.3 % | 0.3 / 12.0 % | 2.9 / 25.3 % |
| diag, 12 cm | 0.9 / 66.5 % | 67.7 / 75.2 % | 76.7 / 77.1 % |
| diag, 4 cm | 0.1 / 23.1 % | 21.1 / 51.8 % | 31.4 / 63.1 % |

- At 0 / 90 / 180 / 270 deg, epoch 3700, 4 cm: strips 1 / 4 / 0 / 7 against 32 / 43 / 10 / 15 %; diag 24 / 38 / 11 / 52 against 42 / 74 / 55 / 84 %.
- **At equal epochs home only is ahead from home on both sheets**; on diag at 12 cm the bank run has caught up by 3700.
- With about the same number of home starts (home only at 900 against the bank at 3700) the bank is ahead: diag 45.8 / 76.7 %, strips 2.7 / 14.6 % (12 cm). So the
  bank's starts do teach something, but less than the home starts they replace.
- From flat / lifted starts the bank run is better: diag 56.2 / 60.9 against 22.7 / 7.3 %, strips 10.3 / 50.8 against 25.2 / 7.6 % (flat on strips: home only ahead), epoch 3700, 12 cm.
- The in-place curriculum is further on in the home-only runs (strips 6 against 12 cm, diag 2 against 4 cm at ~3800), which adds to the gap at 4 cm.
Epoch 6000 (`results/pinch/*_ep6000`, 4 cm limit), pinchHold against the old run at 6000; fold rate from home / flat / lifted starts:
- strips 23.0 / 35.2 / 60.9 % against 44.2 / 36.9 / 39.8 %. The pinch is what was asked for: folded home episodes are pinched 96 % of the steps at 60-90 deg (83 % with two or
  more fingers) against 61 % (25 %); 63 % of the home episodes pinch with three fingers, old 13 %; 60 % of the angle is gained while pinched against 42 %.
  The home starts fail by sliding, not by folding: 99 % of those pinched past 90 deg reach 150 deg, median slide 12.2 cm (old 6.7 cm). The run's gate is still 6 cm (home 49.6 % there), the old run's was 4 cm.
- diag 46.7 / 60.9 / 70.5 % against 64.4 / 48.9 / 34.5 %. More fingers (three-finger pinch in 55 % of the home episodes against 6 %) but not longer: 32 % of the steps at 60-90 deg against 36 %.
- Lower from home and higher from lifted starts in both: the new runs reset 25 % from home and 50 % lifted, the old ones 50 % and 33 %; the reward's own part cannot be told apart with these runs.

Epoch 6000 (12-29, jobs 478620-478627, same test; the bank runs agree with `probe_pinch.py`: 23.0 / 46.7 % at 4 cm). Fold rate, bank / home only:

| sheet, slide limit | home | at 0 / 90 / 180 / 270 deg, bank | home only | flat | lifted |
|---|---|---|---|---|---|
| strips, 12 cm | 67.8 / 74.0 % | 64 / 63 / 62 / 82 | 78 / 79 / 71 / 69 | 53.3 / 27.3 % | 75.1 / 5.6 % |
| strips, 4 cm | 24.2 / 55.7 % | 26 / 20 / 6 / 43 | 57 / 55 / 50 / 62 | 33.7 / 14.8 % | 60.4 / 1.8 % |
| diag, 12 cm | 80.3 / 84.4 % | 84 / 85 / 70 / 83 | 73 / 88 / 81 / 96 | 62.9 / 25.5 % | 74.3 / 6.9 % |
| diag, 4 cm | 45.0 / 75.5 % | 59 / 54 / 20 / 50 | 55 / 84 / 68 / 94 | 59.7 / 12.8 % | 74.4 / 2.3 % |

Outcome: from home the bank run has nearly caught up at 12 cm, but folding in place (4 cm) stays 30 points behind on both sheets. Its curriculum is behind too (6 against 3 cm on
strips, 3 against 2 cm on diag). With about the same number of home starts (home only at 1500) the bank run is still ahead: strips 67.8 / 22.2 %, diag 80.3 / 66.5 % at 12 cm. For the
start the robot has, home only is the better use of the same training time. 1 seed.

Epoch 9000, the end of all four runs (12-30, jobs 479796-479807, same test). Fold rate, bank / home only:

| sheet | home, 12 cm | home, 4 cm | home, 2 cm | flat, 4 cm | lifted, 4 cm |
|---|---|---|---|---|---|
| strips | 78.0 / 85.0 % | 41.9 / 71.6 % | 8.9 / 42.3 % | 58.9 / 17.2 % | 80.5 / 1.2 % |
| diag | 75.6 / 88.1 % | 51.7 / 83.7 % | 22.2 / 61.4 % | 64.2 / 17.6 % | 80.4 / 0.6 % |

At 0 / 90 / 180 / 270 deg from home, 4 cm: strips bank 52 / 36 / 21 / 58, home only 72 / 64 / 67 / 84; diag bank 50 / 52 / 31 / 75, home only 68 / 92 / 78 / 96 %.
Final outcome: the reset bank does not help strips or center_precise_diag fold from home, least of all in place; it only teaches folding on from flat and lifted states. 1 seed, one mix of
starts (home 25 %).
Epoch 9000, both runs finished (`results/pinch/*_ep9000`, 4 cm limit), pinchHold against the old run at 9000; fold rate from home / flat / lifted starts:
- strips 38.9 / 59.6 / 84.2 % against 58.0 / 45.0 / 40.6 %. Folded home episodes are pinched 98 % of the steps at 60-90 deg (89 % with two or more fingers) against 61 % (28 %),
  72 (50) % at 90-120 deg against 48 (20) %; 65 % of the angle is gained while pinched against 36 %; three fingers against the thumb in 56 % of the home episodes against 10 %.
  Home starts still fail by sliding: of those pinched past 90 deg 99 % reach 150 deg, median slide 9.9 cm (old 3.9 cm), off the table 11.2 % (old 2.2 %).
- diag 50.4 / 67.3 / 79.4 % against 81.2 / 61.2 / 38.8 %. By 9000 the pinch is also kept longer here (not yet at 6000): folded home episodes 40 (27) % of the steps at 60-90 deg
  against 26 (10) %, 34 (20) % at 90-120 deg against 18 (4) %, half still pinched at 107 deg against 73 deg; three-finger pinch in 56 % of the home episodes against 14 %.
- Outcome: pinchHold gives the behaviour (a pinch kept through the fold, with more fingers) on both sheets. The fold rate is lower from home and higher from flat / lifted starts;
  the new runs reset 25 % from home and 50 % lifted, the old ones 50 % and 33 %, so the reward's own part of that is not known (1 seed each, no control on the new code).
