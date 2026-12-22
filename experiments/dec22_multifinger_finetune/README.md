# dec22_multifinger_finetune: make the fold use three fingers besides the thumb

## Where dec21 left it (epoch 3000, `../dec21_angle_progress/eval_fingers/`)

`eval_fingers.sh`: 1024 deterministic episodes per checkpoint in its training world. Share of the steps, per
fold-angle bin, with each finger pressing (>= 0.1 N) on the moving half:

| run (epoch) | folds | 2-5 deg: index / middle / ring / pinky / thumb | 30-90 deg | fold progress made with >= 3 non-thumb fingers* |
|---|---|---|---|---|
| goal180_angle s1 (3000) | 52 % | 0.59 / 0.18 / 0.04 / 0.01 / 0.64 | 0.80 / 0.50 / 0.01 / 0.03 / 0.84 | ~2 % |
| goal180_angle s2 (3000) | 54 % | 0.67 / 0.14 / 0.01 / 0.01 / 0.49 | 0.64 / 0.63 / 0.00 / 0.08 / 0.68 | ~19 % |
| goal150to180_keypointerr s2 (3000) | 31 % | 0.33 / 0.18 / 0.06 / 0.01 / 0.63 | 0.69 / 0.48 / 0.01 / 0.05 / 0.79 | ~19 % |
| goal180_angle_faredge s1 (3000) | 43 % | 0.02 / 0.45 / 0.04 / 0.16 / 0.47 | 0.10 / 0.57 / 0.02 / 0.32 / 0.62 | ~3 % |
| goal180_angle_graded3f_nothumb s1 (2800) | 30 % | 0.38 / 0.23 / 0.04 / 0.00 / 0.65 | 0.89 / 0.70 / 0.40 / 0.19 / 0.92 | ~42 % |

\* share of the fold progress made with 4 or 5 fingers counted (the count includes the thumb).

Every policy folds with a pinch: the index (and later the middle) under the moving half pushing up, the thumb on
top of it pushing down (the sign of the vertical contact force). The ring and the pinky do not touch the sheet
until late in the fold. Paying the progress by non-thumb finger count (`graded3f_nothumb`) brings the ring and
pinky in above 30 deg, but one of its two seeds never started (as with most runs from the prior).

## Hypothesis

A policy that already folds can be reshaped by the graded pay; the start from the prior is the unreliable part.
So: continue from one folding policy (`goal180_angle` seed 2, epoch 3000) and change only what is paid.

## Runs (2 seeds each, 3000 epochs, recipe `../dec21_angle_progress/split_angle.yaml` + overrides)

All: `reward.fold_progress: angle`, `multi_finger.progress_thumb: false` (the count is the four other fingers on
the moving half).

| run (wandb name `split_d0d1_...`) | progress_weights (0..3+ fingers) | start lift (0-30 deg, 300) | asks |
|---|---|---|---|
| `finetune_graded3f_nothumb` | 0, 0.2, 0.5, 1 | off | does the graded pay add fingers to a folding policy? |
| `finetune_strict3f_nothumb` | 0, 0, 0.1, 1 | off | is a steeper grade needed, and does the fold survive it? |
| `finetune_graded3f_nothumb_lift3f` | 0, 0.2, 0.5, 1 | lift_weights 0, 0.2, 0.5, 1 | does paying the first 30 deg by lifting fingers make three fingers start the fold? |

Task change for the third run: with `fold_progress: angle` the start lift reward reads the crease hinges' angle
(before: the angle inferred from the fold error, ill-conditioned near flat). Test:
`test_angle_progress.py::test_angle_progress_pays_the_start_lift_on_the_crease_angle`.

    experiments/dec22_multifinger_finetune/launch.sh

Read: `episode_final/done_fold`, `lift_fingers`, then `eval_fingers.sh` on the checkpoints at epoch 1000 and 3000.

## Results

(pending)
