# dec19_split_multifinger: fold a split sheet and hold it with >= 3 fingers, from flat, in place

Task `Isaacsimenvs-RigidCloth-Direct-v0`, Flexiv Rizon 4s + right Wuji hand, keypoint observations (the moving
half's four corners), absolute hand actions, SAPG, 24576 envs, prior
`pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth`. Follows `dec15_plate2_hold` (failed; its
five-finger runs were stopped unconverged).

## Environment (split_multifinger.yaml)

- Sheet: the split family, designs d0 and d1 (1 left + 1 right slit), 3 aspects, side 10-25 cm. Each of the two
  moving pieces carries two of the four keypoints, so the policy sees both. d2-d4 (three moving pieces) need
  per-piece keypoints: later.
- Hinges: stiff and elastic (5e-3 .. 5e-2 N m/rad, no plasticity): a piece springs back when let go.
- Goal: the moving half turned 150 deg .. the angle the contact shells let it close to; held 120 steps (2 s).
- In-place gate curriculum 12 -> 2 cm. Failures: sheet off the table top (xy), the whole sheet more than 1 cm off
  the table (`termination.sheet_airborne_height`), finger penetration.
- multiFinger rewards (`env.multi_finger`): count = fingers pressing (>= 0.1 N, any link of the finger) on the
  moving half, + the thumb on the stationary half. The fold progress reward is paid x `progress_weights[count]`;
  a step counts towards the hold only with count >= `hold_fingers` (3).

## Runs (differ only in multi_finger.progress_weights, entries for 0 .. 5 fingers)

Run name `0_pxpool_split_d0d1_hold3f_progress_<variant>_s1_<job>` (local folder and wandb): split d0 + d1, the hold
asks for 3 fingers, and how the fold progress is paid.

| variant | progress_weights | meaning | job |
|---|---|---|---|
| `graded3f` | 0, 0.05, 0.3, 1, 1, 1 | paid more with each finger, in full from 3 (baseline) | 454333 |
| `hardgate3f` | 0, 0, 0, 1, 1, 1 | paid only with 3 or more: does it still start? | 454334 |
| `graded5f` | 0, 0.05, 0.3, 0.8, 0.9, 1 | paid more up to 5 fingers: does it give 4-5? | 454335 |
| `ungated` | 1, 1, 1, 1, 1, 1 | always paid, only the hold asks for fingers: what does the progress gate add? | 454336 |

```bash
cluster/submit.sh --time=28:00:00 env RUN_TAG=split_d0d1_hold3f_progress_hardgate3f experiments/train.sh \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec19_split_multifinger/split_multifinger.yaml \
    --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth \
    'env.multi_finger.progress_weights=[0,0,0,1,1,1]'
```

6000 epochs each, about 18 h at dec15's 11 s / epoch. Logged per episode end: `fingers_on_sheet`,
`fold_in_tolerance`, `longest_fold_hold`; `gate_stage`; termination reason `airborne`.

## Plan

1. At epoch ~1500: gate stage and fold rate of each run. A run still at stage 0 with a flat fold rate is stopped.
2. Runs that reach stage 5 train on to epoch 6000 (resume if still rising).
3. Evaluation: deterministic, 1024 episodes, at the tightest gate (2 cm), per design, with the finger count during
   the fold and during the hold, and per moving piece.
4. Then: per-piece keypoints, d2-d4.

## Open

- Not checked before training: whether the stiff hinge between the upper-left piece and the upper-right one (the
  left pieces are joined only through the right ones) lifts the left piece when the right one folds over. Look at
  the first rollouts (wandb, epoch 0 and every 500).
- A finger pressing down on a flat sheet counts like one lifting it from below.

## Results

Training metrics at the end (6000 epochs, mean of the last 20 logged points, 20 Dec 2026). Not a
deterministic evaluation. The fold rate is `episode_final/done_fold` (per episode: in tolerance with
>= 3 fingers for 120 steps); the scalar `fold_rate` is per step and reads near 0 throughout. Rates of
runs on different gate stages are not comparable.

| run (`split_d0d1_hold3f_progress_…`) | gate reached | fold rate | by goal 150-160 / 160-170 / 170-180 deg | fingers at episode end | ends: slid out / finger penetration / timeout |
|---|---|---|---|---|---|
| `ungated`    | 6 cm (stage 2)  | 31% | 49 / 38 / 8 % | 3.2 | 5 / 5 / 58 %  |
| `graded5f`   | 9 cm (stage 1)  | 45% | 71 / 54 / 9 % | 3.2 | 9 / 12 / 34 % |
| `graded3f`   | 12 cm (stage 0) | 0%  | 0             | 1.3 | 75 / 1 / 24 % |
| `hardgate3f` | 12 cm (stage 0) | 0%  | 0             | 1.5 | 42 / 2 / 56 % |

- `graded3f` and `hardgate3f` never earned fold progress (0.03-0.07 per episode for 21 h): with fewer
  than 3 fingers the weight is 0 or 0.05, and the policy never got past 1-2 fingers.
- `ungated` and `graded5f` started folding at epoch ~1200-1500, first successes at ~2500, and
  plateaued from ~4000. Both end with 3.2 fingers, so grading the progress reward did not add fingers
  beyond what the 3-finger hold requires; `graded5f` has 2-3x the finger-penetration endings.
- Goals within 10 deg of closed (170-180) stay at 8-9 % in both runs. Whether that is physical or
  unlearned is not established (rollouts not inspected).
- Reaching the gate took `ungated` until epoch ~3200 (stage 1) and ~4400 (stage 2); `graded5f` until
  ~3900 (stage 1).
