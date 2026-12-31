# dec28_split_agentReset: split in all four directions, with and without the reset bank

Does starting from the bank teach split the directions that home-only training learns badly? dec26's all-direction point-cloud run (home only, epoch
12000, every piece folded) folds 71 / 67 / 50 / 31 % top to bottom / right to left / left to right / bottom to top at the 12 cm gate, 32 / 18 / 6 / 0.2 %
under 4 cm drift.

| run (`launch.sh`) | starts |
|---|---|
| `keypoint_split_agentReset_inplace_pinch` | home 25 %, flat 25 %, lifted pinch 50 % (`merged_round1_no_low.pt`) |
| `keypoint_split_inplace_pinch` | home 100 % |

The same in both (`keypoint_split.yaml`, on dec27_agentReset's strips / diag recipe): square split d0, 10-25 cm, keypoint observation, Play prior, in-place
curriculum 12 -> 2 cm (tightened at 50 % folds from home), pinch reward (25, once per episode), at most 9000 epochs, 1 seed.

Judged per direction from home at the same epoch (2000, 4000), at the 12 cm and the 4 cm gate. The home-only run sees four times as many home starts per epoch.

Outcome: both finished at epoch 9000 (2026-12-29, `jobs.txt`). The bank does not teach the weak direction and does not help from home: 30 against 48 % at the 4 cm gate, 72 against 71 % at 12 cm (1 seed). First launched as `split_prior_gate_pinch[_homeonly]` (476103, 476104), cancelled at epoch ~40 only to rename them.

## Results (`run_probe.sh`, `results/`; from home, sheet free, ~2000 home episodes per row, 1 seed)

Fold rate at top to bottom (90 deg) / right to left (0) / left to right (180) / bottom to top (270):

| run | epoch | 12 cm gate | by direction | 4 cm gate | by direction |
|---|---|---|---|---|---|
| agentReset | 2000 | 9.8 % | 33 / 7 / 0 / 0 | 4.5 % | 15 / 2 / 0 / 0 |
| home only | 2000 | 51.4 % | 9 / 55 / 50 / 87 | 8.8 % | 0 / 4 / 1 / 31 |
| agentReset | 4000 | 71.3 % | 93 / 86 / 68 / 38 | 30.9 % | 65 / 38 / 19 / 3 |
| home only | 4000 | 66.1 % | 33 / 76 / 61 / 95 | 26.8 % | 2 / 22 / 18 / 68 |

- Each run has one weak direction, the opposite one: bottom to top with the bank, top to bottom without. So on the keypoint policy home-only training does
  not end in "top to bottom only", and the bank does not make the directions even. Why the weak side differs is not known (one seed each).
- agentReset bottom to top: 6.5 % from the bank's flat starts too, while its lifted starts fold 89.5 % (all directions together).
- Pressing on the fold, home starts at 12 cm: 10.3 N with the bank, 4.2 N without.
- The recorder only saves episodes that end before the time limit, so the videos show no timeouts.

Live viewer of both policies: `view.sh` (port 8080).

Seen in the viewer (Yibo, 2026-12-29): the agentReset policy folds with the non-thumb fingers in every direction, the home-only policy with the thumb in every
direction. That would explain the opposite weak directions (not tested). The bank has no large effect on split.

### Epoch 6000 (12-29), and which digits lift

From home, same probe; top to bottom / right to left / left to right / bottom to top:

| run | 12 cm gate | by direction | 4 cm gate | by direction | pressing on the fold (12 cm) |
|---|---|---|---|---|---|
| agentReset | 73.6 % | 93 / 90 / 67 / 44 | 34.1 % | 82 / 33 / 21 / 1 | 11.2 N |
| home only | 63.0 % | 25 / 67 / 65 / 95 | 36.5 % | 5 / 15 / 45 / 82 | 7.4 N |

Digits that press the moving half's outer face (>= 0.1 N) while the crease goes from 5 to 60 deg, folds from home (`[lift]` of probe_policy.py, 12 cm):
in every direction agentReset lifts with the fingers only (95-97 % of the steps; index 72-81 %, pinky 78-84 %, middle 17-27 %, ring ~0, thumb 0) and home only
with the thumb only (97-99 %). Each policy has one way to lift and uses it in all four directions.

### Epoch 9000 (12-29, final)

| run | 12 cm gate | by direction | 4 cm gate | by direction | pressing on the fold (12 cm) |
|---|---|---|---|---|---|
| agentReset | 71.7 % | 93 / 83 / 69 / 44 | 30.1 % | 68 / 40 / 10 / 6 | 11.3 N |
| home only | 71.4 % | 34 / 76 / 79 / 96 | 47.6 % | 14 / 32 / 60 / 85 | 9.5 N |

Same digits as at 6000: agentReset fingers only (95-97 % of the steps), home only thumb only (97-98 %). agentReset folds 98 % of its lifted and 73 % of its flat
starts (12 cm). Neither run left the 4 cm stage of the curriculum. Videos: `results/videos_ep9000/`.
