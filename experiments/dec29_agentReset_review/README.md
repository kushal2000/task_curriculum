# dec29_agentReset_review: how AgentReset draws its starts, and whether it helps (top to bottom)

Material for the weekly page; no training. `run_paired.sh split|strips|diag` (jobs 478999 to 479001) runs the AgentReset and the home-only checkpoint of
epoch 6000 from the same home starts (seed 7, same sheet, size and pose env by env), 4 cm slide limit, top to bottom only. `analyse.py` pairs the outcomes,
`render.py` makes `images/` and `videos/`.

| sheet | envs | AgentReset | home only | only AgentReset folds | only home-only folds |
|---|---|---|---|---|---|
| split d0 | 523 | 79.9 % | 4.8 % | 396 | 3 |
| strips d2 | 511 | 20.7 % | 58.1 % | 46 | 237 |
| center_precise_diag d1 | 510 | 53.3 % | 79.8 % | 41 | 176 |

1 training seed each. On split the order is reversed bottom to top (1 against 82 %, dec28_split_agentReset), and over all four directions it is 34 against 37 %.

Picture of the starts on strips (4 directions x home, 1/3 and 2/3 of the way, three lifted angles; one finger grouping per row, one camera):
`pick_chain.py` -> `run_start_poses.sh` (job 479091) -> `render_starts.py images/strips_24 122 -25 .62`; page in `page_24/`.

## Pictures of 12-29, second round

- `reach.py <urdf>`: fingertip distance / height of every flat strips state; `pick_set_angle.py` -> `results/chain_set.json`, the ones used in
  `results/chain_set_used.json`; `run_set_angles.sh` + `run_close.sh` -> `images/strips_24_set` (first camera), `images/strips_24_set_close` (closer).
  Columns: home, 1/3, 2/3, lifted SET at 15 / 40 / 70 deg; states near the median. `check_set.py` compares picture and bank.
- `pick_gestures.py` (set at 40 deg, stored forces agree with the label) and `run_gestures.sh` -> `images/gestures_close/gesture_<n>_<view>.png`.
- The bank's 2/3 states are few for b2t (191 of 1320 arrived) and l2r (123 of 1442): the straight joint path meets the sheet or the table there.

## Epoch 9000, all four directions at the 2 cm limit (12-30)

`run_four.sh split|strips|diag` (`probe_four.py`): AgentReset and home only on identical starts -> `results/<sheet>_<run>_ep9000_four_slide0.02/`. `pick_cells.py`: a
typical episode per board and direction (`results/cells_used.json`: the ones shown), `render_cell.py` -> `videos/cells/<sheet>_<ar|home>_<direction>.mp4`,
no text, no goal outline. Split at 2 cm with the official probe: `dec28_split_agentReset/results/*_ep9000_slide0.02`.

At the 4 cm limit: `GATE=0.04 RECORD=40 run_four.sh ...` -> `..._slide0.04/`; `pick_cells_4cm.py` (candidates), `make_cells_4cm.py` -> 18 clips in `videos/cells_4cm/`,
list with start, slide, angle and sha256 in `results/cells_4cm_used.json`.

## Is what the lifted starts teach used from home? (12-30)

`export_curves.py` + `curves_csv.py` -> `results/curves/training_curves.csv` (tensorboard, success per start kind, exploration coefficient 0 only, at the slide limit of the
moment; the episode counter stops at 2^24). `run_checkpoints.sh` (`probe_checkpoints.py`) -> 21 checkpoints per run at a fixed 4 cm and at any slide, `curves_fixed.py` ->
`results/curves/fixed_4cm_curves.csv`. `plot_curves.py` -> `page_curves/`.

- Lifted is learned long before home (split, epoch 1500, any slide: 76.5 vs 0.5 %), and home only cannot fold from lifted starts (5-6 % at any slide, epoch 9000): two skills.
- Home takes off later by epoch with AgentReset on all three; per home episode it is not slower (10 %: split 1.31 vs 4.70 M, strips 2.00 vs 2.67, diag 1.01 vs 1.09).
- Epoch 9000, from home at any slide, AgentReset / home only: split 82.9 / 74.3 %, strips 80.0 / 82.1, diag 75.1 / 89.3. Split and strips: the 4 cm gap is slide; diag: slide and fewer folds.
