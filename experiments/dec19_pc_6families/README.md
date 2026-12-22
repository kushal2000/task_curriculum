# dec19_pc_6families: the six fold-shape families with a point-cloud actor, all at once or in stages

Task `Isaacsimenvs-RigidCloth-Direct-v0`, Flexiv Rizon 4s + right Wuji hand, point-cloud observations (64 live +
64 goal points), SAPG on 4 x gpu_5090 nodes (6144 envs per rank, 24576 in all, `PC_PARAM_AVERAGE=1`), one seed.
Start: the Play point-cloud prior `play_pc_real_rl_from_dagger_ep55000_fp16.pth` (from
`outputs/intersect_start/rlDagger/`, with our `student_env.json`), actor frozen 50 epochs. Question: does training
the families in stages (easy first) beat training all six together?

## Environment (pc_6families.yaml)

`dec2_fold_families/fold_families.yaml` with four changes:

- Success `surface_ordered`: every particle against its own place in the goal sheet, so only the designated fold
  counts. Held 10 steps.
- `termination.sheet_airborne_height: 0.01`: the whole sheet 1 cm above where it landed ends the episode as a
  failure (`airborne`).
- 4 ranks x 6144 envs; the curricula's windows per rank (12500).
- Weights-only `snap_*` every 500 epochs; at most 3000 epochs per run.

Unchanged from dec2: camera DR without extrinsic errors (depth noise, drops, cloud 0-6 steps late), proprio 0-3 and
action 0-2 steps late, plate2 material, hinge DR, in-place gate 12 -> 2 cm and off-table inf -> 0 cm, both from
their loosest stage in every run, lr 8.8e-6.

## Runs

Local folders carry a leading `0_` (SAPG reads it as the policy index); wandb names do not. wandb group
`dec19_pc_6families`.

| run | pool | starts from | ends |
|---|---|---|---|
| `pc_6families_joint` | all six, equal shares | Play prior | 3000 epochs |
| `pc_6families_staged_box2split` | box2, split | Play prior | every family >= 60% over 200 epochs, or 3000 |
| `pc_6families_staged_stripflaps` | + strips, corner_flaps | box2split's last checkpoint | as above |
| `pc_6families_staged_centerPrecise` | + center_precise_vert, center_precise_diag (all six) | stripflaps' last | 3000 epochs |

A stage starts from the whole last checkpoint of the one before (actor, critic, normalisers), weights only: the
epoch, the optimizer and both curricula start again. The early stop (`train.py --stop_family_fold_rate`,
`segment_observer.py`) counts rank 0's envs, at whatever gate stage is in force.

```bash
RUN=joint  experiments/dec19_pc_6families/launch.sh
RUN=staged experiments/dec19_pc_6families/launch.sh   # three jobs, each waiting for the one before
SMOKE=1 RUN=staged experiments/dec19_pc_6families/launch.sh
```

## What to expect

The 12-02 run `0_pcrl_six_families_play_4gpu_s1` (same prior, all six, `surface` success, no airborne end) folded,
over epochs 3000-3500: box2 71%, corner_flaps 32%, split 12%, strips 3%, center_precise_vert 2%, center_precise_diag
4%; at epoch 21700 (gate stage 3) strips was still at 3%. So the 60% stops are not likely within 3000 epochs: the
stages will most likely run to their cap, and stripflaps' strips is the likely holdout.

## Evaluation

Per family, at the tightest gate (2 cm), from `last_*` or the final gate stage's `snap_*` (not `best`: it is chosen on
the training reward, which falls as the gate tightens). Compare the runs on env steps: final fold rate per family,
and the steps to reach it.

## Results

(to fill in)
