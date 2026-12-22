# dec22_multifinger_finetune

Make a policy that already folds use three fingers besides the thumb, by paying progress by finger count.

**Outcome: not finished.** The runs were stopped within 75 epochs. Whether finger-count pay can reshape a folding policy is still open.

| run | progress paid with 0-3 non-thumb fingers | extra |
|---|---|---|
| `finetune_graded3f_nothumb` | 0, 0.2, 0.5, 1 | |
| `finetune_strict3f_nothumb` | 0, 0, 0.1, 1 | |
| `finetune_graded3f_nothumb_lift3f` | 0, 0.2, 0.5, 1 | start lift reward |

- **Lesson:** loading an actor-only `snap_*` lost the fold in the first update (KL 9.5). Resume from a full checkpoint: `from/goal180_angle_s2_ep5500_full.pth` (local only, 317 MB).
- `launch.sh` runs only from branch `yiboc/2026-12-22_snapshot_before_cleanup`: the start lift reward and the non-thumb count are removed from the code.

## Why: how the dec21 policies fold

Share of steps in which each finger presses the moving half, at 30-90 deg (`dec21_angle_progress/eval_fingers.sh`, 1024 episodes, epoch 3000):

| policy | folds | index | middle | ring | little | thumb |
|---|---|---|---|---|---|---|
| `goal180_angle` seed 1 | 52 % | 0.80 | 0.50 | 0.01 | 0.03 | 0.84 |
| `goal180_angle` seed 2 | 54 % | 0.64 | 0.63 | 0.00 | 0.08 | 0.68 |
| `goal150to180_keypointerr` seed 2 | 31 % | 0.69 | 0.48 | 0.01 | 0.05 | 0.79 |
| `goal180_angle_faredge` seed 1 | 43 % | 0.10 | 0.57 | 0.02 | 0.32 | 0.62 |
| `goal180_angle_graded3f_nothumb` seed 1 (epoch 2800) | 30 % | 0.89 | 0.70 | 0.40 | 0.19 | 0.92 |

Every policy pinches: index or middle under the moving half, thumb on top. Only the finger-count pay brings in the ring finger.
