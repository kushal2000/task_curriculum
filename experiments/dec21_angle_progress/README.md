# dec21_angle_progress

Pay fold progress per degree of the crease angle instead of keypoint distance, so the start of a 180 deg fold is paid like the rest. Split sheet (d0, d1), keypoint policy, from the Play prior.

**Outcome: worked.** The first runs to learn the full fold from the prior. Not reliable: with two of the three angle settings one of the two seeds stays at 0 %.

| run | goal | progress paid by | gate, fold rate: seed 1 | seed 2 |
|---|---|---|---|---|
| `goal180_angle` | 180 deg | angle | 6 cm, 40 % | 6 cm, 29 % |
| `goal180_angle_faredge` | 180 deg | angle; fingers led to the far edge | 4 cm, 29 % | 0 % |
| `goal180_angle_graded3f_nothumb` | 180 deg | angle x non-thumb finger count | 6 cm, 37 % | 0 % |
| `goal150to180_keypointerr` | 150-180 deg | keypoint distance | 0 % | 9 cm, 36 % |
| `goal180_keypointerr` | 180 deg | keypoint distance | 0 % | 0 % |

About 5400-6000 epochs (flat runs stopped at 3000), jobs 457743-457747. Rates at different gates do not compare.

**Policies Yibo picked**

- `goal180_angle` seed 2 folds with index, middle and little finger, not the thumb. Continued to epoch 7225: 31 %, still at 6 cm. `outputs/2026-12-21/15-46-12/0_pxpool_split_d0d1_goal180_angle_s2_457745/nn/`, continuation in `outputs/2026-12-22/11-47-01/`.
- `goal180_angle_faredge` seed 1: `outputs/2026-12-21/15-56-34/0_pxpool_split_d0d1_goal180_angle_faredge_s1_457746/nn/`.

**Settings kept in the code**

- `reward.fold_progress: angle`: 250 in all from flat to 180 deg.
- `reward.approach_target: far_edge`: leads the four fingers to the moving half's far edge, the thumb gets no approach reward.
- Goal angle fix: the goal was set to 157-180 deg because the contact shells were thought to stop the fold. They do not, so 180 deg is now 180 deg. Closed sheets within tolerance rose from 40 % to 99.5 % (`closure_probe.py`).

**Run**

```bash
experiments/dec21_angle_progress/launch.sh [run ...]                    # two seeds each, about 21 h
experiments/dec21_angle_progress/eval_fingers.sh <run dir name> <epoch>  # which fingers fold
```

`continue_4gpu.sh` continues a full checkpoint on 4 GPUs; `probe_drift*` measures how far the sheet slides. `graded3f_nothumb` reruns only from branch `yiboc/2026-12-22_snapshot_before_cleanup`.
