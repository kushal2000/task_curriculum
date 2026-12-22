# dec20_split_all_pc

Fold all five split designs (d0-d4) fully from flat, in place, with a point-cloud policy and a 3-finger hold of 2 s.

**Outcome: failed.** 0 folds in 6000 epochs, never past the first gate (12 cm).

- Run: `pc_split_d0to4_fullfold_hold3f_ungated`, from the Play prior, one seed, 4 x RTX 5090.
- It used the frozen-goal progress reward that also failed in `dec20_pc_6families`. That is the likely cause, not tested separately.
- All designs do fold with the angle reward: see `dec21_progress_goal`, round 5.

`split_all_pc.yaml` now pays the default fold error. The original reward and `fold_error_points` are on branch `yiboc/2026-12-22_snapshot_before_cleanup`.
