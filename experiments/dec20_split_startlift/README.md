# dec20_split_startlift

Fold a split sheet (d0, d1) all the way (180 deg) from flat. Does an extra reward for the first 30 deg make several fingers start the fold?

**Outcome: failed.** No run from the prior ever folds. Only the run continued from dec19 does.

| run | starts from | hold | extra | fold rate |
|---|---|---|---|---|
| `hold3f_ungated_continue` | dec19 `ungated`, epoch 6000 | 3 fingers | | 19 % (6 cm gate) |
| `hold3f_ungated` | prior | 3 fingers | | 0 % |
| `holdnofinger_ungated` | prior | no finger asked | | 0 % |
| `hold3f_graded4f_nothumb` | prior | 3 fingers | progress paid by non-thumb fingers | 0 % |
| `hold3f_graded4f_nothumb_lift3f` | prior | 3 fingers | + start lift reward | 0 % |

Keypoint policy, one seed, about 4800 epochs, jobs 456661-456665.

**Why:** the progress reward is the drop of the keypoint distance. The first 10 deg of a 180 deg fold are 0.4 % of it, so the start is almost unpaid. The start lift reward did not fix it; paying by angle did (`dec21_angle_progress`).

The start lift reward and the non-thumb count are removed from the code. Exact reruns of the last two: branch `yiboc/2026-12-22_snapshot_before_cleanup`. `split_startlift.yaml` is the ungated run.
