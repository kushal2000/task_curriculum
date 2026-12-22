# dec20_pc_6families

Fix dec19's wrong-side folds by paying progress towards the goal frozen on the table.

**Outcome: failed.** 0 folds in both attempts; the reward is removed from the code.

| attempt | progress distance | run | epochs | folds | what the policy does |
|---|---|---|---|---|---|
| 1 | farthest particle of the sheet | joint / box2split | 465 / 1152 | 0.2 / 0.3 % | slides the flat sheet towards the goal, which halves the distance |
| 2 | farthest of each half, added | joint / box2split | 5075 / 13500 | 0 / 0 % | holds the sheet still until the time runs out |

**Why attempt 2 fails:** the start pushes the sheet about 6 cm. That raises the stationary half's distance, so lifting the flap no longer beats the best distance so far and is never paid.

`dec21_progress_goal` replaces the reward and still uses `pc_6families.yaml`. That recipe now pays the default fold error. Exact reruns: branch `yiboc/2026-12-22_snapshot_before_cleanup`.

```bash
RUN=joint|box2split experiments/dec20_pc_6families/launch.sh     # RESUME=<run folder> continues one
```
