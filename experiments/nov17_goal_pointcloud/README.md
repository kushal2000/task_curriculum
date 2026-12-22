# nov17_goal_pointcloud

Show the goal as a point cloud. Easy mode (`half_fold`): the half fold from flat. Hard mode (`any_fold`): one more fold from a random folded state.

**Outcome: the keypoint teacher worked, point-cloud RL from scratch failed.**

| run | mode | start | fold rate |
|---|---|---|---|
| `gpH_teacher_ft` | hard, keypoints | finetuned from `flat7RW_base` | 95 % |
| `gpH_teacher` | hard, keypoints | not finetuned | 47 % |
| `gpE_R_shape90` | easy, point cloud, folds within a 90 deg sector | scratch | 39 % |
| `gpE_R_scene` / `gpE_R_shape` | easy, point cloud | scratch | 16 / 4 % |
| `gpH_R_shape90` / `gpH_R_scene` / `gpH_R_shape` | hard, point cloud | scratch | 12 / 9 / 2 % |

One seed, about 3050 epochs. The recipes were renamed since (gpE = `half_fold`, gpH = `any_fold`), the runs keep the old names. DAgger students of both modes are in `outputs/distill/gp{E,H}_D_*`; their fold rates are not recorded here.
