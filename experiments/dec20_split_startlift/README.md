# dec20_split_startlift

Fold a split sheet (designs d0, d1) all the way from a flat start, in place. Follows
`dec19_split_multifinger`: there the policies pried the moving half up with one finger (graded5f the
thumb, ungated the index) and only later pressed with 3-4 fingers. Five runs, one seed each, 6000 epochs,
24576 envs, about 21 h. Recipe: `split_startlift.yaml` (the settings every run shares are in its header).

| run (wandb name) | job | starts from | fold progress reward | hold | start lift reward |
|---|---|---|---|---|---|
| `split_d0d1_hold3f_ungated_continue` | 456661 | dec19 ungated, epoch 6000 (weights only) | any finger count | >= 3 fingers | no |
| `split_d0d1_hold3f_ungated` | 456662 | prior | any finger count | >= 3 fingers | no |
| `split_d0d1_holdnofinger_ungated` | 456663 | prior | any finger count | no finger asked | no |
| `split_d0d1_hold3f_graded4f_nothumb` | 456664 | prior | x [0, 0.05, 0.3, 0.8, 1] by the four other fingers on the moving half | >= 3 fingers | no |
| `split_d0d1_hold3f_graded4f_nothumb_lift3f` | 456665 | prior | as above | >= 3 fingers | yes |

Prior: `pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth`. The hold count is dec19's (fingers
pressing >= 0.1 N on the moving half, + the thumb on the stationary half).

Differences from dec19: the goal is the full fold only (`goal_angle_deg: [180, 180]` = the angle the
contact shells let the sheet close to, 156-180 deg), no goal angle is drawn.

**Start lift reward** (`multi_finger.lift_weights`): raising the moving half from flat to 30 deg pays 300 in
all, evenly per degree, ratcheted, x [0, 0.1, 0.5, 1] by the lifting fingers of the step. A lifting finger
is not the thumb, presses >= 0.1 N on the moving half, and has its fingertip point at most 3 mm above the
surface (contact shell) of the plate it presses: against the edge or under the plate, not on top. Why: the
fold progress reward is the drop of the keypoint distance, and the first 10 deg are 0.4 % of it (30 deg:
3.4 %), so no weight on the progress reward reaches the start of the fold.

Thresholds, measured on dec19's two policies (448 episodes each, `eval_fullfold/` there): of the fingers
touching the moving half under 30 deg, over 95 % press with more than 0.2 N, so 0.1 N separates touching
from not touching. Fingers on top of the flat sheet have the fingertip point under 3 mm above the shell in
0-5 % of the steps; the prying fingers in about half of theirs.

```bash
cluster/submit.sh --time=28:00:00 env RUN_TAG=split_d0d1_hold3f_graded4f_nothumb_lift3f experiments/train.sh \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec20_split_startlift/split_startlift.yaml \
    --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth \
    env.multi_finger.progress_thumb=false 'env.multi_finger.progress_weights=[0,0.05,0.3,0.8,1]' \
    'env.multi_finger.lift_weights=[0,0.1,0.5,1]'
```

The others: drop `lift_weights` (graded4f_nothumb); drop all three (ungated); add
`env.multi_finger.hold_fingers=0` (holdnofinger); the dec19 ungated `snap_*_ep_6000.pth` as `--checkpoint`
(continue).

Logged per episode end, every run: `lift_fingers` (the lifting fingers while the sheet rose to 30 deg),
`lift_angle_deg`, `fingers_on_sheet`, `done_fold`; reward term `start_lift_rew`. Success rate =
`episode_final/done_fold` (the scalar `fold_rate` is per step, not a success rate).

## Results

(pending)
