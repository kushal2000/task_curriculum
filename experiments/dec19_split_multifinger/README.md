# dec19_split_multifinger

Fold a split sheet (designs d0, d1) from flat, in place, and hold it for 2 s with at least 3 fingers. Does paying fold progress by finger count give more fingers?

**Outcome: failed as a way to get more fingers.** Strict grading never starts. Mild grading ends with the same 3.2 fingers as no grading.

| run | progress paid with 0-5 fingers | gate reached | fold rate | fingers |
|---|---|---|---|---|
| `ungated` | 1, 1, 1, 1, 1, 1 | 6 cm | 31 % | 3.2 |
| `graded5f` | 0, 0.05, 0.3, 0.8, 0.9, 1 | 9 cm | 45 % | 3.2 |
| `graded3f` | 0, 0.05, 0.3, 1, 1, 1 | 12 cm | 0 % | 1.3 |
| `hardgate3f` | 0, 0, 0, 1, 1, 1 | 12 cm | 0 % | 1.5 |

Keypoint policy, 6000 epochs, one seed, jobs 454333-454336. Rates at different gates do not compare.

- `ungated` and `graded5f` start folding at epoch 1200-1500 and are flat from 4000.
- Goals within 10 deg of closed stay at 8-9 % (150-160 deg: 49-71 %).
- `graded5f` ends 2-3 x more episodes by finger penetration.

**Setup:** `split_multifinger.yaml`. Stiff elastic hinges, goal 150 deg to closed. A finger counts when it presses the moving half with 0.1 N or more, the thumb also on the stationary half (`isaacsimenvs/tasks/cloth/mdp/multi_finger.py`).

```bash
cluster/submit.sh --time=28:00:00 env RUN_TAG=split_d0d1_hold3f_progress_graded5f experiments/train.sh \
    --task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec19_split_multifinger/split_multifinger.yaml \
    --checkpoint pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth 'env.multi_finger.progress_weights=[0,0.05,0.3,0.8,0.9,1]'
```
