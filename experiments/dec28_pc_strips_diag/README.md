# dec28_pc_strips_diag

Point-cloud policies for the robot from the two keypoint policies `strips_prior_gate_pinch` (epoch 5900) and `diag_prior_gate_pinch`
(epoch 6500) of `dec27_agentReset`: distilled (DAgger), then point-cloud RL. One student per sheet, or one for both?

**Outcome (2026-12-29 08:45 ET): two single policies, on the robot's disk as `deploy/rigid2deform/policy/pc/stage9_strips_diag_pinch/`;
one policy for both sheets is clearly worse.** 4096 episodes from home, deterministic, success with the sheet moved < 6 cm / < 2 cm:

| policy | diag d1 | strips d2 |
|---|---|---|
| teachers of 12-28 (strips ep 5900, diag ep 6500) | 70.6 / 24.7 | 50.0 / 12.0 |
| their students | 70.1 / 23.8 | 43.7 / 9.8 |
| the same teachers later (`LATE=1`: 8000, 8800) | 77.1 / 33.0 | 58.4 / 16.9 |
| their students | 75.1 / 30.7 | 53.8 / 16.3 |
| one student for both; after 1000 epochs of RL (477071) | 43.4 / 9.3; 68.8 / 20.7 | 24.4 / 4.2; 46.1 / 10.0 |
| RL round 1: five designs, gate from 12 cm, ep 1000 (476247, 476245) | 56.0 / 13.9 | 30.8 / 9.1 |
| RL round 2: `ONE_DESIGN=1`, gate 6 -> 2 cm (476579 ep 2500, 476578 ep 2250) | **80.5 / 49.5** | 65.5 / 18.3 |
| the same from the later students, ep 750 (477399, 477398) | 80.5 / 38.0 | **68.3 / 18.4** |
| gate ends at 4 cm, `LAST_4CM=1`, ep 1250 (476935) | 83.8 / 19.2 | |
| five designs, gate 6 -> 4 cm, `FROM_6CM=1 LAST_4CM=1` (477126 ep 1000, 477138 ep 500) | 63.9 / 13.0 | 33.2 / 7.7 |

- Mean of the five designs: the `ONE_DESIGN` policies 40.6 (diag), 32.0 (strips); the five-design ones 52.4 (477126), 40.5 (476245).
- Weak spots: sheets over 22 cm (diag 46 %), strips folded at 180 deg (41 %).
- A better teacher gets there in fewer RL epochs (750 against ~2250); the end level is about the same. The tight gate costs folds for ~500 epochs, then they come back with less sliding.

| run | teacher | distillation | RL |
|---|---|---|---|
| `strips` | strips policy | strips d2, 4096 envs | strips d0-d4, 2 seeds |
| `diag` | diag policy | center_precise_diag d1, 4096 envs | center_precise_diag d0-d4, 2 seeds |
| `both` | each sheet its own (`FamilyTeachers`) | the two sheets, 8192 envs, half each | all ten designs, 2 seeds |

- Starts from home only, four directions, square sheets of 10-25 cm. Success: every grid point of the moving half within 5 deg for 30 steps.
- Distillation (`strips_diag_pc.yaml`): 3000 iterations, in-place gate fixed at 6 cm; cloud, noise and delays as `dec22_goal180_angle_pc`.
- RL (`strips_diag_pc_rl.yaml`, `launch_rl.sh`): the teachers' rewards (pinch reward too), gate 12 -> 2 cm, half the teacher's noise.
- Not looked at: how hard the fingers press on the finished fold (Yibo, 12-28: leave it for now).

```bash
experiments/dec28_pc_strips_diag/launch.sh strips diag both
STUDENT=<student .pth> experiments/dec28_pc_strips_diag/launch_rl.sh <run>
cluster/submit.sh --time=01:00:00 experiments/dec28_pc_strips_diag/evaluate.sh <name>:<sheets>:<policy .pth>   # then compare_table.py
```

## State on 2026-12-29, 11:30 ET

All runs stopped. Success < 6 cm / < 2 cm on the teacher's design, and the mean of the five designs at < 6 cm:

| run | epoch | teacher's design | five designs |
|---|---|---|---|
| strips 477398 (d2 only), deployed | 1500 | 69.6 / 24.3 % | 32.9 % |
| diag 476579 (d1 only), deployed | 2500 | 80.5 / 49.5 % | 40.6 % |
| diag 477126 (five designs) | 2250 | 66.9 / 15.4 % | 56.4 % |
| strips 476245 (five designs) | 1000 | 30.8 / 9.1 % | 40.5 % |

The five-design runs stay weak on d3 and d4 (21-31 %). Next, once approved: five designs, two seeds per family, from the late students.

## Five designs, equal share, 3000 epochs (2026-12-29)

`LATE=1 EPOCHS=3000`, from the late students, gate 12 -> 2 cm. Mean of the five designs, success < 6 cm / < 2 cm in %:

| run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| strips s1 478032 | 46.0 / 9.6 | 48.4 / 9.5 | 53.1 / 10.5 | 50.8 / 13.4 | 51.0 / 14.5 | stopped |
| strips s2 478033 | 46.7 / 7.3 | 45.4 / 10.7 | 48.6 / 8.6 | 50.9 / 10.9 | 52.6 / 15.1 | 52.0 / 17.4 |
| diag s1 478034 | 52.7 / 14.0 | 54.6 / 17.9 | 57.1 / 20.7 | 57.5 / 17.9 | 53.0 / 21.6 | 53.3 / 25.0 |
| diag s2 478035 | 51.0 / 15.4 | 52.7 / 15.5 | 55.7 / 21.6 | 53.1 / 26.2 | stopped | |

Level from about epoch 1500 at < 6 cm; the tighter gate then trades it for less slide. d3 and d4 end at 26-33 %. On the teacher's own design
the policies trained on it alone stay ahead (strips d2 69.6 against 43.2 %, diag d1 80.5 against 60.0 %, at epoch 3000).

The evaluations and rendered videos behind these numbers: `~/mit/task_curriculum_archive/distillPinch_dec28_pc_strips_diag/` (unpack `evaluations.tar.gz` into
`results/` for `compare_table.py`); the checkpoints: `outputs/` and `outputs/distill/`. Merged from the `distillPinch` worktree on 2026-12-30.
