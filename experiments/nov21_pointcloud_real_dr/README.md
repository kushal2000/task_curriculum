# nov21_pointcloud_real_dr

DAgger students for the real single-camera setup, from the `flat7RW_fric` teacher.

**Outcome: trained, not evaluated here.** All five students ran their 3000 iterations. No fold rate is recorded in this repository.

| recipe | points | camera DR | seeds |
|---|---|---|---|
| `rigidcloth_pc_goal_1cam` | 1024 | camera errors, cloud 0-6 steps late | 1 |
| `rigidcloth_pc_goal_1cam_512` | 512 | same | 1 |
| `rigidcloth_pc_goal_1cam_512_realDR` | 512 | + `pointcloud_real` (lost robot points, floating points, cloud 0-8 steps late) | 3 |

Checkpoints: `outputs/distill/rigidcloth_pc_goal_1cam*`.
