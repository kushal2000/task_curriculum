# nov16_pointcloud_dagger

DAgger of a point-cloud student from the keypoint teacher `flat7RW_base`.

**Outcome: used.** Its B-noise students started the RL finetunes of `nov17_pointcloud_rl`. The students' own fold rates are not recorded here.

- Observation: everything two cameras see over the table, the first-frame cloth cloud with moving / stationary labels, 128 robot points.
- DR: camera errors, cloud 0-6 steps late, proprio 0-3, action 0-2.
- Runs: `outputs/distill/sc_*`, 3000 iterations each. The variants (no goal cloud, clean, no robot points, auxiliary head) are overrides, listed in the recipe's header.
