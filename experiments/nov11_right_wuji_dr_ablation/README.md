# nov11_right_wuji_dr_ablation

Which part of the right-hand DR hurts training? Keypoint policy, 7-shape pool, flat start, any place on the table.

**Outcome: worked.** Hand, friction and felt DR each cost at most 3 points. Everything at once costs about half of the folds.

| run | adds to the base recipe | fold rate |
|---|---|---|
| `flat7RW_base` | nothing | 99 % |
| `flat7RW_fric` | contact frictions and their DR | 99 % |
| `flat7RW_sysid` | identified hand and its DR | 98 % |
| `flat7RW_rigid` | 5 mm felt | 96 % |
| `flat7RW_obsDR` | observation DR | 79 % |
| `flat7RW_allDR` | all of the above, 3 seeds | 40 / 60 / 43 % |

One seed each unless noted, about 3050 epochs. Only the fric, sysid and rigid recipes are kept here.
