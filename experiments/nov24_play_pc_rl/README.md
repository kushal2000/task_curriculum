# nov24_play_pc_rl

SAPG on the fold task straight from the point-cloud Play student (`play_pc_real_dagger_it5400`), without a fold teacher.

**Outcome: worked.** Both cloud sizes learn, also in place (gate at its last stage, 2 cm).

| run | live points | pool | in place | fold rate |
|---|---|---|---|---|
| `play_pc_rl_A` / `A_inplace` | 64 | 7 shapes | no / yes | 99 / 85 % |
| `play_pc_rl_B` / `B_inplace` | 256 | 7 shapes | no / yes | 98 / 97 % |
| `play_pc_rigidclothRL_64live_box2` / `box2_inplace` | 64 | box2 | no / yes | 99 / 99 % |

One seed, 3000 epochs. The actor stays frozen for 50 epochs while a fresh critic warms up. Later experiments use 64 points.
