# dec2_fold_families

One point-cloud policy for six families of fold shapes: box2, split, corner_flaps, strips, center_precise_vert, center_precise_diag.

**Outcome: partly worked.** Overall fold rates are fair, but box2 carries them.

| run | start | epochs | gate reached | fold rate |
|---|---|---|---|---|
| `six_families_from_2flapsInplace_4gpu` | nov25's 2flaps in-place policy | 7600 | 2 cm | 63 % |
| `six_families_from_v18_deployDR_4GPU` | v18 random-flaps policy | 7200 | 9 cm | 48 % |
| `six_families_play_4gpu` | Play prior | 21700 | 4 cm | 46 % |

- Play run at 3000-3500 epochs: box2 71 %, corner_flaps 32 %, split 12 %, the other three 2-4 %. strips was still at 3 % at the end.
- Success here (`surface`) accepts any fold that looks right, also one made from the wrong side. `dec19_pc_6families` closes that.
