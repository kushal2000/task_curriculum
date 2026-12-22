# dec19_pc_6families

Six fold families with a point-cloud policy: all at once, or easy families first? Success now needs the asked fold (`surface_ordered`), not one that looks like it.

**Outcome: failed as a policy, useful as a start.** All runs stay at 9-15 % and never pass the first gate (12 cm). The box2 + split checkpoint is where `dec21_progress_goal`'s good policy began.

| run | families | starts from | fold rate |
|---|---|---|---|
| `pc_6families_joint` | six | Play prior | 9 % |
| `pc_6families_staged_box2split` | box2, split | Play prior | 11 % (box2 19, split 2) |
| `pc_6families_staged_stripflaps` | + strips, corner_flaps | box2split | 15 % (box2 32, corner_flaps 19, split 8, strips 2) |
| `pc_6families_staged_centerPrecise` | six | stripflaps | 12 % |

3000 epochs each, one seed, 4 x RTX 5090.

- Stages end slightly higher (12 % against 9 %) but take 3 x the epochs.
- **Why it fails:** 41 % of the folds are made from the wrong side, the stationary half over the moving one. The progress reward pays those in full (`probe_ordered.py`).

**Start of later runs:** `outputs/2026-12-19/18-20-51/0_pc_6families_staged_box2split/nn/last_*_ep_3000_*.pth`

```bash
RUN=joint|staged experiments/dec19_pc_6families/launch.sh
```

The early stop at 60 % per family never fired and is removed from the code.
