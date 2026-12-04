# Fig. 8: Codex-written policies vs ours on the EFE cloth fold

Two panels, styled after `outputs/figures/uploads/reference_plot.png`: fold success at 3 cm and time to fold.

| | success (first fold within 3 cm) | time to fold |
|---|---|---|
| Robotiq gripper, Codex-written policy | 5/10 | 20.5 s (mean release of those 5 folds) |
| Wuji hand, Codex-written policy | 0/5 | no fold |
| Ours | 8/10 | 2.97 s |

Ours: values supplied by hand in `plot.py`.

## Where the baseline numbers come from

The baselines are the policies a Codex agent (gpt-6-astra) wrote in a 3 h EFE rigid2deform session (round 3,
task `rigid2deform-cloth-fold-{robotiq-,}i00-standard`). The saved `/app/output/policy.py` was then run without
the agent on held-out cloth starts drawn from secret seeds (`embodied-first-exam/scripts/rigid2deform_remote/heldout.sh`):

- gripper: trial job 31410626, held-out sets `efe_runs/heldout_r3_robotiq_i00` and `..._set2` (5 starts each)
- hand: trial job 31440671, held-out set `efe_runs/heldout_r3_hand_i00` (5 starts)

(`efe_runs` = `/orcd/scratch/orcd/011/hglin/efe_runs`.) Under the task's own rule (fold error < 1.5 cm held 2 s with
the gripper clear) the gripper policy passed 1/10 and the hand 0/5.

"First fold" = the policy's first grasp-and-release (Robotiq pads > 0.02 closed, < 0.005 open); success = fold
error < 3 cm 2 s after that release; time = simulated seconds to the release. `fold_thresholds.py` prints these
and the 1.5-5 cm tables:

```bash
python3 figures/fig8_codex_baselines/fold_thresholds.py \
    /orcd/scratch/orcd/011/hglin/efe_runs/heldout_r3_robotiq_i00/data \
    /orcd/scratch/orcd/011/hglin/efe_runs/heldout_r3_robotiq_i00_set2/data
```

## Make the figure

```bash
.venv_isaaclab3/bin/python figures/fig8_codex_baselines/plot.py figures/fig8_codex_baselines/figure8
```

Writes `figure8.png` (120 dpi, the reference's pixel scale), `figure8@5x.png` (600 dpi) and `figure8.pdf`.
The committed `figure8.png` is the 600 dpi one.
