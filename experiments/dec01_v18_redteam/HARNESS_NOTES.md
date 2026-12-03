# Harness notes (v18 red-team)

- 2026-12-01 23:56  `experiments/nov27_controlled_evals/render_rigid_cloth.py` (used by render_cells.sbatch) filmed the
  policy MEAN action: `EnvCloudStudentPlayer.get_action` ignores `deterministic`. FIXED in the shared script: it now adds
  the checkpoint's own action noise (last SAPG block), as the sweeps do; `--mean_action` films the mean on purpose.
  Every clip rendered by a job that STARTED before 23:56 is a mean-action clip (the sweeps' success numbers were always
  sampled). Render jobs that start after this use sampled actions with the shared launcher; private "sampled" copies of
  the renderer are no longer needed.
