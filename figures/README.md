# Paper figures

One folder per figure, named `fig<N>_<short name>`. Each holds everything that makes the figure's images:
scripts, job files, small inputs (recordings, meshes), and a README with the commands.

| folder | figure | how it is made |
|---|---|---|
| [`fig1_teaser/`](fig1_teaser/) | Fig. 1: train on rigid plates (many parallel envs), fold four real fabrics | recorded rollouts -> Blender Cycles stills |
| [`fig3_sim_images/`](fig3_sim_images/) | Fig. 3: staged VBD failures and fitted rigid proxies | Newton states -> proxy fit -> Isaac Sim RTX |
| [`fig8_codex_baselines/`](fig8_codex_baselines/) | Fig. 8: Codex-written gripper / hand policies vs ours, success at 3 cm and time to fold | EFE held-out trajectories -> matplotlib |

Conventions:

- Run everything from the repo root. Paths in the scripts are relative to it.
- Outputs go to `outputs/figures/<folder>/`, which is not tracked: create it before an `sbatch`
  (`mkdir -p outputs/figures/<folder>`), because slurm writes the `--output` log there.
- Commit small inputs a figure needs (recordings, mesh caches; a few MB). Leave renders and large intermediates
  out, since the scripts rebuild them.
- Shared assets stay in `assets/` (fabric scans in `assets/fabric_textures/`, the table in `assets/textures/`).
- New figure: copy the closest folder, rename it, and add a row above.
