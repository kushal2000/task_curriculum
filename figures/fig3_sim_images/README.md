# Fig. 3: sim images (staged VBD failures, fitted rigid proxies)

Six sim images: two posed rigid-plate training proxies, two VBD cloth folds that fail, and, for each failure,
a rigid proxy with one added hinge fitted to it. No robot, no policy.

| file | what |
|---|---|
| `vbd_states.py` | staged VBD folds (Newton, 41x41 particles): the sheet is folded by kinematically moved particles, then released -> `<out>/<case>.npz` |
| `fit_proxies.py` | least-squares hinge angles of a proxy with one added hinge, fitted to a VBD frame -> `fit.npz` |
| `proxies.py` | the proxy plate/hinge layouts drawn in the figure |
| `render.py` | Isaac Sim RTX (path-traced) renders of the six images |
| `fig3.sbatch` | the three steps in one job: `sbatch figures/fig3_sim_images/fig3.sbatch [vbd frame] [--sweep]` |

Outputs go to `outputs/figures/fig3_sim_images/`.

From `experiments/nov25_paper_fig3` on `kushal/2026-11-22_play_pointcloud` (742229c8), moved here unchanged except for
paths. It has not been run on this branch.

- The job targets the `portal` partition and `.venv/...` venvs of the cluster it was written on.
- `render.py` uses Isaac Sim RTX, which segfaults at startup in the container on ORCD GPU nodes. There, render with
  Blender instead (`../fig1_teaser/render_blender.py` is a starting point).
