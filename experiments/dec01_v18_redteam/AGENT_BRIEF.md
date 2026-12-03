# v18 red-team: brief for a family agent (2026-12-01)

Goal: for ONE design family, find where the v18 policy (v18_2flaps, epoch 4200) stops folding rigid-plate sheets and
which combinations of physics parameters make it work or fail, on four sheet sizes. For every boundary you find, get a
video on each side of it (success -> failure), LOOK at the two videos, and say what changes in the behaviour.

Repo: /share/portal/kk837/task_curriculum_nov25 (run everything from there; do not `cd` elsewhere, do not commit).
Python for the simulator: /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python (the sbatch files use it).
Python for plain scripts (numpy, imageio, PIL, matplotlib): .venv/isaacsim/bin/python.

## Protocol (already built into the launchers; do not change it)
- pinned start: sheet at the table centre, heading 90 deg (goal_random's -90 bin), robot at its default pose
- fold in place, 400 policy steps, actions SAMPLED from the policy (not the mean)
- success = v18's own training criterion: every sheet point within 20 mm of its goal point, held 10 steps
- no observation / action noise (v18 trained without)

## The harness (shared files: DO NOT EDIT; if one has a bug, copy it into your own folder and fix the copy, and say so)
- `experiments/dec01_v18_redteam/redteam.sbatch` + `redteam_eval.py`: ONE simulator startup runs every
  (design, sheet, material bucket) cell, 1 env per cell, EPS episodes each. Env vars:
    SHAPES=a,b,c                          designs (pool shapes)
    SHEETS="[[L,W,slab],...]"             metres; default = the 12 standard sheets below
    C="[...]" W="[...]" TAU="[...]"       bucket EDGES: bins between neighbouring edges (bending length [m], areal
                                          density [kg/m^2], bending time [s]); buckets = product of the bins
    EPS=10 REPS=1
  Extra hydra overrides go after the script name. Result: outputs/v18_redteam/<job name>.json (one row per cell:
  design, length, width, slab, bucket, ci/wi/ti, c, w, tau, c_max_analytic, episodes, successes, best_mm, end_*).
  IGNORE the `final_mm` field (it is read after the reset and is meaningless).
  Example:
    SHAPES=box2-top-both C="[0.008,0.014,0.024]" W="[0.1,0.3]" TAU="[0.1,0.6]" \
      sbatch --parsable -J redteam_v18_<family>_<what_exactly_it_tests> experiments/dec01_v18_redteam/redteam.sbatch \
      env.physx_chain.hinge_armature=1e-5
- `experiments/dec01_v18_redteam/summarize.py <json...> [--holdable] [--boundaries out.json]`: tables (design x
  size, x slab, x stiffness, x damping, ...), worst cells, and the boundaries: pairs of NEIGHBOURING bins along one
  axis where success goes from >= 70% to <= 30% (each row has the design, the sheet, the axis, the three edges of the
  two bins, the fixed bins of the other axes).
- `experiments/dec01_v18_redteam/render_cells.sbatch`: videos of ONE design on ONE sheet, one clip per bucket. Give it
  the three edges of a boundary along one axis and single bins for the other two, and it films both sides:
    SHAPE=<design> SHEET="[[L,W,slab]]" C="[lo,mid,hi]" W="[lo,hi]" TAU="[lo,hi]" OUT=outputs/v18_redteam/<family>/videos/<name> \
      LABEL="v18 <design> <sheet>" sbatch --parsable -J render_v18_<family>_<boundary> experiments/dec01_v18_redteam/render_cells.sbatch [overrides]
  Clips land in OUT as .mp4 named by bucket and outcome (fold / timeout / off_table ...). One episode per bucket: an
  episode is one sample, so if the clip's outcome contradicts the cell's success rate, film again with SEED=2,3.
  NOTE: this launcher's first smoke test is job 420353 (OUT outputs/v18_redteam/render_smoke_box2, log
  outputs/v18_redteam/slurm_render_v18_smoke_box2_15cm_two_stiffness_bins_420353.out). Before your first render, check
  that it wrote two .mp4 files. If it failed and experiments/dec01_v18_redteam/HARNESS_NOTES.md has no fix, copy the
  sbatch to your folder and fix your copy.
- Slurm: at most 3 of YOUR jobs queued or running at any time (GPUs are scarce: other agents share them). Name every
  job for exactly what it evaluates (`-J`). Never cancel a job that is not yours. Check with
  `squeue -u $USER -o '%i %j %T %M'`. A job takes ~4 min to start the simulator, then ~1-6 min.
- To LOOK at a video: make a contact sheet and Read it, e.g.
    .venv/isaacsim/bin/python -c "
    import sys, numpy as np, imageio.v2 as iio; from PIL import Image
    r = iio.get_reader(sys.argv[1]); n = r.count_frames(); fr = [Image.fromarray(r.get_data(int(i))).resize((480, 360)) for i in np.linspace(0, n - 1, 8)]
    s = Image.new('RGB', (1920, 720)); [s.paste(f, (480 * (k % 4), 360 * (k // 4))) for k, f in enumerate(fr)]; s.save(sys.argv[2], quality=80)" <clip.mp4> <sheet.jpg>
  In the render: the plates are coloured, the green dots are the goal, the label shows step, distance and outcome.

## The standard sheets and ranges
Sizes (length along the fold direction x width): 10x10, 15x15, 25x15, 25x25 cm; slab 1, 3, 5 mm (the default SHEETS).
v18's training ranges, and the wider red-team ranges (go beyond training on purpose):
| parameter | trained on | red-team |
|---|---|---|
| bending length c (stiffness; hinge stiffness ~ w g c^3) | 0.8-4 cm | 0.3-8 cm: C="[0.003,0.005,0.008,0.014,0.024,0.04,0.08]" |
| bending time tau (damping = tau x stiffness) | 0.1-0.6 s | 0.001-2 s: TAU="[0.001,0.01,0.03,0.1,0.6,2.0]" |
| areal density w | 0.06-4 kg/m^2 | 0.02-8: W="[0.02,0.04,0.06,0.17,0.5,1.5,4,8]" |
| hinge armature | 1e-7 kg m^2 | 1e-9 .. 1e-3: env.physx_chain.hinge_armature=<v> (0 = the default 1e-7) |
| slab thickness | 1-5 mm | 0.5 and 8 mm: put them in SHEETS |
| frictions (centres) | cloth 0.6, table 0.55, robot 0.9 | x0.3 and x2: env.rigid_cloth.slat_friction, env.assets.table_friction, env.assets.finger_tip_friction |
| non-centre hinges vs the centre hinge | equal | env.rigid_cloth.hinge_flap_stiffness_scale / hinge_flap_damping_scale / hinge_centre_stiffness_scale / hinge_centre_damping_scale in {0.1, 0.2, 0.5, 2, 5}; strips also env.rigid_cloth.hinge_stiffness_profile="[1,0.7,0.5,0.3,0.5,0.7,1]" (factors across the sheet, interpolated to the hinge count) |
`c_max_analytic` per cell is the sheet's fold-hold limit: above it the folded sheet springs open on its own weight
whatever the policy does. Report those cells as a PHYSICS limit, not a policy failure (summarize.py --holdable drops them).

## Sweeps, in this order (S1 first; then follow what the data says)
- S1  stiffness x damping, w fixed:  C and TAU as above, W="[0.1,0.3]"   (30 buckets x 12 sheets x your designs)
- then boundaries + before/after videos for S1 (the main deliverable), then:
- S2  density:  W as above, C="[0.008,0.014]", TAU="[0.1,0.6]"
- S6  hinge breakdown (families with non-centre hinges), S3 armature, S4 frictions, S5 thickness 0.5 / 8 mm
  -- each with a small material grid, e.g. C="[0.005,0.008,0.014,0.024]" W="[0.1,0.3]" TAU="[0.1,0.6]"
An axis that shows no boundary is a result too: say "no boundary in <range>".

## Deliverable: outputs/v18_redteam/<family>/REPORT.md  (write it early, keep updating it)
1. One-paragraph verdict: where v18 works, where it fails, the main failure mode.
2. Per sheet size (10x10, 15x15, 25x15, 25x25): the success table over stiffness x damping, and the limits found on
   every axis ("works for c <= 2.4 cm; fails above; tau has no effect in 0.001-2 s"), separating policy failures from
   the fold-hold physics limit.
3. A boundary table: design, sheet, axis, value before / after, success before / after, the two video paths, and ONE
   sentence on what you SAW change between the two videos (e.g. "below: pinches the far edge and flips it; above: the
   half springs back as the fingers release").
4. Anything broken or suspicious in the designs or the harness, and every assumption you made.
Numbers must come from the JSONs; say how many episodes each number rests on (10 per cell is thin: pool cells or rerun
with EPS=30 where a boundary matters). Do not state a cause you did not see in a video or a number.
Your final message to the orchestrator: the path of REPORT.md, the 5 most important findings, and open problems.
