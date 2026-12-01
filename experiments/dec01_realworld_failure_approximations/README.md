# Dec 1: reproducing the real-world failures on rigid plates, and what to finetune on (v20a/b/c)

Starting point: the Nov 30 real-world rollouts (Notion "Nov 30", copies in `outputs/realworld_videos_nov30/`)
failed on real cloth, while our rigid-plate policies fold almost every rigid design. Goal of the day: find rigid
approximations that make the policy fail **the way it fails on real cloth**, then finetune on them.
Policy under test throughout: **v18b** = `v18_2flaps` ep4200 (random flaps, the best VBD transfer so far).

## 1. The real-world failures (`outputs/realworld_videos_nov30/`)

| clip | cloth | what happens |
|---|---|---|
| rw1 16:17:48 | denim 23 x 23 cm, 10 g (0.19 kg/m^2), pinned 90 deg | palm drags the near half; the cloth **bunches under the palm**; a corner flips -> crumpled diagonal fold, displaced |
| rw2 16:20:00 | terry towel folded to 12.5 x 25 cm, 25 g | near end flips over, then the hand closes on the thick stack and **lifts the towel off the table** |
| rw3 / rw4 | same towel / small red napkin | pressed and rolled / grabbed into the palm and dragged |

The same push on rigid plates flips the whole half cleanly: a rigid half carries its far side for free; cloth only
moves where it is moved. Video: `outputs/realworld_repro/compare_rw1_real_vs_rigid_vs_expressive.mp4`.

## 2. What does NOT reproduce it (v18b, rw1 geometry 23 x 23 cm, 50 episodes per cell)

| change | result |
|---|---|
| sheet size 10 -> 23 cm, denim mass (size ladder `render_limits.sh`) | folds at every size (simple hinge 98%, random flaps 100%) |
| bending length 10 / 20 / 35 mm, slab 3-9 mm, towel geometry (`rw1_sweep.sh`, `rw2_sweep.sh`) | 98-100% on hinge designs |
| plate damping 3 / 6 / 12 1/s (`rw1_damping.sh`) | 96-100% |
| proper quadratic air drag Cd 1.2 / 3.0 (`rw1_airdrag.sh`; new `rigid_cloth.air_drag_cd`) | 90-100% |
| soft / stiff flap creases (`hyp.sh` softflaps_*, stiffflaps) | 74-100% |
| rw2's grasp-and-lift | not reproduced by any rigid condition |

## 3. What DOES break v18b: a piece of the folding half that can fold over on its own

Probes (one extra crease; `make_nlines_any.py --probe / --probe2`; grid `figures/probe1_grid.png`):
* a single line through the centre fold is harmless **while the crossing is a joint** (88-100%): four creases at one
  point lock the pieces. **Cut** at the crossing (`cut_seams`) the freed piece folds alone: 6-40% at d = 0
  (probe1-cut), 58-74% for big T-pieces (probe2-cut, `figures/probe2_designs.png`).
* the size of the freed piece decides it: big freed pieces fail, small ones are carried along.
* designs with such pieces: box2diag4 10%, corners8 4%, 2lines_any 01/02/11 0-36% (`figures/2lines_any_designs.png`).
* material ladders (`ladder.sh`, videos `outputs/realworld_repro/ladder_*.mp4`): light sheets fail (2lines 01:
  0.06 kg/m^2 0% -> 4 kg/m^2 100%), soft cloth fails (corners8: 8 mm 2% -> 40 mm 94%), stiff centre + soft flaps
  fails (corners8 0%) while soft centre + stiff flaps folds (90%).

## 4. The curated set (9 subproblems x 500 locked designs = 4500; `make_curated.py`, `build_curated_locked.py`)

`designs/curated_s{0..8}_*_500_locked/`, file i of every subproblem on the same sheet i (verified against the env's
own draw). New: `seams_are_cuts` (cut = shared edge, no joint), `simple` emulation from any design (non-centre hinges
welded, centre at box2's stiffness). Hold table `hold_limits/curated_4500_locked.csv`. Figure
`figures/curated_9_subproblems_v18.png`. v18b at denim size (48 episodes each, re-biased designs):
S0 98, S1 100, S2 92, **S3 67, S4 44, S5 79**, S6 98, S7 94, **S8 10** -- only about half are hard for v18b.

## 5. Finetunes from v18b (wandb `cloth_curated_v20`, v18's reward unchanged, fold-in-place floor 35%)

| run | train on | hinge DR |
|---|---|---|
| v20a_curated_uniform (364285) | 9 curated groups, own/simple | x[0.7, 1.4] |
| v20b_curated_differential (367703) | same | collaborator's: non-centre damping x[0.001, 0.1], centre x[1, 10]; stiffness non-centre x[0.1, 1], centre x[1, 3] |
| v20c_expressive_sheet (389235) | usheet4 (32 triangles, soft seams), own/simple/partial, per-crease stiffness field, grippy contact DR | centre x[0.7, 1.4], each crease x[0.3, 3] |

VBD zero-shot (20 episodes, pinned 90 deg, 400 steps; 1 cm held / 2 cm / avg best error):

| policy | default | handkerchief |
|---|---|---|
| v18b | 10 / 70 / 18.3 mm | **45 / 50 / 18.5 mm** |
| v20a ep1200 / ep1700 | 15 / 55 / 21.6 ; 10 / 60 / 19.9 | 10 / 65 / 19.1 ; 0 / 30 / 22.7 |
| v20b ep1000 / ep1500 | 0 / 5 / 29.3 ; 10 / 50 / 21.6 | 0 / 20 / 22.7 ; 0 / 30 / 21.9 |
| v20c ep500 / ep1000 | **25 / 75 / 17.3** ; 20 / 35 / 23.2 | 0 / 30 / 24.9 ; 0 / **65** / 20.5 |

* v20a/b train to 83-87% on the curated set but their VBD transfer is flat or falls (handkerchief held 45% -> 0%);
  on the curated designs they trade skills (S3/S4 up, S1/S5 down, S8 0%).
* v20c (expressive sheet) gives the best default-cloth numbers so far (ep500) but swings by checkpoint; its own
  fold-in-place is still ~5-9% at 5 h. No finetune keeps v18b's held handkerchief folds.

## 6. The expressive sheet (`make_usheet.py`; `rigid_cloth.soft_seam_stiffness`)

4 x 4 cells x 2 triangles (union jack), every edge a crease; loop creases are soft seams (two point springs per
crease: free bending, a little in-plane give) -- stable where rigid seams popped (6% NaN, 25 m/s spikes). With
training friction the palm slides the whole sheet off the table; with a **grippy table + soft cloth** it bunches
under the palm like rw1 (footprint 0.44, lift 9 cm). Hold check at 6144 envs: own 95-100% up to 19 mm.

## 7. Also found today

* VBD default's cloth-table friction is effectively ~0.2 (VBD delivers ~0.56 x configured 0.35), below training
  (0.33-0.72): its main failure is the cloth sliding (drag 17 cm on a 10 cm sheet).
* Startup check fixes (`backends/rigid/checks.py`): each shape's hinges reset before its check, a temporary spring
  during the flatness check (free hinges sagged), none during the joint-write proof (it falsely failed light sheets).
* Rendering of rectangular sheets drew plates as squares (fixed: `plate_polys_m`).
* compute-02 hung v20b twice at the first rollout (2 of 4 ranks); its config runs fine elsewhere.

## Files

`repro/` probes, sweeps, ladders, renders, summaries (`hyp.sh` is the generic one-hypothesis runner: H, SHAPES,
EX, NPER, GEO, CK, SKIP_EVAL). `v20/`, `v20c/` hold checks, tables, gates, launches, VBD evals, launch logs.
`videos/` the policy comparison renders. Results live in `outputs/realworld_repro/`, `outputs/v20/`,
`outputs/v20c/`, `outputs/controlled_evals/eval_pinned_*_v20*`. The scripts read and write those paths.
