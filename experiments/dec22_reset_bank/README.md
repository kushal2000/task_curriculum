# dec22_reset_bank

Scripted initial states for the fold (no policy): the sheet already folded to an angle with its moving half resting on
non-thumb fingers, in each of the four fold directions. Idea from ResetBot (arXiv 2612.31359): train from a bank of
validated intermediate states that keep the controller targets.

- `gen_plate2.py` (`run_gen.sh`): plate2, 15 cm, table centre, DR off, 5 mm contact shell. Per angle and direction:
  solve all 27 joints (the solver of `dec21_nothumb_lift/lift_ik.py`), write the sheet and the robot, let go, hold the
  joint targets for 10 policy steps, keep the state after them (method and the keep rule in the docstring).
- `results/plate2_15cm_{1finger,2fingers}/bank.pt`: per angle, every checked env's `joint_pos`, `joint_vel`,
  `joint_targets`, `sheet_root` (PhysX root transform, world), `sheet_root_vel`, `hinge_pos`, `hinge_vel`, `env_origin`,
  `direction` (0-3: top_to_bottom, bottom_to_top, left_to_right, right_to_left), `kept`, `stable` (still there at 30
  steps), `angle`, `shift`, `finger_force`. `summary.json`: counts per cell and a few states with link frames.
- `report/`: `make_report.py` builds the page (index.html + data.json + robot.json).

## Result (2026-12-22, jobs 460653 two fingers, 460654 one finger)

Kept states (of the solutions checked in the sim, at most 512 per cell):

| run | 15 deg | 30 deg | 45 deg | 60 deg | 75 deg | total |
|---|---|---|---|---|---|---|
| one finger under (top / bottom / left / right) | 109 / 45 / 73 / 118 | 287 / 166 / 206 / 224 | 452 / 417 / 406 / 425 | 461 / 484 / 483 / 473 | 267 / 240 / 246 / 272 | 5854 |
| two fingers under | 51 / 4 / 7 / 24 | 179 / 33 / 69 / 93 | 288 / 118 / 125 / 206 | 356 / 244 / 182 / 322 | 311 / 163 / 162 / 277 | 3214 |

- The half is light: the finger carries 0.03-0.1 N. The first run's 0.1 N rule rejected nearly everything; the rule is
  0.02 N now. At 90 deg the half stands by itself (this world's hinge has no spring), so the angles stop at 75.
- With two fingers asked for, both are within 1.5 mm of the shell but usually one carries the load.
- 15 deg is the scarce cell (the solver finds 58-152 of 4096 with one finger, 7-71 with two).
- Not done: random size / position / yaw, split, the training world's hinge stiffness, the reset code in the env.

## Split sheet, three finger pads, two thumb placements (`gen_split.py`)

Stricter rules asked for on 2026-12-22: the split sheet (`split_d0_a100`, 15 cm, world `split_world.yaml` with elastic hinges
1.6e-2 / 6e-4), three non-thumb finger PADS under the moving part (at least one under each of its two pieces, 10 to 40 mm in
from the far edge, not at the corners), the thumb either pressing the stationary part 10 to 35 mm from the crease
(`--thumb stationary`) or on the moving part's top face (`--thumb moving`).

    cluster/submit.sh --time=01:30:00 --job-name=reset_bank_split_thumb_<mode>_slowload experiments/dec22_reset_bank/run_split.sh \
        --thumb <mode> --out experiments/dec22_reset_bank/results/split_15cm_thumb_<mode>_slowload

The sheet's hinges spring back, so it settles below the angle it is placed at; a state is labelled by the settled angle. After the
release the contacts are loaded slowly (60 steps: a finger that carries much less than its share goes further in), then held
15 steps; kept = angle changes at most 2 deg over the hold, sheet shift at most 1 cm, three finger pads at 0.02 N or more each,
thumb on its face.

Result (jobs 460685 stationary, 460686 moving; kept per direction top/bottom/left/right, settled angle in brackets):

| placed at | thumb on the stationary part | thumb on the moving part |
|---|---|---|
| 85 | 0 (the solver finds no pose) | 0 / 1 / 0 / 0 (73) |
| 70 | 0 | 0 / 10 / 0 / 0 (56 to 64) |
| 55 | 4 / 0 / 14 / 0 (28 to 41) | 0 / 0 / 4 / 1 (33 to 46) |
| 40 | 35 / 12 / 146 / 9 (11 to 31) | 24 / 1 / 78 / 26 (12 to 36) |
| 25 | 16 / 7 / 177 / 17 (7 to 23) | 18 / 58 / 176 / 241 (7 to 26) |
| 15 | 19 / 16 / 83 / 0 (8 to 15) | 25 / 58 / 152 / 299 (5 to 16) |
| total | 555 | 1172 |

Not solved: high angles. Placed at 55 or more, most states fall back to 20 to 35 deg or the whole sheet slides on the table
(nothing fixes the stationary part but its weight, the table's friction and the thumb). Directions are uneven (left_to_right the
most). At the task's 0.1 N finger count far fewer states have three fingers. Some left_to_right states carry 1 to 4 N on the
fingers, far more than the sheet needs: look at them before using them.

The other result folders are earlier attempts: `split_15cm_thumb_<mode>` (fixed 2 mm preload, judged at the placed angle:
almost nothing kept) and `split_15cm_thumb_<mode>_loaded` (loading too fast, it throws the sheet).

## Pose by direction and sheet size (`gen_pose.py`, 2026-12-24)

Yibo's rule: top_to_bottom and right_to_left are lifted by the four fingers, bottom_to_top and left_to_right by the thumb,
always from the middle of the far edge; the other side of the hand pinches the moving part on a large sheet (`--other pinch`)
or holds the stationary part down on a small one (`--other hold`).

    cluster/submit.sh --time=01:30:00 --job-name=reset_bank_pose_<size>cm_<other> experiments/dec22_reset_bank/run_pose.sh \
        --size 0.<size> --other <other> --out experiments/dec22_reset_bank/results/pose_<size>cm_<other>

The states of `gen_split.py` above PENETRATE: after the release the moving part went 4 to 14 mm through the fingers
(`check_penetration.py`), and that check loaded the fingers further into the plate. `gen_pose.py` no longer pushes in (1 mm
preload only) and drops every state with a hand point more than 2 mm inside a plate's contact shell, measured in the sim.

Kept per direction top / bottom / left / right (settled angle range), jobs 461486 and 461504 to 461508:

| sheet | pinch the moving part | hold the stationary part |
|---|---|---|
| 20 cm | 921 / 1579 / 1886 / 801 (5 to 63 deg) | 197 / 1483 / 102 / 31 (12 to 47 deg) |
| 15 cm | 1278 / 1339 / 1083 / 208 (5 to 62 deg) | 107 / 1081 / 106 / 50 (5 to 44 deg) |
| 10 cm | 7 / 57 / 0 / 1 | 0 / 0 / 0 / 2 |

The 10 cm sheet does not stand with either: it springs flat or slides (the hinge stiffness does not scale with the size).
With four fingers lifting, mostly two carry the load. The stationary part's tilt (median 2 deg, a tenth over 5 deg) is not a
rejection yet. The hinge parameters are being redone in experiments/dec23_hinge_bounce: validate again once they are set.

## New plate physics, six kinds of pose, none prescribed (`gen_multi.py`, 2026-12-26)

Yibo (12-26): regenerate on the new plate physics, and do not prescribe the pose per direction: generate several kinds and
let training decide. World `multi_world.yaml`: split_d0_a100, sides 10-25 cm, mass 1-10 x, `hinge_from_geometry` (stiffness
0.5-1.5 x lift-off, damping 1.5-3 x critical), 120 Hz, as the trainings of dec26_new_plate_physics draw it. Each env has its
own sheet and its own solve. Contacts anywhere under the moving part (not only the middle).

    cluster/submit.sh --time=01:30:00 --job-name=reset_bank_multi_<lifter>_<other> experiments/dec22_reset_bank/run_multi.sh \
        --lifter fingers|thumb --other pinch|hold|free --out experiments/dec22_reset_bank/results/multi_<lifter>_<other>

Kept per direction top / bottom / left / right (jobs 469159 to 469164, 10240 solves each, settled 9 to 71 deg):

| lifter | other side pinches | other side holds | other side free |
|---|---|---|---|
| four fingers | 128 / 49 / 44 / 269 | 202 / 71 / 181 / 100 | 676 / 1154 / 102 / 770 |
| thumb | 911 / 1135 / 925 / 672 | 0 / 501 / 195 / 164 | 725 / 1191 / 707 / 839 |

11711 states. On the new physics the sheet barely springs back (2 to 4 deg), does not slide (0.1 mm) and nothing penetrates
(median 0). The fingers lose most states to "the two moving pieces apart": all four pads under one piece (nothing asks for a
finger under each). Not done: wiring into the reset, sampling by success rate (to be decided after this page).
`results/pose_*` and `results/split_*` are on the OLD physics.

**No empty cell (12-26, Yibo: no cell may be 0).** Two causes of the zeros and their fixes, all in `gen_multi.py`: (1) four
fingers under ONE moving piece, the other piece drops: now one finger at least under each piece (reruns
`results/multi_fingers_<other>_bothpieces`); (2) thumb lifts + fingers hold was not solved for top_to_bottom: two of the four
fingers holding are enough (`--other_fingers 2`), and `--rounds 8 --arm_home_w 2 --under_from 0.15`, chained from 70 deg down
(`results/multi_thumb_hold_relaxed_down`; `_relaxed` is the same from 15 deg up, which finds top_to_bottom only at 70).
`report/make_report.py` merges a kind's folders. Merged, kept top / bottom / left / right, 21129 states, all 120 cells non-empty
(smallest: fingers + hold, left_to_right at 15 deg, 1):

| lifter | pinch | hold | free |
|---|---|---|---|
| four fingers | 570 / 198 / 231 / 664 | 467 / 412 / 488 / 223 | 1664 / 2420 / 727 / 1867 |
| thumb | 911 / 1135 / 925 / 672 | 554 / 1728 / 908 / 903 | 725 / 1191 / 707 / 839 |

**A role per digit (12-26, Yibo: e.g. thumb + index flip the sheet; not only thumb against the four fingers).**
`gen_multi.py --roles thumb=under index=under` gives each named digit a role (`under` lifts, `top` on the moving part's
upper face, `stat` presses the stationary part); digits not named touch nothing. Several lifters: one at least under each
moving piece. `--lifter/--other` are the same code with fixed roles. Kept top / bottom / left / right
(`results/roles_<name>`, merged with `_relaxed` where it exists):

| roles | kept |
|---|---|
| thumb + index under | 202 / 758 / 1454 / 279 |
| thumb + index + middle under | 289 / 1137 / 1570 / 267 |
| index + middle under | 1136 / 1504 / 270 / 1058 |
| thumb under, index on top | 190 / 896 / 607 / 480 |
| index under, thumb on top | 541 / 169 / 345 / 103 |
| index + middle under, thumb on top | 1133 / 343 / 816 / 310 |

All twelve kinds: 36986 states, 237 of 240 cells non-empty. Empty: thumb + index under at top_to_bottom 25 and 15 deg,
thumb + index + middle under at top_to_bottom 15 deg (not solved with either setting).

**The bank = seven kinds, two lifters at least (12-26, Yibo: drop every pose with a single lifting digit).** In the bank and
on the page: `multi_fingers_{pinch,hold,free}` (four lift), `roles_thumb_index_middle_under` (three),
`roles_thumb_index_under`, `roles_index_middle_under`, `roles_index_middle_under_thumb_top` (two): 22457 states, 137 of 140
cells non-empty. NOT in the bank (folders kept, `report/make_report.py` does not list them): `multi_thumb_*`,
`roles_thumb_under_index_top`, `roles_index_under_thumb_top`.

**All ten three-digit lifts (12-26, Yibo: add the other three-finger combinations).** `results/roles_<a>_<b>_<c>_under` for
every three of the five digits (the rest free; the five with the thumb also `_relaxed`). The bank is now sixteen kinds,
46558 states, 290 of 320 cells non-empty. Without the thumb: 3579 to 4109 states each, no empty cell. With the thumb and
two fingers that are not its neighbours: 1283 to 2270 each, and 27 empty cells, all placed at 15 or 25 deg (not solved with
either setting).

## Sheets whose halves bend: strips d2 and center_precise d1 (2026-12-27)

Yibo (12-27): the split sheet has one crease only, so it may not need a pinch; first make the states for a sheet with more
creases, no training yet. `gen_multi.py --design` takes such sheets: the solver treats the moving half as flat, the state's angle
is the elevation of the line from the centre crease to the far edge, and the sheet hangs for 240 steps before the check
(`--settle_steps`, 30 on split). `run_sheets.sh` runs the fourteen kinds, lifted and then flat (`--approach`).
Pages: `report/make_report.py --sheet strips_d2|center_precise_d1` (template `report/template_bending.html`).

| sheet | results | kinds on the page | lifted | flat |
|---|---|---|---|---|
| `strips_d2_a100` (8 strips) | `results_strips_d2/` | 12 | 26952 | 15575 |
| `center_precise_vert_d1_b0..7_a100` (one sheet per size bin) | `results_center_precise_d1/` | 14 | 96415 | 46464 |

Share of the checked poses that hold, 25 to 70 deg, the `used_relaxed` runs of both sheets: fingers under and thumb on top
57 % (strips) and 80 % (center_precise); fingers under only 17 % and 42 %; thumb under and fingers on top 1 % and 7 %.
This is about holding still, not about what a policy does. Not wired into the training reset.

**Pinch only, and center_precise_diag d1 (2026-12-28).** Yibo: he meant center_precise_DIAG d1 (not the vertical one above), pinch states
only, and why so few with the thumb under on strips. Cause: a pinch needs the thumb and two other digits at 0.1 N; with the thumb
under, only one finger on top was loaded (thumb-under poses kept 1 %). Fix, `--load_mm 8` (now in `run_sheets.sh`): after letting go, a digit under 0.15 N goes
further in, 0.05 mm a policy step, up to 8 mm: 39 % kept on the same poses. Tried and not used: each finger on top opposite the thumb
(`--align each`: fewer poses, no gain); a smaller `--top_preload` (no gain). The flat stage of the thumb-under kinds comes from the 40 deg states.
`gen_multi.py` now takes slanted creases and seams (a state's angle from the two pieces' poses, polygons in the penetration test).

| sheet | results | kept / checked, fingers under | thumb under | kinds on the page | lifted | flat |
|---|---|---|---|---|---|---|
| strips d2 | `results_strips_d2/` (thumb under: `*_load`) | 57 % (without --load_mm) | 39 % | 8 | 22351 | 13054 |
| center_precise_diag d1, 8 size bins | `results_center_precise_diag_d1/` | 84 % | 78 % | 8 | 92616 | 45497 |

Scarce: thumb under in top_to_bottom (the solver finds few poses). The pages show pinch states only (`PINCH_ONLY` in `report/make_report.py`).
