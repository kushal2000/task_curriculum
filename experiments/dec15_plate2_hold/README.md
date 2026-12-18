# dec15_plate2_hold: fold plate2 to a goal angle (30-180 deg) and hold it, with several fingers

**Status (2026-12-17): failed, kept as a record.** No run reached a usable policy. The full experiment (pinched
starts from a bank of grasps, ramp / residual hand actions, all recipes, tools and viewer lists) is commit
`9abd7a8b`: check it out to rerun anything below. After it the pinched starts and the ramp / residual hand
actions were removed from the code; the goal angle and the finger conditions stay. What is left here runs on
the current code: `plate2_stiff.yaml`, `plate2_grip.yaml`, `plate2_grip_F1.yaml`. Changed since the runs: a goal
angle is drawn uniformly up to the closable angle (it was clamped to it), and the logged keys are now
`fingers_pressing / gripping / fold_in_tolerance / longest_fold_hold / fingers_near`.

Task `Isaacsimenvs-RigidCloth-Direct-v0`, Flexiv Rizon 4s + right Wuji hand, keypoint observations, SAPG,
24576 envs, prior `pretrained_policy/flexiv_right_wuji/nov8_dr_friction_0p5.pth`. wandb project
`task_curriculum`, run names `0_pxpool_plate2_grip_<tag>_s1_<job>`.

## Environment (plate2_stiff.yaml, plate2_grip.yaml)

- Plate: plasticity off, hinge stiffness 5e-3..5e-2 N m/rad, joint damping 2e-4 (springs back when released).
- Goal: a hinge angle in 30-180 deg, capped at the closed angle of the plate; success = within
  max(4 mm, 5 deg chord) for 120 consecutive steps.
- In-place gate curriculum: stationary half drift < 12 / 9 / 6 / 4 / 3 / 2 cm, advancing at fold rate >= 0.5.
- Pinched start: `bank_stiff/plate2_stiff_bank.npz` (11256 five-finger grasps, `tools/make_bank.py`).

## Runs (16 Dec, all from one overnight batch)

| tag | start | finger condition | hand action | grip_rew | job |
|---|---|---|---|---|---|
| P1 | pinched | near + contact, thumb + 2 | absolute, 30-step ramp | 0 | 449393 |
| P2 | pinched | near only, thumb + 2 | absolute, ramp | 0 | 449397 |
| P3 | pinched | none | absolute, ramp | 0 | 449395 |
| P4 | pinched | as P1 | absolute, ramp | 0.5 | 449435 |
| P5 | pinched | as P1 | absolute, ramp | 2.0 | 449436 |
| P6 | pinched | as P1 | residual 0.25 around the grasp | 0 | 449437 |
| P7 | pinched | as P1 | residual 0.25 | 0.5 | 449519 |
| P8 | pinched | near + contact, thumb + 3 | residual 0.25 | 0 | 449593 |
| F1 | flat | as P1 | absolute | 0 | 449392 |

## Results at 07:20 (deterministic, 1024 episodes, `tools/eval_contacts.py`, gate at its loosest stage)

Fingers = fingers touching the sheet for more than half of the 120-step hold, in successful episodes.
Gate stage is the training run's (0-5).

| tag | epoch | fold | goal 30-80 / 80-130 / 130-180 | off table | 1-2 / 3 / 4 / 5 fingers | thumb + >= 3 | gate |
|---|---|---|---|---|---|---|---|
| P1 | 2200 | 67% | 60 / 84 / 59 | 10% | 0 / 74 / 23 / 3 | 26% | 5 |
| P2 | 2200 | 64% | 56 / 78 / 57 | 13% | 58 / 34 / 7 / 0 | 7% | 5 |
| P3 | 2400 | 62% | 46 / 73 / 62 | 10% | 78 / 12 / 7 / 0 | 7% | 5 |
| P4 | 1900 | 63% | 58 / 72 / 58 | 11% | 0 / 42 / 54 / 4 | 58% | 5 |
| P5 | 1800 | 59% | 55 / 68 / 53 | 14% | 0 / 42 / 55 / 3 | 57% | 3 |
| P6 | 1800 | 57% | 74 / 66 / 41 | 19% | 0 / 21 / 39 / 39 | 79% | 3 |
| P7 | 1200 | 53% | 66 / 63 / 39 | 23% | 0 / 8 / 57 / 35 | 92% | 2 |
| P8 | 1000 | 38% | 47 / 46 / 27 | 35% | 0 / 0 / 37 / 63 | 100% | 0 |
| F1 | 2300 | 53% | 62 / 62 / 36 | 31% | 0 / 53 / 40 / 7 | 47% | 1 |

Findings:
- The stiff elastic plate alone does not give a multi-finger hold (P3: 78% of holds with 1-2 fingers).
  The contact condition does, and the policy learns exactly the count asked for (P1: 3, P8: 4-5).
- A residual hand action around the stored grasp (P6-P8) keeps the five-finger pinch; an absolute hand action
  lets go when the ramp ends and re-grasps with fewer fingers.
- A small per-step grip reward (0.5) adds a finger at no cost in success; 2.0 only slows learning.
- The flat start learns late (0% until epoch ~1400, then 53%).
- Residual runs are weakest on 130-180 deg goals (27-41%).
- Contact eval outputs: `outputs/dec15_contacts/grip_<tag>_final.npz` (`eval_contacts.py --report <npz>`).
