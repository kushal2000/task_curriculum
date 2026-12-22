# dec15_plate2_hold

Fold plate2, a stiff plate that springs back, to a goal angle of 30-180 deg and hold it for 2 s with several fingers. Keypoint policy, one seed.

**Outcome: failed.** No usable policy. The finger count can be controlled, but the runs that hold with 4-5 fingers fold least.

| run | start | fingers asked for | hand action, grip reward | epoch | fold | thumb + >= 3 fingers |
|---|---|---|---|---|---|---|
| P1 | pinched | thumb + 2, contact | absolute | 2200 | 67 % | 26 % |
| P2 | pinched | thumb + 2, near only | absolute | 2200 | 64 % | 7 % |
| P3 | pinched | none | absolute | 2400 | 62 % | 7 % |
| P4 / P5 | pinched | as P1 | absolute, 0.5 / 2.0 | 1900 / 1800 | 63 / 59 % | 58 / 57 % |
| P6 / P7 | pinched | as P1 | residual, 0 / 0.5 | 1800 / 1200 | 57 / 53 % | 79 / 92 % |
| P8 | pinched | thumb + 3, contact | residual | 1000 | 38 % | 100 % |
| F1 | flat | as P1 | absolute | 2300 | 53 % | 47 % |

Deterministic evaluation, 1024 episodes, loosest gate (12 cm). The last column counts fingers during the hold of successful episodes.

- A stiff plate alone does not bring more fingers: 78 % of P3's holds use 1-2. Asking for contact does, and the policy learns the count asked for.
- A residual hand action keeps the five-finger pinch. An absolute one lets go and grasps again with fewer fingers.
- A flat start stays at 0 % until epoch 1400.

**Code:** `plate2_stiff.yaml` and `plate2_grip.yaml` run today. Pinched starts, residual actions and the other recipes: commit `9abd7a8b`. F1's recipe: commit `87f8ca87`.
