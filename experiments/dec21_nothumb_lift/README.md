# dec21_nothumb_lift

Can the hand lift the moving half of a flat plate to 30 deg without the thumb, in each of four fold directions? Scripted test, no policy.

**Outcome: failed.** The arm reaches every direction, but no scripted scoop lifts the plate under control.

| fold direction, seen from the robot | reachable strategies | controlled lifts | best angle, shell 0 / 5 mm |
|---|---|---|---|
| towards it (`top_to_bottom`) | 245 / 864 | 0 | 5 / 18 deg |
| away (`bottom_to_top`) | 435 / 864 | 0 | 8 / 32 deg |
| to its right (`left_to_right`) | 386 / 864 | 0 | 14 / 17 deg |
| to its left (`right_to_left`) | 426 / 864 | 0 | 12 / 14 deg |

- **Why:** the plate is 1 mm thick, the fingertip radius about 5 mm. Pushing at the edge presses the plate down and slides it 1-3 cm.
- Folding towards the robot is tightest: the fingers must point back at it, and pad-down poses are out of reach.
- This does not rule out a feedback policy: dec19's `ungated` pries the half up with the index finger.

**Setup:** `lift_probe.yaml`, plate2, 15 cm, stiffest hinge, 10 x mass, no DR. 864 strategies per direction (roll, pitch, yaw, press, curl, thumb pose).

| script | does |
|---|---|
| `lift_probe.py` (`run.sh`) | the lift test above |
| `lift_ik.py` (`run_ik.sh`) | searches poses that hold the plate at each angle |
| `pinch_ik.py` (`run_pinch.sh`) | the same for a pinch with the thumb |
