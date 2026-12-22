# dec21_nothumb_lift

Can the arm and hand lift the moving half of a flat plate to 30 deg with the fingers other than the thumb,
in each of the four fold directions? A scripted test, no policy: `lift_probe.py` (method in its docstring),
world `lift_probe.yaml`.

- **Directions** (robot base at +y, looking toward -y): `top_to_bottom` = the moving half on the far side,
  turned over toward the robot; `bottom_to_top` = the near side, turned away; `left_to_right` = the robot's
  left (+x); `right_to_left` = its right (-x).
- **Sheet**: plate2 (one hinge), 15 cm square, 1 mm, at the table centre. The stiff, heavy end of dec20's
  ranges: hinge 5e-2 N m/rad, mass x 10. Shell 0 (dec20) or 5 mm (dec15). DR off.
- **Strategies**: 864 per direction, one env each. Hand roll (pad down / pad up / either side) x the distal
  links' pitch (10-70 deg) x yaw off the edge normal (-45/0/45 deg) x press (2/6 mm) x curl (straight /
  curled / hook) x thumb pose. Pad up + steep pitch + hook is a rake: fingertips hooked behind the outer edge
  and drawn in toward the hinge.
- **Motion**: hover past the outer edge, lower to the table, push 2.5 cm in under the edge, turn up about the
  hinge to 50 deg. The IK for each waypoint is solved on the URDF arm chain first (FK matches the sim to
  0.01 mm). The sim then follows those joint targets.
- **Reachable**: every waypoint up to 30 deg within 5 mm / 3 deg, with no part of the arm, palm or thumb
  more than 2 mm into the table.
- **Success**: 30 deg reached, no failure termination before, at least one non-thumb finger pressing the
  moving half (>= 0.1 N) then, and the thumb never on the moving half before. **Controlled** = success on a
  reachable path. The few successes on unreachable paths came from the arm hitting the table or the hand
  knocking the plate over in transit.

```bash
cluster/submit.sh --time=01:30:00 --job-name=lift_probe experiments/dec21_nothumb_lift/run.sh \
    --contact_margin 0.005 --out experiments/dec21_nothumb_lift/results/shell5mm.json   # jobs 457378 (0), 457379 (5 mm)
```

## Results (2026-12-21)

| direction | reachable | controlled success, shell 0 | shell 5 mm | best angle on a reachable path, 0 / 5 mm | plate slide (median), 0 / 5 mm |
|---|---|---|---|---|---|
| top_to_bottom | 245 / 864 | 0 | 0 | 5 / 18 deg | 0.9 / 3.3 cm |
| bottom_to_top | 435 / 864 | 0 | 0 | 8 / 32 deg | 1.1 / 3.2 cm |
| left_to_right | 386 / 864 | 0 | 0 | 14 / 17 deg | 0.9 / 3.3 cm |
| right_to_left | 426 / 864 | 0 | 0 | 12 / 14 deg | 1.1 / 3.2 cm |

- **Kinematics: yes in all four directions**, with the far side the tightest. For `top_to_bottom` the fingers
  have to point back at the robot: pad down at a 10-30 deg pitch is unreachable (0 / 108), so only steep
  fingertips, pad up or the sides remain.
- **Physics: no scripted scoop or rake lifts the half.** A 1 mm edge is far below the fingertip's radius
  (about 5 mm), so pushing at it presses the plate down and slides it toward the hinge instead of getting
  under it. The median peak angle is under 1 deg. With the 5 mm shell the edge is rounded and some
  attempts reach 15-30 deg, but the plate slides 3 cm and none holds.
- Open-loop and scripted only: this does not rule out a feedback policy. dec19's ungated policy pried the
  half up with the index finger.

`results/<run>.json`: every env's strategy, IK residual per waypoint (`ik_<waypoint>`: mm, deg, mm into the
table), peak angle, the step it passed 30 deg, fingers pressing then, thumb forces on each half, slide, and
termination reason.
