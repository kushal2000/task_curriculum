# dec23_hinge_bounce

Why do the plates spring around? CPU analysis only, no simulator run yet.

- `hinge.py`: one moving piece as a single hinge, released from 175 deg, drawn from the split training DR (square sheet, stationary half fixed, no contact).
- `bounce.py` then `snap.py`: plate motion in saved training rollouts. Run `OUT=experiments/dec23_hinge_bounce/bounce.json .venv_isaacsim/bin/python experiments/dec23_hinge_bounce/bounce.py`, then `snap.py`.

Findings: spring torque at 180 deg is 3.3x the piece's weight torque (median); damping ratio 0.07 (median); hinge armature 1e-3 is 92 % of the piece's inertia (median); 120 and 480 Hz give the same release. Not checked: PhysX itself, contacts.

## PhysX probe (12-24): the parameter range

`physics_probe.py` (one env per parameter set from `grids.py`; tests: release from a pinned angle, four-finger press,
edge press, pinch + lift), `analyse.py` (tables, pictures), `verdict.py` (pass/fail maps), `video.py` (envs side by side),
`run_probe.sh` for `cluster/submit.sh`. Results in `results/<round>/` (`tables.txt`, `verdict.txt`).

Outcome: the bounce is the spring (8-76x the sheet's weight torque) + the armature (~95x the piece's inertia) + little
damping; the same at 120 / 240 / 480 Hz. Proposed range, relative to the sheet (rho areal density, a side,
G = rho g a^3 / 16, I = rho a^4 / 48): stiffness = S G / pi with S 0-1, damping = tau G with tau 0.15-0.5 s/rad,
armature = 0.3-3 x I, density 1-10 kg/m^2 at 120 Hz (lighter sheets need 240 Hz against finger penetration).
Same maps at 10 / 15 / 25 cm (`round4_*`). Not trained with yet. Videos: `results/demo_120hz/videos`.

## Stiffness from the weight a hinge holds (12-25, decided with Yibo)

Fixed stiffness ranges do not work across designs and sizes (the threshold of a 10 cm corner flap is 100x below a
box2 crease), so every hinge gets `stiffness = S x k1`, `S` in 0.5-1.5, with

    k1 = rho g sum(A d) / pi        ("whole half": the sum runs over every plate beyond the hinge, away from the root)

`hinge_formula.py` computes `k1` and the inertia `I` of those plates for a design yaml; where one plate has several
hinges on the centre crease (split), they share `k1` by length. In the runs damping was 2 x critical,
`2 sqrt(k (I + J))`, and armature `J = I`: no swing; 0.1 x critical swings 30-45 deg past flat. Damping and armature
are not decided yet, and nothing here is in the training code.

Release from 175 deg, 15 cm, 1 kg/m^2 (`--grid formula`, `--release_steps 900` for 15 s):

| design | S 0.5-1.0 | S 1.1-1.5 |
| --- | --- | --- |
| box2, split, corner_flaps (centre crease and corners) | folded (creeps open near 1.0) | opens flat |
| strips, 4 strips | folded to 0.7, a tent at 0.8-1.0 | flat |
| strips, 6 strips | a tent to 0.7, open with the outer strip folded back at 0.8-1.0 | flat |
| center_precise (vert and diag) | a wedge / stacked | the same (flat only from S 3-4) |

box2 has the same threshold at 10 cm and at 25 cm, 10 kg/m^2. The threshold is for a full fold: released from
120 deg, S 0.7 and above opens. With only the plate next to the hinge as load (`adjacent`, grids
`formula_adjacent*`) strips and center_precise stay folded far beyond S 1.5 (center_precise to S 16-96); Yibo chose
whole half for every design.

Probe options added for this: `--fold_hinges` (fold other hinges than the half fold), `--release_steps`;
`render_mujoco.py --no_robot --by_plate`. Page with the videos: https://claude.ai/artifact/6StXtxqJtFrCLpuzu21sDq

## Final parameters (12-25, decided with Yibo; in the training code since 12-26, off by default)

| parameter | value |
|---|---|
| physics frequency | 120 Hz (control 60 Hz) |
| density | 1 to 10 kg/m² |
| stiffness, per hinge | `S × k1`, S 0.5 to 1.5, `k1 = ρ g Σ(A d) / π` over every plate the hinge carries ("whole half", `hinge_formula.py`) |
| damping, per hinge | `ζ × 2 √(stiffness × (I + J))`, ζ 1.5 to 3 |
| armature, per hinge | `J = I` (inertia of the carried plates about the crease) |

The same rule for every design. Evidence (release tests, `results/`):

- ζ (`zeta_*`): overshoot 4 to 5 deg at 0.5, none from 1.5; opening from 175 deg at S 1.5 on box2 15 cm takes 1.05 s at ζ 1.5, 1.98 s at 3, 3.27 s at 5.
- armature (`arm_*`, J = a × I): a 0 leaves strips_d1 half open; 0.25 to 1 clean; 2 and 5 slower with 1 to 4 deg back-bend on landing.
- every family (`corners/`, 75 runs: S 0.5 / 1.5 × ζ 1.5 / 3 × 1 / 10 kg/m², sizes 10 to 25 cm, aspects a050 to a100): no swing, nothing flies, light = heavy. Accepted by Yibo: corner flaps swing 20 to 60 deg during a fall; strips d3, d4 and center_precise never open flat (wedge); strips_d2 at S 0.5 settles slowly; corner_flaps_d4_a050 at S 0.5 can end resting on a tucked flap. Videos of these: `results/corners_rec/` (render with `render_mujoco.py --no_robot --by_plate`).

Page with the videos: https://claude.ai/artifact/6StXtxqJtFrCLpuzu21sDq

### In the training code (12-26)

`domain_randomization.cloth.hinge_from_geometry` (schema: `config/schema/env.py`) is a draw mode of
`backends/rigid/randomization.py`: at every reset each env draws S (`hinge_stiffness_ratio`) and zeta (`hinge_damping_ratio`), and every hinge gets its own
stiffness, damping and armature from `FoldShape.hinge_loads()` (`mdp/geometry/fold_shapes.py`, the formula of
`hinge_formula.py`), the env's sheet side and its mass draw. The design files are unchanged. Off by default; a recipe
turns it on with

```yaml
rigid_cloth:
  density: 1.0                 # x mass_scale -> 1-10 kg/m^2
domain_randomization:
  cloth:
    mass_scale: [1.0, 10.0]
    hinge_from_geometry: true
    hinge_stiffness_ratio: [0.5, 1.5]   # S
    hinge_damping_ratio: [1.5, 3.0]     # zeta
```

and leaves `hinge_from_material`, `hinge_stiffness`, `hinge_damping_scale` and the centre / other scales at their
defaults (the env refuses the mix). Checked: `test_fold_shapes.py -k hinge_loads`; all 354 designs give the same
numbers as `hinge_formula.py`; `check_training_dr.py` (`run_check_dr.sh`) reads stiffness, damping and armature back
from PhysX on five families at 10-25 cm: relative error 3e-7, also after a redraw, and 2 s of stepping stay finite.
No training has run with it yet.
