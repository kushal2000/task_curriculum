# nov25_better_rigidcloth

A better cloth model: 1 mm plates, plastic hinges, heavier sheets (plate2), and more crease patterns (2vert: 25 shapes, 2flaps: 32 shapes).

**Outcome: worked, but needs 12000 epochs or more.**

| pool | in-place gate (12 -> 2 cm) | off-table curriculum |
|---|---|---|
| plate2 + 2vert | 39 % at 3000 epochs, **81 % at 18000** | 29 % at 6000, **80 % at 24000** |
| plate2 + 2vert + 2flaps | 6 % at 3000 epochs, **76 % at 24000** | 26 % at 6000, **80 % at 24000** |

- Every in-place run in bold reached the last gate stage (2 cm).
- Without either curriculum both pools stay at 0 % (3000 epochs).
- plate2 alone: 70 %, with the gate 23 % (3000 epochs, first stage).
- `nopen` (no finger-penetration reset) learns faster: 80 % at 6000 epochs with the off-table curriculum.

One seed each, point-cloud policy from the Play prior. `mix/` holds one recipe per run, `_12k/_18k/_24k` continue the run before. `plate2/`, `2vert/`, `2flaps_hinge/` are the single pools.
