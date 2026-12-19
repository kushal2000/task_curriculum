# Fold-shape designs

Every `*.yaml` under this folder is one pool shape (schema: `mdp/geometry/fold_shapes.load_design`), found by
its `name` wherever it sits, so a recipe names shapes, not paths. `family.yaml` files are not shapes.

## The six families (current)

`fold_pool.families: [box2, split, corner_flaps, strips, center_precise_vert, center_precise_diag]`. Each folder
holds the family's designs, its `family.yaml` (100 geometries: side 10-25 cm, aspect 0.5 / 0.75 / 1, and which
shape each geometry uses) and one diagram. All written by
`isaacsimenvs/scripts/visualization/rigid_cloth/make_fold_families.py` (seed 1204); regenerate, do not hand-edit.

| folder | designs |
|---|---|
| `box2/` | one centre crease |
| `split/` | 1-2 slits (no hinge) per half, staggered |
| `corner_flaps/` | a triangle flap off every outer corner |
| `strips/` | 4-16 vertical strips, random widths |
| `center_precise_vert/` | parallel decoy creases 5-15 mm from the centre, per size bin |
| `center_precise_diag/` | slanted decoy creases 5-15 mm from the centre, per size bin |

Recipe: `experiments/dec2_fold_families/fold_families.yaml`.

## `legacy/`: the earlier pools

Kept because recipes, tests and deploy still name them.

| shapes | used by |
|---|---|
| `box2-mid`, `box2diag4-mid`, `box2x8-mid`, `cross4-mid`, `corners8-mid` | `task.yaml`'s default pool |
| + `box4-mid`, `star8-mid` | `runs/rigid_cloth_right_wuji.yaml` (the 7 shapes), the deploy fold spec; `box2-mid` is the real object |
| `plate2` | `experiments/nov25_better_rigidcloth/plate2/`, `experiments/dec15_plate2_hold/` |
| `plate2_rect` | the dec1 intersect pool (not in this repo) |
| `2vert+hinge/` (25) | `experiments/nov25_better_rigidcloth/2vert/`, `mix/`; `make_2vert_hinge.py` |
| `2flaps+hinge/` (32) | `experiments/nov25_better_rigidcloth/2flaps_hinge/`, `mix/`; `make_2flaps_hinge.py` |

The single designs' diagrams: `isaacsimenvs/scripts/visualization/rigid_cloth/render_designs.py`.
