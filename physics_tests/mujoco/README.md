# MuJoCo 4.1 vs 3.11 on thin rigid plates (2026-12-10)

Question: does MuJoCo 4 (speculative contacts, `discrete` integrator) give more stable contact on our 1-5 mm plates?

**Answer: at our current soft contacts, yes. With contact solref 0.005, today's 3.11 gives the same depths as 4.1, so stiffer
contacts are the first thing to change. What 4.1 adds on top is fewer substeps and plates without the contact shell.**

## Results (job 32483455, L40S; same MJCF in every arm)

A 3.11 implicitfast | B 4.1 implicitfast | C B + speculative | D 4.1 `discrete` | E D + speculative.
Fingertip strikes at 0.5-3 m/s, mean over 1 / 2 / 3 / 5 mm plates and speeds. Each entry: median peak depth [mm] /
% of strikes whose tip centre passed the plate.

| plate | substeps | solref | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| upright, 7 mm shell | 6 | 0.02 (today) | 10.9 / 24 | 6.1 / 21 | 0.6 / 1 | 5.6 / 20 | 0.3 / 0 |
| upright, 7 mm shell | 6 | 0.005 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| on table, 7 mm shell | 6 | 0.02 (today) | 12.4 / 36 | 7.4 / 28 | 3.9 / 6 | 6.5 / 22 | 2.1 / 2 |
| on table, 7 mm shell | 6 | 0.005 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| on table, 7 mm shell | 1 | 0.005 (A-C clamped to 0.0167) | 18.4 / 49 | 9.8 / 43 | 6.9 / 25 | 0.9 / 0 | 0 / 0 |
| upright, no shell | 6 | 0.005 | 2.6 / 0 | 2.6 / 0 | 1.2 / 0 | 3.4 / 0 | 1.1 / 0 |

- A and B are identical once nothing passes the plate. Their difference at 0.02 is recovery: in 3.11 a tip that got past
  the plate stays on the wrong side, in 4.1 it is pushed back.
- Slow press: speculative changes nothing (B = C), as expected. 20 N with the shell: 7.0 mm at solref 0.02, 0 at 0.01.
- Hinged plates keep more residual motion under `discrete` at solref 0.02 (28 vs 16 mm/s at 6 substeps); none at 0.005.
- Speed, world-steps/s: A 10.6 M, B 10.4 M, C 9.8 M, D 7.4 M, E 7.1 M. No unstable worlds, no overflow.

## Limits

- Plain MuJoCo collisions, one capsule finger. The env uses Newton's contacts and hand meshes, so B's recovery may not carry
  over, and E is not available there: Newton's speculative contacts refuse `discrete`.
- Without `discrete`, MuJoCo clamps solref to 2 dt. `summarize.py`'s same-parameters tables drop clamped cells, so their
  rows (substeps) average different solrefs: compare across columns only.
- The table is a plane: 3.11 rejects a margin on box-box pairs unless native CCD is off, which disables speculative in 4.1.
- `mujoco_newtons_cradle.xml` is MuJoCo's example with `condim="1"` on the plates (friction 0 with condim 3 went NaN on the GPU).

## Install / run

```bash
uv pip install --python .venv_isaaclab3/bin/python --target .overlay_mujoco4 --no-deps \
  mujoco-core==4.1.0 newton==1.9.0rc1 warp-lang==1.20.0 \
  "mujoco-warp @ git+https://github.com/google-deepmind/mujoco_warp@79ae79554"
python3 physics_tests/run.py --group mujoco --submit      # -> outputs/physics_tests/{mujoco3,mujoco4}/default.json
python3 physics_tests/run.py --report                     # short table; summarize.py has the long ones, from {v3,v4}.json
```

`experiments/newton4_py` runs the overlay, `experiments/newton_py` the unchanged venv. Undo: delete `.overlay_mujoco4/`.
