# Fig. 1 (teaser): train on rigid plates, fold deformable cloth

Path-traced stills of the Flexiv arm + Wuji hand folding cloth (VBD on Newton) and rigid hinged plates (PhysX),
drawn in Blender Cycles from recorded rollouts. Nothing is simulated at render time: a recording (`.npz`) holds
every robot link pose, the sheet's vertices (or the plates' poses) and the table, per policy step (60 Hz).

## What is here

| file | what |
|---|---|
| `render_blender.py` | the renderer: spec JSON -> PNGs (Cycles, OptiX/CUDA GPU, CPU fallback) |
| `make_spec.py` | builds a spec: recordings (+ texture), frames, camera, size, samples |
| `make_textures.py` | render textures from `assets/fabric_textures` (photo scans, CC0) and `assets/textures/oak.png` |
| `visual_wuji.npz` | Flexiv + Wuji visual meshes, one per link frame (decimated; `build_visual_cache.py` in `experiments/nov25_better_rigidcloth/eval/` rebuilds it from the URDF) |
| `recordings/` | the 9 episodes behind the Fig. 1 draft: 4 VBD fabrics + 5 rigid-plate successes |
| `record_vbd.sbatch` | record new VBD episodes: 4 fabrics x 4 headings (`render_vbd.py --record`) |
| `record_rigid_successes.{py,sbatch}` | record successful rigid-plate episodes (Isaac Sim container) |

## Setup (once)

Blender's Python module, in its own venv (Python 3.11; the wheel runs on the Rocky 8 GPU nodes):

```bash
uv venv --python 3.11 venv_bpy && uv pip install --python venv_bpy/bin/python "bpy==4.2.*" numpy pillow
export BPY_PYTHON=$PWD/venv_bpy/bin/python
python figures/fig1_teaser/make_textures.py      # any Python with numpy + pillow
```

## Render

```bash
mkdir -p outputs/figures/fig1_teaser      # slurm writes its log here
D=figures/fig1_teaser; T=outputs/figures/fig1_teaser/tex
python $D/make_spec.py outputs/figures/fig1_teaser/spec.json --frames 179,-1 --w 1200 --h 900 --spp 256 \
    $D/recordings/denim_64live.npz=$T/denim.png $D/recordings/rigid_plates_4.npz
sbatch $D/render_blender.sbatch $PWD/outputs/figures/fig1_teaser/spec.json      # or: $BPY_PYTHON $D/render_blender.py <spec>
```

A rigid recording takes no texture. A quick look runs on a login node's CPU at `--w 160 --h 120 --spp 4`
(a few seconds). On an L40S a 1200x900, 256-sample still takes a couple of seconds.

Knobs:

- **Camera**: `--view` (direction from the target), `--dist`, `--focal`. The default view, from the robot's right and
  raised, keeps the hand off the sheet; from the front the hand hides the 10 cm sheet.
- **Frames**: `--frames a,b` (negative = from the end) or `--n` evenly spaced.
- **Look**: in `render_blender.py`: materials in `principled(...)` calls, lights in the shot loop (`key` / `fill`),
  world colour and strength, plate colours `PLATE_BLUE` / `PLATE_ORANGE`. Fabric colours: `TINTS` in
  `make_textures.py`.
- **Many envs in one shot**: give a shot several `scenes`, each with an `offset: [dx, dy]` (metres). The Fig. 1
  grid is 20 rigid scenes 0.9 m x 1.2 m apart.

## Record new episodes

```bash
CKPT=<policy.pth> TAG=<name> NUM_ENVS=32 SEED=2 sbatch figures/fig1_teaser/record_vbd.sbatch
```

Array task k records fabric `(denim, towel, cotton, napkin)[k]` at pinned heading `(180, 0, 270, 90)[k]` (protocol.py's
`PINNED_YAW_DEG`; in the robot's view 180 folds left -> right, 90 bottom -> top). Each episode is written as
`vbd_seed<s>_env<e>_<outcome>.npz`. `haus_mm` in it is the per-step fold error: pick `fold_held` episodes, or the
lowest `haus_mm`. The rigid policies fold VBD cloth zero-shot only about 1-2 times in 32 starts, so record 32 envs.

`record_rigid_successes.py` ran on top of uncommitted rigid-backend changes (the `box2split*_1000_locked`
designs and `hinge_cap.py` in the v18 worktree). On this branch it may need `--experiment` / design overrides that
exist here.

## Known issue

Isaac Sim 5.1 RTX rendering (`AppLauncher(enable_cameras=True)`) segfaults at startup inside the Isaac Sim container
on the ORCD GPU nodes (in `rtx.scenedb`, on both L40S and A100). That is why these stills come from Blender.
