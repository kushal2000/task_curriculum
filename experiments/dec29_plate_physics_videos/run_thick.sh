#!/bin/bash
# cluster/submit.sh --time=00:30:00 --job-name=kushal_probe experiments/dec29_plate_physics_videos/run_thick.sh ours|kushal
# 5 mm plates, no shell: ours at 120 Hz, Kushal's at 480 Hz; then the see-through close-ups.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
D=experiments/dec29_plate_physics_videos; O=$D/results/$1_thick
X=""; [ $1 = kushal ] && X="env.sim.dt=0.002083333333 env.decimation=8 env.physx_chain.contact_offset_margin=0.0005 env.hand_sysid=true"
.venv_isaacsim/bin/python $D/probe_thick.py --headless --record --design box2_d0_a100 --side 0.15 --tests press press_edge --pin_root --contact_margin 0 --grid $1_six --out $O \
   'env.fold_pool.thickness_range=[0.005,0.005]' $X
for p in press_20mm press_edge_30mm; do .venv_isaaclab3/bin/python $D/render_thick.py $O $p $D/results/thick_$1_$p.mp4; done
