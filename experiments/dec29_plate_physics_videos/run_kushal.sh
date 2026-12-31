#!/bin/bash
# cluster/submit.sh --time=00:30:00 --job-name=kushal_probe experiments/dec29_plate_physics_videos/run_kushal.sh ours_press|kushal_press|kushal_release [side in cm]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="/tmp/${USER}_${SLURM_JOB_ID:-local$$}"; mkdir -p "$TMPDIR"
D=experiments/dec29_plate_physics_videos
KUSHAL="--contact_margin 0 env.sim.dt=0.002083333333 env.decimation=8 env.physx_chain.contact_offset_margin=0.0005 env.hand_sysid=true"
P=".venv_isaacsim/bin/python $D/probe_kushal.py --headless --record --design ${DESIGN:-box2_d0_a100}"
PRESS="--side 0.15 --tests press press_edge --pin_root"
case $1 in
  ours_press) $P $PRESS --grid ours_density --out $D/results/ours_press ;;
  kushal_press) $P $PRESS --grid kushal_density --out $D/results/kushal_press $KUSHAL ;;
  kushal_release) $P --side 0.$2 --tests release --grid kushal_release_$2 --out $D/results/kushal_release_$2cm $KUSHAL ;;
  ours_six) $P $PRESS --grid ours_six --out $D/results/ours_six ;;
  kushal_six) $P $PRESS --grid kushal_six --out $D/results/kushal_six $KUSHAL ;;
  kushal_weights) $P --side 0.$2 --tests release --grid kushal_weights_$2 --out $D/results/kushal_weights_$2cm $KUSHAL ;;
  ours_noshell_six) $P $PRESS --grid ours_six --out $D/results/ours_noshell_six --contact_margin 0 ;;   # ours without the shell: 1 mm plates, 120 Hz
esac
