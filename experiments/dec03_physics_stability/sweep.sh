#!/bin/bash
# The physics-settings sweep of stability_probe.py: each policy x each setting, PAR at a time on this node's GPU.
#   bash experiments/dec03_physics_stability/sweep.sh   (checkpoints from outputs/physics_stability/ckpt_<P>.txt)
cd /share/portal/kk837/task_curriculum_nov25
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games RC_PLATE_BOX=1
O=outputs/physics_stability; PAR=${PAR:-3}
declare -A V=(
  [base]=""
  [cap1]="env.physx_chain.slat_max_depenetration_velocity=1.0"
  [cap03]="env.physx_chain.slat_max_depenetration_velocity=0.3"
  [cap01]="env.physx_chain.slat_max_depenetration_velocity=0.1"
  [sub2]="env.sim.dt=0.001041666667 env.decimation=16"
  [cap03_sub2]="env.physx_chain.slat_max_depenetration_velocity=0.3 env.sim.dt=0.001041666667 env.decimation=16"
  [drag]="env.rigid_cloth.air_drag_cd=1.2"
)
jobs_list=()
for P in ${POLICIES:-C3 D2}; do for v in base cap1 cap03 cap01 sub2 cap03_sub2 drag; do jobs_list+=("$P $v"); done; done
for j in "${jobs_list[@]}"; do
  set -- $j; P=$1; v=$2; ck=$(cat $O/ckpt_$P.txt)
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 10; done
  echo "$(date +%H:%M) start ${P}_$v"
  /share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python experiments/dec03_physics_stability/stability_probe.py --headless \
    --checkpoint $ck --tag ${P}_$v --num_envs ${NENV:-96} --steps ${STEPS:-400} ${V[$v]} > $O/${P}_$v.log 2>&1 &
  sleep 20
done
wait; echo "$(date +%H:%M) all done"
