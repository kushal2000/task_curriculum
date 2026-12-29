# Sourced from the repository root with a run's name: TAG, the training arguments shared by every start of it (TRAIN) and SCALED_ENV.
case "${1:?120hz_it8 | 480hz_it8}" in
    120hz_it8) DT=0.00833333333 DEC=2 IT=8 ;;
    480hz_it8) DT=0.00208333333 DEC=8 IT=8 ;;
    *) echo "unknown run $1" >&2; exit 2 ;;
esac
TAG=goal180_pcrl_split_tilt30_faredge_lagging_scaledhinge_$1
source experiments/dec23_physics_hz/scaled_hinge/overrides.sh
TRAIN=(--task Isaacsimenvs-RigidCloth-Direct-v0 --experiment experiments/dec22_goal180_angle_pc/goal180_angle_pc_rl.yaml --shape_stats_every 25
       env.reward.progress_max_tilt_deg=30.0 env.reward.approach_target=far_edge env.reward.angle_pieces=lagging
       env.sim.dt=$DT env.decimation=$DEC env.sim.render_interval=$DEC env.physx_chain.solver_position_iterations=$IT
       env.sim.physx.min_position_iteration_count=$IT env.sim.physx.max_position_iteration_count=$IT "${SCALED_OVERRIDES[@]}")
