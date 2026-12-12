#!/bin/bash
# Closed-loop trials of a SimToolReal policy in the MuJoCo deploy sim, one fresh episode per trial, on their own
# ports (so a live robot / viewer on the default ports is not touched). Prints goals reached per trial.
#
#   deploy/simtoolreal/checks/sim_batch.sh <trials> [run.py overrides ...]
#   deploy/simtoolreal/checks/sim_batch.sh 10 policy.checkpoint=pretrained_policy/nov8_friction1p5_dr.pth \
#       goals.timeout_steps=1200 "goals.relative=[[0,0,0.10],[0.05,0,0.10],[-0.05,0,0.10],[0,0,0.15]]"
#
# Logs: $OUT (default /tmp/sim_batch_<time>/): trial_<n>.log and summary.txt. Each trial ends when the policy
# waits for Reset scene (all goals done, a goal timeout, the object lost, a safety trip), at most 240 s.
set -u
cd "$(dirname "$0")/../../.."
N=${1:?usage: sim_batch.sh <trials> [run.py overrides]}; shift
OUT=${OUT:-/tmp/sim_batch_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
P="bus.object_pose_port=5760 bus.joint_state_port=5761 bus.policy_port=5762 bus.camera_frame_port=5763 robot.sim.state_port=5768 robot.sim.control_port=5769 viewer.port=8099"
PY=.venv_deploy/bin/python
$PY deploy/simtoolreal/perception.py perception.source=sim $P "$@" > "$OUT/perception.log" 2>&1 &
PP=$!
trap 'kill $PP 2>/dev/null' EXIT
for t in $(seq 1 "$N"); do
  L=$OUT/trial_$t.log
  $PY deploy/simtoolreal/run.py robot.arm=sim robot.hand=sim run.viewer=false $P "$@" > "$L" 2>&1 < /dev/null &
  RP=$!
  end=$((SECONDS + 240))
  until grep -qE "waiting for Reset scene|Traceback|SystemExit" "$L" || [ $SECONDS -ge $end ]; do sleep 1; done
  kill -INT $RP; for _ in $(seq 20); do kill -0 $RP 2>/dev/null || break; sleep 1; done; kill -0 $RP 2>/dev/null && kill $RP
  sleep 2
  echo "trial $t: $(grep -c 'goal [0-9]* reached' "$L") goals; $(grep -oE 'episode 0[^;]*' "$L" | tail -1)" | tee -a "$OUT/summary.txt"
done
echo "logs: $OUT"
