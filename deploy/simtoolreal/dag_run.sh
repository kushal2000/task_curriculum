#!/bin/bash
# Real-robot DAgger collection for the TinyVP eraser student: the student drives, the teacher (nov8_friction1p5_dr)
# labels every step. One run per call; refuses to overwrite an earlier run's files.
#
#   deploy/simtoolreal/dag_run.sh <NN> [run.py overrides]      e.g. deploy/simtoolreal/dag_run.sh 01
#
# Perception (FoundationPose, deploy/simtoolreal/perception.py) must be tracking. Writes, in $DAG_DIR (default
# deploy/simtoolreal/recordings/dagger_real/): ep_real_<NN>.npz (DAgger: img, x, mem, teacher label, rot, pos per
# step; written on every exit, Ctrl-C included) and trace_real_<NN>.npz; the recording is recordings/<date>/*dag_<NN>*.
set -u
cd "$(dirname "$0")/../.."
NN=${1:?usage: dag_run.sh <NN> [run.py overrides]}; shift
D=${DAG_DIR:-deploy/simtoolreal/recordings/dagger_real}; mkdir -p "$D"
for f in "$D/ep_real_$NN.npz" "$D/trace_real_$NN.npz"; do
  [ -e "$f" ] && { echo "[dag_run] $f exists: pick another NN" >&2; exit 1; }
done
C=${TVP_CSAIL:-/data/pulkitag/users/khain/tvp_fold}
STUDENT=deploy/simtoolreal/policy/tvp_student/student_last.pth
echo "[dag_run] run $NN -> $D/ep_real_$NN.npz, $D/trace_real_$NN.npz"
TVP_POSE=object_pose TVP_CKPT=teacher TVP_STUDENT_FOR_CAM=$STUDENT TVP_DRIVER=student \
TVP_DAGGER=$D/ep_real_$NN.npz TVP_TRACE=$D/trace_real_$NN.npz \
TVP_SRC=$C/src TVP_TINYVP=$C/tinyvp_v2/src TVP_PYLIB=$C/pylib TVP_PYLIB_RLG=$C/pylib_rlg \
.venv_deploy/bin/python deploy/simtoolreal/run_tvp.py robot.arm=Rizon4s-063533 robot.hand=WH2KA01260825022 \
  policy.checkpoint=pretrained_policy/nov8_friction1p5_dr.pth policy.config=pretrained_policy/config.yaml \
  goals.timeout_steps=1200 record.camera=true record.name=dag_$NN "$@"
