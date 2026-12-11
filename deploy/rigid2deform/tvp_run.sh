# tvp_run <name> [overrides]: the TinyVP fold student on the real Flexiv + Wuji (int8 on the Crazyflie), recorded.
#
#   source deploy/rigid2deform/tvp_run.sh      # once per shell (or from ~/.bashrc, with _DEFORM set)
#   tvp_run try7                               # perception (pc_goal) must be running, its goal accepted
#
# Camera video on; a per-run chip log (timing, the image, proprio, memory, raw action, the image settings) in
# recordings/tvp_logs/<date>_<time>_<name>.npz. The real-image fixes default on (2026-12-11: the training plates
# float on a 7 mm contact margin, so the real cloud is lifted 6 mm; splat 8 mm, fill 4 match the deploy sim's
# image); override, e.g. TVP_Z_OFFSET_M=0.007 tvp_run try8. TVP_TINYVP: a tinyvp checkout's src (CSAIL default).
_DEFORM=${_DEFORM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
tvp_run() {
  local name="$1"
  if [[ -z $name || $name == *=* ]]; then echo "usage: tvp_run <name> [config overrides]" >&2; return 1; fi
  shift
  local d=$_DEFORM/deploy/rigid2deform/recordings/tvp_logs; mkdir -p "$d"
  local log="$d/$(date +%Y-%m-%d_%H-%M-%S)_$name.npz"
  echo "[tvp_run] $name: z offset ${TVP_Z_OFFSET_M:-0.006} m, splat ${TVP_SPLAT_M:-0.008} m, fill ${TVP_FILL_MIN:-4}; chip log $log"
  (cd $_DEFORM && \
    TVP_Z_OFFSET_M=${TVP_Z_OFFSET_M:-0.006} TVP_SPLAT_M=${TVP_SPLAT_M:-0.008} TVP_FILL_MIN=${TVP_FILL_MIN:-4} \
    TVP_BUNDLE=${TVP_BUNDLE:-deploy/rigid2deform/policy/tvp/fold_cam_a_mem8} TVP_CHIP=${TVP_CHIP:-usb} \
    TVP_TINYVP=${TVP_TINYVP:-/data/pulkitag/users/khain/tvp_fold/tinyvp/src} TVP_LOG="$log" \
    .venv_deploy/bin/python deploy/rigid2deform/run_tvp_real.py mode=pc_goal \
      robot.arm=Rizon4s-063533 robot.hand=WH2KA01260825022 record.camera=true record.name="$name" "$@")
}
