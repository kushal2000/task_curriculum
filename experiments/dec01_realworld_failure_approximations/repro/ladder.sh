#!/bin/bash
# A property ladder: one design at the rw1 denim geometry (23 x 23 cm, 1 mm, pinned 90 deg), v18 random flaps ep4200;
# per condition a 50-episode eval (its success goes in the caption) and a 1-episode render (seed 1); then all
# conditions side by side in one video.   LADDER=<name> DESIGN=<design> CONDS_FILE=<file of "label|overrides" lines>
cd /share/portal/kk837/task_curriculum_nov25; O=outputs/realworld_repro/ladders/$LADDER; mkdir -p $O
export PYGLET_HEADLESS=1 PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rl_games PINNED_YAW_DEG=90 RC_PLATE_BOX=1
export TMPDIR=/tmp/${USER}_ladder_$LADDER; mkdir -p $TMPDIR
PY=/share/portal/kk837/task_curriculum/.venv/isaacsim/bin/python; FF=$PWD/.venv/isaaclab3/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
CK=$PWD/outputs/material_finetune/2026-11-29_v18_2flaps/0_v18_2flaps/nn/snap_0_v18_2flaps_ep_4200.pth
GEOM="env.fold_pool.length_range=[0.23,0.23] env.fold_pool.width_range=[0.23,0.23] env.fold_pool.thickness_range=[0.001,0.001]"
BASEOV="env.fold_pool.goal_task.hold_limit_table=null env.fold_pool.goal_task.random_fold_only=true env.fold_pool.goal_task.fold_yaw_edges_deg=[-90.5,-89.5] env.fold_pool.init_fold_prob=0.0 env.reward.distance_delta_rew_scale=0.0"
SURF="env.termination.success=surface env.termination.success_steps=10 env.termination.surface.ref_step=12 env.termination.surface.tolerance_frac=0.1 env.termination.surface.layered=true env.termination.surface.goal=analytic env.termination.max_in_place_dist=1.0e9"
ORD="env.termination.success=ordered_sym env.termination.ordered_tolerance=0.02 env.termination.success_steps=10"
# denim material unless a condition overrides an axis (a condition gives W=, C=, TAU= to replace them)
k=0; labels=(); vids=(); succ=()
while IFS='|' read -r LAB OV; do
  [ -z "$LAB" ] && continue
  W=0.19; C=0.02; TAU="0.2,0.3"; EXTRA=""
  for tok in $OV; do case $tok in W=*) W=${tok#W=};; C=*) C=${tok#C=};; TAU=*) TAU=${tok#TAU=};; *) EXTRA="$EXTRA $tok";; esac; done
  MAT="env.fold_pool.goal_task.fold_w_edges=[$W,$(python3 -c "print($W*1.001)")] env.fold_pool.goal_task.fold_c_edges=[$C,$(python3 -c "print($C*1.01)")] env.fold_pool.goal_task.fold_tau_edges=[$TAU]"
  $PY -m isaacsimenvs.scripts.evaluation.eval --task Isaacsimenvs-RigidCloth-Direct-v0 --checkpoint $CK --policy_config pretrained_policy/config.yaml --sapg_expl_coef 0 --max_steps 400 --success_tolerance 0.01 --num_assets_per_type 1 --single_variant --stochastic --headless --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --num_envs 50 --seed 1 --out $O/c$k.json "env.fold_pool.shapes=[$DESIGN]" $GEOM $MAT $BASEOV $SURF $EXTRA > $O/c$k.eval.log 2>&1
  s=$(python3 -c "import json,numpy as np;d=json.load(open('$O/c$k.json'));b=np.array(d['surface']['best_layered_dist']);print(f'{100*(b<=0.01).mean():.0f}')" 2>/dev/null || echo "?")
  $PY experiments/nov27_controlled_evals/render_rigid_cloth.py --headless --enable_cameras --checkpoint $CK --experiment isaacsimenvs/tasks/cloth/config/runs/material_finetune.yaml --episodes 1 --seed 1 --label "$LADDER · $LAB" --out $O/r$k "env.fold_pool.shapes=[$DESIGN]" $GEOM $MAT $BASEOV $ORD $EXTRA > $O/c$k.render.log 2>&1 && LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 .venv/isaaclab3/bin/python experiments/nov27_controlled_evals/render_recording.py $O/r$k >> $O/c$k.render.log 2>&1
  v=$(ls $O/r$k/*.mp4 2>/dev/null | head -1); echo "$k $LAB succ $s video $v $(date +%H:%M)" >> $O/run.log
  labels+=("$LAB"); vids+=("$v"); succ+=("$s"); k=$((k+1))
done < $CONDS_FILE
# side by side: up to 3 per row
n=${#vids[@]}; maxd=0; args=(); filt=""
for i in $(seq 0 $((n-1))); do d=$($FF -i ${vids[$i]} 2>&1 | grep -o "Duration: [0-9:.]*" | cut -d' ' -f2 | awk -F: '{print $1*3600+$2*60+$3}'); maxd=$(python3 -c "print(max($maxd,$d))"); args+=(-i ${vids[$i]}); done
for i in $(seq 0 $((n-1))); do col=$(python3 -c "s='${succ[$i]}';print('lightgreen' if s!='?' and float(s)>=70 else ('gold' if s!='?' and float(s)>=40 else 'tomato'))")
  t=$(echo "${labels[$i]} - ${succ[$i]}pct" | sed "s/'//g; s/:/ /g")
  filt+="[$i:v]fps=30,scale=640:-2,tpad=stop_mode=clone:stop_duration=$maxd,drawbox=x=0:y=ih-44:w=iw:h=44:color=black@0.75:t=fill,drawtext=text='$t':x=12:y=h-34:fontsize=22:fontcolor=$col[v$i];"; done
cols=$(( n < 3 ? n : 3 )); rows=$(( (n + 2) / 3 )); lay=""
for i in $(seq 0 $((n-1))); do r=$((i/3)); c=$((i%3)); x=$([ $c = 0 ] && echo 0 || ([ $c = 1 ] && echo w0 || echo w0+w1)); y=$([ $r = 0 ] && echo 0 || echo h0); lay+="${x}_${y}|"; done
ins=$(for i in $(seq 0 $((n-1))); do printf "[v$i]"; done)
if [ $n -gt 3 ] && [ $((n % 3)) -ne 0 ]; then for e in $(seq $n $((rows*3-1))); do filt+="color=c=white:s=640x480:r=30:d=$maxd[v$e];"; ins+="[v$e]"; r=$((e/3)); c=$((e%3)); x=$([ $c = 0 ] && echo 0 || ([ $c = 1 ] && echo w0 || echo w0+w1)); lay+="${x}_h0|"; done; n=$((rows*3)); fi
filt+="${ins}xstack=inputs=$n:layout=${lay%|},trim=duration=$maxd[out]"
$FF -loglevel error -y "${args[@]}" -filter_complex "$filt" -map "[out]" -c:v libx264 -pix_fmt yuv420p -crf 23 outputs/realworld_repro/ladder_${LADDER}.mp4 && echo "VIDEO outputs/realworld_repro/ladder_${LADDER}.mp4" >> $O/run.log
echo DONE >> $O/run.log
