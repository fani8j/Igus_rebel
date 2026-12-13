#!/bin/bash
# round-5 replays: tool_c_lehf10, jaw_mode closed (config default), crush off, untaped, corrected lids, placement d = box_pose_before (0.009 -0.6135 90), arm lift -0.11.
#   run_r5.sh OUTDIR LISTFILE      LISTFILE lines: "<config name> <episode> <hold> <collision> <flap_gap_m> <edge_lift: 0 or fmaj+ amplitude in m> [extra --set k=v ...]"
#   env: MAXJ=4 (<= 4 workers, all nice 19), VIDEO=1 (mp4 for real_0001 runs)
set -u
OUT=${1:?outdir}; LIST=${2:?list}
PY=~/carton_arm_work/venv/bin/python
SIM=~/carton_arm_work/repo/tools/carton_sim
EPS=~/carton_arm_work/repo/tools/lid_open_friend/scripts/lid_open/episodes_real
IMG=~/carton_arm_work/round2/episode_images
export MUJOCO_GL=egl
mkdir -p "$OUT"
MAXJ=${MAXJ:-4}
while read -r cfg e hold coll gap lift extra; do
  [ -z "${cfg:-}" ] && continue
  case "$cfg" in \#*) continue;; esac
  name=${e}_${cfg}
  [ -f "$OUT/$name/summary.json" ] && continue
  SNAP=$(ls $IMG/$e/head | sed "s/.jpg//;s/^0*\([0-9]\)/\1/" | tr "\n" " ")
  sets=("arm.lift=-0.11" "arm.collision=$coll" "carton.flap_gap=$gap")
  [ "$lift" != "0" ] && sets+=("carton.flap_edge_lift={fmaj+: $lift}")
  vid=""; [ "$e" = "real_0001" ] && [ "${VIDEO:-1}" = "1" ] && vid="--video --video-every 4"
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
  nice -n 19 $PY $SIM/replay_episode.py --episode $EPS/$e --crush off --outdir $OUT/$name --snap-steps $SNAP --box-pose 0.009 -0.6135 90.0 --hold $hold --set "${sets[@]}" ${extra:-} $vid > $OUT/$name.log 2>&1 &
done < "$LIST"
wait
echo ALLDONE > $OUT/ALLDONE
