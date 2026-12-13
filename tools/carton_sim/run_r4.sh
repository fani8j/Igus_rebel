#!/bin/bash
# round-4 replays: tool_c_lehf10 (default), crush off, untaped, corrected lids, placement d = box_pose_before (0.009 -0.6135 90), carton held (fixture | weld_bottom), two arm lifts.
#   run_r4.sh OUTDIR     env: HOLDS="fixture weld_bottom" LIFTS="-0.11 -0.2003" EPISODES="real_0001 ..." PLACE=d|c VIDEO=1 MAXJ=4  (SETS="k=v k2=v2" = extra config overrides for every run, merged into the one --set; a second --set on the command line would REPLACE it)
# At most MAXJ (<= 4) workers, all nice 19.
set -u
OUT=${1:?outdir}; shift
EXTRA=("$@")
PY=~/carton_arm_work/venv/bin/python
SIM=~/carton_arm_work/repo/tools/carton_sim
EPS=~/carton_arm_work/repo/tools/lid_open_friend/scripts/lid_open/episodes_real
IMG=~/carton_arm_work/round2/episode_images
POSES=~/carton_arm_work/runs_r2/image_box_poses.json
export MUJOCO_GL=egl
mkdir -p "$OUT"
MAXJ=${MAXJ:-4}
for hold in ${HOLDS:-fixture weld_bottom}; do for lift in ${LIFTS:--0.11 -0.2003}; do for e in ${EPISODES:-real_0001 real_0002 real_0003 real_0004 real_0006}; do
  SNAP=$(ls $IMG/$e/head | sed "s/.jpg//;s/^0*\([0-9]\)/\1/" | tr "\n" " ")
  if [ "${PLACE:-d}" = "c" ]; then read -r X Y YAW <<< "$($PY -c "import json;p=json.load(open('$POSES'))['$e'];print(*p)")"; pa="--box-pose $X $Y $YAW"; else pa="--box-pose 0.009 -0.6135 90.0"; fi
  name=${e}_${PLACE:-d}_lift${lift}_${hold}${TAG:-}
  extra=""; [ "$e" = "real_0001" ] && [ "${VIDEO:-1}" = "1" ] && extra="--video --video-every 4"
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
  nice -n 19 $PY $SIM/replay_episode.py --episode $EPS/$e --crush off --outdir $OUT/$name --snap-steps $SNAP $pa --hold $hold --set arm.lift=$lift ${SETS:-} $extra "${EXTRA[@]}" > $OUT/$name.log 2>&1 &
done; done; done
wait
echo ALLDONE > $OUT/ALLDONE
