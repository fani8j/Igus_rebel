#!/bin/bash
# Replay the real lid-open episodes. At most 4 workers (the shared host rule), all under nice 19.
#   ./run_replays.sh OUTDIR [--gripper xeg32|lehf20] [--set KEY=VAL ...]   (crush off for every episode, crush on for the two listed in CRUSH_ON)
# Python: PY=/path/to/venv/bin/python ./run_replays.sh ...
set -u
OUT=${1:?outdir}; shift
EXTRA=("$@")
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
EPS=${EPS:-"$HERE/../lid_open_friend/scripts/lid_open/episodes_real"}
CRUSH_ON=${CRUSH_ON:-"real_0001 real_0003"}
MAXJ=${MAXJ:-4}
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$OUT"
jobs_list=()
for e in $CRUSH_ON; do jobs_list+=("$e on"); done      # the slow ones first
for e in $(ls "$EPS" | grep '^real_' | while read x; do [ -d "$EPS/$x" ] && echo $x; done); do jobs_list+=("$e off"); done
for j in "${jobs_list[@]}"; do
  read -r e c <<< "$j"
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
  nice -n 19 $PY "$HERE/replay_episode.py" --episode "$EPS/$e" --crush $c --outdir "$OUT/${e}_crush_$c" "${EXTRA[@]}" > "$OUT/${e}_crush_$c.log" 2>&1 &
done
wait
