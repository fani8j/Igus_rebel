#!/bin/bash
# round-6 replays with the default setup r6_lehf20_443 and the 2x2 real-vs-sim compare video.
#   run_r6.sh OUTDIR "<label>=<episode dir> ..." [extra replay_episode.py args, e.g. --set arm.lift=-0.11]
#   env: PY (venv python), MAXJ=4 (<= 4 workers, all nice 19)
set -u
OUT=${1:?outdir}; LIST=${2:?"label=episode_dir ..."}; shift 2
PY=${PY:-"/media/farhan/My Passport/igus_nvidia/venvs/mujoco4/bin/python"}
HERE=$(cd "$(dirname "$0")" && pwd)
export MUJOCO_GL=egl
mkdir -p "$OUT"
MAXJ=${MAXJ:-4}
for item in $LIST; do
  name=${item%%=*}; ep=${item#*=}
  [ -f "$OUT/$name/summary.json" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 5; done
  nice -n 19 "$PY" "$HERE/replay_episode.py" --episode "$ep" --outdir "$OUT/$name" --compare-video "$@" > "$OUT/$name.log" 2>&1 &
done
wait
echo ALLDONE > "$OUT/ALLDONE"
