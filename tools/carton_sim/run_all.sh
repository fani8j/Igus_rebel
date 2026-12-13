#!/bin/bash
# Full result set into OUTDIR (4 background groups, nice 19, 1 thread each). Usage: run_all.sh OUTDIR
# Environment: PY (python of the venv), MUJOCO_GL=egl.
set -u
OUT="$1"; PY="${PY:-/media/farhan/My Passport/igus_nvidia/venvs/mujoco4/bin/python}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 CARTON_SIM_LOG_DIR="$OUT"
cd "$(dirname "$0")"; mkdir -p "$OUT"
"$PY" -c "import mujoco; print('mujoco', mujoco.__version__)" > "$OUT/version.txt"
N="nice -n 19"
if [ "${HEADLINE_ONLY:-0}" = 1 ]; then     # iteration 6: side, top taped/untaped, weight, dent sweep, flap_open in 4 groups (no conv/sens/render)
( $N "$PY" push_test.py --scenarios side --indentation 0.024 --outdir "$OUT/side" > "$OUT/side.log" 2>&1
  $N "$PY" push_test.py --scenarios top --outdir "$OUT/top_taped" > "$OUT/top_taped.log" 2>&1 ) &
( $N "$PY" push_test.py --untaped --scenarios top --outdir "$OUT/top_untaped" > "$OUT/top_untaped.log" 2>&1
  $N "$PY" push_test.py --scenarios weight --outdir "$OUT/weight" > "$OUT/weight.log" 2>&1 ) &
( $N "$PY" push_test.py --dent-sweep 2 3 4 5 6 7 8 9 10 12 15 --outdir "$OUT/dent" > "$OUT/dent.log" 2>&1 ) &
( $N "$PY" push_test.py --untaped --scenarios flap_open --outdir "$OUT/flap_open" > "$OUT/flap_open.log" 2>&1 ) &
wait
touch "$OUT/ALL.done"
exit 0
fi
( $N "$PY" push_test.py --scenarios side --indentation 0.024 --outdir "$OUT/side" > "$OUT/side.log" 2>&1
  $N "$PY" push_test.py --scenarios top --outdir "$OUT/top_taped" > "$OUT/top_taped.log" 2>&1
  $N "$PY" push_test.py --untaped --scenarios top --outdir "$OUT/top_untaped" > "$OUT/top_untaped.log" 2>&1
  $N "$PY" push_test.py --scenarios weight --outdir "$OUT/weight" > "$OUT/weight.log" 2>&1; touch "$OUT/g1.done" ) &
( $N "$PY" push_test.py --dent-sweep 2 3 4 5 6 7 8 9 10 12 15 --outdir "$OUT/dent" > "$OUT/dent.log" 2>&1
  $N "$PY" push_test.py --untaped --scenarios flap_open --outdir "$OUT/flap_open" > "$OUT/flap_open.log" 2>&1; touch "$OUT/g2.done" ) &
( $N "$PY" sweeps.py conv "$OUT/conv" > "$OUT/conv.log" 2>&1; touch "$OUT/g3.done" ) &
( $N "$PY" sweeps.py sens "$OUT/sens" > "$OUT/sens.log" 2>&1
  $N "$PY" render_demo.py --outdir "$OUT/frames" > "$OUT/render.log" 2>&1; touch "$OUT/g4.done" ) &
wait
touch "$OUT/ALL.done"
