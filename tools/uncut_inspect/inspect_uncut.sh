#!/usr/bin/env bash
# Uncut-tape check of inspection captures with the uncut_v3 YOLO11s-seg model (redline.py, unchanged from its author).
#   tools/uncut_inspect/inspect_uncut.sh <capture_dir> [<capture_dir> ...]
# A capture dir is what `right_cut.py inspect capture` writes (inspect/<run_id>/<HHMMSS>/ with wrist_color.png).
# Output per capture: <capture_dir>/uncut_v3/wrist_color_pred.png (red centre line on each uncut area) and
# wrist_color_pred.json ({"status": "uncut_found"|"none_detected", "segments": [...]}). Prints one line per capture.
# TEST MODEL (author: "NOT ready for cutting"): information only, nothing here decides or moves anything.
# Runs on the CPU (venv ~/venvs/uncut_yolo, CPU torch), nice 19, so it does not compete with the cell's GPU jobs.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${UNCUT_PY:-$HOME/venvs/uncut_yolo/bin/python}"
WEIGHTS="${UNCUT_WEIGHTS:-$HERE/weights/uncut_v3_best.pt}"
CONF="${UNCUT_CONF:-0.05}"    # the author's threshold, chosen on their validation images
[[ $# -ge 1 ]] || { echo "usage: $0 <capture_dir> [...]"; exit 2; }
[[ -x "$PY" ]] || { echo "uncut check skipped: no $PY (create: uv venv ~/venvs/uncut_yolo; uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; uv pip install ultralytics)"; exit 0; }
rc=0
for d in "$@"; do
  img="$d/wrist_color.png"
  if [[ ! -f "$img" ]]; then echo "uncut check: no $img"; rc=1; continue; fi
  out=$(CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${UNCUT_THREADS:-4}" nice -n 19 "$PY" -I "$HERE/redline.py" --image "$img" --weights "$WEIGHTS" \
          --conf "$CONF" --out "$d/uncut_v3" 2>&1 | tail -1)
  echo "uncut check $(basename "$(dirname "$d")")/$(basename "$d"): $out"
done
exit $rc
