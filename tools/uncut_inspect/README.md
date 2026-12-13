# Uncut-tape check (uncut_v3) for the side-cut inspection photos

A colleague's YOLO11s-seg model, run `uncut_v3`, trained on the side-cut inspection dataset (`wrist_color.png` of the
inspection captures). It segments tape that is still UNCUT after a side cut, and `redline.py` draws a red centre line
on each uncut area. The author calls it a **test model, NOT ready for cutting**. It is information only; nothing
decides or moves on it.

Author's validation (conf 0.05): 5/5 uncut images detected, 0/15 false alarms on fully cut boxes; mask precision /
recall 0.40 / 0.60. A detection does not mean the line is in the right place.

| File | |
|---|---|
| `redline.py` | the author's script, unchanged (`--image X.png --weights best.pt`, writes `<stem>_pred.png` + `.json`) |
| `weights/uncut_v3_best.pt` | the trained weights (sha256 80d7bf41...), `weights/uncut_v3_args.yaml` = training args |
| `inspect_uncut.sh <capture_dir>...` | runs it on `wrist_color.png` of inspection captures, output in `<capture_dir>/uncut_v3/` |
| `README_from_author.txt` | the author's note |

Environment: `~/venvs/uncut_yolo` (uv, Python 3.10, CPU-only torch 2.14 + ultralytics 8.4), so it never uses the GPU
the cell's perception needs; about 3 s per image, nice 19. Re-create:
`uv venv ~/venvs/uncut_yolo --python 3.10 && VIRTUAL_ENV=~/venvs/uncut_yolo uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && VIRTUAL_ENV=~/venvs/uncut_yolo uv pip install ultralytics`.

Used by `scan_results/real_angle_trial_right_20261130/run_right_cut.sh` (2026-12-11): inspect pose BEFORE the cut
(`inspect_before/<run>/<HHMMSS>/`), cut, inspect pose AFTER (`inspect/<run>/<HHMMSS>/`), home, then this check on both;
the result goes into the run log's inspect column (`model before=... after=...`).

Smoke test 2026-12-11 on copies of old right-arm captures: r30/r40/r51 (logged full) none_detected; r10/r11/r12
(logged none) uncut_found, one segment each (r10's line is on the tape at the face edge).

## Viewer (2026-12-11)

`make_viewer.py` builds `<root>/uncut_viewer.html` (per run: operator label from run_log.csv, before/after original photo
+ model photo, agreement with the label, filters). `run_right_cut.sh` rebuilds it after every run.
`viewer_server.py` serves it on http://127.0.0.1:8098/ (localhost only, files under the root only, no listings) and makes
the page's **Update** button work: POST /update = `make_viewer.py --run-model` (model on new captures, rebuild), then the
page reloads. Running as user unit `uncut-viewer` (`systemd-run --user --unit uncut-viewer nice -n 10 python3
tools/uncut_inspect/viewer_server.py`; stop: `systemctl --user stop uncut-viewer`). Opened as a file, Update only reloads.
