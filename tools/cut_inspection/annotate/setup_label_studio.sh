#!/usr/bin/env bash
# One-time Label Studio install for the cut_inspection annotation (venv on the external drive, nice 19, localhost only).
#   bash setup_label_studio.sh [<dataset root>]
# Creates <root>/.venv_ls, pip installs label-studio (network needed), writes <root>/.label_studio_data as its data dir and prints how to start it.
set -euo pipefail
ROOT="${1:-/media/farhan/My Passport/igus_nvidia/cut_inspection}"
ANC="$ROOT"; while [ ! -e "$ANC" ]; do ANC="$(dirname "$ANC")"; done
if [ "$(df --output=target "$ANC" 2>/dev/null | tail -1)" = "/" ]; then
  echo "REFUSED: $ROOT is on the root filesystem (the external drive is not mounted?). Mount it or pass another root on the drive." >&2
  exit 2
fi
mkdir -p "$ROOT"
VENV="$ROOT/.venv_ls"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
nice -n 19 "$VENV/bin/python" -m pip install --upgrade pip wheel > /dev/null
nice -n 19 "$VENV/bin/python" -m pip install label-studio
"$VENV/bin/python" -m pip show label-studio | sed -n 1,2p   # (never run `label-studio` without a subcommand: it STARTS a server on 0.0.0.0)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cat <<MSG

Label Studio installed in $VENV.
Start it (localhost only, data dir on the drive; Ctrl-C stops it):

  LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \\
  LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$ROOT" \\
  nice -n 19 "$VENV/bin/label-studio" start --internal-host 127.0.0.1 --host http://127.0.0.1:8080 -p 8080 \\
      --data-dir "$ROOT/.label_studio_data" --no-browser

Then open http://127.0.0.1:8080 , create a project, paste $HERE/label_config.xml into
Settings -> Labeling Interface -> Code, and import tasks made with
  python3 $HERE/make_tasks.py --root "$ROOT" --out tasks.json
(Project Settings -> Cloud Storage -> Add Source Storage -> Local files, absolute path "$ROOT", is needed once
 if the images do not show: Label Studio only serves local files below a configured local storage).
MSG
