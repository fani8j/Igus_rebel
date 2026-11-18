"""Machine-readable event stream of capture.py (`--events <path.jsonl>`), for a supervising program such as the dual-cut web UI.

ADDITIVE ONLY: the stream observes the run, it never takes part in a gate or a decision.  Every emit is wrapped so that a write
problem (disk full, bad path) can never raise into the motion / stop code; after the first failure the stream disables itself and the
terminal output is unchanged.  Without `--events` nothing here is active.

One JSON object per line, flushed at once (a tailing reader sees complete lines only):
    {"seq": 12, "t": 1731400000.123, "event": "<name>", ...fields}
Events (field names are the contract of the UI; see README.md):
    stage_start    stage, box_id, execute, real, arms, views, scale, session_dir, stage_dir, pid
    plan_view      view, arm, ok, reason?, preview?, reused?        one per selected view (preview = absolute PNG path)
    plan_done      mode ("plan-only"|"execute"), kind (hardware), views_ok, skipped, plan_dir
    prompt         id, kind (move_confirm_once | per_move | ack_unconfirmed | truth_offer), text, + for per_move: arm, label,
                   duration_s, max_change_deg, preview?
    prompt_answered id, kind, answer_class (the operator's answer is NOT echoed except its class: go|skip|quit|move|ack|other)
    move_start     arm, label        operator confirmed; the gates now run and the goal is sent when they pass
    move_sent      arm, label        all gates passed, the goal is being sent
    move_finished  arm, label, error_rad
    move_cancelled arm, label, reason, stop_confirmed
    move_failed    arm, label, error
    move_skipped   arm, label
    capture_saved  view, arm?, dir, color?, files
    scene_gate     phase (before|after), status (passed|failed|not run), reason, n_valid, frac_within_tol, frac_closer, median_dev_mm, thresholds
    warning        message           (a line starting with WARNING)
    refusal        message           (REFUSED ... / the text of a SystemExit)
    stop_unconfirmed detail          STOP UNCONFIRMED - USE THE E-STOP
    ack_result     removed (bool)
    session_saved  session_dir, stage, captures
    final          exit_code
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional


class NullEvents:
    active = False

    def emit(self, event: str, **fields) -> None:        # noqa: D401
        return

    def close(self) -> None:
        return


class EventLog:
    """Append-only JSONL writer.  Thread-safe (the supervision threads and the main thread both emit)."""
    active = True

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._seq = 0
        self._failed: Optional[str] = None
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self._f = open(path, "w", encoding="utf-8")       # a fresh file per run: the UI gives every job its own path

    def emit(self, event: str, **fields) -> None:
        try:
            with self._lock:
                if self._failed or self._f is None:
                    return
                self._seq += 1
                rec = {"seq": self._seq, "t": round(time.time(), 3), "event": event}
                rec.update(fields)
                self._f.write(json.dumps(_clean(rec), default=_default, allow_nan=False) + "\n")
                self._f.flush()
        except Exception as e:  # noqa: BLE001 - never into the motion / stop path
            self._failed = f"{type(e).__name__}: {e}"

    def close(self) -> None:
        with self._lock:
            f, self._f = self._f, None
        try:
            if f is not None:
                f.close()
        except Exception:  # noqa: BLE001
            pass


def _clean(o):
    """NaN / inf -> null (strict JSON for the reader); containers are copied."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def answer_class(prompt_kind: str, answer: str) -> str:
    """Class of an answer for the event stream (the typed text itself is not echoed)."""
    a = (answer or "")
    if prompt_kind == "move_confirm_once":
        return "move" if a.strip() == "MOVE" else "other"
    if prompt_kind == "ack_unconfirmed":
        return "ack" if a.strip() == "ACK" else "other"
    s = a.strip().lower()
    if a == "":
        return "go"
    if s == "s":
        return "skip"
    if s == "q":
        return "quit"
    return "other"
