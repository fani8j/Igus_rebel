#!/usr/bin/env python3
"""MOCK ONLY stand-in for tools/cut_inspection/capture.py in the UI tests: same command line (unknown options are ignored), the same
--events contract (cin_events.py) and the same stdin / SIGINT behaviour (answers on stdin, SIGINT = latched stop, exit codes 0/2/4/130).
No ROS, no robot.  FAKE_MODE: normal | slow (a move lasts 30 s) | unconf (a stop ends UNCONFIRMED, prompts ACK, exit 4) |
ignore_sigint (never stops: shutdown tests) | segv_on_sigint (crashes on STOP, exit -11)."""
import argparse
import json
import os
import queue
import signal
import sys
import threading
import time

PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc0f01f00050001ffa3ad5ff40000000049454e44ae426082")

ap = argparse.ArgumentParser()
for name in ("--stage", "--box-id", "--snapshot", "--out", "--events", "--scale", "--views", "--arms", "--camera-domain", "--camera-localhost-only",
             "--run-id", "--recording-dir", "--distance"):
    ap.add_argument(name)
for name in ("--execute", "--confirm-each", "--real", "--allow-unmounted", "--no-truth-prompt"):
    ap.add_argument(name, action="store_true")
a, _ = ap.parse_known_args()
mode = os.environ.get("FAKE_MODE", "normal")
stop = threading.Event()
if mode == "ignore_sigint":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
elif mode == "segv_on_sigint":                    # a tool that crashes while stopping: exit code -11 after the STOP request
    signal.signal(signal.SIGINT, lambda *x: os.kill(os.getpid(), signal.SIGSEGV))
else:
    signal.signal(signal.SIGINT, lambda *x: stop.set())
sdir = os.path.join(a.out, a.box_id, a.stage)
session = os.path.join(a.out, a.box_id)
evf = open(a.events, "w")
seq = [0]
pid_n = [0]
lines: "queue.Queue" = queue.Queue()


def emit(event, **kw):
    seq[0] += 1
    evf.write(json.dumps({"seq": seq[0], "t": time.time(), "event": event, **kw}) + "\n")
    evf.flush()


def reader():
    while True:
        ln = sys.stdin.readline()
        if ln == "":
            lines.put(None)
            return
        lines.put(ln.rstrip("\n"))


threading.Thread(target=reader, daemon=True).start()
print("fake capture started", flush=True)
with open(os.path.join(os.path.dirname(a.events), "argv.json"), "w") as f:
    json.dump({"argv": sys.argv[1:], "env_domain": os.environ.get("ROS_DOMAIN_ID"), "pgid": os.getpgrp(), "pid": os.getpid()}, f)


def finish(rc):
    emit("final", exit_code=rc)
    evf.close()
    print(f"exit {rc}", flush=True)
    sys.exit(rc)


def prompt(kind, text, **kw):
    pid_n[0] += 1
    emit("prompt", id=pid_n[0], kind=kind, text=text, **kw)
    print(text, flush=True)
    while True:
        if stop.is_set() and kind != "ack_unconfirmed":
            return None
        try:
            ln = lines.get(timeout=0.05)
        except queue.Empty:
            continue
        if ln is None:
            return None
        cls = {"move_confirm_once": lambda s: "move" if s == "MOVE" else "other", "ack_unconfirmed": lambda s: "ack" if s == "ACK" else "other"}.get(
            kind, lambda s: "go" if s == "" else ("skip" if s == "s" else ("quit" if s == "q" else "other")))(ln)
        emit("prompt_answered", id=pid_n[0], kind=kind, answer_class=cls)
        return ln


views = ["left_face", "right_face"] if a.views == "all" else a.views.split(",")
emit("stage_start", stage=a.stage, box_id=a.box_id, execute=a.execute, real=a.real, arms=a.arms.split(","), views=a.views, scale=float(a.scale or 0),
     session_dir=session, stage_dir=sdir, pid=os.getpid(), snapshot=a.snapshot, run_id=a.run_id or "", recording_dir=a.recording_dir or "")
os.makedirs(os.path.join(sdir, "plan"), exist_ok=True)
for v in views:
    prev = os.path.join(sdir, "plan", f"preview_{v}.png")
    with open(prev, "wb") as f:
        f.write(PNG)
    emit("plan_view", view=v, arm="left" if v.startswith("left") else "right", ok=True, reused=False, preview=prev)
emit("plan_done", mode="execute" if a.execute else "plan-only", kind="mock", views_ok=views, skipped={}, plan_dir=os.path.join(sdir, "plan"))
if not a.execute:
    print("PLAN ONLY", flush=True)
    finish(0)
if a.real:
    ans = prompt("move_confirm_once", "Type MOVE to continue: ", views=views)
    if ans is None:
        finish(130)
    if ans.strip() != "MOVE":
        emit("refusal", message="not confirmed")
        finish(2)
caps = []
for v in views + ["home"]:
    arm = "left" if v.startswith("left") or v == "home" else "right"
    ans = prompt("per_move", f"  [{arm}:{v}] Enter (empty line) = move, s = skip, q = quit: ", arm=arm, label=v, duration_s=12.0, max_change_deg=40.0,
                 **({"preview": os.path.join(sdir, "plan", f"preview_{v}.png")} if v != "home" else {}))
    if ans is None:
        emit("move_cancelled", arm=arm, label=v, reason="stop requested", stop_confirmed=True) if stop.is_set() else None
        if mode == "unconf" and stop.is_set():
            emit("stop_unconfirmed", detail="fake: could not confirm")
            a2 = prompt("ack_unconfirmed", "Type ACK to remove the collision objects: ")
            emit("ack_result", removed=(a2 or "").strip() == "ACK")
            finish(4)
        finish(130)
    if ans.strip().lower() == "q":
        finish(130)
    if ans.strip().lower() == "s":
        emit("move_skipped", arm=arm, label=v)
        continue
    emit("move_start", arm=arm, label=v)
    time.sleep(0.1)
    emit("move_sent", arm=arm, label=v)
    t_end = time.time() + (30 if mode in ("slow", "unconf", "segv_on_sigint") else (60 if mode == "ignore_sigint" else 0.3))
    while time.time() < t_end:
        if stop.is_set():
            emit("move_cancelled", arm=arm, label=v, reason="SIGINT", stop_confirmed=(mode != "unconf"))
            if mode == "unconf":
                emit("stop_unconfirmed", detail="fake: could not confirm")
                a2 = prompt("ack_unconfirmed", "Type ACK to remove the collision objects: ")
                emit("ack_result", removed=(a2 or "").strip() == "ACK")
                finish(4)
            finish(130)
        time.sleep(0.02)
    emit("move_finished", arm=arm, label=v, error_rad=0.001)
    if v != "home":
        os.makedirs(sdir, exist_ok=True)
        color = os.path.join(sdir, f"{v}_color.png")
        with open(color, "wb") as f:
            f.write(PNG)
        emit("capture_saved", view=v, arm=arm, dir=sdir, color=color, files=[f"{v}_color.png"], pose_error_mm=0.3, pose_error_deg=0.1)
        caps.append(v)
with open(os.path.join(session, "session.json"), "w") as f:
    json.dump({"schema": "cut_inspection_session/v1", "lines": {"top_seam": {"length_mm": 441.0}, "left_face": {"length_mm": 310.0, "cut_path_span_mm": [75, 233]},
                                                                 "right_face": {"length_mm": 310.0}}}, f)
emit("session_saved", session_dir=session, stage=a.stage, captures=caps)
finish(0)
