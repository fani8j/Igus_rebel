"""Fake target agent: status line every 0.2 s, cancel_all -> cancel events, quit/EOF -> exit.  Records commands in FAKE_AGENT_LOG."""
import json
import os
import queue
import signal
import sys
import threading
import time

q = queue.Queue()
log = os.environ.get("FAKE_AGENT_LOG")


def note(s):
    if log:
        with open(log, "a") as f:
            f.write(s + "\n")


def reader():
    for line in sys.stdin:
        try:
            q.put(json.loads(line))
        except ValueError:
            pass
    q.put({"cmd": "quit"})


threading.Thread(target=reader, daemon=True).start()
signal.signal(signal.SIGINT, lambda *_: q.put({"cmd": "quit"}))
signal.signal(signal.SIGTERM, lambda *_: q.put({"cmd": "quit"}))
note(f"start pid={os.getpid()} pgid={os.getpgid(0)} domain={os.environ.get('ROS_DOMAIN_ID')}")
n = 0
while True:
    try:
        c = q.get(timeout=0.2)
    except queue.Empty:
        n += 1
        print(json.dumps({"event": "status", "n": n, "hardware_ok": True, "pid": os.getpid(),
                          "arms": {"arm_left": {"action_available": True}, "arm_right": {"action_available": True}}}), flush=True)
        continue
    note("cmd " + json.dumps(c))
    if c.get("cmd") == "quit":
        break
    if c.get("cmd") == "cancel_all":
        for attempt in (1, 2, 3):
            print(json.dumps({"event": "cancel", "arm": c.get("arm"), "attempt": attempt, "ok": True}), flush=True)
