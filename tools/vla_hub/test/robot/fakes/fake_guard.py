"""Fake guard speaking the manager <-> guard protocol (no ROS).  Records commands in FAKE_GUARD_LOG; the test steers it through the file
FAKE_GUARD_CTL (one JSON object per line: {"emit": {...}} prints an event, {"set": {...}} updates status fields)."""
import json
import os
import queue
import signal
import sys
import threading
import time

q = queue.Queue()
log = os.environ.get("FAKE_GUARD_LOG")
ctl = os.environ.get("FAKE_GUARD_CTL")
quit_delay = float(os.environ.get("FAKE_GUARD_QUIT_DELAY", "0"))
slow_enable = float(os.environ.get("FAKE_GUARD_SLOW_ENABLE", "0"))
stuck = os.environ.get("FAKE_GUARD_STUCK") == "1"       # ignores quit while its state is not free (like the real guard)
pending_enable = []
bad_checks = [c for c in os.environ.get("FAKE_GUARD_BAD_CHECKS", "").split(",") if c]


def note(s):
    if log:
        with open(log, "a") as f:
            f.write(f"{time.time():.3f} {s}\n")


def reader():
    for line in sys.stdin:
        try:
            q.put(json.loads(line))
        except ValueError:
            pass
    q.put({"cmd": "eof"})


def out(o):
    print(json.dumps(o), flush=True)


threading.Thread(target=reader, daemon=True).start()
signal.signal(signal.SIGINT, lambda *_: q.put({"cmd": "quit"}))
signal.signal(signal.SIGTERM, lambda *_: q.put({"cmd": "quit"}))
note(f"start pid={os.getpid()} domain={os.environ.get('ROS_DOMAIN_ID')} local={os.environ.get('ROS_LOCALHOST_ONLY')}")
st = {"enabled": False, "epoch": None, "arm": None, "state": "free", "healthy": True, "healthy_detail": "", "lease": None, "unresolved": None}
ctl_pos = 0
n = 0
out({"event": "started", "guard": True, "pid": os.getpid()})


def checks():
    names = ["graph_fresh", "forbidden_nodes", "trajectory_publishers", "goal_clients", "foreign_goals", "controllers_active"]
    return [{"name": c, "ok": c not in bad_checks, "detail": "scripted" if c in bad_checks else "ok"} for c in names]


quitting = None
while True:
    try:
        c = q.get(timeout=0.1)
    except queue.Empty:
        c = None
    if ctl and os.path.exists(ctl):
        with open(ctl) as f:
            f.seek(ctl_pos)
            for line in f.read().splitlines():
                o = json.loads(line)
                if "emit" in o:
                    out(o["emit"])
                if "set" in o:
                    st.update(o["set"])
            ctl_pos = f.tell()
    if c is None:
        n += 1
        if n % 2 == 0:
            out({"event": "status", "guard": True, "domain": os.environ.get("ROS_DOMAIN_ID"), "t": time.time(), "pid": os.getpid(),
                 "hardware_ok": True, "hardware": [], "arms": {}, "checks": checks(), "denied": [], "reports": [], **st})
        for due, o in list(pending_enable):
            if time.time() >= due:
                pending_enable.remove((due, o))
                out(o)
        if quitting and time.time() >= quitting and not (stuck and st["state"] != "free"):
            note("exit")
            out({"event": "exit", "reason": "quit", "state": st["state"]})
            break
        continue
    note("cmd " + json.dumps(c))
    cmd = c.get("cmd")
    if cmd == "enable":
        bad = [x for x in checks() if not x["ok"]]
        if bad or st["unresolved"]:
            out({"event": "enable_result", "epoch": c["epoch"], "ok": False, "reason": "authority checks failed: " + str(bad), "checks": checks()})
        else:
            st.update(enabled=True, epoch=c["epoch"], arm=c["arm"])
            o = {"event": "enable_result", "epoch": c["epoch"], "ok": True, "checks": checks()}
            if slow_enable:
                pending_enable.append((time.time() + slow_enable, o))
            else:
                out(o)
    elif cmd == "disable":
        if st["enabled"]:
            out({"event": "disabled", "reason": c.get("reason")})
        st.update(enabled=False, epoch=None, arm=None)
    elif cmd == "stop":
        out({"event": "stop_result", "message": "no hub motion to stop" if st["state"] == "free" else "stopping", "state": st["state"]})
    elif cmd in ("quit", "eof"):
        quitting = time.time() + quit_delay
