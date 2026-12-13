"""Fake replay_job speaking the same JSON protocol (no ROS).  Behaviour from env FAKE_MODE:
normal | slow_start | crash | stubborn | plan_refuse"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
mode = os.environ.get("FAKE_MODE", "normal")
out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
plan_only = "--plan-only" in argv


_seq = [0]


def emit(event, **kw):
    _seq[0] += 1                                   # like the real job (replay_job.Proto): every protocol line carries a sequence number
    print(json.dumps({"event": event, "seq": _seq[0], **kw}), flush=True)


def note(s):
    p = os.environ.get("FAKE_JOB_LOG")
    if p:
        with open(p, "a") as f:
            f.write(s + "\n")


note(f"start pid={os.getpid()} pgid={os.getpgid(0)} env_domain={os.environ.get('ROS_DOMAIN_ID')} local={os.environ.get('ROS_LOCALHOST_ONLY')} argv={argv}")
plan = {"duration_s": 5.0, "peak_vel": 0.2, "env_domain": os.environ.get("ROS_DOMAIN_ID"), "env_local": os.environ.get("ROS_LOCALHOST_ONLY")}

if plan_only:
    if mode == "plan_refuse":
        emit("result", status="refused", reason="peak velocity too high; --speed 0.8 would pass", exit_code=2, suggested_speed=0.8)
        sys.exit(2)
    emit("plan", **plan)
    emit("result", status="completed", reason="plan only", exit_code=0)
    sys.exit(0)

if mode == "stubborn":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    subprocess.Popen([sys.executable, "-c", "import signal,time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nwhile True: time.sleep(1)"])


def stopped(*_):
    note("got SIGINT/SIGTERM")
    emit("result", status="stopped", reason="signal", exit_code=130, run_dir=str(out))
    sys.exit(130)


if mode != "stubborn":
    signal.signal(signal.SIGINT, stopped)
    signal.signal(signal.SIGTERM, stopped)

out.mkdir(parents=True)
(out / "log.txt").write_text("fake job log line 1\nfake job log line 2\n")
if mode == "slow_start":
    time.sleep(float(os.environ.get("FAKE_SLOW", "1.5")))
emit("plan", **plan)
if mode == "crash":
    print("Traceback (most recent call last): boom", file=sys.stderr, flush=True)
    sys.exit(3)


def wait_confirm(step):
    nonce = "n-" + step + "-" + str(int(time.time() * 1000) % 100000)
    emit("await", step=step, nonce=nonce)
    while True:
        line = sys.stdin.readline()
        if not line:
            note("stdin EOF")
            emit("result", status="stopped", reason="stdin closed", exit_code=130, run_dir=str(out))
            sys.exit(130)
        o = json.loads(line)
        note("cmd " + line.strip())
        if o.get("cmd") == "abort":
            emit("result", status="stopped", reason="aborted", exit_code=130, run_dir=str(out))
            sys.exit(130)
        if o.get("cmd") == "confirm" and o.get("step") == step and o.get("nonce") == nonce:
            return


def run_phase(phase, secs):
    note("moving " + phase)
    t0 = time.time()
    while time.time() - t0 < secs:
        emit("progress", phase=phase, t=time.time() - t0, total=secs, track_err_deg=0.1, q=[0.0] * 6)
        time.sleep(0.1)


wait_confirm("confirm")
wait_confirm("approach")
run_phase("approach", float(os.environ.get("FAKE_APPROACH_S", "0.6")))
wait_confirm("replay")
run_phase("replay", float(os.environ.get("FAKE_REPLAY_S", "0.6")))
emit("result", status="completed", reason="ok", exit_code=0, run_dir=str(out))
