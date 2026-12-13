#!/usr/bin/env python3
"""A few lines that behave like gr00t_real_infer.py towards its operator (TEST ONLY; knows nothing about robots or ROS).

Prints prompts without a newline, reads stdin lines (Enter / n / q), writes --snapshot images and a --log-dir file, traps SIGINT
(prints "Ctrl-C" and exits 130) or ignores it on request.  Environment switches (set by the test through the hub's base environment):
  FAKE_IGNORE_INT=1     ignore SIGINT            FAKE_IGNORE_TERM=1   ignore SIGTERM too
  FAKE_INT_DELAY=<s>    wait this long before exiting after SIGINT
  FAKE_MARK_DIR=<dir>   write <dir>/int_received when SIGINT arrives, <dir>/argv.json at start, <dir>/env.json at start
  FAKE_EXIT=<code>      print one line and exit with this code at once
  FAKE_NO_PROMPT=1      no key prompt (a script that only prints lines)
"""
import argparse
import json
import os
import signal
import struct
import sys
import threading
import time
import zlib
from pathlib import Path


def png(w, h, rgb):
    """A valid small PNG (a gradient with a coloured block) so that a page can show it."""
    rows = b"".join(b"\x00" + b"".join(bytes((min(255, 30 + x * 180 // w), min(255, 30 + y * 180 // h), 90)) if not (w // 3 < x < 2 * w // 3 and h // 3 < y < 2 * h // 3) else bytes(rgb) for x in range(w)) for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")

ap = argparse.ArgumentParser()
ap.add_argument("--snapshot")
ap.add_argument("--log-dir", default="real_infer_logs")
ap.add_argument("--execute", action="store_true")
ap.add_argument("--step", action="store_true")
ap.add_argument("--go-start", action="store_true")
ap.add_argument("--speed-scale", type=float, default=1.0)
args, _unknown = ap.parse_known_args()

mark = os.environ.get("FAKE_MARK_DIR")
if mark:
    Path(mark).mkdir(parents=True, exist_ok=True)
    Path(mark, "argv.json").write_text(json.dumps(sys.argv))
    Path(mark, "env.json").write_text(json.dumps({k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")}))
    Path(mark, "tty.json").write_text(json.dumps({"stdin": sys.stdin.isatty(), "stdout": sys.stdout.isatty(), "cwd": os.getcwd(), "pgid": os.getpgrp(), "sid": os.getsid(0)}))
code = os.environ.get("FAKE_EXIT")
if code is not None:
    print("fake script: exiting at once", flush=True)
    raise SystemExit(int(code))


def on_int(signum, frame):
    if mark:
        Path(mark, "int_received").write_text(str(time.time()))
    print("\nCtrl-C", flush=True)
    time.sleep(float(os.environ.get("FAKE_INT_DELAY", "0")))
    print("trajectory cancelled", flush=True)
    os._exit(130)


if os.environ.get("FAKE_IGNORE_INT") == "1":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
else:
    signal.signal(signal.SIGINT, on_int)
if os.environ.get("FAKE_IGNORE_TERM") == "1":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

print(f"[fake_infer] {'EXECUTE' if args.execute else 'DRY RUN (arm will not move)'} speed {args.speed_scale}", flush=True)
Path(args.log_dir).mkdir(parents=True, exist_ok=True)
Path(args.log_dir, "real_infer_fake.jsonl").write_text('{"args": {}}\n')
if args.snapshot:
    Path(args.snapshot).mkdir(parents=True, exist_ok=True)
    for n, rgb in (("head.png", (230, 120, 40)), ("wrist_right.png", (60, 160, 230))):
        Path(args.snapshot, n).write_bytes(png(320, 180, rgb))
    print(f"  images saved to {args.snapshot}/ (head.png, wrist_right.png)", flush=True)

lines = []
cv = threading.Condition()


def reader():
    for line in sys.stdin:
        with cv:
            lines.append(line.strip().lower())
            cv.notify_all()


threading.Thread(target=reader, daemon=True).start()


def wait_key(prompt):
    print(prompt, end="", flush=True)
    with cv:
        while not lines:
            cv.wait(0.1)
        return lines.pop(0)


if os.environ.get("FAKE_NO_PROMPT") != "1":
    k = wait_key("  Press Enter to continue (q = stop): ")
    print(f"\n  key {k!r}", flush=True)
    if k == "q":
        raise SystemExit(0)
n = 0
while True:
    n += 1
    print(f"#{n:04d} tick", flush=True)
    with cv:
        cv.wait(0.4)
        if lines:
            k = lines.pop(0)
            if k == "q":
                print("stopping on q", flush=True)
                raise SystemExit(0)
            if k == "n":
                print("next flap", flush=True)
            elif os.environ.get("FAKE_NO_PROMPT") != "1" and args.step:
                print("chunk executed", flush=True)
