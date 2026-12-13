"""Fake stack: runs until SIGINT (or ignores it with FAKE_STACK_STUBBORN=1)."""
import os
import signal
import sys
import time

if os.environ.get("FAKE_STACK_STUBBORN"):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
else:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
print("fake stack up", flush=True)
while True:
    time.sleep(0.1)
