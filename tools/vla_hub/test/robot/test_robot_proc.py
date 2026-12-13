"""GroupProcess: the group leader is not reaped while group cleanup may be needed (G9); the PGID is never signalled after the reap."""
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from vla_hub.robot.proc import GroupProcess


def wait_for(pred, timeout=8.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError(f"timeout waiting for {what}")


def state_of(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def test_the_leader_stays_an_unreaped_zombie_while_a_descendant_lives_g9():
    p = GroupProcess(["sh", "-c", "sleep 30 & echo $! ; exit 0"], dict(os.environ))
    p.start()
    child = None
    wait_for(lambda: p.tail and p.tail[0].isdigit(), what="descendant pid")
    child = int(p.tail[0])
    wait_for(lambda: not p.alive(), what="leader exit observed")
    assert state_of(p.pid) == "Z"                                    # exited but NOT reaped: the zombie keeps the PGID reserved
    assert p.returncode == 0 and p.pgid == p.pid and p.group_alive() and p.anything_alive()
    assert state_of(p.pid) == "Z"                                    # observing / polling never reaps
    assert p.signal_group(signal.SIGTERM) is True                    # signalling is allowed: we still hold the unreaped leader
    wait_for(lambda: state_of(child) in (None, "Z"), what="descendant dead")
    wait_for(lambda: not p.anything_alive(), what="group empty -> reaped")
    assert state_of(p.pid) is None and p.pgid is None                # reaped exactly now; the PGID is forgotten


def test_after_the_reap_the_pgid_is_never_signalled_again_g9(monkeypatch):
    p = GroupProcess([sys.executable, "-c", "pass"], dict(os.environ))
    p.start()
    wait_for(lambda: not p.anything_alive(), what="exit + reap")
    assert p.pgid is None
    calls = []
    monkeypatch.setattr(os, "killpg", lambda *a: calls.append(a))
    assert p.signal_group(signal.SIGKILL) is False and p.shutdown(0.1, 0.1) is True and calls == []
    # even if the old number is put back (as if it were reused by an unrelated group), a reaped GroupProcess refuses
    p.pgid = os.getpgid(0)
    assert p.signal_group(signal.SIGKILL) is False and calls == []


def test_returncodes_are_read_without_reaping_g9():
    p = GroupProcess([sys.executable, "-c", "import sys; sys.exit(3)"], dict(os.environ))
    p.start()
    wait_for(lambda: p.returncode is not None, what="rc")
    assert p.returncode == 3 and state_of(p.pid) == "Z"
    q = GroupProcess([sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ))
    q.start()
    assert q.alive() and q.returncode is None
    os.kill(q.pid, signal.SIGKILL)
    wait_for(lambda: q.returncode is not None, what="rc")
    assert q.returncode == -signal.SIGKILL
    assert p.shutdown(0.1, 0.1) and q.shutdown(0.1, 0.1) and state_of(p.pid) is None and state_of(q.pid) is None


def test_shutdown_ends_a_group_with_descendants_and_reaps_the_leader_g9():
    p = GroupProcess(["sh", "-c", "sleep 60 & sleep 60 & wait"], dict(os.environ))
    p.start()
    time.sleep(0.3)
    assert p.group_alive()
    assert p.shutdown(int_grace=1.0, term_grace=1.0) is True
    assert state_of(p.pid) is None and p.pgid is None


# ------------------------------------------------------------------------------------------------ round 4
def test_reaping_cannot_run_between_the_check_and_the_killpg_g9_round4(monkeypatch):
    """A concurrent reap() must wait while signal_group() is between "the leader is unreaped" and killpg (the kernel may reuse the PGID
    only after the reap)."""
    import threading
    from vla_hub.robot import proc as P
    p = GroupProcess(["sh", "-c", "sleep 30 & echo $! ; exit 0"], dict(os.environ))
    p.start()
    wait_for(lambda: p.tail and p.tail[0].isdigit(), what="descendant pid")
    child = int(p.tail[0])
    wait_for(lambda: not p.alive(), what="leader exit observed")                 # leader = unreaped zombie, a descendant lives
    seen = {}
    real_killpg = os.killpg

    def killpg(pgid, sig):
        t = threading.Thread(target=p.reap, daemon=True)                           # another thread tries to reap at exactly this moment
        t.start()
        t.join(0.4)
        seen["reaper_blocked"] = t.is_alive()
        seen["reaped_during_killpg"] = p._reaped
        seen["thread"] = t
        return real_killpg(pgid, sig)

    monkeypatch.setattr(P.os, "killpg", killpg)
    try:
        assert p.signal_group(signal.SIGTERM) is True
        assert seen["reaper_blocked"] is True and seen["reaped_during_killpg"] is False
        seen["thread"].join(5.0)                                                    # once the signal is out the reap may go on
        assert not seen["thread"].is_alive()
    finally:
        monkeypatch.undo()
        try:
            os.kill(child, signal.SIGKILL)
        except OSError:
            pass
        p.shutdown(int_grace=0.5, term_grace=0.5)


def test_a_child_that_never_reads_its_stdin_cannot_block_send_d3_round4():
    """send() queues for a writer thread: a full pipe neither blocks the caller nor grows without bound (False once the queue is full)."""
    import threading
    p = GroupProcess([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), stdin=True)
    p.start()
    results = []

    def spam():
        for i in range(60):
            results.append(p.send({"cmd": "x", "i": i, "pad": "a" * 80000}))       # each line alone is bigger than a pipe buffer

    t = threading.Thread(target=spam, daemon=True)
    t.start()
    t.join(5.0)
    try:
        assert not t.is_alive(), "send() blocked on a full pipe"
        assert results[0] is True and results[-1] is False and len(results) == 60  # refused (not blocked) once too many commands wait
        assert results.count(True) <= 40
    finally:
        p.shutdown(int_grace=0.5, term_grace=0.5)


def test_send_still_reaches_a_child_that_reads_d3_round4():
    p = GroupProcess([sys.executable, "-u", "-c", "import sys\nfor l in sys.stdin:\n    print('got', l.strip(), flush=True)"], dict(os.environ), stdin=True)
    p.start()
    try:
        assert p.send({"cmd": "a"}) and p.send({"cmd": "b"})
        wait_for(lambda: any('"cmd": "b"' in l or '"cmd":"b"' in l for l in p.tail), what="both commands delivered in order")
        assert [l for l in p.tail if l.startswith("got")][:2][0].find('"a"') > 0
    finally:
        p.shutdown(int_grace=1.0, term_grace=1.0)
    assert p.send({"cmd": "late"}) is False                                          # gone: not reachable


def test_close_stdin_never_blocks_behind_a_stuck_writer_round5():
    """1.5: the final stdin.close() can block behind a writer thread stuck in a full pipe: close_stdin() must return at once."""
    import threading
    p = GroupProcess([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), stdin=True)
    p.start()
    try:
        for i in range(10):
            p.send({"cmd": "x", "i": i, "pad": "a" * 200000})             # the writer thread is now stuck in write(): the child never reads
        time.sleep(0.5)
        done = threading.Event()
        t0 = time.monotonic()
        threading.Thread(target=lambda: (p.close_stdin(), done.set()), daemon=True).start()
        assert done.wait(1.0), "close_stdin() blocked the caller"
        assert time.monotonic() - t0 < 0.5
        assert p.send({"cmd": "late"}) is False
    finally:
        p.shutdown(int_grace=0.5, term_grace=0.5)


def test_close_stdin_still_gives_the_child_eof_round5():
    p = GroupProcess([sys.executable, "-u", "-c", "import sys\nsys.stdin.read()\nprint('eof', flush=True)"], dict(os.environ), stdin=True)
    p.start()
    try:
        p.close_stdin()
        wait_for(lambda: "eof" in p.tail, 5.0, "the child sees EOF")
    finally:
        p.shutdown(int_grace=1.0, term_grace=1.0)
