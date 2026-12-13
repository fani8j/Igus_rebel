"""jobs.py with fake commands (tiny Python scripts): states, tail, cancel scope, one job per kind, shutdown, child env."""
import os
import signal
import subprocess
import sys
import time

import pytest

from vla_hub.jobs import CHILD_ENV, JobBusy, JobRegistry, ManagedProcess, ProcessRunner

PY = sys.executable


def py(code):
    return [PY, "-c", code]


def wait_state(reg, kind, states=("done", "failed", "cancelled"), timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        j = reg.get(kind)
        if j is not None and j.state in states:
            return j
        time.sleep(0.02)
    raise AssertionError(f"job {kind} still {reg.get(kind).state if reg.get(kind) else None}")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                   # a zombie (not reaped yet) counts as dead
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_dead(pid, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


SPAWNER = """
import subprocess, sys, time, os
c = subprocess.Popen(['sleep', '60'])
open(sys.argv[1], 'w').write(str(c.pid))
print('started', flush=True)
time.sleep(60)
"""


def spawner_cmd(pidfile):
    return [PY, "-c", SPAWNER, str(pidfile)]


@pytest.fixture
def reg():
    r = JobRegistry(kill_grace_s=0.5)
    yield r
    r.shutdown(1.0)


def test_child_env_is_forced(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "0")
    r = ProcessRunner(py("import os; print(os.environ['ROS_DOMAIN_ID'], os.environ['ROS_LOCALHOST_ONLY'])"),
                      env_overrides={"ROS_DOMAIN_ID": "7", "KEEP": "1"})
    assert r.run() == 0
    assert r.tail_lines() == ["143 1"] and CHILD_ENV == {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}


def test_done_failed_and_log_tail(reg):
    reg.start("quality_report", py("print('one'); print('two')"), label="L", params={"id": "x"})
    j = wait_state(reg, "quality_report")
    d = j.to_dict()
    assert d["state"] == "done" and d["returncode"] == 0 and d["tail"] == ["one", "two"] and d["params"] == {"id": "x"}
    assert d["started_epoch"] and d["ended_epoch"] >= d["started_epoch"] and d["duration_s"] is not None
    reg.start("quality_report", py("import sys; print('bad'); sys.exit(3)"))
    d = wait_state(reg, "quality_report").to_dict()
    assert d["state"] == "failed" and d["returncode"] == 3 and "3" in d["message"] and d["tail"] == ["bad"]
    reg.start("open_rerun", ["/nonexistent/binary"])
    d = wait_state(reg, "open_rerun").to_dict()
    assert d["state"] == "failed" and d["returncode"] == 127 and "cannot start" in d["tail"][0]


def test_idle_snapshot_and_unknown_kind(reg):
    snap = reg.snapshot()
    assert [s["kind"] for s in snap] == ["quality_report", "open_rerun", "model_import"] and all(s["state"] == "idle" for s in snap)
    with pytest.raises(ValueError):
        reg.start("shell", py("pass"))


def test_tail_is_bounded(reg):
    reg.start("quality_report", py("for i in range(500): print(i)"))
    d = wait_state(reg, "quality_report").to_dict()
    assert len(d["tail"]) <= 40 and d["tail"][-1] == "499"


def test_one_job_per_kind_but_kinds_are_independent(reg):
    reg.start("quality_report", py("import time; time.sleep(30)"))
    with pytest.raises(JobBusy):
        reg.start("quality_report", py("print(1)"))
    reg.start("open_rerun", py("print('other kind runs')"))
    assert wait_state(reg, "open_rerun").state == "done"
    assert reg.running("quality_report") and reg.any_running()
    assert reg.cancel("quality_report") is True
    wait_state(reg, "quality_report")
    reg.start("quality_report", py("print(2)"))                 # free again
    assert wait_state(reg, "quality_report").state == "done"


def test_cancel_signals_only_the_jobs_group(reg, tmp_path):
    bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)
    bystander_same_group = subprocess.Popen(["sleep", "60"])            # in OUR group (the test runner's)
    pidfile = tmp_path / "child.pid"
    try:
        reg.start("quality_report", spawner_cmd(pidfile))
        end = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < end:
            time.sleep(0.02)
        grand = int(pidfile.read_text())
        job = reg.get("quality_report")
        assert os.getpgid(job.runner.pid) == job.runner.pid != os.getpgid(0)        # own session / group
        assert reg.cancel("quality_report") is True
        j = wait_state(reg, "quality_report")
        assert j.state == "cancelled" and j.message == "cancelled"
        assert wait_dead(grand), "the job's grandchild must die with its group"
        assert pid_alive(bystander.pid) and pid_alive(bystander_same_group.pid)
        assert reg.cancel("quality_report") is False                    # nothing running any more
    finally:
        for p in (bystander, bystander_same_group):
            p.kill()
            p.wait()


def test_cancel_escalates_to_sigkill_for_a_term_ignoring_child(reg):
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    job = reg.start("quality_report", py(code))
    end = time.monotonic() + 5
    while "ready" not in job.runner.tail_lines() and time.monotonic() < end:
        time.sleep(0.02)
    reg.cancel("quality_report")
    j = wait_state(reg, "quality_report", timeout=8)
    assert j.state == "cancelled" and j.returncode == -signal.SIGKILL


def test_on_finish_hook_can_fail_or_rename(reg):
    reg.start("quality_report", py("print(1)"), on_finish=lambda job, rc: (True, "custom ok"))
    j = wait_state(reg, "quality_report")
    assert j.state == "done" and j.message == "custom ok"
    reg.start("quality_report", py("print(1)"), on_finish=lambda job, rc: (False, "no report"))
    j = wait_state(reg, "quality_report")
    assert j.state == "failed" and j.message == "no report"

    def boom(job, rc):
        raise RuntimeError("x")
    reg.start("quality_report", py("print(1)"), on_finish=boom)
    j = wait_state(reg, "quality_report")
    assert j.state == "failed" and "finishing step failed" in j.message


def test_shutdown_leaves_no_child_alive(tmp_path):
    reg = JobRegistry(kill_grace_s=0.5)
    pf1, pf2 = tmp_path / "a.pid", tmp_path / "b.pid"
    j1 = reg.start("quality_report", spawner_cmd(pf1))
    j2 = reg.start("open_rerun", spawner_cmd(pf2))
    end = time.monotonic() + 5
    while not (pf1.exists() and pf2.exists()) and time.monotonic() < end:
        time.sleep(0.02)
    pids = [j1.runner.pid, j2.runner.pid, int(pf1.read_text()), int(pf2.read_text())]
    t0 = time.monotonic()
    reg.shutdown(2.0)
    assert time.monotonic() - t0 < 4.0
    assert all(wait_dead(p, 2.0) for p in pids)
    with pytest.raises(RuntimeError):
        reg.start("quality_report", py("print(1)"))                   # closed: no new children after shutdown


def test_managed_process_start_stop(tmp_path):
    pf = tmp_path / "c.pid"
    m = ManagedProcess("viewer", kill_grace_s=0.5)
    r = m.start(spawner_cmd(pf))
    assert m.alive() and r.pgid == r.pid
    end = time.monotonic() + 5
    while not pf.exists() and time.monotonic() < end:
        time.sleep(0.02)
    grand, pid = int(pf.read_text()), r.pid
    with pytest.raises(RuntimeError):
        m.start(py("pass"))
    m.stop(2.0)
    assert not m.alive() and wait_dead(pid) and wait_dead(grand)
    m.stop(1.0)                                                       # idempotent
    m2 = ManagedProcess("never")
    m2.stop()
