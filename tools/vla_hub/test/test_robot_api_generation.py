"""G1 at the API level: the control check and the commit are ONE logical step (control generation validated inside the manager's critical
section).  Real RobotManager with the fake job / guard scripts (no ROS), real RobotApi + ControlLock."""
import json
import sys
import time
from pathlib import Path

import pytest

from vla_hub.robot import manager as M
from vla_hub.robot_api import ControlLock, RobotApi

sys.path.insert(0, str(Path(__file__).resolve().parent / "robot"))
from support import simreal_config  # noqa: E402

FAKES = Path(__file__).resolve().parent / "robot" / "fakes"
PA, PB = "page-a-000000000000000000", "page-b-000000000000000000"


class Cat:
    def list_datasets(self):
        return [{"id": "ds", "path": "/x/ds", "episodes": 3}]

    def list_runs(self):
        return []

    def refresh(self):
        pass


def wait_for(pred, timeout=10.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError(what)


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    monkeypatch.setenv("FAKE_JOB_LOG", str(tmp_path / "job.log"))
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")], stop_term_after_s=0.6, stop_kill_after_s=1.2)
    a = RobotApi(Cat(), m, ros_check=lambda: (True, None), control=ControlLock(grace_s=60.0))
    a._tmp = tmp_path
    a.control.touch(PA)
    yield a
    m.shutdown(job_grace=1.0)


def act(api, page, **body):
    return api.dispatch(body, page)


SPEC = {"dataset_id": "ds", "episode": 0, "target": "simreal", "arm": "arm_left", "signal": "state", "speed": 0.5}


def test_the_generation_bumps_on_every_change_of_the_controlling_page_inside_the_lock_g1(api):
    g0 = api.control.generation_now()
    assert api.control.controller_generation(PA) == g0 and api.control.controller_generation(PB) is None
    api.control.take(PB, force=True)
    g1 = api.control.generation_now()
    assert g1 > g0 and api.control.controller_generation(PA) is None and api.control.controller_generation(PB) == g1
    api.control.release(PB)
    assert api.control.generation_now() > g1
    assert api.manager.control_generation_source() == api.control.generation_now()


def test_page_a_confirm_that_passed_the_check_is_refused_when_page_b_takes_control_before_the_commit_g1(api):
    code, r = act(api, PA, action="enable_real", target="simreal", arm="arm_left")
    for _ in range(30):                                                               # a freshly started guard may need a moment
        code, r = act(api, PA, action="enable_real", target="simreal", arm="arm_left")
        if code == 200:
            break
        time.sleep(0.3)
    assert code == 200, r
    epoch = r["epoch"]
    code, r = act(api, PA, action="start", spec=SPEC, epoch=epoch)
    assert code == 200, r
    aw = wait_for(lambda: api.manager.job()["awaiting"], what="await")
    # page B takes control exactly between A's check (generation read) and the manager's commit: deterministic via the commit hook
    api.manager._commit_hook = lambda: api.control.take(PB, force=True)
    code, r = act(api, PA, action="confirm", step=aw["step"], nonce=aw["nonce"], epoch=epoch)
    api.manager._commit_hook = None
    assert code == 409 and "controlling page changed" in r["message"], (code, r)
    assert not any(l.startswith("cmd") and "confirm" in l for l in (api._tmp / "job.log").read_text().splitlines())   # nothing reached the job
    wait_for(lambda: api.manager.job()["state"] == "finished", what="B's take-over stopped the job")
    assert api.manager.status("simreal")["real"]["enabled"] is False
    # and page A is read-only from now on
    code, r = act(api, PA, action="confirm", step="confirm", nonce="x", epoch=epoch)
    assert code == 403


def test_control_mutation_cannot_interleave_after_generation_check_g1(api):
    import threading
    result = []
    def contender():
        acquired = api.control._lock.acquire(blocking=False)
        result.append(acquired)
        if acquired:
            api.control._lock.release()
    with api.manager._lock:
        before = api.control.generation_now()
        t = threading.Thread(target=contender)
        t.start()
        t.join(2)
        assert not t.is_alive() and result == [False]
        assert api.control.generation_now() == before
    api.control.take(PB, force=True)
    assert api.control.generation_now() > before
