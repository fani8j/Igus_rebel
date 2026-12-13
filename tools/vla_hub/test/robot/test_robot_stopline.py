"""Stop line (2026-11-20): the stop response names the run it stopped, the jobs summary carries cancel_confirmed (read-only fields)."""
import threading

from vla_hub.robot import manager as M
from vla_hub.robot_api import RobotApi

from test_robot_manager_real import SPEC, mgr      # noqa: F401  (fixture used by name)


class _NoProc:
    pgid = None

    def signal_group(self, sig):
        return False


def _job(mgr, state, name="20261120_x"):
    js = M._Job(SPEC, [], mgr.store / name, {}, mgr._target("simreal"))
    js.proc = _NoProc()
    js.state = state
    return js


def test_stop_names_the_running_job_and_its_real_flag(mgr):
    mgr._job = _job(mgr, "replaying")
    r = mgr.stop()
    mgr._job = None                                   # the fake process has no shutdown()
    assert r["stopped_run_id"] == "20261120_x" and r["stopped_real"] is True


def test_stop_names_nothing_when_idle_or_finished(mgr):
    r = mgr.stop()
    assert r["stopped_run_id"] is None and r["stopped_real"] is None
    mgr._job = _job(mgr, "finished")
    r = mgr.stop()
    mgr._job = None
    assert r["stopped_run_id"] is None and r["stopped_real"] is None


def test_the_api_stop_adds_the_script_run_id_before_signalling():
    order = []

    class Script:
        def active(self):
            return True

        def active_info(self):
            order.append("info")
            return {"run_id": "S1", "real": True}

        def stop(self, why):
            order.append("stop")
            return {"signalled": True}

    class Mgr:
        _lock = threading.RLock()

        def stop(self):
            return {"ok": True, "job_signalled": False, "agent_targets": []}

    api = RobotApi(None, Mgr(), ros_check=lambda: (True, None))
    api.script = Script()
    r = api.stop()
    assert order == ["info", "stop"] and r["script_run_id"] == "S1" and r["script_real"] is True and r["job_signalled"] is True


def test_the_summary_has_cancel_confirmed_from_the_result():
    class Mgr:
        _lock = threading.RLock()

        def job(self):
            return {"state": "finished", "run_dir": "/x/r1", "result": {"standstill_verified": True, "cancel_confirmed": False}}

        def targets(self):
            return []

    class Cat:
        def refresh(self):
            pass

    api = RobotApi(Cat(), Mgr(), ros_check=lambda: (True, None))
    j = api.summary()["job"]
    assert j["cancel_confirmed"] is False and j["standstill_verified"] is True and j["run_id"] == "r1"
