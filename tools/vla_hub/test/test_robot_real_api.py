"""Phase 4, HTTP/API side: server-issued page ids, control changes, the controlling-page watchdog, the real-target actions (enable /
disable, epoch), per-target speed limits and what the status document passes through.  Fake managers only (no ROS, no processes)."""
import asyncio

import pytest

pytest.importorskip("tornado")
from tornado.testing import gen_test  # noqa: E402

from test_http_robot import A, B, Base, FakeManager  # noqa: E402
from vla_hub.robot import manager as M  # noqa: E402
from vla_hub.robot_api import REAL_PAGE_SILENCE_S, ControlLock, PageRegistry, RobotApi  # noqa: E402


class RealFake(FakeManager):
    """FakeManager with the phase-4 contract: real target with kind / limits, epoch on start / confirm, enable / disable,
    control_changed, and a `real` block in the status of the real target."""

    def __init__(self):
        super().__init__()
        self.real_block = {"enabled": False, "epoch": None, "arm": None, "expires_in_s": None, "disabled_reason": "never enabled",
                           "checks": [{"name": "hardware", "ok": True, "detail": "Igus/Rebel"}, {"name": "guard", "ok": False, "detail": "not running"}],
                           "guard": {"running": False, "healthy": False, "detail": "not running", "lease": None, "unresolved": None}}
        self.enable_refuse = None

    def targets(self):
        t = super().targets()
        t[0].update(kind="mock", real_ready=False, physical_arms={}, speed_default=1.0, speed_max=1.0, requirements=[])
        t[1].update(kind="real", allow_motion=True, real_ready=True, physical_arms={"arm_left": "left", "arm_right": "right"},
                    speed_default=0.2, speed_max=0.3, requirements=["the guard is running"])
        return t

    def status(self, name):
        st = super().status(name)
        if name == "real":
            st = {"target": "real", "available": True, "agent_running": True, "agent": {"hardware": [], "hardware_ok": False, "arms": {}},
                  "stack": {"state": "none"}, "job": self.job_state, "real": self.real_block}
        return st

    def start(self, spec, epoch=None):
        self.calls.append(("start", spec, epoch))
        return {"run_dir": "/x/run", "pid": 1}

    def confirm(self, step, nonce, epoch=None):
        self.calls.append(("confirm", step, nonce, epoch))
        return self.confirm_result

    def enable_real(self, target, arm):
        self.calls.append(("enable_real", target, arm))
        if self.enable_refuse:
            raise M.ManagerRefused(self.enable_refuse, {"checks": [{"name": "guard", "ok": False, "detail": "not running"}]})
        return {"epoch": 7, "expires_in_s": 600.0}

    def disable_real(self, reason):
        self.calls.append(("disable_real", reason))
        return {"ok": True}

    def control_changed(self, reason):
        self.calls.append(("control_changed", reason))
        return {}


class RealBase(Base):
    def make_manager(self, cat):
        self.fake = RealFake()
        return self.fake

    def calls(self, name):
        return [c for c in self.fake.calls if c[0] == name]


# ------------------------------------------------------------------------------------------------ page identity
class TestPageIds:
    def test_registry_issues_distinct_128_bit_ids_and_forgets_the_oldest(self):
        r = PageRegistry(keep=3)
        ids = [r.issue() for _ in range(4)]
        assert len(set(ids)) == 4 and all(len(i) >= 22 for i in ids)
        assert not r.known(ids[0]) and all(r.known(i) for i in ids[1:])
        assert not r.known(None) and not r.known("page-a") and not r.known(5)


class TestPageIdsHttp(RealBase):
    def test_endpoint_needs_token_host_and_origin(self):
        assert self.fetch("/api/robot/page", method="POST", body="{}").code == 401
        assert self.fetch("/api/robot/page", method="POST", body="{}", headers=self.hdr(None, Origin="http://evil.example")).code == 403
        assert self.fetch("/api/robot/page", method="POST", body="{}", headers=self.hdr(None, Host="evil.example")).code == 403
        assert self.fetch("/api/robot/page", method="GET", headers=self.hdr(None)).code in (404, 405)

    def test_issues_a_fresh_random_id_per_call(self):
        ids = {self.j(self.fetch("/api/robot/page", method="POST", body="{}", headers=self.hdr(None)))["page_id"] for _ in range(3)}
        assert len(ids) == 3 and all(len(i) >= 22 for i in ids)

    def test_an_id_the_server_did_not_issue_is_no_page_id(self):
        d = self.j(self.fetch("/api/robot", headers=self.hdr("raw:forged-page-id-123")))
        assert d["control"]["is_controller"] is False and d["control"]["holder_idle_s"] is None          # it did not even claim control
        r = self.act({"action": "take_control"}, "raw:forged-page-id-123")
        assert r.code == 400
        assert self.act({"action": "plan", "spec": self.ds_spec()}, "raw:forged-page-id-123").code == 403
        assert self.act({"action": "take_control"}, A).code == 200                                          # an issued one works

    def test_duplicated_tab_has_its_own_id_and_only_one_page_controls(self):
        assert self.status(A).code == 200                    # tab 1
        tab2 = self.j(self.fetch("/api/robot/page", method="POST", body="{}", headers=self.hdr(None)))["page_id"]       # the duplicate
        d = self.j(self.fetch("/api/robot", headers=self.hdr("raw:" + tab2)))
        assert d["control"]["is_controller"] is False and d["control"]["other_active"] is True
        assert self.act({"action": "plan", "spec": self.ds_spec()}, "raw:" + tab2).code == 403
        assert self.act({"action": "plan", "spec": self.ds_spec()}, A).code == 200
        assert self.calls("control_changed") == []             # nothing changed hands

    def test_take_release_each_call_control_changed_once(self):
        assert self.status(A).code == 200
        assert self.act({"action": "take_control", "force": True}, B).code == 200
        assert len(self.calls("control_changed")) == 1
        assert self.act({"action": "take_control", "force": True}, B).code == 200           # already the holder: no change
        assert len(self.calls("control_changed")) == 1
        assert self.act({"action": "release_control"}, A).code == 200                        # A is not the holder: nothing
        assert len(self.calls("control_changed")) == 1
        assert self.act({"action": "release_control"}, B).code == 200
        assert len(self.calls("control_changed")) == 2


# ------------------------------------------------------------------------------------------------ control changes and watchdog (injected clock)
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_api(manager=None):
    clk = Clock()
    m = manager or RealFake()
    return RobotApi(None, m, ros_check=lambda: (True, None), clock=clk), m, clk


class TestControlChanges:
    def test_exactly_one_call_per_change(self):
        api, m, clk = make_api()
        c = api.control
        c.touch("a")                                         # nobody before: a claim is no change
        assert m.calls == []
        c.take("b", True)                                    # take-over
        assert [x[0] for x in m.calls] == ["control_changed"]
        c.touch("b"); c.touch("a"); c.take("b", False)
        assert len(m.calls) == 1
        c.release("b")
        assert len(m.calls) == 2
        c.touch("a")                                         # claims the free page: no call
        assert len(m.calls) == 2
        clk.t += 11                                          # holder silent for more than the grace time
        c.check_inactive(); c.check_inactive(); api.watchdog_tick()
        assert len(m.calls) == 3 and "stopped answering" in m.calls[-1][1]
        c.touch("c")                                         # claims after the loss was reported: no second call
        assert len(m.calls) == 3

    def test_a_loss_noticed_by_the_next_touch_is_reported_once(self):
        api, m, clk = make_api()
        api.control.touch("a")
        clk.t += 30
        api.control.touch("b")
        api.watchdog_tick()
        assert len(m.calls) == 1

    def test_today_s_manager_has_no_control_changed(self):
        fake = FakeManager()
        api, _, clk = make_api(fake)
        api.control.touch("a")
        api.control.take("b", True)
        api.control.release("b")
        clk.t += 99
        assert api.watchdog_tick() is False


def real_job(**kw):
    j = {"state": "replaying", "target": "real", "arm": "arm_left", "real": True, "run_dir": "/x/runs/1"}
    j.update(kw)
    return j


class TestWatchdog:
    def test_fires_once_after_the_silence_limit_stop_then_control_changed(self):
        api, m, clk = make_api()
        api.control.touch("a")
        m.job_state = real_job()
        clk.t += REAL_PAGE_SILENCE_S - 0.1
        assert api.watchdog_tick() is False and m.calls == []
        clk.t += 0.2
        assert api.watchdog_tick() is True
        assert [c[0] for c in m.calls] == ["stop", "control_changed"] and "5 s" in m.calls[1][1]
        clk.t += 1
        assert api.watchdog_tick() is False and len(m.calls) == 2           # once per job
        m.job_state = {"state": "finished", "target": "real", "real": True, "run_dir": "/x/runs/1"}
        assert api.watchdog_tick() is False
        m.job_state = real_job(run_dir="/x/runs/2")                        # a new job is watched again
        api.control.touch("a")
        clk.t += 6
        assert api.watchdog_tick() is True

    def test_a_polling_page_keeps_the_job_alive(self):
        api, m, clk = make_api()
        m.job_state = real_job()
        for _ in range(40):
            api.control.touch("a")
            clk.t += 1.0
            assert api.watchdog_tick() is False
        assert not [c for c in m.calls if c[0] == "stop"]

    def test_not_for_mock_not_for_idle_not_for_a_finished_job(self):
        api, m, clk = make_api()
        api.control.touch("a")
        clk.t += 8
        for job in ({"state": "replaying", "target": "mock", "real": False}, {"state": "replaying", "target": "mock"}, {"state": "idle"},
                    {"state": "finished", "target": "real", "real": True}, {"state": "planning", "target": "mock"}):
            m.job_state = job
            assert api.watchdog_tick() is False, job
        assert [c for c in m.calls if c[0] == "stop"] == []

    def test_real_is_also_derived_from_the_target_kind(self):
        api, m, clk = make_api()
        api.control.touch("a")
        clk.t += 8
        m.job_state = {"state": "approaching", "target": "real", "run_dir": "/x/r"}            # no "real" flag in the job
        assert api.watchdog_tick() is True

    def test_nobody_controls_a_real_job(self):
        api, m, clk = make_api()
        m.job_state = real_job(state="awaiting_confirm")
        assert api.watchdog_tick() is True and [c[0] for c in m.calls] == ["stop", "control_changed"]

    def test_status_poll_by_the_holder_is_what_counts(self):
        api, m, clk = make_api()
        api.control.touch("a")
        m.job_state = real_job()
        clk.t += 4
        api.control.touch("b")                    # another page polling does not keep the job alive
        clk.t += 2
        assert api.watchdog_tick() is True

    def test_a_failing_manager_does_not_break_the_tick(self):
        api, m, clk = make_api()
        m.job_state = real_job()
        m.stop = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        assert api.watchdog_tick() is True and m.calls[-1][0] == "control_changed"


# ------------------------------------------------------------------------------------------------ real-target actions
class TestEnableDisable(RealBase):
    def test_enable_needs_the_controlling_page(self):
        assert self.status(A).code == 200
        r = self.act({"action": "enable_real", "target": "real", "arm": "arm_left"}, B)
        assert r.code == 403 and "read-only" in self.j(r)["message"]
        assert self.act({"action": "enable_real", "target": "real", "arm": "arm_left"}, None).code == 403
        assert self.calls("enable_real") == []
        r = self.act({"action": "enable_real", "target": "real", "arm": "arm_left"}, A)
        assert r.code == 200 and self.j(r)["epoch"] == 7 and self.j(r)["expires_in_s"] == 600.0
        assert self.calls("enable_real") == [("enable_real", "real", "arm_left")]

    def test_enable_validation_and_whitelist(self):
        self.control()
        for body, code in (({"action": "enable_real", "target": "mock", "arm": "arm_left"}, 400), ({"action": "enable_real", "target": "nope", "arm": "arm_left"}, 404),
                           ({"action": "enable_real", "target": "real", "arm": "arm_x"}, 400), ({"action": "enable_real", "target": 5, "arm": "arm_left"}, 400),
                           ({"action": "enable_real", "target": "real"}, 400), ({"action": "enable_real", "target": "real", "arm": "arm_left", "epoch": 1}, 400),
                           ({"action": "enable_real", "target": "real", "arm": "arm_left", "ttl": 99999}, 400),
                           ({"action": "disable_real", "reason": "x"}, 400)):
            assert self.act(body).code == code, body
        assert self.calls("enable_real") == [] and self.calls("disable_real") == []

    def test_a_manager_refusal_carries_the_checks(self):
        self.control()
        self.fake.enable_refuse = "the guard is not running"
        r = self.act({"action": "enable_real", "target": "real", "arm": "arm_left"})
        d = self.j(r)
        assert r.code == 409 and d["message"] == "the guard is not running" and d["checks"][0]["name"] == "guard" and d["refused"] is True

    def test_disable_works_from_any_page_with_a_token(self):
        assert self.status(A).code == 200
        for page in (A, B, None):
            r = self.act({"action": "disable_real"}, page)
            assert r.code == 200 and self.j(r)["ok"] is True
        assert len(self.calls("disable_real")) == 3 and isinstance(self.calls("disable_real")[0][1], str)
        assert self.fetch("/api/robot/action", method="POST", body='{"action":"disable_real"}', headers={"X-Token": "wrong"}).code == 401

    def test_old_manager_has_no_real_actions(self):
        class Old(FakeManager):
            pass
        old = Old()
        api = RobotApi(None, old, ros_check=lambda: (True, None))
        api.control.touch("p1")
        code, body = api.dispatch({"action": "enable_real", "target": "real", "arm": "arm_left"}, "p1")
        assert code == 400                                             # the old real target has no kind
        code, body = api.dispatch({"action": "disable_real"}, "p1")
        assert code == 200 and body["ok"] is True


class TestEpoch(RealBase):
    def real_spec(self, **kw):
        return self.ds_spec(target="real", speed=0.2, **kw)

    def test_start_requires_the_epoch_for_the_real_target_and_forwards_it(self):
        self.control()
        r = self.act({"action": "start", "spec": self.real_spec()})
        assert r.code == 400 and "epoch" in self.j(r)["message"]
        for bad in ("7", 7.5, True, [1]):
            assert self.act({"action": "start", "spec": self.real_spec(), "epoch": bad}).code == 400, bad
        assert self.calls("start") == []
        r = self.act({"action": "start", "spec": self.real_spec(), "epoch": 7})
        assert r.code == 200
        c = self.calls("start")[-1]
        assert c[2] == 7 and c[1]["target"] == "real" and c[1]["speed"] == 0.2

    def test_start_forbids_the_epoch_for_the_mock_target(self):
        self.control()
        r = self.act({"action": "start", "spec": self.ds_spec(), "epoch": 7})
        assert r.code == 400 and "only for the real robot" in self.j(r)["message"]
        assert self.act({"action": "start", "spec": self.ds_spec()}).code == 200
        assert self.calls("start")[-1][2] is None

    def test_confirm_epoch_follows_the_job_target(self):
        self.control()
        self.fake.job_state = real_job(state="awaiting_confirm")
        body = {"action": "confirm", "step": "confirm", "nonce": "n1"}
        assert self.act(body).code == 400
        assert self.calls("confirm") == []
        assert self.act({**body, "epoch": "7"}).code == 400
        assert self.act({**body, "epoch": 7}).code == 200
        assert self.calls("confirm") == [("confirm", "confirm", "n1", 7)]
        self.fake.job_state = {"state": "awaiting_confirm", "target": "mock", "real": False}
        r = self.act({**body, "epoch": 7})
        assert r.code == 400 and "only for the real robot" in self.j(r)["message"]
        assert self.act(body).code == 200 and self.fake.calls[-1] == ("confirm", "confirm", "n1", None)           # mock: no epoch is passed on
        assert self.fake.calls[-1][3] is None

    def test_confirm_stays_controller_only(self):
        self.control()
        self.fake.job_state = real_job(state="awaiting_confirm")
        r = self.act({"action": "confirm", "step": "confirm", "nonce": "n1", "epoch": 7}, B)
        assert r.code == 403 and self.calls("confirm") == []


class TestSpeedLimits(RealBase):
    def test_real_target_limits_and_default(self):
        self.control()
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real", speed=0.31)}).code == 400
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real", speed=1.0)}).code == 400
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real", speed=0.3)}).code == 200
        spec = {k: v for k, v in self.ds_spec(target="real").items() if k != "speed"}
        assert self.act({"action": "plan", "spec": spec}).code == 200
        assert self.calls("plan")[-1][1]["speed"] == 0.2                                  # the target's default
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real", speed=0.04)}).code == 400

    def test_mock_keeps_one_and_the_old_default(self):
        self.control()
        assert self.act({"action": "plan", "spec": self.ds_spec(speed=1.0)}).code == 200
        assert self.act({"action": "plan", "spec": self.ds_spec(speed=1.01)}).code == 400
        spec = {k: v for k, v in self.ds_spec().items() if k != "speed"}
        assert self.act({"action": "plan", "spec": spec}).code == 200 and self.calls("plan")[-1][1]["speed"] == 1.0

    def test_commanded_is_refused_on_real_for_rollout_runs_only(self):
        self.control()
        base = {"run_id": "20261110_100000", "target": "real", "arm": "arm_left", "speed": 0.2}
        r = self.act({"action": "plan", "spec": {**base, "signal": "commanded"}})
        assert r.code == 400 and "on the real robot an inference run is replayed from its measured states only" in self.j(r)["message"]
        assert self.act({"action": "plan", "spec": {**base, "signal": "measured"}}).code == 200
        assert self.act({"action": "plan", "spec": {**base, "run_id": "replay_1", "signal": "commanded"}}).code == 200       # a replay record: not a rollout
        assert self.act({"action": "plan", "spec": {**base, "target": "mock", "speed": 1.0, "signal": "commanded"}}).code == 200   # mock unchanged
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real", speed=0.2, signal="action")}).code == 200      # datasets unchanged


class TestStatusDocument(RealBase):
    def test_real_block_and_page_limit_pass_through(self):
        d = self.j(self.status())
        t = {x["name"]: x for x in d["targets"]}
        r = t["real"]["status"]["real"]
        assert r["enabled"] is False and r["disabled_reason"] == "never enabled" and r["checks"][1] == {"name": "guard", "ok": False, "detail": "not running"}
        assert r["guard"]["unresolved"] is None
        assert d["page"] == {"silence_limit_s": 5.0}
        assert t["real"]["kind"] == "real" and t["real"]["speed_max"] == 0.3 and t["real"]["physical_arms"] == {"arm_left": "left", "arm_right": "right"}
        assert "real" not in t["mock"]["status"]
        self.fake.real_block = {**r, "enabled": True, "epoch": 7, "arm": "arm_left", "expires_in_s": 590.5}
        assert self.j(self.status())["targets"][1]["status"]["real"]["epoch"] == 7

    def test_job_summary_says_whether_the_job_is_real(self):
        self.status()
        self.fake.job_state = real_job()
        assert self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]["real"] is True
        self.fake.job_state = {"state": "replaying", "target": "mock"}
        assert self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]["real"] is False

    def test_stop_reports_what_was_asked_even_from_a_minimal_manager(self):
        self.status()
        self.fake.stop = lambda: {"ok": True}
        d = self.j(self.stop(B))
        assert d["job_signalled"] is False and d["agent_targets"] == [] and "not an e-stop" in d["note"] and "handler_s" in d
        self.fake.stop = lambda: {"ok": True, "job_signalled": True, "agent_targets": ["real"], "note": "x"}
        d = self.j(self.stop(None))
        assert d["job_signalled"] is True and d["agent_targets"] == ["real"] and d["note"] == "x"


class TestWatchdogWiredIntoTheServer(RealBase):
    def test_the_context_pass_runs_the_api_tick_and_survives_errors(self):
        self.status()                                         # builds the RobotApi
        ticks = []
        self.ctx._robot_api.watchdog_tick = lambda: ticks.append(1) or (_ for _ in ()).throw(RuntimeError("x"))
        self.ctx.watchdog_once()
        assert ticks == [1]
        self.ctx.watchdog_once()
        assert ticks == [1, 1]                                # the busy flag was cleared after the error
        self.ctx.shutdown_robot()
        self.ctx.watchdog_once()
        assert ticks == [1, 1]                                # stopped with the robot shutdown


class TestPeriodicCallbackRuns(RealBase):
    @gen_test(timeout=20)
    async def test_the_ioloop_callback_stops_a_real_job_of_a_silent_page(self):
        r = await self.http_client.fetch(f"http://127.0.0.1:{self.get_http_port()}/api/robot", headers=self.hdr(A))     # builds the RobotApi, A controls
        assert r.code == 200 and self.app_has_watchdog()
        self.ctx._robot_api.silence_s = 0.3
        self.fake.job_state = real_job()
        for _ in range(60):
            if [c for c in self.fake.calls if c[0] == "control_changed"]:
                break
            await asyncio.sleep(0.1)
        assert [c[0] for c in self.fake.calls if c[0] in ("stop", "control_changed")] == ["stop", "control_changed"]
        await asyncio.sleep(1.2)
        assert len([c for c in self.fake.calls if c[0] == "stop"]) == 1             # once

    def app_has_watchdog(self):
        return self._app.settings.get("watchdog") is not None
