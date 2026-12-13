"""Robot routes (GET /api/robot, POST /api/robot/action, POST /api/robot/stop): a fake manager for validation / refusals / control
rules, and the real RobotManager driven by the fake job / agent / stack scripts of test/robot/fakes (no ROS needed)."""
import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase, gen_test  # noqa: E402

from fixtures import build_world  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.robot import manager as M  # noqa: E402
from vla_hub.robot import targets as T  # noqa: E402
from vla_hub.robot_api import ControlLock, ros_availability  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402

TOKEN = "t-robot-123"
FAKES = Path(__file__).resolve().parent / "robot" / "fakes"
A, B = "page-a", "page-b"


class FakeManager:
    """Same interface as RobotManager; records what it was asked to do."""

    def __init__(self):
        self.calls = []
        self.refuse = None
        self.plan_gate = None            # threading.Event: plan() blocks until set
        self.job_state = {"state": "idle"}
        self.confirm_result = {"ok": True}
        self.stop_called = threading.Event()

    def targets(self):
        return [{"name": "mock", "ros_domain_id": 143, "ros_localhost_only": 1, "allow_motion": True, "expected_hardware": "mock_components/GenericSystem",
                 "arms": ["arm_left", "arm_right"], "can_start_stack": True, "has_recorder": False},
                {"name": "real", "ros_domain_id": 11, "ros_localhost_only": 1, "allow_motion": False, "expected_hardware": "Igus/Rebel",
                 "arms": ["arm_left", "arm_right"], "can_start_stack": False, "has_recorder": False}]

    def status(self, name):
        self.calls.append(("status", name))
        if name == "real":
            return {"target": "real", "available": False, "reason": "target real does not allow motion (real motion is not enabled in this version)",
                    "stack": {"state": "none"}, "job": self.job_state}
        return {"target": name, "available": True, "agent_running": True, "agent": {"hardware": [], "hardware_ok": False, "arms": {}},
                "stack": {"state": "none"}, "job": self.job_state}

    def _stack_state(self, name):
        return {"state": "none"}

    def stack_log_tail(self, name, lines=60):
        return ["log line"]

    def job(self):
        return self.job_state

    def _maybe_refuse(self, what):
        if self.refuse:
            raise M.ManagerRefused(self.refuse, {"suggested_speed": 0.8, "checks": [{"name": "dynamics", "ok": False, "detail": "x"}]})

    def plan(self, spec):
        self.calls.append(("plan", spec))
        if self.plan_gate is not None:
            self.plan_gate.wait(20)
        self._maybe_refuse("plan")
        return {"duration_s": 5.0, "peak_vel": 0.2, "max_vel": 0.5, "checks": [], "motion_allowed": spec["target"] == "mock"}

    def start(self, spec):
        self.calls.append(("start", spec))
        self._maybe_refuse("start")
        if spec["target"] == "real":
            raise M.ManagerRefused("target real does not allow motion (real motion is not enabled in this version)")
        return {"run_dir": "/x/run", "pid": 1}

    def confirm(self, step, nonce):
        self.calls.append(("confirm", step, nonce))
        return self.confirm_result

    def abort(self):
        self.calls.append(("abort",))
        return {"ok": True, "via": "stdin"}

    def stop(self):
        self.calls.append(("stop",))
        self.stop_called.set()
        return {"ok": True, "job_signalled": False, "agent_targets": [], "t_s": 0.0, "note": "software stop, not an e-stop"}

    def start_stack(self, target):
        self.calls.append(("start_stack", target))
        self._maybe_refuse("stack")
        return {"state": "running"}

    def stop_stack(self, target):
        self.calls.append(("stop_stack", target))
        return {"state": "none"}

    def shutdown(self):
        self.calls.append(("shutdown",))
        return {"job": False, "plan": False, "agents": [], "stacks": []}


class Base(AsyncHTTPTestCase):
    manager_kind = "fake"
    ros_ok = True

    def make_manager(self, cat):
        if self.manager_kind == "fake":
            self.fake = FakeManager()
            return self.fake
        raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
        raw["targets"]["mock"]["stack_launch"] = [sys.executable, str(FAKES / "fake_stack.py")]
        cfg = Path(self._tmp.name) / "targets.yaml"
        cfg.write_text(yaml.safe_dump(raw))
        m = M.RobotManager(cfg, cat.store.runs_dir, job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                           agent_argv=[sys.executable, str(FAKES / "fake_agent.py")], stop_term_after_s=0.6, stop_kill_after_s=1.2)
        m.domain_nodes = lambda tg, spin_s=2.0: []
        return m

    def get_app(self):
        self._pids = {}
        self._tmp = tempfile.TemporaryDirectory()
        self._env = {k: os.environ.get(k) for k in ("FAKE_AGENT_LOG", "FAKE_JOB_LOG", "FAKE_MODE")}
        os.environ["FAKE_AGENT_LOG"] = str(Path(self._tmp.name) / "agent.log")
        os.environ["FAKE_JOB_LOG"] = str(Path(self._tmp.name) / "job.log")
        self.world = build_world(Path(self._tmp.name))
        self.catalog = Catalog(self.world.config())
        self.auth = Auth(self.get_http_port(), token=TOKEN, media_secret="s")
        self.ctx = Context(self.catalog, self.auth, display_check=lambda: True, robot_factory=self.make_manager,
                           ros_check=lambda: (self.ros_ok, None if self.ros_ok else "ROS is not available in the server's environment: test"))
        static = Path(self._tmp.name) / "static"
        static.mkdir()
        (static / "index.html").write_text("<html></html>")
        return make_app(self.ctx, str(static))

    def tearDown(self):
        try:
            self.ctx.shutdown_robot()
        finally:
            self.ctx.jobs.shutdown(1.0)
            self.ctx.shutdown_pools()
            for k, v in self._env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            self._tmp.cleanup()
            super().tearDown()

    def pid(self, name):
        """The page ids are issued by the server: a test page name ("page-a") is mapped to one issued id."""
        if name not in self._pids:
            self._pids[name] = self.ctx.pages.issue()
        return self._pids[name]

    def hdr(self, page=A, **extra):
        h = {"X-Token": TOKEN}
        if page:
            h["X-Page-Id"] = self.pid(page) if not page.startswith("raw:") else page[4:]
        h.update(extra)
        return h

    def status(self, page=A):
        return self.fetch("/api/robot", headers=self.hdr(page))

    def act(self, body, page=A, **hdr):
        return self.fetch("/api/robot/action", method="POST", body=json.dumps(body), headers=self.hdr(page, **hdr))

    def stop(self, page=A, **hdr):
        return self.fetch("/api/robot/stop", method="POST", body="{}", headers=self.hdr(page, **hdr))

    @staticmethod
    def j(r):
        return json.loads(r.body, parse_constant=lambda n: (_ for _ in ()).throw(ValueError(n)))

    def ds_spec(self, **kw):
        d = {"dataset_id": "ds_clean", "episode": 0, "target": "mock", "arm": "arm_right", "signal": "state", "speed": 1.0}
        d.update(kw)
        return d

    def control(self):
        assert self.status(A).code == 200            # the first page that polls becomes the controller


class TestAuthAndStatus(Base):
    def test_token_host_origin(self):
        for p in ("/api/robot",):
            assert self.fetch(p).code == 401
            assert self.fetch(p, headers=self.hdr(Host="evil.example")).code == 403
        for p in ("/api/robot/action", "/api/robot/stop"):
            assert self.fetch(p, method="POST", body="{}").code == 401
            assert self.fetch(p, method="POST", body="{}", headers=self.hdr(Origin="http://evil.example")).code == 403

    def test_status_document(self):
        d = self.j(self.status())
        assert d["ros"]["available"] is True and d["control"]["is_controller"] is True
        names = {t["name"]: t for t in d["targets"]}
        assert names["mock"]["status"]["available"] is True and "job" not in names["mock"]["status"]
        assert names["real"]["allow_motion"] is False and "real motion is not enabled" in names["real"]["motion_text"]
        assert d["job"]["state"] == "idle" and d["stack_log"]["mock"] == ["log line"] and d["limits"] == {"speed_min": 0.05, "speed_max": 1.0}
        assert d["page"] == {"silence_limit_s": 5.0}

    def test_jobs_route_carries_the_robot_summary(self):
        self.status()
        d = self.j(self.fetch("/api/jobs", headers=self.hdr()))
        assert d["robot"]["job_state"] == "idle" and d["robot"]["stacks"] == {"mock": "none"} and d["robot"]["job"]["state"] == "idle"
        self.fake.job_state = {"state": "approaching", "target": "mock", "arm": "arm_right", "last_progress": {"phase": "approach", "t": 12.0, "total": 15.7}}
        d = self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]
        assert d == {"state": "approaching", "target": "mock", "arm": "arm_right", "step": None, "phase": "approach", "t": 12.0, "total": 15.7, "run_id": None, "real": False, "kind": None, "standstill_verified": None, "cancel_confirmed": None}      # round 7 + stop line: read-only fields
        self.fake.job_state = {"state": "finished", "target": "mock", "arm": "arm_right", "result": {"status": "stopped", "standstill_verified": True}}
        j = self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]
        assert j["standstill_verified"] is True and j["cancel_confirmed"] is None
        self.fake.job_state = {"state": "finished", "target": "mock", "arm": "arm_right", "result": {"status": "stopped", "cancel_confirmed": False}}
        assert self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]["cancel_confirmed"] is False


class TestWhitelistAndSpec(Base):
    def test_unknown_action_and_extra_fields(self):
        self.control()
        for body in ({"action": "rm"}, {"action": ""}, {}, {"action": ["plan"]}, {"action": "stop"}, {"action": "shutdown"}, {"action": "a_plan"}):
            assert self.act(body).code == 400, body
        for body in ({"action": "abort", "cmd": "x"}, {"action": "start_stack", "target": "mock", "argv": ["x"]},
                     {"action": "confirm", "step": "confirm", "nonce": "n", "force": True}, {"action": "plan", "spec": self.ds_spec(), "limits": {}}):
            r = self.act(body)
            assert r.code == 400 and "unexpected" in self.j(r)["message"], body
        assert self.fetch("/api/robot/action", method="POST", body="[1]", headers=self.hdr()).code == 400
        assert not [c for c in self.fake.calls if c[0] not in ("status",)]

    def test_spec_rejects_paths_limits_and_bad_values(self):
        self.control()
        bad = [
            {"path": "/etc/passwd"}, {"dataset_path": "/x"}, {"source": {"type": "dataset", "path": "/x"}}, {"limits": {"max_vel": 5}}, {"max_vel": 5},
            {"allow_faster": True}, {"slice": {"start_s": 1}}, {"out": "/tmp/x"}, {"argv": []},
            {"speed": 1.2}, {"speed": 0.01}, {"speed": float("nan")}, {"speed": "1"}, {"speed": True}, {"speed": None},
            {"arm": "arm_x"}, {"arm": None}, {"target": ""}, {"target": 5}, {"episode": -1}, {"episode": True}, {"episode": "0"}, {"episode": 99},
            {"signal": "measured"}, {"start_s": -1}, {"start_s": 5, "end_s": 2}, {"end_s": "x"},
            {"run_id": "20261110_100000"},                      # both ids
            {"dataset_id": None},                               # neither id
            {"dataset_id": "nope"}, {"dataset_id": 5},
        ]
        for patch in bad:
            spec = self.ds_spec()
            spec.update(patch)
            if patch == {"dataset_id": None}:
                spec.pop("dataset_id")
            r = self.act({"action": "plan", "spec": spec})
            assert r.code in (400, 404), (patch, r.code, r.body)
        assert self.act({"action": "plan", "spec": "x"}).code == 400
        assert self.act({"action": "plan"}).code == 400
        assert not [c for c in self.fake.calls if c[0] in ("plan", "start")]

    def test_run_spec_checks(self):
        self.control()
        base = {"run_id": "20261110_100000", "target": "mock", "arm": "arm_right", "signal": "measured", "speed": 0.5}
        assert self.act({"action": "plan", "spec": base}).code == 200
        for patch, code in (({"run_id": "bag_20261109_202728"}, 400), ({"run_id": "real_infer_20261109_190931"}, 400), ({"run_id": "nope"}, 404),
                            ({"run_id": "20261110_130000"}, 400), ({"signal": "state"}, 400), ({"episode": 0}, 400)):
            assert self.act({"action": "plan", "spec": {**base, **patch}}).code == code, patch

    def test_ids_are_resolved_to_catalog_paths(self):
        self.control()
        r = self.act({"action": "plan", "spec": self.ds_spec(start_s=1, end_s=9, speed=0.5)})
        assert r.code == 200 and self.j(r)["plan"]["duration_s"] == 5.0
        spec = [c for c in self.fake.calls if c[0] == "plan"][-1][1]
        assert spec == {"target": "mock", "arm": "arm_right", "speed": 0.5, "slice": {"start_s": 1.0, "end_s": 9.0},
                        "source": {"type": "dataset", "path": str(self.world.datasets / "ds_clean"), "episode": 0, "signal": "state"}}
        r = self.act({"action": "start", "spec": {"run_id": "20261110_100000", "target": "mock", "arm": "arm_right"}})
        assert r.code == 200
        spec = [c for c in self.fake.calls if c[0] == "start"][-1][1]
        assert spec["source"] == {"type": "run", "path": str(self.world.runs / "20261110_100000"), "signal": "measured"} and spec["speed"] == 1.0
        assert not (set(spec) - {"target", "arm", "source", "slice", "speed"})

    def test_replay_record_is_an_allowed_source(self):
        self.control()
        r = self.act({"action": "plan", "spec": {"run_id": "replay_1", "target": "mock", "arm": "arm_right"}})
        assert r.code == 200


class TestFinishedJobRefreshesTheCatalog(Base):
    def get_app(self):
        app = super().get_app()
        self.catalog.ttl = 300.0                      # a long memo: only an explicit refresh can show a new record
        return app

    def runs(self):
        return {r["id"] for r in self.j(self.fetch("/api/runs", headers=self.hdr()))}

    def test_a_new_replay_record_shows_up_after_the_job_finished_without_pressing_refresh(self):
        from fixtures import write_replay_record
        assert self.ctx.robot_api is not None
        before = self.runs()
        write_replay_record(Path(self.catalog.cfg.store_dir), "20261111_999999_replay_mock")
        assert "20261111_999999_replay_mock" not in self.runs()                  # memoised: not listed yet
        run_dir = str(Path(self.catalog.cfg.store_dir) / "runs" / "20261111_999999_replay_mock")
        self.fake.job_state = {"state": "replaying", "run_dir": run_dir, "last_progress": {"phase": "replay", "t": 3.0, "total": 9.0}}
        self.fetch("/api/jobs", headers=self.hdr())
        assert "20261111_999999_replay_mock" not in self.runs()                  # a running job does not refresh
        self.fake.job_state = {"state": "finished", "run_dir": run_dir, "result": {"status": "completed"}}
        d = self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job"]
        assert d["run_id"] == "20261111_999999_replay_mock"
        now = self.runs()
        assert "20261111_999999_replay_mock" in now and now > before
        assert self.j(self.fetch("/api/overview", headers=self.hdr()))["counts"]["runs"]["total"] == len(now)    # the header counters too

    def test_the_catalog_is_refreshed_once_per_finished_job(self):
        assert self.ctx.robot_api is not None
        calls = []
        orig = self.catalog.refresh
        self.catalog.refresh = lambda: (calls.append(1), orig())[1]
        self.fake.job_state = {"state": "finished", "run_dir": "/x/runs/a"}
        for _ in range(3):
            self.fetch("/api/jobs", headers=self.hdr())
            self.status()
        assert len(calls) == 1
        self.fake.job_state = {"state": "finished", "run_dir": "/x/runs/b"}
        self.fetch("/api/jobs", headers=self.hdr())
        assert len(calls) == 2


class TestStackStopRules(Base):
    def test_stop_stack_is_refused_while_a_job_is_active(self):
        self.control()
        for state in ("planning", "awaiting_confirm", "approach_wait", "approaching", "replay_wait", "replaying"):
            self.fake.job_state = {"state": state}
            r = self.act({"action": "stop_stack", "target": "mock"})
            assert r.code == 409 and "stop the replay first" in self.j(r)["message"], state
        assert not [c for c in self.fake.calls if c[0] == "stop_stack"]
        for state in ("idle", "finished"):
            self.fake.job_state = {"state": state}
            assert self.act({"action": "stop_stack", "target": "mock"}).code == 200, state
        assert [c for c in self.fake.calls if c[0] == "stop_stack"] == [("stop_stack", "mock")] * 2


class TestRefusalsAndControl(Base):
    def test_manager_refusals_are_409_with_the_reason(self):
        self.control()
        self.fake.refuse = "peak velocity too high; --speed 0.8 would pass"
        for body in ({"action": "plan", "spec": self.ds_spec()}, {"action": "start", "spec": self.ds_spec()}, {"action": "start_stack", "target": "mock"}):
            r = self.act(body)
            d = self.j(r)
            assert r.code == 409 and d["ok"] is False and d["message"] == self.fake.refuse and d["suggested_speed"] == 0.8, body
        self.fake.refuse = None
        r = self.act({"action": "start", "spec": self.ds_spec(target="real")})
        assert r.code == 409 and "real motion is not enabled in this version" in self.j(r)["message"]
        assert self.act({"action": "plan", "spec": self.ds_spec(target="real")}).code == 200          # planning for real works offline

    def test_confirm_validation_and_wrong_nonce(self):
        self.control()
        for body in ({"action": "confirm", "step": "nope", "nonce": "n"}, {"action": "confirm", "step": "confirm"}, {"action": "confirm", "step": "confirm", "nonce": ""},
                     {"action": "confirm", "step": "confirm", "nonce": 5}, {"action": "confirm", "step": "confirm", "nonce": "x" * 200}):
            assert self.act(body).code == 400, body
        self.fake.confirm_result = {"ok": False, "reason": "ignored: pending is step 'confirm' with another nonce"}
        r = self.act({"action": "confirm", "step": "confirm", "nonce": "stale"})
        assert r.code == 409 and "another nonce" in self.j(r)["message"]

    def test_only_the_controlling_page_can_start_or_confirm(self):
        assert self.status(A).code == 200
        assert self.j(self.status(B))["control"] == {"is_controller": False, "other_active": True, "holder_idle_s": pytest.approx(0, abs=2), "grace_s": 10.0}
        for body in ({"action": "plan", "spec": self.ds_spec()}, {"action": "start", "spec": self.ds_spec()}, {"action": "confirm", "step": "confirm", "nonce": "n"},
                     {"action": "start_stack", "target": "mock"}, {"action": "stop_stack", "target": "mock"}):
            r = self.act(body, B)
            assert r.code == 403 and "read-only" in self.j(r)["message"], body
            assert self.act(body, None).code == 403, body                          # no page id at all
        assert not [c for c in self.fake.calls if c[0] not in ("status",)]
        assert self.act({"action": "start_stack", "target": "mock"}, A).code == 200

    def test_abort_and_stop_work_from_any_page(self):
        assert self.status(A).code == 200
        assert self.act({"action": "abort"}, B).code == 200
        assert self.act({"action": "abort"}, None).code == 200
        assert self.stop(B).code == 200 and self.stop(None).code == 200 and self.fake.stop_called.is_set()

    def test_take_control(self):
        assert self.status(A).code == 200
        r = self.act({"action": "take_control"}, B)
        assert r.code == 409 and self.j(r)["needs_force"] is True
        assert self.act({"action": "take_control", "force": "yes"}, B).code == 400
        assert self.act({"action": "take_control", "force": True}, B).code == 200
        assert self.act({"action": "plan", "spec": self.ds_spec()}, A).code == 403            # A lost control
        assert self.act({"action": "plan", "spec": self.ds_spec()}, B).code == 200
        assert self.act({"action": "take_control"}, None).code == 400
        assert self.act({"action": "release_control"}, B).code == 200
        assert self.act({"action": "plan", "spec": self.ds_spec()}, B).code == 403
        assert self.act({"action": "take_control"}, A).code == 200                              # free: no force needed
        assert self.act({"action": "take_control", "x": 1}, A).code == 400

    def test_control_lock_expires(self):
        now = [0.0]
        c = ControlLock(grace_s=10, clock=lambda: now[0])
        c.touch("a")
        c.touch("b")
        assert c.is_controller("a") and not c.is_controller("b")
        now[0] = 5
        c.touch("a")
        now[0] = 14
        c.touch("b")                                      # a polled at 5: still active at 14
        assert c.is_controller("a")
        now[0] = 16
        c.touch("b")                                      # idle for 11 s: b claims
        assert c.is_controller("b") and not c.is_controller("a")
        c.touch("bad id!")
        assert not c.is_controller("bad id!") and not c.is_controller(None)


class TestStopIsIndependent(Base):
    @gen_test(timeout=30)
    async def test_stop_answers_while_a_plan_blocks(self):
        base = f"http://127.0.0.1:{self.get_http_port()}"
        assert (await self.http_client.fetch(base + "/api/robot", headers=self.hdr(A))).code == 200
        self.fake.plan_gate = threading.Event()
        plan_f = self.http_client.fetch(base + "/api/robot/action", method="POST", headers=self.hdr(A), raise_error=False,
                                        body=json.dumps({"action": "plan", "spec": self.ds_spec()}))
        for _ in range(100):
            if any(c[0] == "plan" for c in self.fake.calls):
                break
            await asyncio.sleep(0.05)
        assert any(c[0] == "plan" for c in self.fake.calls)
        # saturate the action pools so that nothing else could be served from them
        t0 = time.monotonic()
        r = await self.http_client.fetch(base + "/api/robot/stop", method="POST", headers=self.hdr(B), body="{}")
        dt = time.monotonic() - t0
        assert r.code == 200 and dt < 1.0 and not plan_f.done()
        assert json.loads(r.body)["ok"] is True and "handler_s" in json.loads(r.body)
        self.fake.plan_gate.set()
        assert (await plan_f).code == 200


class TestRosUnavailable(Base):
    ros_ok = False

    def test_page_says_so_and_planning_still_works(self):
        d = self.j(self.status())
        assert d["ros"]["available"] is False and "ROS is not available in the server's environment" in d["ros"]["reason"]
        mock = [t for t in d["targets"] if t["name"] == "mock"][0]["status"]
        assert mock["available"] is False and "ROS is not available" in mock["reason"]
        assert not [c for c in self.fake.calls if c == ("status", "mock")]               # no agent is started without ROS
        for body in ({"action": "start_stack", "target": "mock"}, {"action": "start", "spec": self.ds_spec()}):
            r = self.act(body)
            assert r.code == 409 and "ROS is not available" in self.j(r)["message"], body
        assert self.act({"action": "plan", "spec": self.ds_spec()}).code == 200
        assert self.fetch("/api/overview", headers=self.hdr()).code == 200               # everything else keeps working
        assert self.stop().code == 200

    def test_ros_availability_function(self):
        ok, why = ros_availability({"PATH": "/nonexistent"})
        assert ok is False and "ros2" in why and "PATH" in why


class TestRobotUnavailable(Base):
    def make_manager(self, cat):
        raise OSError("store not writable")

    def test_everything_else_keeps_working(self):
        d = self.j(self.status())
        assert "the robot page is not available" in d["error"] and d["targets"] == []
        assert self.act({"action": "abort"}).code == 409
        r = self.stop()
        assert r.code == 200 and self.j(r)["ok"] is True
        assert self.fetch("/api/overview", headers=self.hdr()).code == 200
        assert self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["job_state"] == "idle"


# ----------------------------------------------------------------------------------------------- the real manager
def wait_for(pred, timeout=10.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {what}")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class TestRealManagerWithFakes(Base):
    manager_kind = "real"

    def job(self, page=A):
        return self.j(self.status(page))["job"]

    def await_step(self, step):
        return wait_for(lambda: (self.job().get("awaiting") or {}).get("step") == step and self.job()["awaiting"], 15, f"await {step}")

    def test_full_flow_over_http(self):
        self.control()
        assert self.act({"action": "start_stack", "target": "mock"}).code == 200
        assert self.j(self.status())["targets"][0]["status"]["stack"]["state"] == "running"
        assert self.act({"action": "plan", "spec": self.ds_spec()}).code == 200
        r = self.act({"action": "start", "spec": self.ds_spec()})
        assert r.code == 200 and "run_dir" in self.j(r)
        assert self.act({"action": "start", "spec": self.ds_spec()}).code == 409                       # one job at a time
        aw = self.await_step("confirm")
        stale = dict(aw)
        assert self.act({"action": "confirm", "step": "approach", "nonce": aw["nonce"]}).code == 409    # wrong step
        assert self.act({"action": "confirm", "step": "confirm", "nonce": "wrong"}).code == 409          # wrong nonce
        assert self.act({"action": "confirm", "step": "confirm", "nonce": aw["nonce"]}, B).code == 403    # other page
        assert self.act({"action": "confirm", "step": "confirm", "nonce": aw["nonce"]}).code == 200
        aw2 = self.await_step("approach")
        assert self.act({"action": "confirm", "step": "confirm", "nonce": stale["nonce"]}).code == 409    # stale page
        assert self.act({"action": "confirm", "step": "approach", "nonce": aw2["nonce"]}).code == 200
        aw3 = self.await_step("replay")
        assert self.act({"action": "confirm", "step": "replay", "nonce": aw3["nonce"]}).code == 200
        job = wait_for(lambda: self.job() if self.job()["state"] == "finished" else None, 15, "finished")
        assert job["result"]["status"] == "completed"
        assert self.act({"action": "stop_stack", "target": "mock"}).code == 200

    def test_stop_during_motion_and_a_new_job_can_start(self):
        os.environ["FAKE_REPLAY_S"] = "20"
        try:
            self.control()
            assert self.act({"action": "start", "spec": self.ds_spec()}).code == 200
            for step in ("confirm", "approach", "replay"):
                aw = self.await_step(step)
                assert self.act({"action": "confirm", "step": step, "nonce": aw["nonce"]}).code == 200
            wait_for(lambda: self.job()["state"] == "replaying", 10, "replaying")
            t0 = time.monotonic()
            r = self.stop(B)
            assert r.code == 200 and time.monotonic() - t0 < 1.0 and self.j(r)["job_signalled"] is True
            job = wait_for(lambda: self.job() if self.job()["state"] == "finished" else None, 15, "finished")
            assert job["result"]["status"] == "stopped"
            assert job["result"]["stopped_by"]["kind"] == "software_stop" and job["result"]["reason"] == "stopped by Software stop"
            assert job["result"]["reason_raw"] == "signal"                                       # the raw reason is kept
            os.environ["FAKE_REPLAY_S"] = "0.3"
            assert self.act({"action": "start", "spec": self.ds_spec()}).code == 200
        finally:
            os.environ.pop("FAKE_REPLAY_S", None)

    def test_abort_at_step_2_is_recorded_and_the_stack_cannot_be_stopped_during_a_job(self):
        self.control()
        assert self.act({"action": "start_stack", "target": "mock"}).code == 200
        assert self.act({"action": "start", "spec": self.ds_spec()}).code == 200
        aw = self.await_step("confirm")
        assert self.act({"action": "confirm", "step": "confirm", "nonce": aw["nonce"]}).code == 200
        self.await_step("approach")
        r = self.act({"action": "stop_stack", "target": "mock"})
        assert r.code == 409 and "stop the replay first" in self.j(r)["message"]
        assert self.j(self.status())["targets"][0]["status"]["stack"]["state"] == "running"
        assert self.act({"action": "abort"}).code == 200
        job = wait_for(lambda: self.job() if self.job()["state"] == "finished" else None, 15, "finished")
        sb = job["result"]["stopped_by"]
        assert sb["kind"] == "abort" and sb["step"] == 2 and job["result"]["reason"] == "aborted by the operator at step 2 (Start approach)"
        assert self.act({"action": "stop_stack", "target": "mock"}).code == 200               # allowed again

    def test_real_target_start_refused_and_plan_ok(self):
        self.control()
        r = self.act({"action": "start", "spec": self.ds_spec(target="real"), "epoch": 1})
        assert r.code == 409 and "does not allow motion" in self.j(r)["message"]
        assert self.act({"action": "start_stack", "target": "real"}).code == 409
        r = self.act({"action": "plan", "spec": self.ds_spec(target="real")})
        assert r.code == 200

    def test_plan_refusal_keeps_the_suggested_speed(self):
        self.control()
        os.environ["FAKE_MODE"] = "plan_refuse"
        r = self.act({"action": "plan", "spec": self.ds_spec()})
        d = self.j(r)
        assert r.code == 409 and d["suggested_speed"] == 0.8 and "--speed 0.8" in d["message"]

    def test_shutdown_leaves_no_child_alive(self):
        self.control()
        assert self.act({"action": "start_stack", "target": "mock"}).code == 200
        os.environ["FAKE_REPLAY_S"] = "30"
        try:
            assert self.act({"action": "start", "spec": self.ds_spec()}).code == 200
            aw = self.await_step("confirm")
            m = self.ctx.robot
            wait_for(lambda: self.j(self.status())["targets"][0]["status"].get("agent"), 10, "agent status")
            pids = [m._agents["mock"].pid, m._stacks["mock"]["proc"].pid, m._job.proc.pid]
            assert all(alive(p) for p in pids)
            t0 = time.monotonic()
            self.ctx.shutdown_robot()
            assert time.monotonic() - t0 < 20
            for p in pids:
                wait_for(lambda p=p: not alive(p), 5, f"pid {p} gone")
        finally:
            os.environ.pop("FAKE_REPLAY_S", None)
