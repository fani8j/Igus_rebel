"""replay_job rules for a REAL target (no ROS): plan limits, no overrides, sources, hooks, lease protocol on the job side."""
import dataclasses
import io
import json
import threading

import numpy as np
import pytest
import yaml

import replay_episode as R
from test_lerobot_to_plan import make_dataset
from test_replay_episode import rest_to_rest
from vla_hub.robot import guard_client as GC
from vla_hub.robot import replay_job as J
from vla_hub.robot import targets as T

from support import UUID_A, real_target, simreal_config


@pytest.fixture
def ds(tmp_path):
    t, q = rest_to_rest(30.0)
    return make_dataset(tmp_path / "ds", q)


def build(tg, argv, ds_path=None):
    a = J.build_parser().parse_args(["--target", tg.name, "--arm", "arm_left", "--dataset", str(ds_path), "--plan-only", *argv])
    a.signal = "state"
    p = J.Plan(a, tg)
    p.build()
    return p


def real(tmp_path):
    return T.load_targets(simreal_config(tmp_path))["simreal"]


def test_real_plan_uses_the_targets_limits_and_passes_the_driver_topic(ds, tmp_path):
    tg = real(tmp_path)
    p = build(tg, ["--speed", "0.9"], ds)
    ra = p.rargs
    assert ra.approach_vel == 0.10 and ra.mock_hardware is False and ra.max_acc == 0.40 and ra.max_plan_dev_deg == 5.0
    assert ra.hardware_state_topic == "/igus_rebel_left/hardware_state" and ra.controller_manager == "/controller_manager"
    ev = p.event(False)
    assert ev["real"] is True and ev["path_check"] == {"required": True, "ok": None, "approach_max_deg": 45.0, "approach_deg": None,
                                                      "checked_states": None, "service": "/check_state_validity",
                                                      "detail": "checked against the live robot when the job starts"}


@pytest.mark.parametrize("flag", [["--max-vel", "0.5"], ["--max-acc", "0.5"], ["--max-dev-deg", "3"], ["--approach-vel", "0.2"], ["--allow-faster"],
                                  ["--limit-margin-deg", "0"], ["--max-jump-deg", "9"], ["--smooth-s", "0.1"], ["--stale-cancel-s", "9"]])
def test_real_target_accepts_no_limit_override_at_all(ds, tmp_path, flag):
    with pytest.raises(R.ReplayError, match="no limit overrides"):
        build(real(tmp_path), flag, ds)


def test_real_speed_is_capped_by_the_target(ds, tmp_path):
    tg = real(tmp_path)
    low = dataclasses.replace(tg, limits={**tg.limits, "speed_max": 0.6})
    build(low, ["--speed", "0.6"], ds)
    with pytest.raises(R.ReplayError, match="above the real target's speed_max"):
        build(low, ["--speed", "0.7"], ds)


def test_real_planned_duration_is_capped(ds, tmp_path):
    tg = real(tmp_path)
    short = dataclasses.replace(tg, limits={**tg.limits, "max_duration_s": 20.0})
    with pytest.raises(R.ReplayError, match="max_duration_s"):
        build(short, ["--speed", "1.0"], ds)


def test_mock_plan_has_no_path_check_unless_configured(ds, tmp_path):
    mock = T.load_targets(T.DEFAULT_CONFIG)["mock"]
    assert "path_check" not in build(mock, [], ds).event(False)
    cfg = dataclasses.replace(mock, collision_check={"service": "/check_state_validity", "required": True, "step_deg": 0.5})
    assert build(cfg, [], ds).event(False)["path_check"]["required"] is True


def test_real_dataset_without_the_arm_in_its_joint_names_is_refused(ds, tmp_path):
    tg = real(tmp_path)
    a = J.build_parser().parse_args(["--target", "simreal", "--arm", "arm_right", "--dataset", str(ds), "--plan-only"])
    a.signal = "state"
    with pytest.raises(R.PlanError):                                           # the helper dataset only has the left arm's columns / data
        J.Plan(a, tg).build()


def test_mock_hardware_declaration_is_never_made_for_a_real_target(ds, tmp_path):
    assert build(real(tmp_path), [], ds).rargs.mock_hardware is False


# ------------------------------------------------------------------ job side of the lease
class FakeLease:
    def __init__(self, deny=None):
        self.deny, self.log, self.tick_reason = deny, [], None

    def acquire(self, arm, uuid, label, timeout=1.0):
        self.log.append(("acquire", arm, uuid, label))
        if self.deny:
            raise GC.LeaseDenied(self.deny)
        return 7

    def tick(self, phase, el):
        self.log.append(("tick", phase))
        return self.tick_reason

    def release(self, gen, outcome, timeout=0.5):
        self.log.append(("release", gen, outcome))
        return True

    def close(self):
        pass


def make_job(tmp_path, lease):
    tg = real(tmp_path)
    a = J.build_parser().parse_args(["--target", "simreal", "--arm", "arm_left", "--dataset", "-", "--out", str(tmp_path / "out")])
    job = J.Job(a, tg, J.Proto(io.StringIO()))
    job.out = tmp_path / "out"
    job.out.mkdir()
    job.logfh = open(job.out / "log.txt", "w")
    job.rec = J.Record(job.out, {"checks": [], "files": {"videos": {}}})
    job.lease = lease
    return job


def test_no_granted_means_abort_before_the_send(tmp_path):
    lease = FakeLease(deny="authority check failed: forbidden_nodes")
    hooks = J.GuardHooks(make_job(tmp_path, lease))
    with pytest.raises(R.Abort) as e:
        hooks.acquire(None, "replay", UUID_A)
    assert e.value.code == R.EXIT_REFUSED and "denied the lease" in str(e.value) and "nothing sent" in str(e.value)
    (tmp_path / "b").mkdir()
    with pytest.raises(R.Abort, match="no connection"):
        J.GuardHooks(make_job(tmp_path / "b", None)).acquire(None, "replay", UUID_A)


def test_tick_and_before_send_pass_the_guards_reason_on(tmp_path):
    lease = FakeLease()
    hooks = J.GuardHooks(make_job(tmp_path, lease))
    hooks.acquire(None, "replay", UUID_A)
    assert hooks.tick(None, "replay", UUID_A, 1.0, "run") is None and hooks.before_send(None, "replay", UUID_A) is None
    lease.tick_reason = "the guard revoked the lease: no heartbeat"
    assert "revoked" in hooks.tick(None, "replay", UUID_A, 1.0, "run") and "revoked" in hooks.before_send(None, "replay", UUID_A)


class Run:
    goal_info = {"sent": True, "acceptance_known": False}


def test_released_reports_the_outcome_and_the_exception_path_uses_goal_info(tmp_path):
    lease = FakeLease()
    job = make_job(tmp_path, lease)
    hooks = J.GuardHooks(job)
    hooks.acquire(None, "replay", UUID_A)
    res = {"sent": True, "acceptance_known": True, "terminal_status": 5, "cancel_confirmed": True, "standstill_verified": True,
           "reason": "Ctrl-C / signal", "anomaly": None}
    hooks.released(Run(), "replay", UUID_A, res)
    out = lease.log[-1][2]
    assert lease.log[-1][:2] == ("release", 7) and out["sent"] and out["terminal_status"] == 5 and out["cancel_confirmed"] is True
    assert out["standstill_verified"] is True and out["stopped"] is True and out["anomaly"] is False
    hooks.acquire(None, "replay", UUID_A)
    hooks.released(Run(), "replay", UUID_A, None)                                     # exception path: run.goal_info
    out = lease.log[-1][2]
    assert out["sent"] is True and out["acceptance_known"] is False and out["terminal_status"] is None and out["stopped"] is False
    assert [o["delivered"] for o in job.rec.d["lease_outcomes"]] == [True, True]
    hooks.acquire(None, "approach", UUID_A)
    hooks.released(Run(), "approach", UUID_A, {**res, "reason": None, "anomaly": "arm 20 deg off", "terminal_status": 4, "cancel_confirmed": None})
    assert lease.log[-1][2]["anomaly"] is True


def test_path_check_approach_distance_limit_refuses_before_any_service_call(tmp_path):
    job = make_job(tmp_path, FakeLease())
    live = np.zeros(6)
    start = np.radians([60.0, 0, 0, 0, 0, 0])
    tt, pos, vel, _ = R.approach_points(live, start, 0.1)
    with pytest.raises(R.Abort) as e:
        job.check_path_stage(None, "approach", tt, pos, vel)
    assert e.value.code == R.EXIT_REFUSED and "60.0 deg" in str(e.value) and "limit 45 deg" in str(e.value)
    assert job.path_check["ok"] is False and job.path_check["approach_deg"][0] == 60.0


def test_job_refuses_a_real_target_without_the_manager_secret(tmp_path, ds, monkeypatch):
    """run_motion refuses (nothing started, no ROS imported) when the per-job secret is missing."""
    tg = real(tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", "143")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.delenv(J.GUARD_SECRET_ENV, raising=False)
    a = J.build_parser().parse_args(["--target", "simreal", "--arm", "arm_left", "--dataset", str(ds), "--out", str(tmp_path / "o")])
    a.signal = "state"
    buf = io.StringIO()
    job = J.Job(a, tg, J.Proto(buf))
    job.out = tmp_path / "o"
    job.out.mkdir()
    job.logfh = open(job.out / "log.txt", "w")
    job.rec = J.Record(job.out, {"checks": [], "files": {"videos": {}}})
    plan = J.Plan(a, tg)
    plan.build()
    rc = job.run_motion(plan)
    assert rc == R.EXIT_REFUSED
    rec = json.loads((job.out / "run.json").read_text())
    assert rec["status"] == "refused" and {c["name"]: c["ok"] for c in rec["checks"]}["guard_secret"] is False


def test_cancel_answered_goal_terminated_without_result_is_a_distinct_failed_text_e7(tmp_path):
    job = make_job(tmp_path, FakeLease())
    job.on_event("goal_result", {"label": "replay", "status": None, "code": None, "text": "no result received", "reason": "the guard revoked the lease",
                                 "sent": True, "worst_err_deg": 0.0, "cancel_confirmed": False, "cancel_says_terminal": True,
                                 "standstill_verified": True})
    job.map_result(R.EXIT_FAILED, None)
    d = job.rec.d
    assert d["status"] == "failed" and "already ended" in d["reason"] and "result did not arrive" in d["reason"]
    assert d["cancel_confirmed"] is False and d["cancel_says_terminal"] is True and d["replay"]["cancel_says_terminal"] is True


def test_the_await_context_says_whether_an_approach_is_needed_g7(tmp_path):
    """ACCEPTED rule: an arm already within 0.5 deg of the start pose has no approach, so the run has TWO confirmations."""
    import threading
    job = make_job(tmp_path, FakeLease())
    job.speed = 0.5
    live = np.zeros(6)
    for diff_deg, expect in ((0.2, False), (3.0, True)):
        start = live + np.radians([diff_deg, 0, 0, 0, 0, 0])
        c = J.Confirmer(job)
        job.abort_flag.clear()
        th = threading.Thread(target=lambda: _swallow(lambda: c.confirm_start({"live": live, "start": start, "pubs": [], "duration_s": 5.0})), daemon=True)
        th.start()
        ev = None
        t0 = time.monotonic()
        while ev is None and time.monotonic() - t0 < 3:
            for line in job.proto.w.fh.getvalue().splitlines() if hasattr(job.proto.w.fh, "getvalue") else []:
                o = json.loads(line)
                if o["event"] == "await" and o["step"] == "confirm" and o.get("max_diff_deg") == pytest.approx(diff_deg):
                    ev = o
            time.sleep(0.02)
        job.abort_flag.set()
        th.join(3)
        assert ev is not None and ev["approach_needed"] is expect


def _swallow(fn):
    try:
        fn()
    except R.Abort:
        pass


import time  # noqa: E402
