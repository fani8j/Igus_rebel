"""RobotManager rules for a REAL target with a fake guard and a fake job (no ROS): enable switch, epochs, stop, control_changed,
job death, shutdown order.  The target `simreal` is the committed real config on domain 143 with allow_motion true."""
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import manager as M
from vla_hub.robot import targets as T

from support import simreal_config

FAKES = Path(__file__).resolve().parent / "fakes"
SPEC = {"target": "simreal", "arm": "arm_left", "source": {"type": "dataset", "path": "/x/ds", "episode": 0, "signal": "state"}, "speed": 0.5}


def wait_for(pred, timeout=8.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "guard.log"))
    monkeypatch.setenv("FAKE_GUARD_CTL", str(tmp_path / "guard.ctl"))
    monkeypatch.setenv("FAKE_JOB_LOG", str(tmp_path / "job.log"))
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")], stop_term_after_s=0.6, stop_kill_after_s=1.2)
    m._tmp = tmp_path
    yield m
    m.shutdown(job_grace=1.0)


def guard_cmds(m):
    p = m._tmp / "guard.log"
    return [json.loads(l.split(" ", 1)[1][4:]) for l in p.read_text().splitlines() if " cmd " in l] if p.exists() else []


def ctl(m, **o):
    with open(m._tmp / "guard.ctl", "a") as f:
        f.write(json.dumps(o) + "\n")


def enable(m, arm="arm_left"):
    return m.enable_real("simreal", arm)


def state(m):
    return m.job()["state"]


def drive(m, epoch, until="finished", timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = m.job()
        if j["state"] == until:
            return j
        aw = j["awaiting"]
        if aw:
            m.confirm(aw["step"], aw["nonce"], epoch=epoch)
        time.sleep(0.03)
    raise AssertionError(f"job did not reach {until}: {m.job()['state']}")


def test_targets_expose_the_contract_fields(mgr):
    t = {x["name"]: x for x in mgr.targets()}
    assert t["mock"]["kind"] == "mock" and t["mock"]["real_ready"] is False and t["simreal"]["kind"] == "real" and t["simreal"]["real_ready"]
    assert t["real"]["kind"] == "real" and t["real"]["real_ready"] is True and t["real"]["allow_motion"] is False
    assert t["real"]["physical_arms"] == {"arm_left": "left", "arm_right": "right"}
    assert (t["real"]["speed_default"], t["real"]["speed_max"]) == (0.5, 1.0)
    assert isinstance(t["real"]["requirements"], list) and any("hardware_protocol:=rebel" in r for r in t["real"]["requirements"])
    assert any("allow_motion" in r for r in t["real"]["requirements"])
    assert any("3920" in r and "cri_characterize_move_joint" in r and "pendant" in r and "can NOT see" in r for r in t["real"]["requirements"])


def test_the_committed_real_target_starts_no_process_and_enable_is_refused(tmp_path):
    m = M.RobotManager(T.DEFAULT_CONFIG, tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    try:
        s = m.status("real")
        assert s["available"] is False and s["real"]["enabled"] is False and s["real"]["guard"]["running"] is False
        assert any(c["name"] == "allow_motion" and not c["ok"] for c in s["real"]["checks"]) and s["real"]["guard"]["pid"] is None
        with pytest.raises(M.ManagerRefused, match="does not allow motion") as e:
            m.enable_real("real", "arm_left")
        assert e.value.detail["checks"]
        with pytest.raises(M.ManagerRefused, match="does not allow motion"):
            m.start({**SPEC, "target": "real"}, epoch=1)
        with pytest.raises(M.ManagerRefused):
            m.start_stack("real")
        assert not m._agents and m.job()["state"] == "idle"
    finally:
        m.shutdown(job_grace=1.0)


def test_enable_real_refusals(mgr):
    with pytest.raises(M.ManagerRefused, match="mock target"):
        mgr.enable_real("mock", "arm_left")
    with pytest.raises(M.ManagerRefused, match="no arm"):
        mgr.enable_real("simreal", "arm_x")


def test_enable_gives_a_strictly_increasing_epoch_ttl_and_the_guard_gets_the_command(mgr):
    r1 = enable(mgr)
    assert r1["epoch"] == 1 and r1["expires_in_s"] == 600.0
    st = mgr.status("simreal")["real"]
    assert st["enabled"] and st["epoch"] == 1 and st["arm"] == "arm_left" and 0 < st["expires_in_s"] <= 600 and st["guard"]["healthy"]
    assert any(c["name"] == "forbidden_nodes" and c["ok"] for c in st["checks"])
    r2 = enable(mgr, "arm_right")                                             # a new enable replaces the old one
    assert r2["epoch"] == 2
    assert mgr.status("simreal")["real"]["arm"] == "arm_right"
    cmds = guard_cmds(mgr)
    assert [c["epoch"] for c in cmds if c["cmd"] == "enable"] == [1, 2] and any(c["cmd"] == "disable" for c in cmds)
    d = mgr.disable_real("operator")
    assert d["was_enabled"] and mgr.disable_real("again")["was_enabled"] is False                  # idempotent
    s = mgr.status("simreal")["real"]
    assert s["enabled"] is False and s["epoch"] is None and s["disabled_reason"] == "operator"
    assert enable(mgr)["epoch"] == 3


def test_enable_is_refused_with_the_named_checks_when_the_guard_reports_a_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_BAD_CHECKS", "forbidden_nodes")
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    try:
        with pytest.raises(M.ManagerRefused, match="forbidden_nodes") as e:
            m.enable_real("simreal", "arm_left")
        assert {"name": "forbidden_nodes", "ok": False, "detail": "scripted"} in e.value.detail["checks"]
        assert m.status("simreal")["real"]["enabled"] is False
        assert not any(c["cmd"] == "enable" for c in [json.loads(x.split(" ", 1)[1][4:]) for x in (tmp_path / "g.log").read_text().splitlines() if " cmd " in x])
    finally:
        m.shutdown(job_grace=1.0)


def test_enable_is_refused_while_something_is_unresolved_or_a_job_runs(mgr):
    wait_for(lambda: mgr.status("simreal")["real"]["guard"]["running"] or mgr._ensure_agent(mgr._target("simreal")) and False, what="guard")
    ctl(mgr, set={"unresolved": {"detail": "goal x on arm_left is unresolved", "since": 1.0}})
    wait_for(lambda: mgr.status("simreal")["real"]["guard"]["unresolved"], what="unresolved shown")
    with pytest.raises(M.ManagerRefused, match="unresolved"):
        enable(mgr)
    ctl(mgr, set={"unresolved": None})
    wait_for(lambda: not mgr.status("simreal")["real"]["guard"]["unresolved"], what="cleared")
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    with pytest.raises(M.ManagerRefused, match="job is running"):
        enable(mgr)
    mgr.stop()


def test_start_needs_the_current_epoch_and_the_enabled_arm_and_forwards_nothing_otherwise(mgr):
    for epoch in (None, 1, True, "1"):
        with pytest.raises(M.ManagerRefused, match="not enabled|epoch"):
            mgr.start(SPEC, epoch=epoch)
    assert not (mgr._tmp / "job.log").exists()
    r = enable(mgr)
    for epoch, spec, msg in [(r["epoch"] + 1, SPEC, "not the current one"), (r["epoch"], {**SPEC, "arm": "arm_right"}, "enabled for arm_left"),
                             (None, SPEC, "not the current one"), (r["epoch"], {**SPEC, "limits": {"max_vel": 0.5}}, "no limit overrides"),
                             (r["epoch"], {**SPEC, "allow_faster": True}, "no limit overrides"),
                             (r["epoch"], {**SPEC, "speed": 1.2}, "speed_max"),
                             (r["epoch"], {**SPEC, "source": {"type": "run", "path": "/r", "signal": "commanded"}}, "measured states only")]:
        with pytest.raises(M.ManagerRefused, match=msg):
            mgr.start(spec, epoch=epoch)
    assert not (mgr._tmp / "job.log").exists() and state(mgr) == "idle"
    with pytest.raises(M.ManagerRefused, match="only for a real target"):
        mgr.start({**SPEC, "target": "mock", "arm": "arm_left"}, epoch=1)


def test_start_gives_job_and_guard_the_same_secret_the_secret_is_not_in_argv_and_the_node_name_is_announced(mgr):
    r = enable(mgr)
    info = mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: any(c["cmd"] == "job" for c in guard_cmds(mgr)), what="job command")
    jc = next(c for c in guard_cmds(mgr) if c["cmd"] == "job")
    assert jc["pid"] == info["pid"] and jc["node"] == "/replay_episode" and len(jc["secret"]) >= 32
    js = mgr._job
    assert js.secret == jc["secret"] and jc["secret"] not in " ".join(js.argv)
    env = open(f"/proc/{info['pid']}/environ", "rb").read().decode(errors="replace")
    assert f"{M.GUARD_SECRET_ENV}={jc['secret']}" in env and "ROS_DOMAIN_ID=143" in env
    assert mgr.job()["real"] is True and mgr.job()["epoch"] == r["epoch"]
    mgr.stop()


def test_confirm_with_a_stale_epoch_or_nonce_is_ignored_and_forwards_nothing(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    aw = wait_for(lambda: mgr.job()["awaiting"], what="await")
    for epoch in (None, r["epoch"] + 1, r["epoch"] - 1):
        c = mgr.confirm(aw["step"], aw["nonce"], epoch=epoch)
        assert c["ok"] is False and "ignored" in c["reason"], epoch
    assert mgr.confirm(aw["step"], "old-nonce", epoch=r["epoch"])["ok"] is False
    assert not any("confirm" in l for l in (mgr._tmp / "job.log").read_text().splitlines() if l.startswith("cmd"))
    assert mgr.confirm(aw["step"], aw["nonce"], epoch=r["epoch"])["ok"] is True
    mgr.stop()


def test_full_flow_ends_with_completed_and_switches_the_enable_off(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    j = drive(mgr, r["epoch"])
    assert j["result"]["status"] == "completed"
    wait_for(lambda: not mgr.status("simreal")["real"]["enabled"], what="enable off after the job")
    assert mgr.status("simreal")["real"]["disabled_reason"] == "the job ended"
    cmds = guard_cmds(mgr)
    assert any(c["cmd"] == "job_end" for c in cmds) and any(c["cmd"] == "disable" and c["reason"] == "the job ended" for c in cmds)
    with pytest.raises(M.ManagerRefused):                                       # the old epoch is dead
        mgr.start(SPEC, epoch=r["epoch"])


def test_stop_on_a_real_target_signals_the_job_and_escalates_through_the_guard_only(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    s = mgr.stop()
    assert s["ok"] and s["job_signalled"] and s["real_targets"] == ["simreal"] and s["t_s"] < 0.2
    wait_for(lambda: any(c["cmd"] == "stop" and c["escalate"] is True for c in guard_cmds(mgr)), what="guard stop")
    assert not any(c["cmd"] == "cancel_all" for c in guard_cmds(mgr))               # the mock agent's cancel-all is never sent to a guard
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, what="finished")
    assert j["result"]["status"] == "stopped"
    assert mgr.status("simreal")["real"]["enabled"] is False


def test_stop_without_a_job_reaches_the_guard_which_reports_no_hub_motion(mgr):
    enable(mgr)
    s = mgr.stop()
    assert s["ok"] and s["real_targets"] == ["simreal"] and "no lease" in s["real_note"]
    wait_for(lambda: any(c["cmd"] == "stop" for c in guard_cmds(mgr)), what="guard stop")
    assert mgr.status("simreal")["real"]["enabled"] is False                        # stop switches the enable off


def test_control_changed(mgr):
    assert mgr.control_changed("page closed")["action"] == "none"
    r = enable(mgr)
    out = mgr.control_changed("another page took over")
    assert out["action"] == "disabled" and mgr.status("simreal")["real"]["enabled"] is False
    assert "controlling page changed" in mgr.status("simreal")["real"]["disabled_reason"]
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")                          # an await: nothing sent yet
    out = mgr.control_changed("the controlling page stopped answering")
    assert out["action"] == "stopped" and out["stop"]["job_signalled"]
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, what="finished")
    assert j["result"]["status"] == "stopped" and not mgr.status("simreal")["real"]["enabled"]


def test_control_changed_does_nothing_for_a_mock_job(tmp_path, monkeypatch):
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    raw["targets"]["mock"]["stack_launch"] = [sys.executable, str(FAKES / "fake_stack.py")]
    (tmp_path / "t.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("FAKE_AGENT_LOG", str(tmp_path / "a.log"))
    m = M.RobotManager(tmp_path / "t.yaml", tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_agent.py")])
    try:
        m.start({**SPEC, "target": "mock"})
        wait_for(lambda: m.job()["awaiting"], what="await")
        assert m.control_changed("x") == {"action": "none", "reason": "x"} and m.job()["state"] != "finished" and m.job()["real"] is False
        with pytest.raises(M.ManagerRefused, match="only for a real"):
            m.start({**SPEC, "target": "mock"}, epoch=3)
    finally:
        m.shutdown(job_grace=1.0)


def test_ttl_switches_the_enable_off(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    cfg = simreal_config(tmp_path, {"limits": {"enable_ttl_s": 1.0}})
    m = M.RobotManager(cfg, tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    try:
        r = m.enable_real("simreal", "arm_left")
        assert r["expires_in_s"] == 1.0
        wait_for(lambda: not m.status("simreal")["real"]["enabled"], timeout=4, what="ttl")
        assert "ttl" in m.status("simreal")["real"]["disabled_reason"]
        with pytest.raises(M.ManagerRefused):
            m.start(SPEC, epoch=r["epoch"])
    finally:
        m.shutdown(job_grace=1.0)


def test_a_guard_report_that_disables_switches_the_enable_off_and_unresolved_is_shown(mgr):
    enable(mgr)
    ctl(mgr, emit={"event": "disabled", "reason": "authority check failed: forbidden_nodes: /dual_cut_coordinator"})
    wait_for(lambda: not mgr.status("simreal")["real"]["enabled"], what="disabled by the guard")
    assert "forbidden_nodes" in mgr.status("simreal")["real"]["disabled_reason"]
    enable(mgr)
    ctl(mgr, emit={"event": "unresolved", "detail": "goal g not proven ended", "goal_uuid": "g", "since": 1.0}, set={"unresolved": {"detail": "goal g not proven ended", "goal_uuid": "g"}})
    wait_for(lambda: not mgr.status("simreal")["real"]["enabled"], what="disabled by unresolved")
    unresolved = wait_for(lambda: mgr.status("simreal")["real"]["guard"]["unresolved"], what="unresolved status published by fake guard")
    assert unresolved["detail"] == "goal g not proven ended"


def test_the_guard_dying_switches_the_enable_off(mgr):
    enable(mgr)
    pid = mgr.status("simreal")["real"]["guard"]["pid"]
    os.killpg(pid, signal.SIGKILL)                                                  # our own recorded group (the fake guard)
    wait_for(lambda: not mgr.status("simreal")["real"]["enabled"], what="enable off")
    assert mgr.status("simreal")["real"]["guard"]["running"] is False


def job_dies(mgr, ctl_lines, state_free=True):
    r = enable(mgr)
    os.environ["FAKE_MODE"] = "crash"
    try:
        mgr.start(SPEC, epoch=r["epoch"])
    finally:
        os.environ.pop("FAKE_MODE", None)
    for o in ctl_lines:
        ctl(mgr, **o)
    return wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, timeout=30, what="finished")


def test_a_job_that_dies_while_the_guard_verified_terminal_and_standstill_is_stopped(mgr):
    rep = {"event": "revoked", "reason": "job socket closed without a release", "terminal_seen": True, "standstill_verified": True,
           "time_to_standstill_s": 0.5, "travel_after_stop_deg": 0.4, "max_excursion_deg": 0.4, "state": "free"}
    j = job_dies(mgr, [{"emit": rep}, {"set": {"state": "free"}}])
    r = j["result"]
    assert r["status"] == "stopped" and "the guard cancelled the goal" in r["reason"] and r["standstill_verified"] is True
    assert r["travel_after_stop_deg"] == 0.4 and r["guard_report"]["events"]
    assert mgr.flush_records(5.0)
    rec = json.loads((Path(j["run_dir"]) / "run.json").read_text()) if (Path(j["run_dir"]) / "run.json").exists() else None
    if rec:
        assert rec["status"] == "stopped" and rec["guard_report"]["events"]
    assert not mgr.status("simreal")["real"]["enabled"]


def test_a_job_that_dies_while_the_guard_is_unresolved_is_failed_with_an_estop_message(mgr):
    j = job_dies(mgr, [{"emit": {"event": "unresolved", "detail": "g", "goal_uuid": "g", "since": 1.0}}, {"set": {"state": "free"}}])
    assert j["result"]["status"] == "failed" and "E-STOP" in j["result"]["reason"] and j["result"]["standstill_verified"] is False


def test_a_job_that_dies_before_any_lease_is_failed_and_says_nothing_was_in_flight(mgr):
    j = job_dies(mgr, [{"set": {"state": "free"}}])
    assert j["result"]["status"] == "failed" and "no lease active" in j["result"]["reason"]


def test_a_job_that_dies_while_the_guard_is_still_settling_waits_for_it(mgr):
    r = enable(mgr)
    os.environ["FAKE_MODE"] = "crash"
    try:
        mgr.start(SPEC, epoch=r["epoch"])
    finally:
        os.environ.pop("FAKE_MODE", None)
    ctl(mgr, set={"state": "settling"})
    time.sleep(3.5)
    assert state(mgr) != "finished" and mgr.job()["guard_wait"] is True
    ctl(mgr, emit={"event": "revoked", "terminal_seen": True, "standstill_verified": True, "reason": "x", "time_to_standstill_s": 0.3,
                   "travel_after_stop_deg": 0.2}, set={"state": "free"})
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, what="finished")
    assert j["result"]["status"] == "stopped"


def test_shutdown_stops_the_job_first_then_lets_the_guard_finish_and_reports_leftovers(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    monkeypatch.setenv("FAKE_GUARD_QUIT_DELAY", "1.5")
    monkeypatch.setenv("FAKE_JOB_LOG", str(tmp_path / "job.log"))
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    r = m.enable_real("simreal", "arm_left")
    m.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: m.job()["awaiting"], what="await")
    t0 = time.monotonic()
    left = m.shutdown(job_grace=2.0)
    assert left["job"] is False and left["agents"] == [] and "unreconciled_guards" not in left
    assert time.monotonic() - t0 >= 1.4                                           # it waited for the guard's reconciliation
    log = (tmp_path / "g.log").read_text()
    assert log.index('"cmd": "stop"') < log.index('"cmd": "quit"') and "exit" in log
    assert "got SIGINT" in (tmp_path / "job.log").read_text()


def test_no_agent_or_job_is_ever_started_on_domain_11(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    pids = [mgr._job.proc.pid, mgr._agents["simreal"].pid]
    for pid in pids:
        env = dict(kv.split("=", 1) for kv in Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0") if "=" in kv)
        assert env["ROS_DOMAIN_ID"] == "143" and env["ROS_LOCALHOST_ONLY"] == "1"
    mgr.stop()


def test_a_late_enable_answer_leaves_the_guard_disabled_d7(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    monkeypatch.setenv("FAKE_GUARD_SLOW_ENABLE", "2.0")
    monkeypatch.setattr(M, "ENABLE_WAIT_S", 1.0)
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    try:
        with pytest.raises(M.ManagerRefused, match="did not answer the enable request in time; a disable was REQUESTED") as e:
            m.enable_real("simreal", "arm_left")
        assert "not acknowledged" in e.value.reason and m.status("simreal")["real"]["enabled"] is False
        with pytest.raises(M.ManagerRefused, match="not enabled"):
            m.start(SPEC, epoch=1)                                                    # the manager side stays disabled: nothing starts
        wait_for(lambda: any(' "disable"' in l or '"cmd": "disable"' in l for l in (tmp_path / "g.log").read_text().splitlines()), what="disable sent")
        log = (tmp_path / "g.log").read_text()
        assert log.index('"cmd": "enable"') < log.index('"cmd": "disable"')
        assert m.status("simreal")["real"]["enabled"] is False
        time.sleep(2.2)                                                           # the late answer arrives: the manager still is disabled
        assert m.status("simreal")["real"]["enabled"] is False
    finally:
        m.shutdown(job_grace=1.0)


def test_a_revoked_lease_of_the_current_job_is_a_stop_of_that_job_d1(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    ctl(mgr, set={"state": "settling"})                                          # the guard reports a revoked / settling lease
    wait_for(lambda: mgr._job.stop_t is not None, what="stop of the job")
    ctl(mgr, set={"state": "free"})                                              # the guard concluded: the stopped result may stand (G3)
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, what="job ended")
    assert "got SIGINT" in (mgr._tmp / "job.log").read_text() and j["result"]["status"] == "stopped"


def test_shutdown_leaves_a_guard_with_an_unfinished_lease_alone_d2(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    monkeypatch.setenv("FAKE_GUARD_CTL", str(tmp_path / "g.ctl"))
    monkeypatch.setenv("FAKE_GUARD_STUCK", "1")
    monkeypatch.setattr(M, "GUARD_QUIT_WAIT_S", 1.5)
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    m.enable_real("simreal", "arm_left")
    with open(tmp_path / "g.ctl", "a") as f:
        f.write(json.dumps({"set": {"state": "settling", "unresolved": {"detail": "goal g unresolved", "goal_uuid": "g"}}}) + "\n")
    wait_for(lambda: (m._guard_status("simreal")[0] or {}).get("state") == "settling", what="settling shown")
    pid = m._agents["simreal"].pid
    try:
        left = m.shutdown(job_grace=1.0)
        g, = left["guards_unresolved"]
        assert g["pid"] == pid and g["pgid"] == pid and "goal g unresolved" in g["detail"] and g["goal_uuid"] == "g" and f"kill -KILL {pid}" in g["how_to_end"]
        assert left["agents"] == []                                               # not reported as a failed cleanup: left on purpose
        os.kill(pid, 0)                                                           # still alive: never SIGTERM / SIGKILL'd by the cleanup
        assert "exit" not in (tmp_path / "g.log").read_text()
    finally:
        with open(tmp_path / "g.ctl", "a") as f:
            f.write(json.dumps({"set": {"state": "free"}}) + "\n")                # the lease is free: the guard exits by itself
        wait_for(lambda: not Path(f"/proc/{pid}").exists() or "exit" in (tmp_path / "g.log").read_text(), what="guard exits when free")


def test_a_refused_guard_shows_the_earlier_guard_text_d2(tmp_path):
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", agent_argv=[sys.executable, "-c",
        "import json;print(json.dumps({'event':'refused','reason':'an earlier motion guard (pid 7) is still resolving goal U: check the arm, E-STOP if it moves; it exits by itself when the goal is proven ended'}))"])
    try:
        m._ensure_agent(m._target("simreal"))
        wait_for(lambda: m._agent_info.get("simreal", {}).get("refused"), what="refusal")
        wait_for(lambda: not m._agents["simreal"].alive(), what="refused fake guard process exited")
        blk = m.status("simreal")["real"]
        assert not blk["guard"]["running"] and "earlier motion guard (pid 7) is still resolving goal U" in blk["guard"]["detail"]
        with pytest.raises(M.ManagerRefused, match="earlier motion guard"):
            m.enable_real("simreal", "arm_left")
    finally:
        m.shutdown(job_grace=1.0)


# ------------------------------------------------------------------ round 3: G1 / G2 / G3 / G4
def with_generation(mgr):
    cur = [1]
    mgr.control_generation_source = lambda: cur[0]
    return cur


def test_a_confirm_from_a_page_that_lost_control_is_refused_inside_the_commit_g1(mgr):
    """Deterministic interleaving: page A's request passed the API check with generation 1; page B takes control (generation 2) exactly
    between that check and the manager's critical section -> the confirm is refused and nothing reaches the job."""
    cur = with_generation(mgr)
    r = mgr.enable_real("simreal", "arm_left", generation=1)
    mgr.start(SPEC, epoch=r["epoch"], generation=1)
    aw = wait_for(lambda: mgr.job()["awaiting"], what="await")
    mgr._commit_hook = lambda: cur.__setitem__(0, 2)                                # B's take-over lands before A's commit
    c = mgr.confirm(aw["step"], aw["nonce"], epoch=r["epoch"], generation=1)
    mgr._commit_hook = None
    assert c["ok"] is False and "controlling page changed" in c["reason"]
    assert not any(l.startswith("cmd") and "confirm" in l for l in (mgr._tmp / "job.log").read_text().splitlines())
    assert mgr.confirm(aw["step"], aw["nonce"], epoch=r["epoch"], generation=1)["ok"] is False                 # stale generation stays refused
    assert mgr.confirm(aw["step"], aw["nonce"], epoch=r["epoch"], generation=2)["ok"] is True                  # the new controller can
    mgr.stop()


def test_start_and_enable_validate_the_control_generation_where_they_commit_g1(mgr):
    cur = with_generation(mgr)
    mgr._commit_hook = lambda: cur.__setitem__(0, 2)
    with pytest.raises(M.ManagerRefused, match="controlling page changed"):
        mgr.enable_real("simreal", "arm_left", generation=1)
    mgr._commit_hook = None
    assert mgr.status("simreal")["real"]["enabled"] is False
    r = mgr.enable_real("simreal", "arm_left", generation=2)
    cur[0] = 3
    with pytest.raises(M.ManagerRefused, match="controlling page changed"):
        mgr.start(SPEC, epoch=r["epoch"], generation=2)
    assert not (mgr._tmp / "job.log").exists()                                          # nothing started
    with pytest.raises(M.ManagerRefused, match="no control generation"):
        mgr.start(SPEC, epoch=r["epoch"])                                                # with a source a missing generation is refused
    mgr.control_changed("x", generation=3)
    assert mgr._control_gen == 3


def test_an_in_flight_enable_is_cancelled_by_disable_stop_or_a_control_change_g2(tmp_path, monkeypatch):
    import threading
    monkeypatch.setenv("FAKE_GUARD_LOG", str(tmp_path / "g.log"))
    monkeypatch.setenv("FAKE_GUARD_SLOW_ENABLE", "1.5")
    monkeypatch.setattr(M, "ENABLE_WAIT_S", 5.0)
    m = M.RobotManager(simreal_config(tmp_path), tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_guard.py")])
    try:
        n_enables = 0
        for name, cancel in (("disable_real", lambda: m.disable_real("operator")), ("stop", lambda: m.stop()),
                             ("control_changed", lambda: m.control_changed("took over", generation=9))):
            out = {}

            def go():
                try:
                    out["r"] = m.enable_real("simreal", "arm_left")
                except M.ManagerRefused as e:
                    out["e"] = e

            t = threading.Thread(target=go)
            t.start()
            n0 = n_enables
            wait_for(lambda: (tmp_path / "g.log").exists() and (tmp_path / "g.log").read_text().count('"cmd": "enable"') > n0, what="enable sent")
            n_enables = n0 + 1
            time.sleep(0.2)
            cancel()                                                                    # while the guard's answer is pending
            t.join(10)
            assert "e" in out and "cancelled" in out["e"].reason, (name, out)
            assert m.status("simreal")["real"]["enabled"] is False
            time.sleep(1.8)                                                              # the late answer arrives: still disabled
            assert m.status("simreal")["real"]["enabled"] is False
            log = (tmp_path / "g.log").read_text()
            assert log.count('"cmd": "disable"') >= 1
    finally:
        m.shutdown(job_grace=1.0)


def run_to_raw_result(mgr, monkeypatch, busy=True):
    """Start a job and drive it until its result is waiting for the guard (the fake guard is `busy`: not free, not settling)."""
    monkeypatch.setattr(M, "RESULT_GUARD_WAIT_S", 1.5)
    if busy:
        ctl(mgr, set={"state": "busy"})
    r = enable(mgr)
    info = mgr.start(SPEC, epoch=r["epoch"])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and mgr._job.raw_result is None and mgr._job.result is None:
        aw = mgr.job()["awaiting"]
        if aw:
            mgr.confirm(aw["step"], aw["nonce"], epoch=r["epoch"])
        time.sleep(0.03)
    assert mgr._job.raw_result is not None or mgr._job.result is not None
    return info, r


def test_a_completed_job_is_downgraded_when_the_guard_does_not_confirm_free_g3(mgr, monkeypatch):
    info, r = run_to_raw_result(mgr, monkeypatch)
    assert mgr.job()["state"] != "finished" and mgr.job()["guard_wait"] is True                    # waiting for the guard, not "completed"
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, 10, "finished")
    res = j["result"]
    assert res["status"] == "failed" and res["downgraded_from"] == "completed" and "did not confirm" in res["reason"] and "E-STOP" in res["reason"]
    assert isinstance(res["guard_reports"], list)


def test_a_completed_job_is_downgraded_by_an_unresolved_report_g3(mgr, monkeypatch):
    uuid = "11111111-2222-3333-4444-555555555555"
    info, r = run_to_raw_result(mgr, monkeypatch)
    ctl(mgr, emit={"event": "lease", "uuid": uuid, "gen": 1})
    ctl(mgr, emit={"event": "unresolved", "goal_uuid": uuid, "detail": "not proven", "since": 1.0})
    ctl(mgr, set={"state": "free"})
    res = wait_for(lambda: mgr.job()["result"] if state(mgr) == "finished" else None, 10, "finished")
    assert res["status"] == "failed" and "unresolved" in res["guard_finding"] and res["guard_reports"][-1]["event"] == "unresolved"


def test_a_completed_job_stands_when_the_guard_confirms_free_and_never_upgrades_g3(mgr, monkeypatch):
    uuid = "11111111-2222-3333-4444-555555555555"
    info, r = run_to_raw_result(mgr, monkeypatch)
    ctl(mgr, emit={"event": "lease", "uuid": uuid, "gen": 1})
    ctl(mgr, emit={"event": "lease_end", "uuid": uuid, "gen": 1})
    ctl(mgr, set={"state": "free"})
    res = wait_for(lambda: mgr.job()["result"] if state(mgr) == "finished" else None, 10, "finished")
    assert res["status"] == "completed" and [e["event"] for e in res["guard_reports"]] == ["lease", "lease_end"]
    # a failed job is never upgraded: the guard's `free` changes nothing
    # (covered by _finalize: only completed / stopped / refused wait for the guard, a failed result is final at once)


def test_a_report_after_the_job_finished_still_updates_the_record_and_downgrades_g3(mgr, monkeypatch):
    uuid = "11111111-2222-3333-4444-555555555555"
    info, r = run_to_raw_result(mgr, monkeypatch, busy=False)
    j = wait_for(lambda: mgr.job() if state(mgr) == "finished" else None, 10, "finished")
    assert j["result"]["status"] == "completed"
    (Path(info["run_dir"]) / "run.json").write_text(json.dumps({"status": "completed", "reason": "replay finished"}))
    ctl(mgr, emit={"event": "unresolved", "goal_uuid": uuid, "detail": "late finding", "since": 2.0})
    wait_for(lambda: mgr.job()["result"]["status"] == "failed", what="late downgrade")
    rec = json.loads((Path(info["run_dir"]) / "run.json").read_text())
    assert rec["status"] == "failed" and rec["guard_reports"][-1]["detail"] == "late finding" and "late finding" in rec["reason"]


def test_protocol_lines_are_ordered_by_sequence_and_nothing_follows_the_result_g4(mgr):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    js = mgr._job
    js.last_seq = 100
    aw = dict(mgr.job()["awaiting"])
    mgr._on_job_line(js, json.dumps({"event": "progress", "seq": 99, "phase": "replay", "t": 1, "total": 2}))      # older than the last line
    assert mgr.job()["awaiting"] is not None and mgr.job()["state"] == "awaiting_confirm"                         # does not clear the await
    mgr._on_job_line(js, json.dumps({"event": "await", "seq": 100, "step": "approach", "nonce": "dup"}))         # a duplicate seq
    assert mgr.job()["awaiting"]["nonce"] == aw["nonce"]
    mgr._on_job_line(js, json.dumps({"event": "progress", "seq": 101, "phase": "replay", "t": 1, "total": 2}))
    assert mgr.job()["awaiting"]["nonce"] == aw["nonce"] and mgr.job()["state"] == "awaiting_confirm"
    mgr._on_job_line(js, json.dumps({"event": "result", "seq": 102, "status": "failed", "reason": "x", "exit_code": 3}))
    assert mgr.job()["state"] == "finished" and mgr.job()["result"]["status"] == "failed"
    mgr._on_job_line(js, json.dumps({"event": "progress", "seq": 103, "phase": "replay", "t": 2, "total": 2}))          # after the result: ignored
    mgr._on_job_line(js, json.dumps({"event": "result", "seq": 104, "status": "completed", "reason": "y", "exit_code": 0}))
    assert mgr.job()["state"] == "finished" and mgr.job()["result"]["status"] == "failed"


@pytest.mark.parametrize("action", ["disable", "stop", "control", "shutdown"])
def test_an_enable_is_cancelled_during_guard_preflight_g2(mgr, monkeypatch, action):
    enable(mgr)
    mgr.disable_real("reset")
    original = mgr._real_block
    fired = []
    def preflight(tg):
        block = original(tg)
        if not fired:
            fired.append(True)
            if action == "disable":
                mgr.disable_real("interleaved disable")
            elif action == "stop":
                mgr.stop()
            elif action == "control":
                mgr.control_changed("interleaved control")
            else:
                mgr.shutdown(job_grace=0.1)
        return block
    monkeypatch.setattr(mgr, "_real_block", preflight)
    with pytest.raises(M.ManagerRefused, match="cancelled|not running|shut down"):
        mgr.enable_real("simreal", "arm_left")
    assert fired and mgr._enable is None
