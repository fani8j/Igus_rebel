"""RobotManager with fake job / agent / stack scripts speaking the real JSON protocol (no ROS)."""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import manager as M
from vla_hub.robot import targets as T

FAKES = Path(__file__).resolve().parent / "fakes"
SPEC = {"target": "mock", "arm": "arm_right", "source": {"type": "dataset", "path": "/x/ds", "episode": 0, "signal": "state"}, "speed": 1.0}


def wait_for(pred, timeout=8.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError(f"timeout waiting for {what}")


def group_gone(pgid):
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    raw["targets"]["mock"]["stack_launch"] = [sys.executable, str(FAKES / "fake_stack.py")]
    cfg = tmp_path / "targets.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("FAKE_AGENT_LOG", str(tmp_path / "agent.log"))
    monkeypatch.setenv("FAKE_JOB_LOG", str(tmp_path / "job.log"))
    m = M.RobotManager(cfg, tmp_path / "runs", job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                       agent_argv=[sys.executable, str(FAKES / "fake_agent.py")], stop_term_after_s=0.6, stop_kill_after_s=1.2)
    m.domain_nodes = lambda tg, spin_s=2.0: []
    m._tmp = tmp_path
    yield m
    m.shutdown(job_grace=1.0)


def state(m):
    return m.job()["state"]


def agent_cmds(m):
    p = m._tmp / "agent.log"
    return [json.loads(l[4:]) for l in p.read_text().splitlines() if l.startswith("cmd ")] if p.exists() else []


def test_targets_and_status_of_non_motion_target(mgr):
    t = {x["name"]: x for x in mgr.targets()}
    assert t["mock"]["ros_domain_id"] == 143 and t["mock"]["allow_motion"] is True and t["mock"]["can_start_stack"] is True
    assert t["real"]["ros_domain_id"] == 11 and t["real"]["allow_motion"] is False and t["real"]["can_start_stack"] is False
    assert t["real"]["expected_hardware"] == "Igus/Rebel"
    s = mgr.status("real")
    assert s["available"] is False and "does not allow motion" in s["reason"]
    assert not mgr._agents                                                 # no agent for a non-motion target
    with pytest.raises(M.ManagerRefused):
        mgr.status("nope")


def test_status_starts_the_agent_on_demand_with_the_target_env(mgr):
    assert not mgr._agents
    mgr.status("mock")
    s = wait_for(lambda: mgr.status("mock") if mgr.status("mock").get("agent") else None, what="agent status")
    assert s["available"] and s["agent_running"] and s["agent"]["event"] == "status" and s["job"]["state"] == "idle"
    assert "domain=143" in (mgr._tmp / "agent.log").read_text()          # started with the target's ROS domain
    pid = s["agent_pid"]
    mgr.status("mock")
    assert mgr.status("mock")["agent_pid"] == pid                         # not respawned


def test_plan_returns_the_plan_event_with_offline_env_and_refusals_carry_the_reason(mgr, monkeypatch):
    plan = mgr.plan(SPEC)
    assert plan["duration_s"] == 5.0
    assert plan["env_domain"] is None and plan["env_local"] == "1"        # plan-only jobs never get a ROS domain
    # plan for the real target works offline and still has no domain (never 11)
    real = mgr.plan({**SPEC, "target": "real"})
    assert real["env_domain"] is None
    monkeypatch.setenv("FAKE_MODE", "plan_refuse")
    with pytest.raises(M.ManagerRefused, match="would pass") as e:
        mgr.plan(SPEC)
    assert e.value.detail["suggested_speed"] == 0.8
    assert state(mgr) == "idle"


def test_spec_validation(mgr):
    bad = [{**SPEC, "bogus": 1}, {**SPEC, "arm": "arm_x"}, {**SPEC, "speed": float("nan")}, {**SPEC, "speed": 9}, {**SPEC, "target": "x"},
           {**SPEC, "source": {"type": "dataset"}}, {**SPEC, "source": {"type": "run", "path": "/r", "signal": "state"}},
           {**SPEC, "limits": {"max_vel": 1.0, "bogus": 2}}, {**SPEC, "slice": {"start_s": -1}}]
    for spec in bad:
        with pytest.raises(M.ManagerRefused):
            mgr.start(spec)
    assert state(mgr) == "idle" and not (mgr._tmp / "job.log").exists()   # nothing was started


def test_start_refuses_the_real_target_and_starts_no_process(mgr):
    with pytest.raises(M.ManagerRefused, match="does not allow motion"):
        mgr.start({**SPEC, "target": "real"})
    assert not (mgr._tmp / "job.log").exists() and not mgr._agents and state(mgr) == "idle"
    # the env the manager would use for each target is always the target's own, never domain 11 for mock
    assert T.env_for(mgr._target("mock"))["ROS_DOMAIN_ID"] == "143" and mgr.offline_env().get("ROS_DOMAIN_ID") is None


def full_flow(m, spec=SPEC):
    info = m.start(spec)
    assert re.search(r"/\d{8}_\d{6}_replay_mock$", info["run_dir"]) and Path(info["run_dir"]).parent == m.store
    return info


def await_state(m, st):
    wait_for(lambda: state(m) == st, what=f"state {st} (now {state(m)})")
    return m.job()


def test_state_machine_and_nonce_rules(mgr):
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    aw = j["awaiting"]
    assert aw["step"] == "confirm" and j["plan"]["duration_s"] == 5.0 and "fake job log line 1" in "\n".join(j["log_tail"])
    # wrong nonce / wrong step / nothing pending: ignored, state unchanged, nothing sent to the job
    assert mgr.confirm("confirm", "bad-nonce")["ok"] is False
    assert mgr.confirm("approach", aw["nonce"])["ok"] is False
    time.sleep(0.3)
    assert state(mgr) == "awaiting_confirm" and "approach" not in (mgr._tmp / "job.log").read_text().split("start pid")[1].replace("approach_", "")
    assert "moving" not in (mgr._tmp / "job.log").read_text()
    # a second job can not be started
    with pytest.raises(M.ManagerRefused, match="already running"):
        mgr.start(SPEC)
    with pytest.raises(M.ManagerRefused, match="running"):
        mgr.plan(SPEC)
    assert mgr.confirm("confirm", aw["nonce"])["ok"] is True
    assert mgr.confirm("confirm", aw["nonce"])["ok"] is False             # consumed
    j = await_state(mgr, "approach_wait")
    assert mgr.confirm("approach", j["awaiting"]["nonce"])["ok"]
    await_state(mgr, "approaching")
    assert wait_for(lambda: mgr.job()["last_progress"], what="progress")["phase"] == "approach"
    j = await_state(mgr, "replay_wait")
    assert mgr.confirm("replay", j["awaiting"]["nonce"])["ok"]
    await_state(mgr, "replaying")
    j = await_state(mgr, "finished")
    assert j["result"]["status"] == "completed" and j["result"]["exit_code"] == 0 and j["last_progress"]["phase"] == "replay"
    wait_for(lambda: not mgr.job()["alive"], what="job process gone")
    # after finished a new job may start
    mgr.start(SPEC)
    await_state(mgr, "awaiting_confirm")
    mgr.abort()
    await_state(mgr, "finished")


def test_job_env_is_exactly_the_target_env(mgr, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")                              # a hostile inherited value
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "0")
    full_flow(mgr)
    await_state(mgr, "awaiting_confirm")
    line = next(l for l in (mgr._tmp / "job.log").read_text().splitlines() if l.startswith("start"))
    assert "env_domain=143" in line and "local=1" in line
    assert "domain=143" in (mgr._tmp / "agent.log").read_text()
    mgr.abort()


@pytest.mark.parametrize("target_state", ["planning", "awaiting_confirm", "approaching"])   # replaying: next test
def test_stop_in_every_state_is_fast_cancels_goals_and_ends_stopped(mgr, monkeypatch, target_state):
    monkeypatch.setenv("FAKE_APPROACH_S", "30")
    monkeypatch.setenv("FAKE_REPLAY_S", "30")
    if target_state == "planning":
        monkeypatch.setenv("FAKE_MODE", "slow_start")
        monkeypatch.setenv("FAKE_SLOW", "5")
    info = full_flow(mgr)
    if target_state == "planning":
        wait_for(lambda: (Path(info["run_dir"]) / "log.txt").exists(), what="fake job past its signal setup")
    if target_state != "planning":
        j = await_state(mgr, "awaiting_confirm")
        if target_state != "awaiting_confirm":
            mgr.confirm("confirm", j["awaiting"]["nonce"])
            j = await_state(mgr, "approach_wait")
            mgr.confirm("approach", j["awaiting"]["nonce"])
            await_state(mgr, "approaching") if target_state == "approaching" else None
    assert state(mgr) in ("planning", "awaiting_confirm", "approaching")
    t0 = time.monotonic()
    r = mgr.stop()
    assert time.monotonic() - t0 < 0.2 and r["ok"] and "not an e-stop" in r["note"] and r["job_signalled"]
    j = await_state(mgr, "finished")
    assert j["result"]["status"] == "stopped"
    wait_for(lambda: any(c.get("cmd") == "cancel_all" and c.get("arm") == "all" for c in agent_cmds(mgr)), what="cancel_all at the agent")
    mgr.stop()
    mgr.stop()                                                             # any number of times, in any state (finished)
    assert state(mgr) == "finished"


def test_stop_during_replay_and_new_job_afterwards(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_APPROACH_S", "0.3")
    monkeypatch.setenv("FAKE_REPLAY_S", "30")
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    mgr.confirm("confirm", j["awaiting"]["nonce"])
    j = await_state(mgr, "approach_wait")
    mgr.confirm("approach", j["awaiting"]["nonce"])
    j = await_state(mgr, "replay_wait")
    mgr.confirm("replay", j["awaiting"]["nonce"])
    await_state(mgr, "replaying")
    t0 = time.monotonic()
    mgr.stop()
    assert time.monotonic() - t0 < 0.2
    assert await_state(mgr, "finished")["result"]["status"] == "stopped"
    wait_for(lambda: any(c.get("cmd") == "cancel_all" for c in agent_cmds(mgr)), what="cancel_all at the agent")
    assert all(c["arm"] == "all" for c in agent_cmds(mgr) if c.get("cmd") == "cancel_all")
    monkeypatch.setenv("FAKE_REPLAY_S", "0.3")
    wait_for(lambda: not mgr.job()["alive"])
    mgr.start(SPEC)
    await_state(mgr, "awaiting_confirm")


def test_stop_when_idle_is_a_safe_noop_and_never_blocks(mgr):
    for _ in range(3):
        t0 = time.monotonic()
        r = mgr.stop()
        assert time.monotonic() - t0 < 0.2 and r["ok"] and r["job_signalled"] is False and r["agent_targets"] == []
    mgr.status("mock")
    wait_for(lambda: mgr._agents.get("mock") and mgr._agents["mock"].alive())
    r = mgr.stop()                                                         # idle but an agent runs: cancel_all goes out anyway
    assert r["agent_targets"] == ["mock"]
    wait_for(lambda: any(c.get("cmd") == "cancel_all" for c in agent_cmds(mgr)))


def test_stop_escalates_against_a_job_that_ignores_sigint_and_kills_its_group(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "stubborn")
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    pgid = j["pgid"]
    mgr.stop()
    time.sleep(0.3)
    assert not group_gone(pgid)                                            # SIGINT ignored
    wait_for(lambda: group_gone(pgid), timeout=6, what="group killed by the escalation")         # SIGTERM then SIGKILL to OUR group
    assert await_state(mgr, "finished")["result"]["status"] == "failed"   # no result event: synthesized


def test_job_crash_is_reported_as_failed_with_its_output(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "crash")
    full_flow(mgr)
    j = await_state(mgr, "finished")
    assert j["result"]["status"] == "failed" and j["result"]["exit_code"] == 3 and "boom" in j["result"]["reason"]
    assert any("boom" in l for l in j["proc_tail"])
    monkeypatch.setenv("FAKE_MODE", "normal")
    wait_for(lambda: not mgr.job()["alive"])
    mgr.start(SPEC)                                                        # the manager is usable after a crash
    await_state(mgr, "awaiting_confirm")


@pytest.mark.parametrize("step", ["confirm", "approach", "replay"])
def test_abort_at_each_await_sends_nothing(mgr, monkeypatch, step):
    monkeypatch.setenv("FAKE_APPROACH_S", "0.3")
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    order = ["confirm", "approach", "replay"]
    for s in order[:order.index(step)]:
        j = mgr.job()
        assert mgr.confirm(s, j["awaiting"]["nonce"])["ok"]
        wait_for(lambda: mgr.job()["awaiting"] is not None and mgr.job()["awaiting"]["step"] != s, what="next await")
    wait_for(lambda: mgr.job()["awaiting"] and mgr.job()["awaiting"]["step"] == step)
    moved_before = (mgr._tmp / "job.log").read_text().count("moving")
    assert mgr.abort()["ok"]
    j = await_state(mgr, "finished")
    assert j["result"]["status"] == "stopped" and j["result"]["reason_raw"] == "aborted" and j["result"]["stopped_by"]["kind"] == "abort"
    assert j["result"]["stopped_by"]["step"] == {"confirm": 1, "approach": 2, "replay": 3}[step]
    assert j["result"]["reason"].startswith(f"aborted by the operator at step {j['result']['stopped_by']['step']}")
    assert (mgr._tmp / "job.log").read_text().count("moving") == moved_before        # the aborted step was never started
    assert mgr.abort()["ok"] is False                                                # nothing left to abort


def test_stack_start_refuses_when_the_domain_has_nodes_and_for_real(mgr):
    mgr.domain_nodes = lambda tg, spin_s=2.0: ["/foreign_node", "/other"]
    with pytest.raises(M.ManagerRefused, match="not free") as e:
        mgr.start_stack("mock")
    assert e.value.detail == ["/foreign_node", "/other"] and "/foreign_node" in str(e.value) and mgr._stack_state("mock")["state"] == "none"
    with pytest.raises(M.ManagerRefused, match="never starts a real stack"):
        mgr.start_stack("real")
    assert mgr._stack_state("real")["state"] == "none"


def test_stack_lifecycle_log_tail_and_group_stop(mgr):
    s = mgr.start_stack("mock")
    assert s["state"] == "running"
    wait_for(lambda: "fake stack up" in mgr.stack_log_tail("mock"), what="stack log")
    with pytest.raises(M.ManagerRefused, match="already running"):
        mgr.start_stack("mock")
    pgid = s["pgid"]
    assert s["pid"] == pgid
    r = mgr.stop_stack("mock", int_grace=3.0)
    assert r["group_gone"] and group_gone(pgid) and r["state"] == "exited"
    assert (mgr.store / ".stacks").is_dir()


def test_stack_that_ignores_sigint_is_escalated(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_STACK_STUBBORN", "1")
    s = mgr.start_stack("mock")
    wait_for(lambda: "fake stack up" in mgr.stack_log_tail("mock"))
    t0 = time.monotonic()
    r = mgr.stop_stack("mock", int_grace=0.5)
    assert r["group_gone"] and group_gone(s["pgid"]) and time.monotonic() - t0 < 10


def test_shutdown_leaves_no_child_alive(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_APPROACH_S", "30")
    stack = mgr.start_stack("mock")
    mgr.status("mock")
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    mgr.confirm("confirm", j["awaiting"]["nonce"])
    j = await_state(mgr, "approach_wait")
    mgr.confirm("approach", j["awaiting"]["nonce"])
    await_state(mgr, "approaching")
    wait_for(lambda: mgr._agents["mock"].alive())
    pgids = {"job": mgr._job.proc.pgid, "agent": mgr._agents["mock"].pgid, "stack": stack["pgid"]}
    assert len(set(pgids.values())) == 3 and os.getpgid(0) not in pgids.values()        # each in its own group, never ours
    t0 = time.monotonic()
    left = mgr.shutdown(job_grace=2.0)
    assert time.monotonic() - t0 < 25
    assert left == {"job": False, "plan": False, "agents": [], "stacks": []}
    for name, pg in pgids.items():
        assert group_gone(pg), f"{name} group {pg} still alive"
    with pytest.raises(M.ManagerRefused):
        mgr.start(SPEC)                                                               # a closed manager starts nothing


def test_shutdown_stubborn_job_is_killed(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "stubborn")
    full_flow(mgr)
    j = await_state(mgr, "awaiting_confirm")
    pg = j["pgid"]
    left = mgr.shutdown(job_grace=0.5)
    assert left["job"] is False and group_gone(pg)


def test_only_recorded_groups_are_ever_signalled():
    text = Path(M.__file__).read_text() + (Path(M.__file__).parent / "proc.py").read_text()
    for banned in ("pkill", "killall", "pgrep", "os.kill(", "shell=True"):
        assert banned not in text, banned
    assert "rclpy" not in Path(M.__file__).read_text().replace("no rclpy", "")


def test_start_stack_does_not_count_our_own_agent_as_a_foreign_node(mgr):
    mgr.status("mock")                                                   # starts the agent (a ROS node on the real stack)
    wait_for(lambda: mgr._agents.get("mock") and mgr._agents["mock"].alive(), what="agent")
    mgr.domain_nodes = lambda tg, spin_s=2.0: ["/vla_hub_target_agent"]
    assert mgr.start_stack("mock")["state"] == "running"                 # only our own agent is on the domain: free
    mgr.stop_stack("mock", int_grace=2.0)
    mgr.domain_nodes = lambda tg, spin_s=2.0: ["/vla_hub_target_agent", "/vla_hub_target_agent"]
    with pytest.raises(M.ManagerRefused, match="not free"):             # a second agent (another hub) is foreign
        mgr.start_stack("mock")
    mgr.domain_nodes = lambda tg, spin_s=2.0: ["/vla_hub_target_agent", "/rviz"]
    with pytest.raises(M.ManagerRefused, match="not free"):
        mgr.start_stack("mock")


def test_start_stack_without_our_agent_still_refuses_an_agent_named_node(mgr):
    assert not mgr._agents
    mgr.domain_nodes = lambda tg, spin_s=2.0: ["/vla_hub_target_agent"]
    with pytest.raises(M.ManagerRefused, match="not free"):             # not ours: foreign
        mgr.start_stack("mock")


def test_stopped_by_is_recorded_for_software_stop_abort_and_outside_signal(mgr, monkeypatch):
    monkeypatch.setenv("FAKE_APPROACH_S", "5")
    def start_to_approach():
        mgr.start(SPEC)
        for s in ("confirm", "approach"):
            wait_for(lambda s=s: mgr.job()["awaiting"] and mgr.job()["awaiting"]["step"] == s, what=s)
            assert mgr.confirm(s, mgr.job()["awaiting"]["nonce"])["ok"]
        wait_for(lambda: mgr.job()["state"] == "approaching", what="approaching")
    # 1 software stop while moving; run.json gets patched, the raw reason stays
    start_to_approach()
    rd = Path(mgr.job()["run_dir"])
    (rd / "run.json").write_text(json.dumps({"status": "running", "reason": None}))
    mgr.stop()
    j = await_state(mgr, "finished")
    r = j["result"]
    assert r["status"] == "stopped" and r["stopped_by"]["kind"] == "software_stop" and r["reason"] == "stopped by Software stop" and r["reason_raw"] == "signal"
    assert mgr.flush_records(5.0)                        # D2: run.json is patched by the record thread, not by the pump under the lock
    rec = json.loads((rd / "run.json").read_text())
    assert rec["stopped_by"]["kind"] == "software_stop" and rec["reason"] == "stopped by Software stop" and rec["reason_raw"] == "signal"
    # 2 abort during a goal
    start_to_approach()
    assert mgr.abort()["ok"]
    j = await_state(mgr, "finished")
    assert j["result"]["stopped_by"] == {"kind": "abort", "phase": "approach", "text": "aborted by the operator during the approach"}
    # 3 an outside SIGINT (nobody called stop / abort)
    start_to_approach()
    os.killpg(mgr._job.proc.pgid, signal.SIGINT)
    j = await_state(mgr, "finished")
    assert j["result"]["stopped_by"]["kind"] == "signal" and j["result"]["reason"] == "interrupted (signal)"


@pytest.mark.parametrize("step,n,name,tail", [("confirm", 1, "Confirm", "nothing was sent"), ("approach", 2, "Start approach", "nothing was sent"),
                                              ("replay", 3, "Start replay", "the approach was done and the replay was not started")])
def test_an_unanswered_confirmation_ends_the_job_as_confirm_timeout_not_as_an_operator_abort(mgr, monkeypatch, step, n, name, tail):
    monkeypatch.setenv("FAKE_APPROACH_S", "0.3")
    mgr.await_timeout_s = 60.0
    mgr.start(SPEC)
    for s in ["confirm", "approach", "replay"][:n - 1]:
        wait_for(lambda s=s: mgr.job()["awaiting"] and mgr.job()["awaiting"]["step"] == s, what=s)
        assert mgr.confirm(s, mgr.job()["awaiting"]["nonce"])["ok"]
    wait_for(lambda: mgr.job()["awaiting"] and mgr.job()["awaiting"]["step"] == step, what=step)
    j = mgr.job()
    assert j["await_timeout_s"] == 60.0 and 0 < j["await_remaining_s"] <= 60.0         # the countdown the page shows
    mgr.await_timeout_s = 1.0                                                          # nobody answers
    j = await_state(mgr, "finished")
    r = j["result"]
    assert r["status"] == "stopped" and r["stopped_by"] == {"kind": "confirm_timeout", "step": n, "step_name": step, "timeout_s": 1.0,
                                                            "text": f"confirmation not answered within 1 s at step {n} ({name}): {tail}"}
    assert r["reason"] == r["stopped_by"]["text"] and r["reason_raw"] == "aborted"        # the raw reason is kept
    assert mgr.job()["await_remaining_s"] is None


def test_the_ten_minute_timeout_is_worded_in_minutes_and_an_operator_abort_still_wins_over_a_later_timeout(mgr):
    js = M._Job({}, [], Path("/x"), {}, T.load_targets(T.DEFAULT_CONFIG)["mock"])
    js.abort_t, js.abort_kind, js.abort_where, js.timeout_s = 1.0, "confirm_timeout", {"step": "approach"}, 600.0
    assert M.stopped_by(js)["text"] == "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent"
    mgr.await_timeout_s = 600.0
    mgr.start(SPEC)
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    assert mgr.abort()["ok"]
    j = await_state(mgr, "finished")
    assert j["result"]["stopped_by"]["kind"] == "abort"
