"""Round 4: regression tests for the review findings of REVIEW_4A (guard / lease / path check): F2, F5, F6 / D4, F8, F11 / D2 (in
test_robot_guard_core.py), D1 / F1, D3, D5, D6.  Each fails on the round-3 code."""
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from vla_hub.robot import guard as G
from vla_hub.robot import lease as L
from vla_hub.robot import pathcheck as PC

from support import UUID_A, UUID_B, Clock, FakeProvider, Sink, real_target
from test_robot_guard_core import Harness, h, ready, wait_for                # noqa: F401  (h is a fixture)
from test_robot_lease import OK, PROVEN, STAND_OK, grant, machine


# ------------------------------------------------------------------------------------------------ F2
def test_the_delivery_proof_is_owed_from_the_acceptance_whatever_phase_follows_f2():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "run", 0.1)                                                       # the engine reports the acceptance at t = 0
    obs = {**OK, "status_delivered": False, "uuid_status": None, "uuid_ever_seen": False, "active": []}
    for i in range(7):                                                              # `stopping` / `accept` heartbeats keep the lease alive for 1.4 s ...
        c.advance(0.2)
        m.hb(gen, 2 + i, "stopping" if i % 2 else "accept", 0.2)
        if i < 4:
            assert m.tick(obs) == [] and m.state == "leased", i                    # (within the 1 s since the acceptance: no verdict yet)
        else:
            m.tick(obs)
    assert m.state == "settling" and "status delivery not proven" in m.lease["revoked"]


def test_the_proof_timer_starts_at_the_acceptance_not_at_the_first_tick_f2():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "run", 0.1)
    c.advance(1.5)                                                                  # ticks were late: the first one comes 1.5 s after the acceptance
    m.hb(gen, 2, "accept", 0.1)
    m.tick({**OK, "status_delivered": False, "uuid_status": None, "uuid_ever_seen": False, "active": []})
    assert m.state == "settling" and "not proven" in m.lease["revoked"]


# ------------------------------------------------------------------------------------------------ D1 / F1
def test_after_the_acceptance_a_release_is_free_only_with_a_delivered_array_d1():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "run", 0.1)
    m.tick({**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A]})   # proven (the uuid was RECEIVED)
    m.release(gen, PROVEN)
    nodel = {**OK, "status_delivered": False, "uuid_status": 4, "uuid_ever_seen": True, "active": []}
    c.advance(0.1)
    assert m.tick(nodel) == [] and m.state == "leased" and m.lease["pending_release"]                # status "valid" but nothing delivered: not free
    c.advance(0.1)
    acts = m.tick({**nodel, "status_delivered": True})
    assert m.state == "free" and "lease_end" in [a[1].get("event") for a in acts if a[0] == "report"]


def test_after_the_acceptance_a_settle_gate_needs_a_delivered_array_d1():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "run", 0.1)
    m.revoke("manager stop")
    m.release(gen, {**PROVEN, "stopped": True, "cancel_confirmed": True, "standstill_verified": True})
    obs = {**OK, "status_delivered": False, "uuid_status": 4, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}
    for _ in range(5):
        c.advance(0.2)
        m.tick(obs)
    assert m.state == "settling"                                                                         # not free on facts alone
    c.advance(0.2)
    m.tick({**obs, "status_delivered": True})
    assert m.state == "free"


def test_before_our_goal_was_accepted_facts_are_all_there_is_d1_residual():
    """A goal that was never sent has no status array to wait for (an action server publishes only on a goal change): the release
    proves the end by its own statement plus the facts (valid evidence, controller holding)."""
    m, c = machine()
    gen = grant(m)
    m.release(gen, {"sent": False, "acceptance_known": None, "terminal_status": None, "cancel_confirmed": None, "standstill_verified": None, "stopped": False})
    c.advance(0.1)
    m.tick({**OK, "status_delivered": False, "uuid_status": None, "uuid_ever_seen": False, "active": []})
    assert m.state == "free"


def test_qos_problem_from_the_publishers_qos_in_the_graph_d1():
    N = lambda **k: types.SimpleNamespace(**{a: types.SimpleNamespace(name=b) for a, b in k.items()})      # noqa: E731
    sub = N(reliability="RELIABLE", durability="TRANSIENT_LOCAL")
    assert G.qos_problem(N(reliability="RELIABLE", durability="TRANSIENT_LOCAL"), sub) is None
    assert "BEST_EFFORT" in G.qos_problem(N(reliability="BEST_EFFORT", durability="TRANSIENT_LOCAL"), sub)
    assert "VOLATILE" in G.qos_problem(N(reliability="RELIABLE", durability="VOLATILE"), sub)
    assert G.qos_problem(N(reliability="BEST_EFFORT", durability="VOLATILE"), N(reliability="BEST_EFFORT", durability="VOLATILE")) is None
    assert G.qos_problem(N(reliability="UNKNOWN", durability="UNKNOWN"), sub) is None                  # not stated: the incompatible-QoS event covers it


def test_a_publisher_that_cannot_reach_our_subscription_never_makes_the_status_valid_d1():
    t = G.StatusTracker()
    t.observe(0.0, [b"a"], "the status publisher is VOLATILE but our subscription is TRANSIENT_LOCAL")
    for k in range(1, 200):                                                          # 100 s with the publisher present: elapsed time proves nothing
        t.observe(k * 0.5, [b"a"], "the status publisher is VOLATILE but our subscription is TRANSIENT_LOCAL")
        assert not t.valid(k * 0.5) and t.t is None
    assert "VOLATILE" in t.why_invalid()
    t.observe(100.0, [b"a"], None)                                                   # fixed (e.g. the publisher was replaced by a compatible one)
    assert t.valid(100.0)


def test_an_incompatible_qos_event_of_the_subscription_invalidates_the_evidence_until_the_next_generation_d1():
    t = G.StatusTracker()
    t.observe(0.0, [b"a"])
    t.observe(3.0, [b"a"])
    assert t.valid(3.0)
    t.note_incompatible_qos("incompatible QoS (policy 2, total 1)")
    t.observe(3.5, [b"a"])
    assert not t.valid(3.5) and "incompatible" in t.why_invalid()
    g = t.generation
    t.observe(4.0, [b"b"])                                                           # a new publisher: new generation, new subscription
    assert t.generation == g + 1 and t.incompatible is None
    t.observe(6.5, [b"b"])
    assert t.valid(6.5)


def test_delivery_is_recorded_per_generation_and_never_manufactured_d1():
    t = G.StatusTracker()
    t.observe(0.0, [b"a"])
    t.observe(5.0, [b"a"])
    assert t.valid(5.0) and t.delivered is False                                     # facts say valid; nothing was delivered (no goal yet)
    t.on_array({UUID_A: 2}, 5.1)
    assert t.delivered is True
    t.observe(5.2, [b"b"])                                                           # the publisher changed: the delivery record is gone
    assert t.delivered is False and t.goals == {}


def test_a_stalled_publisher_query_invalidates_the_status_evidence_d1():
    t = G.StatusTracker()
    t.observe(0.0, [b"a"])
    t.observe(3.0, [b"a"])
    assert t.valid(3.0)
    t.stalled("the status publisher query is not current")
    assert not t.valid(3.1) and "not current" in t.why_invalid()
    t.observe(3.2, [b"a"])                                                           # the query answers again, same publisher: valid again
    assert t.valid(3.2)


def _ros_stub(tmp=None):
    ev = G.RosEvidence.__new__(G.RosEvidence)
    ev.tg = real_target()
    ev.arms = list(ev.tg.arms)
    ev.status_trk = {a: G.StatusTracker() for a in ev.arms}
    ev.seen = {a: {} for a in ev.arms}
    ev._pubinfo = {}
    ev.problem = None
    ev.stq = types.SimpleNamespace(reliability=types.SimpleNamespace(name="RELIABLE"), durability=types.SimpleNamespace(name="TRANSIENT_LOCAL"))
    ev.fut_lc = ev.fut_hw = None
    ev.t_lc = ev.t_hw = 0.0
    ev.next_lc = ev.next_hw = 1e18
    ev.cancels = []
    ev.new_subs = []
    ev._new_status_sub = lambda a: ev.new_subs.append(a)

    def boom(*a, **k):
        raise AssertionError("a synchronous graph call on the guard loop")

    ev.node = types.SimpleNamespace(get_publishers_info_by_topic=boom, count_publishers=boom, get_node_names_and_namespaces=boom,
                                    get_client_names_and_types_by_node=boom)
    ev.rclpy = types.SimpleNamespace(spin_once=lambda node, timeout_sec=0: None)
    return ev


def test_the_loop_makes_no_graph_call_and_only_consumes_the_worker_result_d4_f6():
    ev = _ros_stub()
    spec_a = {a: ev.tg.arms[a] for a in ev.arms}
    now = time.monotonic()
    pub = types.SimpleNamespace(reliability=types.SimpleNamespace(name="RELIABLE"), durability=types.SimpleNamespace(name="TRANSIENT_LOCAL"))
    ev._pubinfo = {a: {"t": now, "pubs": [(b"gid-" + a.encode(), pub)], "error": None} for a in ev.arms}
    ev.spin(0.0)                                                                     # must not raise: every graph call of the stub raises
    assert all(ev.status_trk[a].gid == b"gid-" + a.encode() for a in ev.arms)
    # no answer yet / an old answer / an error: the evidence is invalid, not carried forward
    ev._pubinfo = {}
    ev.spin(0.0)
    assert all(not ev.status_trk[a].valid(time.monotonic()) and "not current" in ev.status_trk[a].why_invalid() for a in ev.arms)
    ev._pubinfo = {a: {"t": time.monotonic() - 5.0, "pubs": [(b"x", pub)], "error": None} for a in ev.arms}
    ev.spin(0.0)
    assert all("not current" in ev.status_trk[a].why_invalid() for a in ev.arms)


def test_a_qos_incompatible_publisher_seen_by_the_loop_is_invalid_d1():
    ev = _ros_stub()
    bad = types.SimpleNamespace(reliability=types.SimpleNamespace(name="RELIABLE"), durability=types.SimpleNamespace(name="VOLATILE"))
    for k in range(4):
        now = time.monotonic() + k * 3.0
        ev._pubinfo = {a: {"t": time.monotonic(), "pubs": [(b"g", bad)], "error": None} for a in ev.arms}
        ev.spin(0.0)
        for a in ev.arms:
            ev.status_trk[a].since = (ev.status_trk[a].since or 0) - 10.0              # as if the publisher had been there for a long time
    assert all(not ev.status_trk[a].valid(time.monotonic()) and "VOLATILE" in ev.status_trk[a].why_invalid() for a in ev.arms)


def test_hardware_summary_uses_the_graph_workers_nodes_not_a_graph_call_d4():
    ev = _ros_stub()
    ev.hwcomps = {"components": [], "error": "x"}
    ev.graph = {"t": 1.0, "nodes": ["/a", "/b"]}
    s = ev.hardware_summary()
    assert s["nodes"] == ["/a", "/b"] and s["node_count"] == 2


def test_status_history_and_array_size_are_bounded_d4():
    ev = _ros_stub()
    arm = ev.arms[0]
    ev.status_cur = {arm: "gen"}
    ev.status_trk[arm].observe(0.0, [b"a"])

    def msg(entries):
        return types.SimpleNamespace(status_list=[types.SimpleNamespace(goal_info=types.SimpleNamespace(goal_id=types.SimpleNamespace(uuid=list(u.bytes))), status=st)
                                                  for u, st in entries])

    import uuid as _u
    for i in range(G.MAX_SEEN_PER_ARM + 300):                                       # a long-lived generation: one terminal goal after the other
        ev._on_status(arm, "gen", msg([(_u.uuid4(), 4)]))
    assert len(ev.seen[arm]) <= G.MAX_SEEN_PER_ARM
    ev._on_status(arm, "gen", msg([(_u.UUID(UUID_A), 2)]))
    assert UUID_A in ev.seen[arm] and ev.status_trk[arm].goals == {UUID_A: 2}
    big = msg([(_u.uuid4(), 4) for _ in range(G.MAX_STATUS_GOALS + 1)])
    ev.status_trk[arm].t = 1.0
    ev._on_status(arm, "gen", big)                                                  # an unbounded array is not iterated and not trusted
    assert ev.status_trk[arm].t is None and "not trusted" in ev.status_trk[arm].overflow and len(ev.seen[arm]) <= G.MAX_SEEN_PER_ARM


# ------------------------------------------------------------------------------------------------ F5
def _core(tg=None, sink=None):
    clk = Clock()
    tg = tg or real_target()
    sink = sink or Sink()
    return G.GuardCore(tg, FakeProvider(tg, clk), sink, None, clock=clk), clk, sink


def test_a_malformed_escalate_is_never_a_weaker_stop_f5():
    core, clk, sink = _core()
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    core.handle_cmd({"cmd": "stop", "escalate": "yes"})
    assert core.machine.state == "settling" and core.machine.lease["escalate"] is True               # fail closed: the strongest stop of that arm
    ev = sink.events("cmd_malformed")
    assert ev and "escalate must be true or false" in ev[-1]["problems"][0] and ev[-1]["action"].startswith("executed fail-closed")
    sr = sink.events("stop_result")
    assert sr and sr[-1]["escalate"] is True


@pytest.mark.parametrize("bad", [{"epoch": "1"}, {"epoch": True}, {"epoch": 1.5}, {"arm": "arm_x"}, {"arm": ["arm_left"]}, {"ttl_s": True}, {"ttl_s": float("nan")},
                                 {"ttl_s": -1}, {"ttl_s": 7200}, {"ttl_s": "600"}, {"surprise": 1}])
def test_a_malformed_enable_is_rejected_field_by_field_f5(bad):
    core, clk, sink = _core()
    cmd = {"cmd": "enable", "epoch": 1, "arm": "arm_left", "ttl_s": 600}
    cmd.update(bad)
    core.handle_cmd(cmd)
    res = sink.events("enable_result")
    assert res and res[-1]["ok"] is False and "malformed enable command" in res[-1]["reason"] and sink.events("cmd_malformed")
    assert core.pending == [] and core.machine.enabled is None


@pytest.mark.parametrize("bad", [{"pid": 0}, {"pid": "5"}, {"pid": True}, {"secret": 5}, {"secret": ""}, {"secret": "x" * 201}, {"node": "relative"}, {"node": 7}, {"extra": 1}])
def test_a_malformed_job_registration_is_rejected_and_reported_f5(bad):
    core, clk, sink = _core()
    cmd = {"cmd": "job", "pid": 123, "secret": "s", "node": "/replay_episode"}
    cmd.update(bad)
    core.handle_cmd(cmd)
    assert core.job is None and sink.events("cmd_malformed")


def test_unknown_and_non_text_commands_are_reported_f5():
    core, clk, sink = _core()
    for c in ({"cmd": "format_disk"}, {"cmd": 5}, {"cmd": None}, {}):
        core.handle_cmd(c)
    assert len(sink.events("cmd_malformed")) == 4 and core.machine.state == "free"


def test_a_disable_with_a_garbled_reason_still_disables_f5():
    core, clk, sink = _core()
    core.machine.enable(1, "arm_left", 600)
    core.handle_cmd({"cmd": "disable", "reason": 5})
    assert core.machine.enabled is None and sink.events("cmd_malformed")[-1]["action"].startswith("executed fail-closed")


# ------------------------------------------------------------------------------------------------ D3
def _full_pipe_file():
    r, w = os.pipe()
    os.set_blocking(w, False)
    try:
        while True:
            os.write(w, b"x" * 4096)
    except BlockingIOError:
        pass
    os.set_blocking(w, True)                                                        # now every further write blocks
    return r, os.fdopen(w, "w")


def test_a_full_stderr_pipe_cannot_stop_the_guard_d3(monkeypatch):
    r, fh = _full_pipe_file()
    monkeypatch.setattr(sys, "stderr", fh)
    try:
        core, clk, sink = _core()
        done = threading.Event()

        def run():
            for i in range(5):
                clk.advance(2.0)
                core.core_error("evidence", RuntimeError("boom"))
            core.step(spin=False)
            done.set()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        assert done.wait(3.0), "the guard blocked writing to a full stderr pipe"
        assert core.errors == 5
    finally:
        os.close(r)
        monkeypatch.undo()


def test_a_closed_stderr_cannot_raise_out_of_the_error_handler_d3(monkeypatch):
    fh = open(os.devnull, "w")
    fh.close()
    monkeypatch.setattr(sys, "stderr", fh)
    core, clk, sink = _core()
    for i in range(3):
        clk.advance(2.0)
        core.core_error("evidence", RuntimeError("boom"))                          # used to raise ValueError from print(...)
    assert core.errors == 3
    core.provider.evidence = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("evidence broke"))
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    for _ in range(40):                                                              # reconciliation continues: the heartbeat never comes, the lease is revoked
        clk.advance(0.1)
        core.step(spin=False)
    assert core.machine.state == "settling"


# ------------------------------------------------------------------------------------------------ D5
def test_complete_messages_left_in_the_buffer_are_processed_without_new_socket_data_d5(h):
    c, gen = ready(h)                                                               # a granted lease on an authenticated connection
    n = G.MAX_MSGS_PER_CONN_STEP + 5
    lines = [json.dumps({"t": "hb", "gen": gen, "seq": i + 1, "phase": "presend", "el_s": 0.1}) for i in range(n - 1)]
    lines.append(json.dumps({"t": "release", "gen": gen, "outcome": {"sent": False}}))             # the 25th message: behind the per-step bound
    c.sock.sendall(("\n".join(lines) + "\n").encode())                                                # ONE write, nothing more is ever sent
    wait_for(lambda: h.core.machine.state == "free", timeout=3.0, what="the release behind the first 20 messages")
    assert not [o for o in h.out.events("revoked")]
    assert h.core.machine.lease["outcome"] == {"sent": False}


# ------------------------------------------------------------------------------------------------ D6
class _Msg:
    def __init__(self, names, positions):
        self.name, self.position = names, positions


def test_a_nan_joint_update_invalidates_the_cached_position_d6():
    src = PC.StateSource.__new__(PC.StateSource)
    src.pos, src.rx, src.spin = {}, {}, lambda dt: time.sleep(dt)
    src._cb(_Msg(["j1", "j2"], [0.1, 0.2]))
    names, pos = src.snapshot(["j1", "j2"], wait_s=0.5)
    assert names == ["j1", "j2"] and pos == [0.1, 0.2]
    src._cb(_Msg(["j1", "j2"], [float("nan"), 0.25]))                               # a newer, explicitly invalid value for j1
    with pytest.raises(PC.PathCheckError, match="missing"):
        src.snapshot(["j1", "j2"], wait_s=0.1)                                       # the old finite j1 (still < 0.3 s old) must NOT be used
    src._cb(_Msg(["j1", "j2"], [0.3, 0.25]))
    assert src.snapshot(["j1", "j2"], wait_s=0.5)[1] == [0.3, 0.25]


# ------------------------------------------------------------------------------------------------ F8
def test_one_lock_directory_per_machine_whatever_exists_at_start_f8(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", None)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg"))
    d1 = G.runtime_dir()
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    assert d1 == G.runtime_dir() == Path(f"/tmp/vla_hub-{os.getuid()}")             # not /run/user/<uid>/vla_hub, however the machine looks at the start


def test_a_guard_of_the_older_layout_still_excludes_a_new_one_f8(monkeypatch, tmp_path):
    import fcntl
    base = tmp_path / "canon"
    legacy = tmp_path / "legacy"
    legacy.mkdir(mode=0o700)
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base))
    monkeypatch.setattr(G, "legacy_lock_dir", lambda: legacy)
    old = open(legacy / "arm-left.lock", "a+")                                      # an old-style guard holds the arm in the directory it used
    fcntl.flock(old.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(RuntimeError, match="already owns the physical left arm"):
            G.lock_arms(["left"])
    finally:
        old.close()
    for f in G.lock_arms(["left"]):
        f.close()


def test_lock_arms_asks_for_the_legacy_directory_once_round5(monkeypatch, tmp_path):
    base = tmp_path / "canon"
    legacy = tmp_path / "legacy"
    legacy.mkdir(mode=0o700)
    calls = []
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base))
    monkeypatch.setattr(G, "legacy_lock_dir", lambda: calls.append(1) or legacy)
    for f in G.lock_arms(["left", "right"]):
        f.close()
    assert len(calls) == 1
