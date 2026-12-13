"""GuardCore + LeaseClient over a REAL Unix socket with a fake evidence provider (no ROS): authentication, grant, heartbeat, revoke,
cancel by uuid, release outcomes, intruders - the deterministic race tests of the lease protocol."""
import json
import os
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path

import pytest

from vla_hub.robot import guard as G
from vla_hub.robot import guard_client as GC
from vla_hub.robot import lease as L

from support import UUID_A, UUID_B, Clock, FakeProvider, Sink, good_ev, real_target

SECRET = "s3cret-" + "x" * 30
NODE = "/replay_episode"


def wait_for(pred, timeout=5.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


class Harness:
    def __init__(self, uid=None):
        self.dir = Path(tempfile.mkdtemp(prefix="vg", dir="/tmp"))
        self.path = self.dir / "g.sock"
        self.tg = real_target()
        self.prov = FakeProvider(self.tg, time.monotonic)
        self.out = Sink()
        self.srv = G.bind_socket(self.path)
        self.core = G.GuardCore(self.tg, self.prov, self.out, self.srv, uid=uid)
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.clients = []

    def _loop(self):
        while not self.stop.is_set():
            if self.paused.is_set():
                time.sleep(0.005)
                continue
            with self.lock:
                self.core.step(spin=False)
            time.sleep(0.002)

    def cmd(self, **c):
        self.core.cmds.put(c)

    def enable(self, epoch=1, arm="arm_left", ttl=600):
        self.cmd(cmd="enable", epoch=epoch, arm=arm, ttl_s=ttl)
        r = wait_for(lambda: [o for o in self.out.events("enable_result") if o["epoch"] == epoch], what="enable_result")[-1]
        return r

    def job(self, pid=None):
        self.cmd(cmd="job", pid=pid or os.getpid(), secret=SECRET, node=NODE)
        wait_for(lambda: self.core.job is not None, what="job registered")

    def client(self, secret=SECRET, node=NODE, connect=True):
        c = GC.LeaseClient(self.path, secret, os.getpid(), node)
        self.clients.append(c)
        if connect:
            c.connect()
        return c

    def close(self):
        self.stop.set()
        self.thread.join(2)
        for c in self.clients:
            c.close()
        self.srv.close()


@pytest.fixture
def h():
    x = Harness()
    yield x
    x.close()


def ready(h, arm="arm_left"):
    r = h.enable(1, arm)
    assert r["ok"], r
    h.job()
    c = h.client()
    gen = c.acquire(arm, UUID_A, "replay")
    return c, gen


def test_runtime_dir_and_socket_modes(tmp_path, monkeypatch):
    base = Path(tempfile.mkdtemp(prefix="xd", dir="/tmp"))
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base / "vla_hub"))
    d = G.runtime_dir()
    assert d == base / "vla_hub" and stat.S_IMODE(d.stat().st_mode) == 0o700
    s = G.bind_socket(G.socket_path("t"))
    assert stat.S_IMODE(G.socket_path("t").stat().st_mode) == 0o600
    with pytest.raises(RuntimeError, match="another live guard"):
        G.bind_socket(G.socket_path("t"))                                    # a second live guard on the same socket is refused
    s.close()
    G.bind_socket(G.socket_path("t")).close()                                  # a stale file is replaced
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", None)
    d1 = G.runtime_dir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/somewhere-else")                       # F8: the environment is ignored
    assert G.runtime_dir() == d1 == Path(f"/tmp/vla_hub-{os.getuid()}")                # round 4: ONE directory, whether /run/user/<uid> exists or not


def test_runtime_dir_refuses_a_symlink_or_foreign_directory(monkeypatch, tmp_path):
    base = tmp_path / "x"
    base.mkdir()
    (base / "real").mkdir()
    os.symlink(base / "real", base / "vla_hub")
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base / "vla_hub"))
    with pytest.raises(OSError):
        G.runtime_dir()


def test_arm_flock_is_exclusive_per_physical_arm(monkeypatch):
    base = Path(tempfile.mkdtemp(prefix="xd", dir="/tmp"))
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base / "vla_hub"))
    a = G.lock_arms(["left", "right"])
    with pytest.raises(RuntimeError, match="another motion guard .* owns the physical left arm"):
        G.lock_arms(["left"])                                                  # an aliasing target can never also have a guard
    with pytest.raises(RuntimeError, match="right arm"):
        G.lock_arms(["right"])
    for f in a:
        f.close()
    for f in G.lock_arms(["left", "right"]):                                   # released with the guard
        f.close()


def test_hello_needs_the_secret_the_pid_the_node_and_our_uid(h):
    with pytest.raises(GC.LeaseError):                                         # no job registered yet
        h.client()
    h.job()
    with pytest.raises(GC.LeaseError, match="refused"):
        h.client(secret="wrong")
    with pytest.raises(GC.LeaseError, match="refused"):
        h.client(node="/some_other_node")                                      # the manager announced /replay_episode
    h.cmd(cmd="job", pid=os.getpid() + 12345, secret=SECRET, node=NODE)
    time.sleep(0.05)
    with pytest.raises(GC.LeaseError, match="refused"):                         # peer pid is not the announced job pid
        h.client()
    h.job()
    c = h.client()                                                             # the right one is welcome
    assert h.core.job["node"] == NODE and h.core.job["conn"] is not None
    with pytest.raises(GC.LeaseError):                                         # a second hello for the same job is refused
        h.client()
    text = json.dumps(h.out.objs)
    assert SECRET not in text                                                  # the secret is never emitted


def test_a_peer_with_another_uid_is_dropped_at_accept():
    x = Harness(uid=os.getuid() + 1)
    try:
        x.job()
        with pytest.raises(GC.LeaseError):
            x.client()
    finally:
        x.close()


def test_an_unauthenticated_peer_gets_nothing(h):
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(h.path))
    s.sendall(b'{"t":"acquire","arm":"arm_left","goal_uuid":"%s","label":"x"}\n' % UUID_A.encode())
    s.settimeout(2)
    assert b"not authenticated" in s.recv(1000) and h.core.machine.state == "free"
    s.close()


def test_acquire_is_denied_unless_enabled_and_authority_ok(h):
    h.job()
    c = h.client()
    with pytest.raises(GC.LeaseDenied, match="not enabled"):
        c.acquire("arm_left", UUID_A, "replay")
    assert h.enable(1)["ok"]
    h.prov.mut.append(lambda ev: ev["graph"]["traj_pubs"].__setitem__("arm_right", ["/intruder"]))
    with pytest.raises(GC.LeaseDenied, match="trajectory_publishers"):
        c.acquire("arm_left", UUID_A, "replay")
    h.prov.mut.clear()
    with pytest.raises(GC.LeaseDenied, match="enabled for arm_left"):
        c.acquire("arm_right", UUID_A, "replay")
    assert c.acquire("arm_left", UUID_A, "replay") == 1
    with pytest.raises(GC.LeaseDenied, match="lease is"):                       # one lease at a time
        c.acquire("arm_left", UUID_B, "approach")


def test_enable_is_refused_with_the_named_check_for_each_intruder(h):
    cases = [(lambda ev: ev["graph"]["nodes"].append("/dual_cut_coordinator"), "forbidden_nodes"),
             (lambda ev: ev["graph"]["traj_pubs"].__setitem__("arm_left", ["/x"]), "trajectory_publishers"),
             (lambda ev: ev["graph"]["fjt_clients"].__setitem__("arm_right", ["/x"]), "goal_clients"),
             (lambda ev: ev["status"]["arm_right"]["goals"].__setitem__(UUID_B, 2), "foreign_goals"),
             (lambda ev: ev["other_arm"]["arm_right"].update(still=False, detail="moving"), "other_arm_still")]
    for i, (mut, name) in enumerate(cases, start=1):
        h.prov.mut[:] = [mut]
        r = h.enable(i)
        assert r["ok"] is False and name in r["reason"] and any(c["name"] == name and not c["ok"] for c in r["checks"]), (name, r)
    assert h.core.machine.enabled is None


def test_full_lease_heartbeat_release_free(h):
    c, gen = ready(h)
    assert h.prov.lease_started == ["arm_left"] and gen == 1
    for i in range(5):
        assert c.tick("run", 0.1 * i) is None
        time.sleep(0.12)
    assert wait_for(lambda: c.n_ok >= 3 or (c.tick("run", 1.0) is None and c.n_ok >= 3), what="ok replies")
    h.prov.set_status("arm_left", UUID_A, 4)
    assert c.release(gen, {"sent": True, "acceptance_known": True, "terminal_status": 4, "cancel_confirmed": None,
                           "standstill_verified": None, "stopped": False})
    wait_for(lambda: h.core.machine.state == "free", what="free")
    assert h.core.machine.enabled is not None and h.out.events("lease_end")                 # the enable stays on for the replay lease
    c2 = c.acquire("arm_left", UUID_B, "replay")
    assert c2 == 2


def test_no_heartbeat_revokes_cancels_by_uuid_and_the_job_learns_it(h):
    c, gen = ready(h)
    assert c.tick("accept", 0.0) is None
    t0 = time.monotonic()
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert 0.4 <= time.monotonic() - t0 <= 1.2
    assert "no heartbeat" in h.core.machine.lease["revoked"]
    wait_for(lambda: ("uuid", "arm_left", UUID_A) in h.prov.cancels, what="cancel by uuid")
    assert ("all", "arm_left", None) not in h.prov.cancels                                  # never a cancel-all without the operator's stop
    reason = wait_for(lambda: c.tick("run", 1.0), what="job notified")
    assert "revoked" in reason
    assert h.core.machine.enabled is None and h.out.events("disabled")


def test_socket_closed_without_release_revokes(h):
    c, gen = ready(h)
    c.close()
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert "socket closed" in h.core.machine.lease["revoked"]
    wait_for(lambda: ("uuid", "arm_left", UUID_A) in h.prov.cancels, what="cancel")


def test_job_process_gone_revokes(h):
    h.enable(1)
    child = os.fork()
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    h.job()
    c = h.client()
    c.acquire("arm_left", UUID_A, "replay")
    h.core.sender["pid"], h.core.sender["pidfd"] = child, None                    # the pid the guard watches is dead (reaped)
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert "job process is gone" in h.core.machine.lease["revoked"]


def test_authority_failure_while_leased_revokes_and_cancels(h):
    c, gen = ready(h)
    c.tick("run", 0.0)
    h.prov.mut.append(lambda ev: ev["graph"]["nodes"].append("/dual_cut_coordinator"))
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert "forbidden_nodes" in h.core.machine.lease["revoked"]
    wait_for(lambda: ("uuid", "arm_left", UUID_A) in h.prov.cancels, what="cancel")
    reason = wait_for(lambda: c.tick("run", 0.5), what="job notified")
    assert "forbidden_nodes" in reason


def test_foreign_goal_on_the_other_arm_while_leased_revokes(h):
    c, gen = ready(h)
    h.prov.set_status("arm_right", UUID_B, 2)
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert "foreign_goals" in h.core.machine.lease["revoked"]


def test_the_other_arm_moving_while_leased_revokes(h):
    c, gen = ready(h)
    h.prov.mut.append(lambda ev: ev["other_arm"]["arm_right"].update(deviation_deg=1.2, still=False))
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert "other_arm_still" in h.core.machine.lease["revoked"]


def test_manager_stop_revokes_and_escalates_to_cancel_all_of_that_arm_only(h):
    c, gen = ready(h)
    h.prov.set_status("arm_left", UUID_A, 2)                                       # the goal stays EXECUTING: the cancel does not take
    h.cmd(cmd="stop", escalate=True)
    r = wait_for(lambda: h.out.events("stop_result"), what="stop result")[-1]
    assert "cancel by goal id" in r["message"] and r["state"] == "settling"
    wait_for(lambda: ("all", "arm_left", None) in h.prov.cancels, timeout=5, what="escalation")
    assert all(x[1] == "arm_left" for x in h.prov.cancels) and h.prov.cancels[0] == ("uuid", "arm_left", UUID_A)
    t_first = h.prov.cancels.index(("uuid", "arm_left", UUID_A))
    assert h.prov.cancels.index(("all", "arm_left", None)) > t_first
    # the goal ends and the arm is still: resolved
    h.prov.set_status("arm_left", UUID_A, 5)
    wait_for(lambda: h.core.machine.state == "free", what="resolved")
    rep = h.out.events("revoked")[-1]
    assert rep["terminal_seen"] and rep["standstill_verified"] and rep["time_to_standstill_s"] == 0.4 and rep["travel_after_stop_deg"] == 0.3


def test_stop_without_a_lease_reports_no_hub_motion(h):
    h.enable(1)
    h.cmd(cmd="stop", escalate=True)
    r = wait_for(lambda: h.out.events("stop_result"), what="stop result")[-1]
    assert r["message"] == "no hub motion to stop" and h.prov.cancels == []


def test_acknowledgement_after_the_revocation_is_cancelled_by_uuid_and_unresolved_until_terminal(h):
    """The goal is revoked before it is acknowledged; it shows up on the status topic LATER: the guard keeps cancelling by uuid."""
    c, gen = ready(h)
    h.cmd(cmd="disable", reason="operator")
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    n0 = len([x for x in h.prov.cancels if x[0] == "uuid"])
    time.sleep(1.3)
    n1 = len([x for x in h.prov.cancels if x[0] == "uuid"])
    assert n1 > n0 >= 1                                                           # not seen at all yet: still cancelling every second
    h.prov.set_status("arm_left", UUID_A, 1)                                       # the late acknowledgement: ACCEPTED
    wait_for(lambda: h.core.machine.state == "settling" and h.core.machine.lease["n_cancel"] > n1, what="more cancels")
    assert h.core.machine.state == "settling"                                      # an active goal blocks resolution
    h.prov.set_status("arm_left", UUID_A, 5)
    wait_for(lambda: h.core.machine.state == "free", what="free")


def test_release_without_proof_is_unresolved_and_keeps_cancelling(h):
    c, gen = ready(h)
    c.release(gen, {"sent": True, "acceptance_known": False, "terminal_status": None, "cancel_confirmed": None,
                    "standstill_verified": None, "stopped": False})
    wait_for(lambda: h.core.machine.state == "settling", what="settling")
    wait_for(lambda: ("uuid", "arm_left", UUID_A) in h.prov.cancels, what="cancel")
    assert h.core.machine.enabled is None
    with pytest.raises(GC.LeaseDenied):
        c.acquire("arm_left", UUID_B, "x")


def test_client_stops_after_the_guard_stops_answering(h):
    """Dropped `ok` replies: the guard loop is frozen; the job's tick returns a reason once 0.5 s passed without an answer."""
    h.enable(1)
    h.job()
    now = [100.0]
    c = GC.LeaseClient(h.path, SECRET, os.getpid(), NODE, clock=lambda: now[0])
    h.clients.append(c)
    c.connect()
    c.acquire("arm_left", UUID_A, "replay")
    assert c.tick("run", 0.0) is None
    wait_for(lambda: (c.tick("run", 0.0), c.n_ok)[1] >= 1, what="first ok")
    h.paused.set()
    time.sleep(0.05)
    outs = []
    for i in range(1, 12):
        now[0] += 0.1
        outs.append(c.tick("run", 0.1 * i))
    assert outs[0] is None and outs[3] is None
    assert outs[-1] and "no answer from the guard" in outs[-1]
    first = next(i for i, o in enumerate(outs) if o)
    assert 4 <= first <= 6                                                          # > 0.5 s


def test_tick_never_blocks_even_when_the_guard_does_not_read(h):
    c, gen = ready(h)
    h.paused.set()
    t0 = time.monotonic()
    for i in range(5000):
        c.tick("run", float(i))
        c.last_hb = -1e9                                                            # force a heartbeat line every call
    assert time.monotonic() - t0 < 2.0                                              # bounded send buffer, no blocking
    assert c.dead and "send buffer" in c.dead


def test_guard_death_is_seen_by_the_job(h):
    c, gen = ready(h)
    h.stop.set()
    h.thread.join(2)
    h.srv.close()
    for conn in list(h.core.conns):
        conn.sock.close()
    reason = wait_for(lambda: c.tick("run", 0.1), what="job sees the guard gone")
    assert "guard" in reason


def test_manager_stdin_eof_revokes_and_the_guard_exits_after_reconciling(h):
    c, gen = ready(h)
    h.cmd(cmd="eof")
    wait_for(lambda: h.core.machine.state == "settling", what="revocation")
    assert not h.core.exited
    h.prov.set_status("arm_left", UUID_A, 5)
    wait_for(lambda: h.core.exited, what="exit after reconcile")
    assert h.core.machine.state == "free"


def test_a_guard_that_is_not_free_never_exits_on_its_deadline_and_exits_once_free(h):
    """D2: shutdown requested while settling: still alive after the (reconcile) deadline; exits by itself once the lease is free."""
    c, gen = ready(h)
    h.stop.set()
    h.thread.join(2)
    clk = Clock()
    core = G.GuardCore(h.tg, h.prov, Sink(), None, clock=clk)
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    core.begin_shutdown("quit command")
    assert core.machine.state == "settling" and core.shutdown_deadline is not None
    for _ in range(300):                                                           # 30 s past the 20 s reconcile deadline
        clk.advance(0.1)
        core.step(spin=False)
    assert core.exited is False and core.machine.state == "settling"
    assert core.healthy()[0] is False
    h.prov.set_status("arm_left", UUID_A, 5)
    clk.advance(0.5)
    core.step(spin=False)
    clk.advance(0.5)
    core.step(spin=False)
    assert core.machine.state == "free" and core.exited is True


def test_the_guard_survives_a_dead_stdout(h):
    """Writer errors are ignored: a LineWriter whose reader vanished marks itself broken, emit returns False, the guard keeps working."""
    c, gen = ready(h)
    r, w = os.pipe()
    h.core.out = G.LineWriter(os.fdopen(w, "w"))
    os.close(r)                                                                      # the manager's end of the pipe is gone
    for _ in range(50):
        h.core.emit({"event": "x"})
        time.sleep(0.01)
        if h.core.out.broken:
            break
    assert h.core.out.broken and h.core.emit({"event": "y"}) is None                 # emit swallows it
    h.cmd(cmd="stop", escalate=False)
    wait_for(lambda: h.core.machine.state == "settling", what="the lease is still managed (stop works) with a dead stdout")
    assert h.thread.is_alive() and not h.core.exited


def test_a_stalled_job_that_sends_late_is_still_covered_and_cancelled(h):
    """D1 at socket level: granted, then the job stalls (no hb, no release, socket open), the guard revokes; far longer than 30 s of the
    injected sender-gone-free clock later the lease is still settling and still cancelling; the goal then appears (late send) and is
    cancelled by uuid; only after job_gone evidence + terminal + standstill does the lease become free."""
    c, gen = ready(h)
    wait_for(lambda: h.core.machine.state == "settling", what="revocation by missing heartbeat")
    base = len([x for x in h.prov.cancels if x[0] == "uuid"])
    # emulate 100 s of stall with the machine clock (a late sender is alive: socket open, pid alive)
    m = h.core.machine
    h.paused.set()
    time.sleep(0.05)
    t0 = m.clock()
    clk = Clock(t0)
    m.clock = clk
    cancels = 0
    for _ in range(1000):
        clk.advance(0.1)
        cancels += len([a for a in m.tick({"authority_ok": True, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": h.prov.stand,
                                           "job_gone": False, "controller_holding": True, "status_valid": True, "status_gen": 1}) if a[0] == "cancel_uuid"])
    assert m.state == "settling" and cancels >= 95                                  # 100 s, one cancel per second
    # the late goal shows up on the status topic and is cancelled: terminal -> free (standstill ok), no job_gone needed
    acts = m.tick({"authority_ok": True, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": h.prov.stand, "job_gone": False,
                   "controller_holding": True, "status_valid": True, "status_gen": 1})
    assert m.state == "free"


def test_job_gone_needs_closed_socket_and_dead_pid(h):
    c, gen = ready(h)
    snd = h.core.sender
    assert snd is not None and snd["pidfd"] is not None                              # a pidfd of the job (race-free) on this kernel
    h.core.pid_dead = lambda s: True                                                # pid dead but the socket is still open
    h.paused.set()
    time.sleep(0.05)
    assert snd["closed"] is False
    obs = {"authority_ok": True, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": h.prov.stand}
    h.core.machine.revoke("x")
    h.paused.clear()
    time.sleep(0.2)
    assert h.core.machine.state == "settling"                                       # "gone" is not claimed while the socket is open
    c.close()
    wait_for(lambda: snd["closed"], what="socket closed")
    wait_for(lambda: h.core.machine.state == "free", timeout=15, what="free after sender gone (pid dead + socket closed) + 5 s quiet")


def test_pid_dead_uses_a_pidfd_and_falls_back_to_kill0():
    child = os.fork()
    if child == 0:
        time.sleep(0.3)
        os._exit(0)
    snd = {"pid": child, "pidfd": G._pidfd(child)}
    assert snd["pidfd"] is not None and G._pid_dead(snd) is False
    os.waitpid(child, 0)
    assert G._pid_dead(snd) is True                                                 # pidfd: exited
    assert G._pid_dead({"pid": child, "pidfd": None}) is True                      # fallback: kill(pid, 0)
    assert G._pid_dead({"pid": os.getpid(), "pidfd": None}) is False


def test_a_refused_newcomer_names_the_earlier_guard_and_its_goal(monkeypatch, tmp_path):
    base = Path(tempfile.mkdtemp(prefix="xd", dir="/tmp"))
    monkeypatch.setattr(G, "RUNTIME_DIR_OVERRIDE", str(base / "vla_hub"))
    held = G.lock_arms(["left"])
    d = G.runtime_dir()
    (d / "lease-left.state").write_text(json.dumps({"pid": os.getpid(), "uuid": UUID_A, "detail": "lease settling: hb"}))
    with pytest.raises(RuntimeError) as e:
        G.lock_arms(["left"])
    t = str(e.value)
    assert f"pid {os.getpid()}" in t and UUID_A in t and "E-STOP if it moves" in t and "exits by itself" in t
    for f in held:
        f.close()


# ------------------------------------------------------------------ D5 / D6
def test_status_tracker_needs_two_settled_seconds_and_drops_goals_on_a_replaced_publisher():
    t = G.StatusTracker()
    g1, g2 = b"a", b"b"
    t.observe(10.0, [g1])
    t.on_array({UUID_A: 2})
    assert t.t is None                                                                # matched < 2 s: no evidence
    t.observe(11.9, [g1])
    assert t.t is None
    t.observe(12.0, [g1])
    assert t.t == 12.0 and t.goals == {UUID_A: 2}
    assert t.observe(12.1, [g2]) is True                                              # publisher replaced
    assert t.t is None and t.goals == {}                                              # cached goals dropped, evidence gone
    t.observe(13.0, [g2])
    assert t.t is None
    t.observe(14.2, [g2])
    assert t.t == 14.2
    t.observe(14.3, [g2, g1])                                                         # two publishers
    assert t.t is None and t.goals == {}
    t.observe(14.4, [])                                                               # none
    assert t.t is None
    t.observe(14.5, [g1])
    t.observe(16.4, [g1])
    assert t.t is None
    t.observe(16.5, [g1])
    assert t.t == 16.5


def test_unsettled_status_evidence_fails_authority_until_settled():
    from vla_hub.robot import authority as A
    ev = good_ev(real_target(), 100.0)
    ev["status"]["arm_left"]["t"] = None                                              # tracker: not settled
    chk = A.evaluate_authority(ev, real_target(), 100.0, lease_arm="arm_left")
    assert "status:arm_left" in {c["name"] for c in chk if not c["ok"]}


def test_an_unreadable_node_makes_the_graph_snapshot_incomplete():
    tg = real_target()
    nodes = [("a", "/"), ("b", "/"), ("c", "/")]

    def clients(n, ns):
        if n == "b":
            raise RuntimeError("cannot read")
        return []
    now = [5.0]
    with pytest.raises(G.GraphIncomplete, match="node /b could not be inspected"):
        G.snapshot_graph(lambda: nodes, clients, lambda t: [], tg.arms, "/vla_hub_guard", lambda: now[0])
    seq = iter([list(nodes), list(nodes)[:1] + list(nodes)[2:]])
    g = G.snapshot_graph(lambda: next(seq), clients, lambda t: [], tg.arms, "/vla_hub_guard", lambda: now[0])
    assert "/b" not in g["nodes"]                                                      # an immediate re-list shows b gone
    ok = G.snapshot_graph(lambda: nodes[:1], lambda n, ns: [("/arm_left_trajectory_controller/follow_joint_trajectory/_action/send_goal", ["x"])],
                          lambda t: [], tg.arms, "/vla_hub_guard", lambda: now[0])
    assert ok["fjt_clients"]["arm_left"] == ["/a"]
    # stale old evidence -> graph_fresh fails
    from vla_hub.robot import authority as A
    ev = good_ev(tg, 100.0)
    ev["graph"]["t"] = 98.0
    assert "graph_fresh" in {c["name"] for c in A.evaluate_authority(ev, tg, 100.0, lease_arm="arm_left") if not c["ok"]}


def test_status_line_carries_checks_lease_and_never_the_secret(h):
    c, gen = ready(h)
    wait_for(lambda: any(o.get("event") == "status" and o.get("lease") for o in h.out.objs), what="status with the lease")
    st = [o for o in h.out.objs if o.get("event") == "status" and o.get("lease")][-1]
    assert st["guard"] and st["enabled"] and st["epoch"] == 1 and st["arm"] == "arm_left" and st["lease"]["uuid"] == UUID_A
    assert {c["name"] for c in st["checks"]} >= {"forbidden_nodes", "controllers_active"}
    assert SECRET not in json.dumps(h.out.objs)


def test_guard_and_agent_modules_have_no_publisher_and_never_send_goals():
    import ast
    for name in ("guard.py", "target_agent.py", "guard_client.py", "lease.py", "authority.py"):
        text = (Path(__file__).resolve().parents[2] / "vla_hub" / "robot" / name).read_text()
        tree = ast.parse(text)
        bad_calls = {"create_publisher", "publish", "send_goal", "send_goal_async", "ActionClient", "Publisher"}
        called = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                f = n.func
                called.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for m in [getattr(n, "module", None) or ""] + [a.name for a in n.names]:
                    assert not m.startswith("trajectory_msgs") and not m.startswith("control_msgs.action"), f"{name} imports {m}"
                    assert "rclpy.action" not in m
        assert not (called & bad_calls), (name, called & bad_calls)
        for token in ("create_publisher", ".publish(", "send_goal(", "send_goal_async", "ActionClient(", "JointTrajectory(", "FollowJointTrajectory.Goal"):
            if name == "guard.py" and token == "send_goal(":
                continue
            assert token not in text or name == "guard.py" and token in ("send_goal(",), (name, token)
    # the only thing guard.py ever sends to a controller: CancelGoal requests
    g = (Path(__file__).resolve().parents[2] / "vla_hub" / "robot" / "guard.py").read_text()
    assert "CancelGoal.Request()" in g and "call_async" in g


# ------------------------------------------------------------------ E1 / E2 / E3 / E5
def test_a_frozen_joint_yields_no_fresh_sample_and_no_standstill_e1():
    from collections import deque
    arms = {"arm_left": [f"arm_left_joint{i}" for i in range(1, 7)]}
    hist = {"arm_left": deque()}
    js = G.JointSets(arms, hist)
    names = arms["arm_left"]
    js.on_message(1.0, names, [0.1] * 6)                                              # a full message: sample at t=1.0
    assert len(hist["arm_left"]) == 1 and hist["arm_left"][-1][0] == 1.0
    js.on_message(1.1, names[:3], [0.2] * 3)                                         # a partial message: joints 4..6 not updated
    assert len(hist["arm_left"]) == 1                                                 # no sample: spread 0.1 s > 0.05 s
    for k in range(2, 20):                                                            # joints 1-5 keep publishing, joint 6 frozen
        js.on_message(1.0 + 0.1 * k, names[:5], [0.2] * 5)
    assert len(hist["arm_left"]) == 1                                                 # the frozen joint's cached value is never re-stamped
    js.on_message(3.0, names, [0.2] * 6)                                              # a full message again
    assert len(hist["arm_left"]) == 2 and hist["arm_left"][-1][0] == 3.0
    # a split stack within the spread: admitted with the OLDEST time
    js.on_message(4.0, names[:3], [0.3] * 3)
    js.on_message(4.03, names[3:], [0.3] * 3)
    assert hist["arm_left"][-1][0] == 4.0 and len(hist["arm_left"]) == 3
    # standstill over such samples: not verified when joint 6 froze (no samples), authority joint_states fails on the old time
    from vla_hub.robot import authority as A
    tg = real_target()
    ev = good_ev(tg, 100.0)
    ev["joints"]["arm_left"]["t"] = hist["arm_left"][-1][0] - 90.0
    assert "joint_states:arm_left" in {c["name"] for c in A.evaluate_authority(ev, tg, 100.0, lease_arm="arm_left") if not c["ok"]}


NAMES6 = [f"arm_left_joint{i}" for i in range(1, 7)]


def test_controller_hold_needs_steady_reference_and_zero_velocity_over_the_window_e3():
    h = G.ControllerHold(NAMES6)
    assert h.view(0.0)["holding"] is False and h.view(0.0)["t"] is None
    for k in range(30):
        h.on_state(k * 0.02, NAMES6, [0.1] * 6, [0.0] * 6)
    v = h.view(0.58)
    assert v["holding"] is True and v["t"] == pytest.approx(0.58)
    assert h.view(1.2)["t"] == pytest.approx(0.58)                                    # silent topic: old time (authority freshness fails)
    for k in range(30, 45):
        h.on_state(k * 0.02, NAMES6, [0.1 + 0.001 * (k - 29), 0.1, 0.1, 0.1, 0.1, 0.1], [0.0] * 6)   # 0.001 rad = 0.057 deg
    assert h.view(0.88)["holding"] is False and "moved" in h.view(0.88)["detail"]
    g = G.ControllerHold(NAMES6)
    for k in range(30):
        g.on_state(k * 0.02, NAMES6, [0.1] * 6, [0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
    assert g.view(0.58)["holding"] is False and "velocity" in g.view(0.58)["detail"]


@pytest.mark.parametrize("bad,why", [
    (dict(names=NAMES6[:5]), "not exactly"),
    (dict(names=NAMES6[:5] + ["arm_right_joint6"]), "not exactly"),
    (dict(pos=[0.1] * 5), "positions missing"),
    (dict(vel=[]), "velocities missing"),
    (dict(vel=[0.0] * 5), "velocities missing"),
    (dict(pos=[0.1, float("nan"), 0.1, 0.1, 0.1, 0.1]), "non-finite"),
    (dict(vel=[0.0, 0.0, float("inf"), 0.0, 0.0, 0.0]), "non-finite"),
])
def test_malformed_controller_state_fails_the_holding_check_f3(bad, why):
    h = G.ControllerHold(NAMES6)
    for k in range(30):
        h.on_state(k * 0.02, NAMES6, [0.1] * 6, [0.0] * 6)
    assert h.view(0.58)["holding"] is True
    h.on_state(0.58, bad.get("names", NAMES6), bad.get("pos", [0.1] * 6), bad.get("vel", [0.0] * 6))
    v = h.view(0.6)
    assert v["holding"] is False and why in v["detail"] and v["t"] == pytest.approx(0.58)       # a fresh, FAILING sample


def test_controller_state_is_mapped_by_joint_name_f3():
    h = G.ControllerHold(NAMES6)
    rev = list(reversed(NAMES6))
    for k in range(30):
        h.on_state(k * 0.02, rev, [6, 5, 4, 3, 2, 1], [0.0] * 6)
    assert h.view(0.58)["holding"] is True and list(h.buf[-1][1]) == [1, 2, 3, 4, 5, 6]


def test_the_status_tracker_generation_bumps_on_a_publisher_change_e4():
    t = G.StatusTracker()
    t.observe(0.0, [b"a"])
    g1 = t.generation
    t.observe(3.0, [b"a"])
    assert t.valid(3.0) and t.generation == g1
    t.observe(3.1, [b"b"])
    assert t.generation > g1 and not t.valid(3.1)


def test_enable_and_acquire_are_denied_on_an_incomplete_graph_snapshot_e2(h):
    h.prov.graph_ok = False                                                           # incomplete snapshot (node could not be inspected)
    r = h.enable(1)
    assert r["ok"] is False and "graph_complete" in r["reason"]
    h.prov.graph_ok = True
    assert h.enable(2)["ok"] is True
    h.job()
    c = h.client()
    h.prov.graph_ok = False
    with pytest.raises(GC.LeaseDenied, match="graph_complete"):
        c.acquire("arm_left", UUID_A, "replay")
    h.prov.graph_ok = True
    assert c.acquire("arm_left", UUID_A, "replay") == 1


def test_a_blocking_state_writer_never_delays_the_loop_e5(tmp_path, monkeypatch):
    """Heartbeat expiry and cancel actions still happen on time (injected clock) while the state-file writer is REALLY stuck in a blocking
    system call (the fsync of the worker thread): F12 - the earlier fake failed on a missing attribute and never blocked at all."""
    gate, entered = threading.Event(), threading.Event()
    real_fsync = os.fsync

    def stuck_fsync(fd):
        entered.set()
        gate.wait(15)
        return real_fsync(fd)

    monkeypatch.setattr(G.os, "fsync", stuck_fsync)
    clk = Clock()
    prov = FakeProvider(real_target(), clk)
    core = G.GuardCore(real_target(), prov, Sink(), None, clock=clk)
    core.state_dir = tmp_path
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    core.step(spin=False)                                                             # hands the first record to the writer thread
    assert entered.wait(5.0), "the writer thread never reached the blocking call: this test would prove nothing"
    t0 = time.monotonic()
    for _ in range(40):                                                               # 4 s of injected time, hb never comes
        clk.advance(0.1)
        core.step(spin=False)
    elapsed = time.monotonic() - t0
    assert not gate.is_set() and elapsed < 1.0                                        # the writer is STILL blocked; the loop did not wait for it
    assert core.machine.state == "settling" and ("uuid", "arm_left", UUID_A) in prov.cancels
    gate.set()


# ------------------------------------------------------------------ round 3: F4 / F5 / F6 / F10 / F11
def raw_peer(h):
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(h.path))
    s.settimeout(0.5)
    return s


GARBAGE = [b"not json at all\n", b"[1,2,3]\n", b'"just a string"\n', b'{"t": 5}\n', b'{"t": null}\n', b'{}\n', b'\xff\xfe\x00garbage\n',
           b'{"t":"hello","secret":"\xc3\xa4\xc3\xb6\xc3\xbc","job_pid":"x","node_name":5}\n',
           b'{"t":"hello","secret":123,"job_pid":1,"node_name":"/n"}\n',
           b'{"t":"acquire","arm":"arm_left","goal_uuid":"%s","label":"x"}\n' % (b"a" * 32),            # 32 chars, not a canonical uuid
           b'{"t":"acquire","arm":["x"],"goal_uuid":null,"label":{}}\n', b'{"t":"hb","gen":"1","seq":[],"phase":3}\n',
           b'{"t":"release","gen":1,"outcome":"x"}\n', b'{"t":"release","gen":1,"outcome":{"sent":"yes","terminal_status":true}}\n',
           b"x" * 70000 + b"\n"]


def test_garbage_on_the_socket_and_stdin_while_leased_does_not_hurt_the_guard_f5(h):
    c, gen = ready(h)
    for _ in range(3):
        for g in GARBAGE:
            s = raw_peer(h)
            try:
                s.sendall(g)
            except OSError:
                pass
            time.sleep(0.01)
            s.close()
    # the same garbage on the AUTHENTICATED connection
    for g in GARBAGE[:-1]:
        try:
            c.sock.settimeout(0.5)
            c.sock.sendall(g)
        except OSError:
            break
    for bad in ({"cmd": "enable", "epoch": "x", "arm": 5, "ttl_s": None}, {"cmd": "job", "pid": "p", "secret": 3}, {"cmd": "stop", "escalate": "yes"},
                {"cmd": 7}, {"cmd": "disable", "reason": 5}, {"cmd": "enable", "epoch": True, "arm": "arm_left", "ttl_s": float("nan")}):
        h.cmds_put = h.core.cmds.put(bad)
    time.sleep(0.4)
    assert h.thread.is_alive() and not h.core.exited
    assert h.core.machine.state in ("leased", "settling") and h.core.machine.lease["uuid"] == UUID_A
    # heartbeats from the real client keep the lease; its expiry still works once they stop
    ok = None
    for _ in range(5):
        ok = c.tick("run", 0.1)
        time.sleep(0.12)
    wait_for(lambda: h.core.machine.state == "settling", what="heartbeat expiry still works after the garbage")
    assert ("uuid", "arm_left", UUID_A) in h.prov.cancels


def test_validation_helpers_f5():
    assert G.valid_uuid(UUID_A) and not G.valid_uuid("a" * 32) and not G.valid_uuid(UUID_B.upper()) and not G.valid_uuid(UUID_A.replace("-", ""))
    assert not G.valid_uuid(None) and not G.valid_uuid(5) and not G.valid_uuid("")
    assert G._secret_equal("ä", "ä") is True and G._secret_equal("ä", "a") is False and G._secret_equal(1, "a") is False        # no TypeError
    assert G.clean_outcome({"sent": True, "terminal_status": 4}) == {"sent": True, "terminal_status": 4}
    assert G.clean_outcome({"sent": True, "terminal_status": 4, "junk": 1}) is None
    for bad in ({"sent": "yes"}, {"terminal_status": True}, {"terminal_status": "4"}, {"label": 5}, "x", None, {"goal_uuid": "x" * 200}, {"goal_uuid": "x"}, {"terminal_status": 7}):
        assert G.clean_outcome(bad) is None


def test_an_exception_in_a_phase_is_logged_and_the_lease_ticks_on_f5():
    clk = Clock()
    prov = FakeProvider(real_target(), clk)
    core = G.GuardCore(real_target(), prov, Sink(), None, clock=clk)
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    def boom(*a, **k):
        raise RuntimeError("evidence exploded")
    prov.evidence = boom
    prov.uuid_status = boom
    prov.active_goals = boom
    prov.status_valid_gen = boom
    prov.spin = boom
    for _ in range(40):                                                               # 4 s: no heartbeat
        clk.advance(0.1)
        core.step(spin=True)
    assert core.errors > 0 and core.machine.state == "settling"                       # fail closed: the lease was revoked, not lost
    assert core.exited is False


def test_slow_graph_provider_and_a_connection_flood_do_not_delay_a_heartbeat_timeout_f6():
    clk = Clock()
    prov = FakeProvider(real_target(), clk)
    prov.graph_pending = True                                                         # the graph snapshot never completes
    d = Path(tempfile.mkdtemp(prefix="vg", dir="/tmp"))
    srv = G.bind_socket(d / "g.sock")
    core = G.GuardCore(real_target(), prov, Sink(), srv, clock=clk)
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    core.cmds.put({"cmd": "enable", "epoch": 2, "arm": "arm_left", "ttl_s": 60})       # a pending enable on the dead graph provider
    peers = []
    for _ in range(40):                                                                # connection flood (stepping between connects)
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(0.05)
        try:
            s.connect(str(d / "g.sock"))
            s.sendall(b"x" * 20000)
        except OSError:
            pass
        peers.append(s)
        core.step(spin=False)
    t0 = time.monotonic()
    revoked_at = None
    for i in range(30):
        clk.advance(0.1)
        core.step(spin=False)
        if core.machine.state == "settling" and revoked_at is None:
            revoked_at = clk() - 1000.0
    assert time.monotonic() - t0 < 2.0
    assert len(core.conns) <= G.MAX_CONNS                                              # extra connections were closed
    assert revoked_at is not None and revoked_at <= 1.2 + 0.11                         # first-hb allowance 1.0 s: on time
    assert core.pending == [] or all(clk() - p["t0"] <= G.GRAPH_DEADLINE_S for p in core.pending)
    ev = [o for o in core.out.objs if o.get("event") == "enable_result"]
    assert ev and ev[-1]["ok"] is False and "graph" in ev[-1]["reason"]                # denied after the 1 s deadline
    for s in peers:
        s.close()
    srv.close()


def test_old_connections_do_not_survive_a_job_replacement_f10(h):
    h.enable(1)
    h.job()
    old = h.client()
    h.job()                                                                           # a NEW registration (new secret generation)
    wait_for(lambda: old.sock is not None and h.core.job["conn"] is None, what="registration replaced")
    with pytest.raises(GC.LeaseError):
        old.acquire  # noqa: B018
        for _ in range(20):
            old._send_blocking({"t": "acquire", "arm": "arm_left", "goal_uuid": UUID_A, "label": "x"}, 0.5)
            old._next(("granted", "denied"), 0.5)
            time.sleep(0.05)
    assert h.core.machine.state == "free"                                              # the old connection never got a lease
    new = h.client()
    assert new.acquire("arm_left", UUID_A, "replay") == 1
    # a second authenticated connection of the SAME registration cannot exist; hb / release only on the lease connection
    assert h.core.lease_conn is h.core.job["conn"] and h.core.sender["pid"] == os.getpid()
    h.cmd(cmd="job_end")
    wait_for(lambda: h.core.job is None, what="job_end")
    wait_for(lambda: h.core.machine.state == "settling", what="the lease of a closed registration is revoked")


def test_hb_and_release_are_accepted_only_on_the_lease_connection_f10(h):
    c, gen = ready(h)
    # forge a second connection claiming to be the job: it cannot hello (the job slot is taken), so it is refused
    s = raw_peer(h)
    s.sendall(b'{"t":"hb","gen":%d,"seq":1,"phase":"run"}\n' % gen)
    assert b"not authenticated" in s.recv(300)
    s.close()
    assert h.core.machine.lease["seq"] is None


def _dead_pid():
    child = os.fork()
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    return child


def test_a_restarted_guard_restores_a_not_free_lease_and_stays_settling_f11(tmp_path):
    clk = Clock()
    prov = FakeProvider(real_target(), clk)
    child = _dead_pid()                                                               # a dead job pid
    sf = tmp_path / "lease-left.state"                                                # keyed by the PHYSICAL arm (arm_left = left)
    sf.write_text(json.dumps({"pid": 999, "uuid": UUID_A, "arm": "arm_left", "physical": "left", "job_pid": child, "since": 1.0, "detail": "lease settling: hb"}))
    core = G.GuardCore(real_target(), prov, Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is True and core.machine.state == "settling" and core.machine.lease["uuid"] == UUID_A
    assert core.machine.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"
    for _ in range(20):
        clk.advance(0.1)
        core.step(spin=False)
    assert ("uuid", "arm_left", UUID_A) in prov.cancels and sf.exists()                 # covering; the file stays while not free
    for _ in range(80):                                                                # the dead sender + 5 s quiet + valid evidence
        clk.advance(0.1)
        core.step(spin=False)
    assert core.machine.state == "free"
    wait_for(lambda: not sf.exists(), what="state file removed when free")


def test_a_restart_finds_the_record_of_an_alias_target_of_the_same_physical_arm_d2(tmp_path):
    """The record is keyed by the PHYSICAL arm: a guard of another target with the same physical arms restores it (it used to read only its own
    guard-<target>.state and started free)."""
    import dataclasses
    clk = Clock()
    alias = dataclasses.replace(real_target(), name="alias_of_real")
    (tmp_path / "lease-left.state").write_text(json.dumps({"pid": 999, "target": "real", "uuid": UUID_A, "arm": "arm_left", "job_pid": _dead_pid(),
                                                           "since": 1.0, "detail": "lease settling: hb"}))
    core = G.GuardCore(alias, FakeProvider(alias, clk), Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is True and core.machine.state == "settling"
    assert core.machine.lease["uuid"] == UUID_A and core.machine.lease["arm"] == "arm_left"


@pytest.mark.parametrize("content", ["garbage", "", "[1, 2]", json.dumps({"uuid": "x" * 32, "arm": "arm_left"}), json.dumps({"uuid": UUID_A, "arm": "arm_right"}),
                                     json.dumps({"uuid": UUID_A, "arm": "nope"})])
def test_an_unreadable_or_malformed_record_is_not_free_f11_d2(tmp_path, content):
    clk = Clock()
    prov = FakeProvider(real_target(), clk)
    sf = tmp_path / "lease-left.state"
    sf.write_text(content)
    core = G.GuardCore(real_target(), prov, Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is True and core.machine.state == "settling"                     # NOT free
    assert core.machine.lease["arm"] == "arm_left" and "unusable" in core.machine.lease["revoked"]
    assert core.machine.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"
    for _ in range(60):                                                                 # nothing proves the unknown lease ended: it never frees itself
        clk.advance(0.1)
        core.step(spin=False)
    assert core.machine.state == "settling" and ("uuid", "arm_left", G.ZERO_UUID) in prov.cancels     # it keeps cancelling every goal of that arm


def test_a_permission_error_on_the_record_is_not_free_d2(tmp_path, monkeypatch):
    clk = Clock()
    sf = tmp_path / "lease-right.state"
    sf.write_text("{}")
    real_read = Path.read_text

    def read_text(self, *a, **k):
        if self == sf:
            raise PermissionError(13, "denied")
        return real_read(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    core = G.GuardCore(real_target(), FakeProvider(real_target(), clk), Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is True and core.machine.state == "settling" and core.machine.lease["arm"] == "arm_right"
    assert "unreadable" in core.machine.lease["revoked"]


def test_a_second_record_blocks_every_enable_f11(tmp_path):
    clk = Clock()
    child = _dead_pid()
    for phys, arm in (("left", "arm_left"), ("right", "arm_right")):
        (tmp_path / f"lease-{phys}.state").write_text(json.dumps({"pid": 1, "uuid": UUID_A if phys == "left" else UUID_B, "arm": arm, "job_pid": child, "since": 1.0, "detail": "d"}))
    core = G.GuardCore(real_target(), FakeProvider(real_target(), clk), Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is True and len(core.blocked_records) == 1 and "lease-right.state" in core.blocked_records[0]
    checks = core.evaluate()
    assert any(c["name"] == "lease_records" and not c["ok"] for c in checks)


def test_no_record_means_free_and_the_record_follows_the_lease_f11(tmp_path):
    clk = Clock()
    core = G.GuardCore(real_target(), FakeProvider(real_target(), clk), Sink(), None, clock=clk)
    core.state_dir = tmp_path
    assert core.restore_from_dir() is False and core.machine.state == "free"
    core.machine.enable(1, "arm_left", 600)
    core.machine.acquire("arm_left", UUID_A, "replay", True, "")
    core.step(spin=False)
    sf = tmp_path / "lease-left.state"
    wait_for(lambda: sf.exists(), what="record written")
    o = json.loads(sf.read_text())
    assert o["uuid"] == UUID_A and o["arm"] == "arm_left" and o["physical"] == "left" and o["target"] == "real"


def test_status_data_is_bound_to_the_subscription_generation_f4():
    """A queued callback of an earlier subscription (old publisher) can neither refill the goal map nor the history after a reset."""
    import types as _t
    ev = G.RosEvidence.__new__(G.RosEvidence)
    ev.arms = ["arm_left"]
    ev.seen = {"arm_left": {}}
    ev.status_trk = {"arm_left": G.StatusTracker()}
    ev.status_subs, ev.status_cur = {}, {}
    made = []
    ev.node = _t.SimpleNamespace(destroy_subscription=lambda sub: made.append(("destroy", sub)),
                                 create_subscription=lambda *a, **k: made.append(("create", a[1])) or ("sub", len(made)))
    ev.tg = real_target()
    ev.GoalStatusArray, ev.stq = object, None
    ev.SubscriptionEventCallbacks = lambda **k: k
    ev._new_status_sub("arm_left")
    g1 = ev.status_cur["arm_left"]
    import uuid as _u
    u = _u.UUID(UUID_A)
    msg = _t.SimpleNamespace(status_list=[_t.SimpleNamespace(goal_info=_t.SimpleNamespace(goal_id=_t.SimpleNamespace(uuid=list(u.bytes))), status=2)])
    ev.status_trk["arm_left"].observe(0.0, [b"a"])
    ev._on_status("arm_left", g1, msg)
    assert ev.status_trk["arm_left"].goals == {UUID_A: 2} and ev.seen["arm_left"] == {UUID_A: 2}
    ev._new_status_sub("arm_left")                                                     # publisher change: new subscription, new generation
    ev.status_trk["arm_left"].observe(1.0, [b"b"])
    ev.seen["arm_left"].clear()
    assert ("destroy", ("sub", 1)) in made or any(m[0] == "destroy" for m in made)
    ev._on_status("arm_left", g1, msg)                                                  # the OLD generation's queued callback: ignored
    assert ev.status_trk["arm_left"].goals == {} and ev.seen["arm_left"] == {}
    ev._on_status("arm_left", ev.status_cur["arm_left"], msg)                           # the current one counts
    assert ev.status_trk["arm_left"].goals == {UUID_A: 2}


@pytest.mark.parametrize("failed", [False, True])
def test_grant_waits_for_durable_state_and_write_failure_revokes_f11(tmp_path, failed):
    import types
    clk = Clock()
    core = G.GuardCore(real_target(), FakeProvider(real_target(), clk), Sink(), None, clock=clk)
    core.machine.enable(1, "arm_left", 600)
    core.state_dir = tmp_path
    ticket = {"done": threading.Event(), "error": None}
    core.state_writer = types.SimpleNamespace(submit=lambda path, text: ticket)
    sent = []
    conn = types.SimpleNamespace(dead=False, gen=0, sender={"pid": os.getpid()}, send=sent.append)
    core.job = {"conn": conn, "node": NODE}
    core.evaluate = lambda **kw: [{"name": "test", "ok": True}]
    core.healthy = lambda: (True, "")
    core._finish_acquire({"conn": conn, "arm": "arm_left", "uuid": UUID_A, "label": "replay"}, True, "")
    assert sent == [] and core.machine.state == "leased"
    core._deliver_grant()
    assert sent == []
    ticket["error"] = "disk error" if failed else None
    ticket["done"].set()
    core._deliver_grant()
    assert sent[-1]["t"] == ("denied" if failed else "granted")
    assert not failed or all(o["t"] != "granted" for o in sent)
    assert core.machine.state == ("settling" if failed else "leased")


def test_state_writer_atomically_persists_a_restorable_record_f11(tmp_path):
    path = tmp_path / "guard.state"
    writer = G.LatestWriter()
    text = json.dumps({"uuid": UUID_A, "arm": "arm_left"})
    ticket = writer.submit(path, text)
    assert ticket["done"].wait(5) and ticket["error"] is None
    assert json.loads(path.read_text()) == json.loads(text)
    assert not path.with_name(path.name + ".tmp").exists()


def test_stdin_reads_are_bounded_and_oversized_lines_cannot_hide_commands_f6():
    import io
    class Bounded(io.StringIO):
        def readline(self, size=-1):
            assert size == G.MAX_LINE + 1
            return super().readline(size)
    stream = Bounded("x" * (G.MAX_LINE * 5) + '\n{"cmd":"stop"}\n' + 'x' * (G.MAX_LINE * 2))
    assert list(G.stdin_messages(stream)) == [{"cmd": "stop"}]
