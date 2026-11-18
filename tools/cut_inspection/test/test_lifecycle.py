"""Goal lifecycle of IO.execute with a FAKE action client: deterministic fault injection (findings 1 and 2) + capture freshness (8),
state freshness (4) and the session-specific collision prefix.  Needs rclpy importable (skipped otherwise)."""
import collections
import queue
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("rclpy")
import cin_io as cio  # noqa: E402

JOINTS = cio.joints_of("left")
TIMES = np.linspace(0, 20, 21)
POS = np.outer(TIMES / 20, np.ones(6))
FAST = dict(accept_timeout_s=0.3, unknown_cancel_s=0.8, terminal_wait_s=0.8)


class Fut:
    def __init__(self, value=None, done=False, exc=None):
        self._v, self._d, self._e = value, done, exc

    def done(self):
        return self._d

    def result(self):
        return self._v

    def exception(self):
        return self._e

    def set(self, v):
        self._v, self._d = v, True


class Handle:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.cancel_calls = 0
        self.result_fut = Fut()

    def cancel_goal_async(self):
        self.cancel_calls += 1
        return Fut(NS(return_code=0), True)

    def get_result_async(self):
        return self.result_fut


class Client:
    def __init__(self, io):
        self.io = io
        self.sent = []
        self.send_fut = Fut()
        self.active_when_sent = None

    def wait_for_server(self, timeout_sec=0):
        return True

    def send_goal_async(self, goal, goal_uuid=None, **kw):
        self.active_when_sent = self.io._active                # the goal id must be recorded BEFORE the send
        self.sent.append(goal_uuid)
        return self.send_fut


def terminal(status, code=0):
    return NS(status=status, result=NS(error_code=code))


def make_io(client_setup=None):
    io = cio.IO.__new__(cio.IO)
    io._goal_lock = threading.Lock()
    io._active = None
    io._multi_active = {}
    io.stop_event = threading.Event()
    io.cleaning = False
    io._stdin_q = queue.Queue()
    io.in_prompt = False
    io._cancel_clients = {}
    io.cancel_calls = []
    io.cancel_reply_code = 0
    io.cancel_reply_ignored = False
    io.standstill = (True, "still")
    q = {j: 0.0 for j in cio.IO.__init__.__globals__["joints_of"]("left") + cio.joints_of("right")}
    io.current_all = lambda max_age=0.5: dict(q)
    io.verify_standstill = lambda *a, **k: io.standstill
    io.fjt = {"left": Client(io)}

    def cancel_uuid(arm, u):
        io.cancel_calls.append(bytes(u.uuid).hex())
        return Fut(NS(return_code=io.cancel_reply_code), not io.cancel_reply_ignored)
    io._cancel_uuid = cancel_uuid
    return io


def run(io, guard=lambda el, q: None, pre_send=None, **kw):
    from trajectory_msgs.msg import JointTrajectory
    return io.execute("left", JointTrajectory(), TIMES, POS, guard, pre_send, **{**FAST, **kw})


def accept(io, status_after=None):
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    return h


# --------------------------------------------------------------------------------------------- finding 1: acceptance race
def test_stop_latched_before_send_sends_nothing():
    io = make_io()
    io.stop_event.set()
    with pytest.raises(cio.UserStop):
        run(io)
    assert io.fjt["left"].sent == [] and io.cancel_calls == []


def test_pre_send_failure_sends_nothing():
    io = make_io()

    def pre():
        raise SystemExit("REFUSED: gate")
    with pytest.raises(SystemExit):
        run(io, pre_send=pre)
    assert io.fjt["left"].sent == [] and io._active is None


def test_stop_stays_latched_between_pre_send_and_send():
    io = make_io()
    with pytest.raises(cio.UserStop):
        run(io, pre_send=lambda: io.stop_event.set())          # a stop that arrives during the final gates
    assert io.fjt["left"].sent == []


def test_goal_id_recorded_before_send_and_used_for_cancel():
    io = make_io()
    cli = io.fjt["left"]
    io.stop_event.clear()
    threading.Timer(0.1, io.stop_event.set).start()            # stop while the acknowledgement is pending
    out = run(io)                                              # no acknowledgement ever, cancel replies code 2 (unknown id)
    assert cli.active_when_sent is not None                    # recorded before the send
    sent_id = bytes(cli.sent[0].uuid).hex()
    assert out["uuid"] == sent_id
    assert io.cancel_calls and all(c == sent_id for c in io.cancel_calls)       # EVERY cancel names this goal id
    assert len(io.cancel_calls) >= 2                                            # repeated
    assert out["sent"] and out["accepted"] is None
    assert out["stop_confirmed"] is False                                       # nothing established: unconfirmed


def test_late_acceptance_after_stop_is_cancelled_by_handle_and_confirmed():
    io = make_io()
    cli = io.fjt["left"]
    h = Handle()
    threading.Timer(0.05, io.stop_event.set).start()

    def late():                                                 # acknowledgement arrives only after the stop was latched
        time.sleep(0.25)
        cli.send_fut.set(h)

        def finish():
            time.sleep(0.15)
            h.result_fut.set(terminal(5))
        threading.Thread(target=finish, daemon=True).start()
    threading.Thread(target=late, daemon=True).start()
    out = run(io, unknown_cancel_s=2.0)
    assert h.cancel_calls >= 1 and out["accepted"] is True
    assert out["terminal_status"] == 5 and out["stop_confirmed"] is True
    assert len(set(io.cancel_calls)) == 1


def test_acknowledgement_timeout_cancels_by_id():
    io = make_io()
    out = run(io)                                               # send future never completes
    assert out["reason"].startswith("no acknowledgement")
    assert io.cancel_calls and out["stop_confirmed"] is False


def test_rejected_goal_needs_no_cancel():
    io = make_io()
    io.fjt["left"].send_fut.set(Handle(accepted=False))
    with pytest.raises(RuntimeError, match="rejected") as e:
        run(io)
    assert e.value.cin_result["rejected"] and e.value.cin_result["stop_confirmed"] is True


# --------------------------------------------------------------------------------------------- finding 2: confirmed cancellation
def running(io, guard, standstill=(True, "still"), cancel_result=5, finish_after=0.15, ignore_cancel=False):
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    io.standstill = standstill
    orig = h.cancel_goal_async

    def cancel():
        r = orig()
        if not ignore_cancel:
            threading.Timer(finish_after, lambda: h.result_fut.set(terminal(cancel_result))).start()
        return r
    h.cancel_goal_async = cancel
    return h


def test_guard_reason_cancels_decodes_result_and_verifies_standstill():
    io = make_io()
    h = running(io, None)
    out = run(io, guard=lambda el, q: "coordinator became EXECUTING")
    assert out["reason"] == "coordinator became EXECUTING"
    assert h.cancel_calls >= 1 and out["terminal_status"] == 5 and out["stop_confirmed"] is True
    assert out["standstill_ok"] and io._active is None


def test_cancel_not_answered_is_unconfirmed_and_goal_stays_active():
    io = make_io()
    running(io, None, ignore_cancel=True)                       # the controller never reports a terminal result
    out = run(io, guard=lambda el, q: "stop")
    assert out["terminal_status"] is None and out["stop_confirmed"] is False
    assert io._active is not None                               # supervision identity kept: a later stop keeps cancelling it


def test_result_canceled_but_arm_not_still_is_unconfirmed():
    io = make_io()
    running(io, None, standstill=(False, "joints moved 0.1 rad"))
    out = run(io, guard=lambda el, q: "stop")
    assert out["terminal_status"] == 5 and out["standstill_ok"] is False and out["stop_confirmed"] is False


def test_exception_in_guard_cancels_and_reraises_after_confirmation():
    io = make_io()
    h = running(io, None)

    def bad(el, q):
        raise ValueError("guard broke")
    out = run(io, guard=bad)                                    # guard exceptions become a cancel reason
    assert "supervision failed" in out["reason"] and h.cancel_calls >= 1 and out["stop_confirmed"] is True


def test_exception_outside_guard_is_cancelled_in_finally():
    io = make_io()
    h = running(io, None)
    calls = {"n": 0}

    def cur(max_age=0.5):
        calls["n"] += 1
        if calls["n"] > 2:
            raise KeyboardInterrupt()                           # e.g. Ctrl-C delivered as an exception inside supervision
        return {j: 0.0 for j in JOINTS + cio.joints_of("right")}
    io.current_all = cur
    with pytest.raises(KeyboardInterrupt) as e:
        run(io)
    assert h.cancel_calls >= 1 and e.value.cin_result["terminal_status"] == 5 and e.value.cin_result["stop_confirmed"] is True


def test_lost_joint_states_cancel_the_goal():
    io = make_io()
    h = running(io, None)
    io.current_all = lambda max_age=0.5: None
    out = run(io)
    assert "no fresh /joint_states" in out["reason"] and h.cancel_calls >= 1 and out["stop_confirmed"] is True


def test_q_in_stdin_cancels():
    io = make_io()
    h = running(io, None)
    threading.Timer(0.15, lambda: io._stdin_q.put("q")).start()          # 'q' typed while the goal runs
    out = run(io)
    assert out["reason"] == "'q' entered" and h.cancel_calls >= 1 and out["stop_confirmed"] is True


def test_q_before_send_sends_nothing():
    io = make_io()
    io._stdin_q.put("q")
    with pytest.raises(cio.UserStop):
        run(io)
    assert io.fjt["left"].sent == []


def test_normal_completion_needs_no_cancel():
    io = make_io()
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    h.result_fut.set(terminal(4, 0))
    out = run(io)
    assert out["terminal_status"] == 4 and out["error_code"] == 0 and out["stop_confirmed"] is None
    assert io.cancel_calls == [] and h.cancel_calls == 0


def test_request_stop_is_handler_safe_and_never_takes_the_goal_lock():
    """finding 5: the handler only latches an Event; even while another thread HOLDS the non-reentrant _goal_lock it returns at once."""
    io = make_io()
    io._active = {"arm": "left", "uuid": NS(uuid=bytes(range(16))), "handle": None}
    done = threading.Event()
    with io._goal_lock:                                            # e.g. the signal arrives while the main thread holds the lock
        t = threading.Thread(target=lambda: (io.request_stop("SIGINT"), done.set()), daemon=True)
        t.start()
        assert done.wait(1.0), "request_stop blocked on _goal_lock (handler deadlock)"
        assert io.stop_event.is_set() and io.cancel_calls == []     # nothing was cancelled inside the handler
    assert io.stop_reason == "SIGINT"


def test_stop_watcher_thread_cancels_by_id_after_the_latch_even_while_cleaning():
    io = make_io()
    io._active = {"arm": "left", "uuid": NS(uuid=bytes(range(16))), "handle": None}
    io.cleaning = True
    io.start_stop_watcher()
    io.request_stop("SIGTERM")
    t0 = time.monotonic()
    while not io.cancel_calls and time.monotonic() - t0 < 2.0:
        time.sleep(0.02)
    assert io.cancel_calls and set(io.cancel_calls) == {bytes(range(16)).hex()}


def test_real_signal_handler_path_does_not_deadlock():
    import os
    import signal
    io = make_io()
    old = signal.signal(signal.SIGUSR1, lambda s, f: io.request_stop("SIGUSR1"))
    try:
        with io._goal_lock:
            os.kill(os.getpid(), signal.SIGUSR1)                    # handler runs in THIS thread while it holds the lock
            time.sleep(0.05)
        assert io.stop_event.is_set()
    finally:
        signal.signal(signal.SIGUSR1, old)


# --------------------------------------------------------------------------------------------- finding 4: per-joint freshness
def js_io():
    io = cio.IO.__new__(cio.IO)
    io._lock = threading.Lock()
    io._js, io._js_t = {}, {}
    io._hist = collections.deque(maxlen=4000)
    io.all_joints = cio.joints_of("left") + cio.joints_of("right")
    return io


def js_msg(names, pos):
    return NS(name=list(names), position=list(pos))


def test_one_stale_joint_makes_the_state_unusable_and_stops_history():
    io = js_io()
    io._on_js(js_msg(io.all_joints, [0.0] * 12))
    assert io.current_all() is not None and len(io._hist) == 1
    io._js_t[io.all_joints[9]] -= 2.0                           # one joint of the RIGHT arm has not been received for 2 s
    assert io.current_all() is None
    io._on_js(js_msg(io.all_joints[:6], [0.0] * 6))             # only the left arm keeps publishing
    assert len(io._hist) == 1                                   # no history sample built from stale data
    assert io.standstill_now()[0] is False


def test_nonfinite_joint_is_not_a_state():
    io = js_io()
    p = [0.0] * 12
    p[3] = float("nan")
    io._on_js(js_msg(io.all_joints, p))
    assert io.current_all() is None and len(io._hist) == 0


def test_standstill_needs_whole_window_of_fresh_samples():
    io = js_io()
    now = time.monotonic()
    for k in range(40):
        io._hist.append((now - 1.3 + k * 0.03, np.zeros(12)))
    io._js_t = {j: now for j in io.all_joints}
    assert io.standstill_now(1.0)[0]
    io._hist.clear()
    for k in range(10):                                         # only the last 0.3 s: window not covered
        io._hist.append((now - 0.3 + k * 0.03, np.zeros(12)))
    assert not io.standstill_now(1.0)[0]


# --------------------------------------------------------------------------------------------- hardware runtime checks (both arms)
def hw_msg(seq, **kw):
    d = dict(component="arm_right_hw", connected=True, activated=True, latched=False, latch_reason="", status_fresh=True, status_age_s=0.01,
             move_active=False, move_stop_pending=False, drives_disabled_mask=0, status_sequence=seq)
    d.update(kw)
    return NS(**d)


def hw_io(msgs):
    io = cio.IO.__new__(cio.IO)
    io.hw_msgs = {"arm_right_hw": collections.deque(msgs)}
    return io


def test_hw_run_failures_status_fresh_and_sequence_advance():
    t = time.monotonic()
    ok = [(t - 0.4 + 0.1 * i, hw_msg(10 + i)) for i in range(4)]
    assert hw_io(ok).hw_run_failures(["arm_right_hw"]) == []
    frozen = [(t - 0.4 + 0.1 * i, hw_msg(10)) for i in range(4)]
    assert any("frozen" in f for f in hw_io(frozen).hw_run_failures(["arm_right_hw"]))
    stale = [(t - 0.4 + 0.1 * i, hw_msg(10 + i, status_fresh=False)) for i in range(4)]
    assert any("status_fresh" in f for f in hw_io(stale).hw_run_failures(["arm_right_hw"]))
    one = [(t - 0.05, hw_msg(10))]
    assert hw_io(one).hw_run_failures(["arm_right_hw"])                          # a single message proves no advancement
    assert hw_io([]).hw_run_failures(["arm_right_hw"])
    assert hw_io(ok).hw_run_failures([])                                         # unknown owners: not healthy


# --------------------------------------------------------------------------------------------- finding 8: both stamps after the boundary
class FakeNode:
    def __init__(self):
        self.cbs = {}

    def create_subscription(self, typ, topic, cb, *a, **k):
        self.cbs[topic] = cb
        return topic

    def destroy_subscription(self, s):
        pass


def stamp_msg(ns, enc="rgb8"):
    return NS(header=NS(stamp=NS(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="f"), encoding=enc)


def grab_io():
    io = cio.IO.__new__(cio.IO)
    io.node = FakeNode()
    io.cam_node = io.node
    io.cam_cb = None
    io.cb = None
    io.stop_event = threading.Event()
    io.cleaning = False
    io._stdin_q = queue.Queue()
    io.bridge = NS(imgmsg_to_cv2=lambda m, enc: np.zeros((2, 2, 3), np.uint8) if enc == "bgr8" else np.zeros((2, 2), np.uint16))
    return io


def feed(io, color_ns, depth_ns):
    cb = io.node.cbs
    cb["/c/color"](stamp_msg(color_ns))
    cb["/c/depth"](stamp_msg(depth_ns, "16UC1"))
    cb["/c/info"](NS(k=[1] * 9, d=[], width=2, height=2))


def grab_with(io, color_ns, depth_ns, after=1000, timeout=0.4, tick=None):
    res = {}

    def go():
        try:
            res["r"] = io.grab("/c/color", "/c/depth", "/c/info", after, timeout, tick=tick)
        except Exception as e:  # noqa: BLE001
            res["r"] = e
    th = threading.Thread(target=go)
    th.start()
    time.sleep(0.1)
    feed(io, color_ns, depth_ns)
    th.join()
    return res["r"]


def test_grab_requires_both_stamps_after_the_boundary():
    assert grab_with(grab_io(), 2000, 2000) is not None
    assert grab_with(grab_io(), 2000, 500) is None              # colour after, DEPTH before the standstill boundary
    assert grab_with(grab_io(), 500, 2000) is None              # colour before
    assert grab_with(grab_io(), 1000, 1000) is None             # equal to the boundary is not after


def test_grab_tick_supervision_can_abort():
    class Boom(Exception):
        pass

    def tick():
        raise Boom()
    assert isinstance(grab_with(grab_io(), 2000, 2000, tick=tick), Boom)


# --------------------------------------------------------------------------------------------- session-specific prefix
def test_prefix_is_per_session_and_only_own_objects_are_removed():
    a, b = cio.IO.__new__(cio.IO), cio.IO.__new__(cio.IO)
    import uuid
    a.prefix, b.prefix = f"cin_{uuid.uuid4().hex[:8]}_", f"cin_{uuid.uuid4().hex[:8]}_"
    assert a.prefix != b.prefix and a.prefix.startswith("cin_") and a.prefix.endswith("_")
    scene = {a.prefix + "carton": 1, b.prefix + "carton": 1, "table": 1, "camera_pole": 1}
    applied = []
    a.world_objects = lambda: dict(scene)
    a._apply = lambda objs: ([applied.append(o.id) for o in objs], [scene.pop(o.id) for o in objs])
    left = a.remove_cin_objects()
    assert applied == [a.prefix + "carton"] and left == []
    assert b.prefix + "carton" in scene and "table" in scene
    assert a.foreign_cin_objects() == [b.prefix + "carton"]


def test_new_session_has_a_unique_prefix_in_init():
    src = open(cio.__file__).read()
    assert 'self.prefix = f"{PREFIX}{uuidlib.uuid4().hex[:8]}_"' in src


# --------------------------------------------------------------------------------------------- finding 1/2: post-stop HardwareState (REAL helpers)
class HwFeed(threading.Thread):
    """Feeds real-looking igus_rebel_msgs/HardwareState-like messages into io.hw_msgs at ~20 Hz; the verification under test runs the REAL
    cin_io.hw_run_failures (hw_owner.feedback_window_failures / hardware_state_run_failures) and the real sequence-progress check."""

    def __init__(self, io, owner="arm_left_hw", mode="advance", stall_at=None, stall_len=0.0):
        super().__init__(daemon=True)
        self.io, self.owner, self.mode, self.stall_at, self.stall_len = io, owner, mode, stall_at, stall_len
        self.seq, self.stop, self.t0 = 100, False, time.monotonic()
        io.hw_msgs[owner] = collections.deque(maxlen=400)

    def run(self):
        while not self.stop:
            el = time.monotonic() - self.t0
            if self.stall_at is not None and self.stall_at <= el < self.stall_at + self.stall_len:
                time.sleep(0.02)
                continue                                         # NO messages at all during the stall
            if self.mode == "advance":
                self.seq += 1
            kw = dict(component=self.owner, connected=True, activated=True, latched=False, latch_reason="", status_fresh=self.mode != "stale",
                      status_age_s=0.01, move_active=False, move_stop_pending=False, drives_disabled_mask=0, status_sequence=self.seq)
            self.io.hw_msgs[self.owner].append((time.monotonic(), NS(**kw)))
            time.sleep(0.05)


def real_stop_io(owner="arm_left_hw", **feed):
    io = make_io()
    io.verify_standstill = cio.IO.verify_standstill.__get__(io)
    io.hw_sequence_baseline = cio.IO.hw_sequence_baseline.__get__(io)
    io.hw_run_failures = cio.IO.hw_run_failures.__get__(io)             # REAL, not stubbed
    io.standstill_now = lambda window=1.0, tol=0.002: (True, "joints still")
    io.stop_hw_owners = [owner]
    io.hw_msgs = {}
    f = HwFeed(io, owner, **feed)
    f.start()
    time.sleep(0.4)
    return io, f


def test_advancing_hardware_feedback_confirms_after_a_whole_window():
    io, f = real_stop_io()
    t0 = time.monotonic()
    ok, detail = io.verify_standstill(timeout=4.0, window=0.5)
    f.stop = True
    assert ok and "sequence advancing" in detail and time.monotonic() - t0 >= 0.5


def test_frozen_sequence_with_fresh_looking_messages_is_not_a_confirmed_stop():
    io, f = real_stop_io(mode="frozen")                         # status_fresh True, joint standstill fine, but the sequence stands still
    ok, detail = io.verify_standstill(timeout=1.5, window=0.5)
    f.stop = True
    assert not ok and ("frozen" in detail or "did not advance" in detail)


def test_sequence_must_advance_beyond_the_baseline_taken_at_the_start():
    io, f = real_stop_io(mode="frozen")
    base = io.hw_sequence_baseline(["arm_left_hw"])["arm_left_hw"]
    f.stop = True
    msgs = [(t, int(m.status_sequence)) for t, m in io.hw_msgs["arm_left_hw"]]
    now = time.monotonic()
    assert any("did not advance" in x for x in cio.chk.sequence_progress_failures(msgs, base, now, 0.5, now - 0.5))


def test_stall_longer_than_300ms_inside_the_window_is_refused_then_recovers():
    io, f = real_stop_io(stall_at=0.2, stall_len=0.6)           # no hardware messages for 0.6 s starting 0.2 s after the baseline
    ok, detail = io.verify_standstill(timeout=1.2, window=1.0)
    f.stop = True
    assert not ok                                                # the stall broke the continuous window: not confirmed in time
    io2, f2 = real_stop_io(stall_at=0.1, stall_len=0.5)
    ok2, _ = io2.verify_standstill(timeout=6.0, window=0.8)     # after the stall a whole clean window passes
    f2.stop = True
    assert ok2


def test_unhealthy_flags_from_the_real_hw_owner_helpers_block_confirmation():
    io, f = real_stop_io(mode="stale")                          # status_fresh=False
    ok, detail = io.verify_standstill(timeout=1.2, window=0.4)
    f.stop = True
    assert not ok and "status_fresh" in detail


def test_missing_baseline_is_unconfirmed():
    io = make_io()
    io.verify_standstill = cio.IO.verify_standstill.__get__(io)
    io.hw_sequence_baseline = cio.IO.hw_sequence_baseline.__get__(io)
    io.hw_run_failures = cio.IO.hw_run_failures.__get__(io)
    io.standstill_now = lambda window=1.0, tol=0.002: (True, "joints still")
    io.stop_hw_owners = ["arm_left_hw"]
    io.hw_msgs = {}
    ok, detail = io.verify_standstill(timeout=0.5, window=0.2)
    assert not ok


def test_mock_is_exempt_no_owners_no_hardware_requirement():
    io = make_io()
    io.verify_standstill = cio.IO.verify_standstill.__get__(io)
    io.hw_sequence_baseline = cio.IO.hw_sequence_baseline.__get__(io)
    io.standstill_now = lambda window=1.0, tol=0.002: (True, "joints still")
    io.stop_hw_owners = []
    io.hw_msgs = {}
    assert io.verify_standstill(timeout=1.0, window=0.2)[0]


def test_canceled_result_plus_frozen_hardware_gives_stop_unconfirmed_in_execute():
    io, f = real_stop_io(mode="frozen")
    v = io.verify_standstill
    io.verify_standstill = lambda *a, **k: v(timeout=0.8, window=0.3)
    running(io, None)
    out = run(io, guard=lambda el, q: "stop")
    f.stop = True
    assert out["terminal_status"] == 5 and out["standstill_ok"] is False and out["stop_confirmed"] is False


def test_stale_final_gate_at_the_send_refuses_and_sends_nothing():
    io = make_io()
    from trajectory_msgs.msg import JointTrajectory
    with pytest.raises(SystemExit, match="final gate is"):
        io.execute("left", JointTrajectory(), TIMES, POS, lambda el, q: None,
                   lambda: (JointTrajectory(), TIMES, POS, time.monotonic() - 0.8), **FAST)
    assert io.fjt["left"].sent == []
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    h.result_fut.set(terminal(4, 0))
    out = io.execute("left", JointTrajectory(), TIMES, POS, lambda el, q: None,
                     lambda: (JointTrajectory(), TIMES, POS, time.monotonic() - 0.1), **FAST)
    assert out["terminal_status"] == 4


# --------------------------------------------------------------------------------------------- finding 2 (v3): guard from the moment of send
def test_default_acceptance_timeout_is_about_two_seconds():
    import inspect
    assert inspect.signature(cio.IO.execute).parameters["accept_timeout_s"].default == 2.0


def test_guard_runs_during_the_acknowledgement_wait():
    io = make_io()                                              # the send future never completes
    seen = []

    def guard(el, q):
        seen.append(el)
        return "coordinator became EXECUTING" if len(seen) >= 3 else None
    out = run(io, guard=guard, accept_timeout_s=5.0)
    assert out["reason"] == "coordinator became EXECUTING" and out["accepted"] is None     # not the acknowledgement timeout
    assert len(seen) >= 3 and io.cancel_calls                      # cancelled by UUID while the acknowledgement was still pending


def test_stop_q_and_lost_joint_data_work_during_the_acknowledgement_wait():
    io = make_io()
    io.current_all = lambda max_age=0.5: None
    out = run(io, accept_timeout_s=5.0)
    assert "no fresh /joint_states" in out["reason"] and io.cancel_calls


def test_elapsed_time_is_based_on_the_send_time_not_the_ack_time_or_pre_send():
    io = make_io()
    h = Handle()
    ack_after = {"t": None}
    els = []

    cli = io.fjt["left"]

    def late_ack():
        time.sleep(0.3)
        cli.send_fut.set(h)
        threading.Timer(0.2, lambda: h.result_fut.set(terminal(4, 0))).start()

    def pre():
        time.sleep(0.4)                                          # slow final gates must not count as goal time
        threading.Thread(target=late_ack, daemon=True).start()   # the acknowledgement arrives 0.3 s AFTER the send

    def guard(el, q):
        els.append(el)
        return None
    out = run(io, guard=guard, pre_send=pre, accept_timeout_s=2.0)
    assert out["terminal_status"] == 4
    assert els and els[0] < 0.2                                  # first guard call right after the send
    assert max(els) >= 0.25                                      # elapsed kept counting through the acknowledgement wait (from the send)


def test_pre_send_may_replace_the_trajectory_that_is_sent():
    io = make_io()
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    h.result_fut.set(terminal(4, 0))
    from trajectory_msgs.msg import JointTrajectory
    new = JointTrajectory()
    sent = {}
    orig = io.fjt["left"].send_goal_async

    def spy(goal, goal_uuid=None, **kw):
        sent["traj"] = goal.trajectory
        return orig(goal, goal_uuid=goal_uuid)
    io.fjt["left"].send_goal_async = spy
    out = io.execute("left", JointTrajectory(), TIMES, POS, lambda el, q: None, lambda: (new, TIMES, POS), **FAST)
    assert out["terminal_status"] == 4 and sent["traj"] is new


# --------------------------------------------------------------------------------------------- camera domain (second context)
def test_cameras_are_read_through_the_camera_node_not_the_main_node():
    io = grab_io()
    main_node, cam_node = FakeNode(), FakeNode()
    io.node, io.cam_node = main_node, cam_node
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("r", io.grab("/c/color", "/c/depth", "/c/info", 1000, 0.4)))
    th.start()
    time.sleep(0.1)
    assert set(cam_node.cbs) == {"/c/color", "/c/depth", "/c/info"} and main_node.cbs == {}      # subscriptions live in the camera context
    cam_node.cbs["/c/color"](stamp_msg(2000))
    cam_node.cbs["/c/depth"](stamp_msg(2000, "16UC1"))
    cam_node.cbs["/c/info"](NS(k=[1] * 9, d=[], width=2, height=2))
    th.join()
    assert res["r"] is not None                                    # freshness logic unchanged (stamps after the boundary)


def test_topic_published_check_looks_in_the_camera_context():
    io = cio.IO.__new__(cio.IO)

    class N:
        def __init__(self, n):
            self.n = n

        def get_publishers_info_by_topic(self, t):
            return [object()] * self.n
    io.node, io.cam_node = N(0), N(2)                               # nothing in the arm domain, two camera publishers in the camera domain
    assert io.topic_publishers("/arm_left/wrist_camera/color/image_raw") == 2
    io.cam_node = N(0)
    assert io.topic_publishers("/arm_left/wrist_camera/color/image_raw") == 0           # -> "wrist cameras off" message


def test_same_domain_uses_one_context_second_context_for_another_domain():
    """The real constructor on a throw-away domain: same domain -> cam_node is the main node; other domain -> its own context and node."""
    import os
    old = {k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")}
    os.environ["ROS_DOMAIN_ID"], os.environ["ROS_LOCALHOST_ONLY"] = "209", "1"
    try:
        a = cio.IO()
        assert a.cam_node is a.node and not a.camera_plan["separate_context"] and a.cam_ctx is None
        a.shutdown()
        b = cio.IO(camera_domain=210, camera_localhost_only=0)
        assert b.cam_node is not b.node and b.cam_ctx.get_domain_id() == 210 and b.node.context.get_domain_id() == 209
        assert b.camera_plan["separate_context"] and b.camera_plan["camera_localhost_only"] == 0
        assert os.environ["ROS_LOCALHOST_ONLY"] == "1"               # the temporary override was restored
        b.shutdown()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------------------------- both-arms step: controller-side end
def test_multi_controller_abort_calls_abort_hook_at_once():
    """A JTC abort (status 6 / error_code -4) of one arm of a both-arms step must trip the shared abort immediately (Fable 2026-11-15)."""
    io = make_io()
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    h.result_fut.set(terminal(6, -4))
    hits = []
    run(io, multi=True, abort_hook=hits.append)
    assert hits and "status 6" in hits[0] and "error_code -4" in hits[0]


def test_multi_success_does_not_call_abort_hook():
    io = make_io()
    h = Handle()
    io.fjt["left"].send_fut.set(h)
    h.result_fut.set(terminal(4, 0))
    hits = []
    out = run(io, multi=True, abort_hook=hits.append)
    assert hits == [] and out["terminal_status"] == 4
