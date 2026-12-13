"""sticky_switches (operator 2026-11-16): Enable execution and the blocked-detection permission stay on after a normal run end."""
import pytest

from dual_cut_ui import bridge as B
from helpers import Env


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path, sticky_switches=True)
    yield e
    e.close()


def gate_calls(env):
    return [c[1] for c in env.bridge.names("set_gates")]


def allow_calls(env):
    return [c[1] for c in env.bridge.names("set_allow_blocked")]


@pytest.mark.parametrize("end", [B.STATE_PLANNED, B.STATE_IDLE])
def test_a_normal_run_end_keeps_the_gates_and_the_permission(env, end):
    env.bridge.push_status(state=B.STATE_EXECUTING)
    env.bridge.push_status(state=end)
    env.core.join_background()
    assert gate_calls(env) == [] and allow_calls(env) == []


def test_a_stopped_run_still_closes_everything(env):
    env.bridge.push_status(state=B.STATE_EXECUTING)
    env.bridge.push_status(state=B.STATE_STOPPED, stop_latched=True)
    env.core.join_background()
    assert gate_calls(env) == [False]


def test_inspection_motion_needs_no_switch_when_always(tmp_path):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True)
    try:
        assert not any("inspection motion is not enabled" in b for b in e.core._inspection_gate_blockers())
    finally:
        e.close()


def test_armed_cut_is_not_shown_as_inspection_blocker_when_sticky(tmp_path):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True)
    try:
        e.core._ui_gates_on = True
        assert not any("execution gates" in x for x in e.core._view_insp_blockers("after", None))
        assert any("execution gates" in x for x in e.core._inspection_blockers("after", None))     # the start still checks
    finally:
        e.close()


def test_page_sees_inspection_motion_on_when_always(tmp_path):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True)
    try:
        e.core._ui_gates_on = True
        m = e.core.state("op")["inspection"]["motion"]
        assert m["on"] is True and m["blockers"] == []
    finally:
        e.close()


def test_auto_inspect_after_starts_after_a_normal_run_end(tmp_path, monkeypatch):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True, auto_inspect_after=True, auto_inspect_delay_s=0.0)
    calls = []
    monkeypatch.setattr(e.core, "_i_start", lambda args, page_id: calls.append(args) or {})
    try:
        e.bridge.push_status(state=B.STATE_EXECUTING)
        e.bridge.push_status(state=B.STATE_PLANNED)
        e.core.join_background()
        import time as _t
        t0 = _t.time()
        while not calls and _t.time() - t0 < 3:
            _t.sleep(0.02)
        assert calls and calls[0]["stage"] == "after" and calls[0]["approve_all"] and calls[0]["parallel"]
        assert calls[0]["views"] == "left_face,right_face" and calls[0]["box_id"].startswith("box_")
    finally:
        e.close()


def test_no_auto_inspect_after_a_stop(tmp_path, monkeypatch):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True, auto_inspect_after=True, auto_inspect_delay_s=0.0)
    calls = []
    monkeypatch.setattr(e.core, "_i_start", lambda args, page_id: calls.append(args) or {})
    try:
        e.bridge.push_status(state=B.STATE_EXECUTING)
        e.bridge.push_status(state=B.STATE_STOPPED, stop_latched=True)
        e.core.join_background()
        import time as _t
        _t.sleep(0.3)
        assert calls == []
    finally:
        e.close()


def test_auto_inspect_answers_the_move_prompt(tmp_path, monkeypatch):
    e = Env(tmp_path, sticky_switches=True, insp_motion_always=True, auto_inspect_after=True, auto_inspect_delay_s=0.0)

    class FakeJob:
        id = "j1"
        stop_requested_at = None
        pending = {"id": 7, "kind": "move_confirm_once"}
        answers = []

        def running(self):
            return not self.answers

        def answer(self, pid, a):
            self.answers.append((pid, a))
            return True, "ok"
    fj = FakeJob()

    def fake_start(args, page_id):
        e.core.insp.job = fj
        return {}
    monkeypatch.setattr(e.core, "_i_start", fake_start)
    monkeypatch.setattr(e.core, "_inspection_motion_blockers", lambda job: [])
    try:
        e.bridge.push_status(state=B.STATE_EXECUTING)
        e.bridge.push_status(state=B.STATE_PLANNED)
        e.core.join_background()
        import time as _t
        t0 = _t.time()
        while not fj.answers and _t.time() - t0 < 3:
            _t.sleep(0.02)
        assert fj.answers == [(7, "move")]
    finally:
        e.close()
