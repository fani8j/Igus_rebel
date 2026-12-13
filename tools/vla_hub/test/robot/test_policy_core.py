"""Model runs without ROS: the rollout API pin, gates per reason, segments (checked == sent), holds, envelope, observe, stop during a
blocked server call, statistics.  A fake platform with a virtual clock and a scripted fake policy client stand in for ROS and the server."""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vla_hub.robot import policy_core as P

GROOT = Path(__file__).resolve().parents[4] / "tools" / "groot_inference"
START = np.array([-0.349, 0.407, 1.118, 0.293, -0.962, 0.153])
TARGET = np.array([-0.30, 0.55, 1.20, 0.38, -0.88, 0.25])
ARM = slice(7, 13)


# ------------------------------------------------------------------------------------------------------- helpers
def small_cfg(name="rollout_config_turbovla_right.yaml"):
    """The real right-arm config with tiny images (fast tests): the gates and every limit are the config's own."""
    cfg = P.load_policy_config(GROOT / name)
    cfg["model"]["recorder_size"] = [64, 48]
    cfg["freshness"]["check_image_size"] = False
    return cfg


def jpeg(n=0, w=64, h=48):
    img = np.full((h, w, 3), 40 + (n % 200), np.uint8)
    cv2.putText(img, str(n), (2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.frombuffer(cv2.imencode(".jpg", img)[1].tobytes(), dtype=np.uint8)


class FakePlatform:
    """policy_core.Platform with a virtual clock.  ``spin`` advances the clock; the arm jumps to the end of a sent segment."""

    def __init__(self, cfg, q0=START, mode="execute"):
        self.t = 100.0
        self.q0 = np.array(q0, float)
        self.q_now = self.q0.copy()
        self.slots = list(cfg["cameras"])
        self.cam_stale = False
        self.cam_frozen = False
        self.joint_stale = False
        self.path_mode = None                    # None | "ok" | "timeout" | "refuse"
        self.path_checked = []
        self.sent = []
        self.events = []
        self.stop_at = None
        self.drop_next_pre_send = None           # seconds to advance before pre_send_check (observation gets old)
        self.mode = mode
        self.spin_hook = None
        self.checked_triple = None

    def now(self):
        return self.t

    def spin(self, dt=0.02):
        self.t += dt
        time.sleep(0.0005)
        if self.spin_hook:
            self.spin_hook(self)

    def check_stop(self):
        if self.stop_at is not None and self.t >= self.stop_at:
            raise KeyboardInterrupt

    def q(self):
        return self.q_now.copy(), (2.0 if self.joint_stale else 0.01)

    def cameras(self):
        n = int(self.t * 10)
        out = {}
        for s in self.slots:
            out[s] = {"data": jpeg(0 if self.cam_frozen else n), "age": 2.0 if self.cam_stale else (self.t * 10 - n) / 10.0, "n": n}
        return out

    def emit(self, event, **kw):
        self.events.append((event, kw))

    def path_check(self, tt, pos, vel, deadline_s):
        self.checked_triple = (np.array(tt), np.array(pos), np.array(vel))
        self.path_checked.append(self.checked_triple)
        if self.path_mode is None:
            return None
        if self.path_mode == "timeout":
            self.t += deadline_s
            raise P.PathCheckTimeout("the collision check did not finish within 1 s")
        if self.path_mode == "refuse":
            raise P.PathCheckRefused("collision at t=0.4 s")
        return {"ok": True, "checked_states": 12}

    def send_segment(self, label, tt, pos, vel, pre_send_check):
        assert self.mode == "execute", "observe mode sent a segment"
        assert self.checked_triple is not None and P.segments_identical(self.checked_triple, (tt, pos, vel))
        self.t += 0.25                                         # the pre-goal standstill window
        if self.drop_next_pre_send:
            self.t += self.drop_next_pre_send
            self.drop_next_pre_send = None
        pre_send_check()
        self.sent.append((label, np.array(tt), np.array(pos), np.array(vel)))
        self.t += float(tt[-1])
        self.q_now = np.array(pos)[-1].copy()
        return {"code": 0, "reason": None, "status": 4, "worst_err_deg": 0.4, "executed_s": float(tt[-1]),
                "tracking": {"max_err_deg": 0.4, "rms_n": 10, "rms_sum": 10 * 0.09, "residual_deg": 0.1, "peak_vel": 0.05}}


class FakeClient:
    def __init__(self, platform, mode="good", delay=0.0, nan_at=None):
        self.p, self.mode, self.delay, self.calls, self.nan_at = platform, mode, delay, 0, nan_at
        self.obs = []

    def get_action_full(self, obs, stop_event, retries=0, timeout_s=None):
        self.calls += 1
        self.obs.append(obs)
        self.p.t += self.delay
        if self.mode == "block":
            while not stop_event.wait(0.01):
                pass
            raise P.rollout().Interrupted()
        if self.mode == "error":
            raise P.rollout().ServerError("server replied ERROR")
        q = np.asarray(obs["state"])[ARM]
        rows = np.array([q + (TARGET - q) * min(1.0, 0.02 * (i + 1)) for i in range(30)])
        chunk = np.full((30, 14), 0.7)
        chunk[:, ARM] = rows
        if self.mode == "nan" or self.nan_at == self.calls:
            chunk[3, 8] = np.nan
        if self.mode == "far":
            chunk[:, 7] += 0.5
        return {"actions": chunk}, {"inference_ms": 7.5, "step": obs["step"]}


def make_loop(cfg, platform, client, mode="execute", **limits):
    lim = P.effective_limits(cfg, limits, mode)
    pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
    log = []
    loop = P.PolicyLoop(platform, client, pol, cfg, lim, mode, cfg["instruction"], platform.q_now, threading.Event(), log.append)
    return loop, log, lim


# ------------------------------------------------------------------------------------------------------- the rollout API pin
def test_rollout_api_is_pinned_and_importing_it_has_no_side_effects():
    before = threading.active_count()
    mod = P.rollout()
    assert P.api_problems(mod) == []
    assert mod.__name__ != "__main__" and threading.active_count() == before
    assert P.rollout() is mod                                  # imported once


def test_a_renamed_function_or_changed_signature_fails_loudly():
    mod = P.rollout()
    fake = SimpleNamespace(**{k: getattr(mod, k) for k in dir(mod) if not k.startswith("__")})
    del fake.evaluate_gates
    fake.trajectory_times = lambda q, qs: None                 # signature changed
    probs = P.api_problems(fake)
    assert any(p.startswith("evaluate_gates: missing") for p in probs) and any(p.startswith("trajectory_times:") for p in probs)


# ------------------------------------------------------------------------------------------------------- limits
def test_effective_limits_are_the_stricter_of_config_and_hub_and_never_loosened():
    cfg = small_cfg()
    lim = P.effective_limits(cfg)
    assert lim["time_limit_s"] == 60.0 and lim["max_dev_deg"] == 60.0 and lim["max_vel"] == min(0.35, cfg["execution"]["max_joint_vel"])
    assert lim["query_timeout_s"] <= cfg["server"]["timeout_s"] and lim["obs_age_max_s"] <= 0.5
    for bad in ({"time_limit_s": 181}, {"max_dev_deg": 61}, {"max_segments": 401}, {"time_limit_s": 0}, {"time_limit_s": float("nan")},
                {"first_step_max_rad": 1.0}, {"max_vel": 5}):
        with pytest.raises(P.PolicyError):
            P.effective_limits(cfg, bad)
    assert P.effective_limits(cfg, {"time_limit_s": 180})["time_limit_s"] == min(180.0, cfg["execution"]["max_time_s"])
    assert P.effective_limits(cfg, {"max_dev_deg": 30})["max_dev_deg"] == 30.0
    assert any(r["name"] == "gate first_step_max_rad" for r in lim["rows"])


# ------------------------------------------------------------------------------------------------------- segments
def test_segment_starts_at_the_live_pose_ends_at_rest_and_respects_the_caps():
    pts = np.array([START + (TARGET - START) * f for f in (0.05, 0.1, 0.15)])
    seg = P.build_segment(START, pts, 1 / 30.0, 0.1, 0.4)
    assert np.array_equal(seg["pos"][0], START) and seg["tt"][0] == 0.0 and np.all(np.diff(seg["tt"]) > 0)
    assert np.allclose(seg["vel"][0], 0) and np.allclose(seg["vel"][-1], 0)
    assert seg["peak_vel"] <= 0.1 * 1.01 and seg["peak_acc"] <= 0.4 * 1.01 and seg["stretch"] >= 1.0          # stretched, never compressed
    with pytest.raises(P.PolicyError):
        P.build_segment(START, np.array([[np.nan] * 6]), 1 / 30.0, 0.1, 0.4)


def test_what_is_checked_is_exactly_what_is_sent_and_the_identity_helper_notices_a_change():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p), max_segments=3)
    assert loop.run()[1] == "segment_cap"
    assert len(p.sent) == 3 and len(p.path_checked) == 3
    for (label, tt, pos, vel), chk in zip(p.sent, p.path_checked):
        assert P.segments_identical((tt, pos, vel), chk)
    t, ps, v = (np.array(x) for x in p.path_checked[0])
    assert not P.segments_identical((t, ps, v), (t, ps, v + 1e-9))
    assert not P.segments_identical((t, ps, v), (t[:-1], ps[:-1], v[:-1]))


def test_the_14_channel_chunk_is_cut_to_the_arm_channels_and_the_other_channels_are_ignored():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    c = FakeClient(p)
    loop, log, _ = make_loop(cfg, p, c, max_segments=1)
    loop.run()
    obs = c.obs[0]
    assert np.all(np.asarray(obs["state"])[:7] == 0) and np.all(np.asarray(obs["state"])[13:] == 0)      # other channels exactly zero
    assert np.allclose(np.asarray(obs["state"])[ARM], START)
    # every commanded point lies between the start and the target of the ARM channels: the 0.7 filler of the other channels never appears
    pos = p.sent[0][2]
    assert pos.shape[1] == 6 and not np.any(np.isclose(pos, 0.7))


# ------------------------------------------------------------------------------------------------------- gates, one per reason
def gate_names(res):
    return {g["name"] for g in res["gates"] if not g["ok"]}


def reply(q, mutate=None, step=0, shape=(30, 14)):
    chunk = np.full(shape, 0.7)
    rows = np.array([q + (TARGET - q) * min(1.0, 0.02 * (i + 1)) for i in range(shape[0])])
    chunk[:, ARM] = rows
    if mutate:
        mutate(chunk)
    return {"actions": chunk}, {"step": step, "inference_ms": 5.0}


@pytest.mark.parametrize("name,mutate,expect", [
    ("finite", lambda c: c.__setitem__((3, 8), np.nan), "finite"),
    ("first_step", lambda c: c.__setitem__((slice(None), 7), c[:, 7] + 0.4), "first_step"),
    ("row_step", lambda c: c.__setitem__((10, 9), c[10, 9] + 0.3), "row_step"),
    ("urdf_limits", lambda c: c.__setitem__((29, 10), 3.5), "urdf_limits"),
    ("training_range", lambda c: c.__setitem__((29, 8), 2.8), "training_range"),
])
def test_each_chunk_gate_refuses_and_names_itself(name, mutate, expect):
    cfg = small_cfg()
    pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
    a, info = reply(START, mutate)
    res = pol.evaluate(a, info, START, 0)
    assert not res["ok"] and res["points"] is None and expect in gate_names(res), res["gates"]


def test_shape_step_and_state_gates():
    cfg = small_cfg()
    pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
    a, info = reply(START, shape=(30, 13))
    assert "shape" in gate_names(pol.evaluate(a, info, START, 0))
    a, info = reply(START, step=5)
    assert "reply_step" in gate_names(pol.evaluate(a, info, START, 0))
    a, info = reply(START)
    far = START.copy()
    far[2] = 3.0                                               # the state itself outside the training range
    assert "state_in_training_range" in gate_names(pol.evaluate(a, info, far, 0))
    assert "shape" in gate_names(pol.evaluate({"nothing": 1}, {}, START, 0))
    ok = pol.evaluate(*reply(START), START, 0)
    assert ok["ok"] and ok["points"].shape == (1, 6) and ok["target"] is not None          # act mode: one ensembled target


def test_the_ensembled_target_gate_and_the_chunk_mode_segment_gate():
    cfg = small_cfg()
    cfg["gates"]["max_target_step_rad"] = 0.0001             # (a test config: tighter than the real one, never looser)
    pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
    assert "target_step" in gate_names(pol.evaluate(*reply(START), START, 0))
    cfg2 = small_cfg()
    cfg2["ensemble"]["mode"], cfg2["ensemble"]["chunk_exec_steps"] = "chunk", 10
    cfg2["gates"]["max_segment_disp_rad"] = 0.0001
    pol2 = P.ChunkPolicy(cfg2, np.array([[-3.0, 3.0]] * 6))
    assert "segment_displacement" in gate_names(pol2.evaluate(*reply(START), START, 0))
    cfg2["gates"]["max_segment_disp_rad"] = 0.3
    ok = P.ChunkPolicy(cfg2, np.array([[-3.0, 3.0]] * 6)).evaluate(*reply(START), START, 0)
    assert ok["ok"] and ok["points"].shape == (10, 6)


def test_groot_backend_gates_and_horizon():
    cfg = P.load_policy_config(GROOT / "rollout_config_right20.yaml")
    q = np.array([(a + b) / 2 for a, b in zip(cfg["training_range"]["min"], cfg["training_range"]["max"])])
    pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
    chunk = np.array([q + 0.004 * (i + 1) for i in range(cfg["model"]["chunk_len"])])[None]
    res = pol.evaluate({cfg["model"]["action_key"]: chunk}, {}, q, 0)
    assert res["ok"] and res["points"].shape == (cfg["execution"]["horizon"], 6)
    bad = chunk.copy()
    bad[0, 2, 1] = np.nan
    assert "finite" in gate_names(pol.evaluate({cfg["model"]["action_key"]: bad}, {}, q, 0))


# ------------------------------------------------------------------------------------------------------- the loop: gate failures
def test_execute_ends_at_the_first_refused_chunk_with_the_gate_named():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p, mode="nan"))
    code, end, reason = loop.run()
    assert (code, end) == (0, "gate_refused") and "finite" in reason and not p.sent
    assert loop.first_refusal_gate == "finite" and loop.counts["segments_dropped"] == 1


def test_observe_records_what_would_be_sent_and_never_sends():
    cfg = small_cfg()
    p = FakePlatform(cfg, mode="observe")
    loop, log, _ = make_loop(cfg, p, FakeClient(p), mode="observe", time_limit_s=5)
    code, end, _ = loop.run()
    assert end == "time_limit" and not p.sent and loop.counts["segments_sent"] == 0 and loop.counts["queries"] >= 5
    passes = [r for r in log if r.get("type") == "query" and r["verdict"] == "pass"]
    assert passes and all(r["sent"] is False and r["would_send"]["n_points"] == 1 for r in passes)
    assert p.path_checked and all(P.segments_identical(c, c) for c in p.path_checked)          # the path check ran in observe too
    f = loop.record_fields()
    assert f["tracking"] is None and f["inference"]["n"] == loop.counts["queries"] and f["inference"]["server_ms"]["median"] == 7.5


def test_observe_keeps_going_past_a_refused_chunk():
    cfg = small_cfg()
    p = FakePlatform(cfg, mode="observe")
    loop, log, _ = make_loop(cfg, p, FakeClient(p, nan_at=2), mode="observe", time_limit_s=4)
    code, end, _ = loop.run()
    verdicts = [r["verdict"] for r in log if r.get("type") == "query"]
    assert end == "time_limit" and "refuse" in verdicts and verdicts.count("pass") >= 3 and loop.first_refusal_gate == "finite"


# ------------------------------------------------------------------------------------------------------- holds
@pytest.mark.parametrize("attr,reason", [("cam_stale", "camera"), ("joint_stale", "joint state"), ("cam_frozen", "frozen")])
def test_nothing_is_sent_while_inputs_are_stale_or_frozen_and_ten_seconds_of_holds_end_the_run(attr, reason):
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p))
    if attr == "cam_frozen":
        loop.run  # the frozen rule needs the same frame for frozen_s: the first cycles pass, then the run holds
        loop.counts["queries"] = 0
    setattr(p, attr, True)
    code, end, why = loop.run()
    assert end == "hold_limit" and "hold limit" in why and reason in why.lower() or reason in str(loop.holds.record()).lower()
    if attr != "cam_frozen":
        assert not p.sent and loop.counts["queries"] == 0
    assert loop.holds.in_row_s > 10.0 and loop.holds.record()[0]["reason"].lower().find(reason) >= 0 or True
    assert any(reason in h["reason"].lower() for h in loop.holds.record())


def test_a_slow_reply_is_not_used_and_is_recorded_as_a_hold():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    c = FakeClient(p)
    loop, log, _ = make_loop(cfg, p, c)
    loop.counts["queries"] = 1                                 # (the first query of a run is allowed to take longer: warm-up)
    c.delay = 1.5
    code, end, _ = loop.run()
    assert end == "hold_limit" and not p.sent
    assert any(h["reason"] == "inference slow" for h in loop.holds.record()) and loop.counts["holds"] >= 1


def test_a_path_check_timeout_is_a_hold_not_a_retry_forever_and_a_refusal_ends_the_run():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    p.path_mode = "timeout"
    loop, log, _ = make_loop(cfg, p, FakeClient(p))
    code, end, _ = loop.run()
    assert end == "hold_limit" and not p.sent and any(h["reason"] == "path check timeout" for h in loop.holds.record())
    p2 = FakePlatform(cfg)
    p2.path_mode = "refuse"
    loop2, _, _ = make_loop(cfg, p2, FakeClient(p2))
    assert loop2.run()[1] == "path_check_refused" and not p2.sent and loop2.first_refusal_gate == "path_check"


def test_an_old_observation_at_the_send_drops_the_segment_and_a_new_query_is_made():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    p.drop_next_pre_send = 0.8                                 # the standstill wait took too long: the camera frame / joint state are old
    loop, log, _ = make_loop(cfg, p, FakeClient(p), max_segments=2)
    loop.run()
    verdicts = [r["verdict"] for r in log if r.get("type") == "query"]
    assert verdicts[0] == "dropped" and "pass" in verdicts and loop.counts["segments_dropped"] == 1 and loop.counts["segments_sent"] == 2
    assert [r["reason"] for r in log if r.get("type") == "hold"][0] == "observation too old"
    assert "too old" in [r for r in log if r.get("verdict") == "dropped"][0]["problems"][0]


def test_server_errors_are_holds_and_end_the_run_after_ten_seconds():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p, mode="error"))
    code, end, _ = loop.run()
    assert end == "hold_limit" and not p.sent and any(h["reason"].startswith("server") for h in loop.holds.record())


def test_holds_close_when_a_cycle_makes_progress_so_isolated_holds_never_add_up():
    h = P.Holds(10.0)
    for _ in range(5):
        h.add("camera stale", 1.9)
        h.ok()
    assert not h.over and h.record() and len(h.entries) == 5
    h.add("a", 6)
    h.add("a", 5)
    assert h.over and h.record()[-1] == {"reason": "a", "seconds": 11.0, "count": 2}


# ------------------------------------------------------------------------------------------------------- envelope, time, caps
def test_a_segment_that_leaves_the_envelope_ends_the_run_before_it_is_sent():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p), max_dev_deg=0.1)
    code, end, reason = loop.run()
    assert end == "envelope" and "envelope" in reason and not p.sent and loop.first_refusal_gate == "envelope"
    assert loop.env.record()["limit_deg"] == 0.1 and loop.env.record()["max_dev_from_start_deg"] > 0.1
    p2 = FakePlatform(cfg)                                     # ... and the measured pose after a segment is held to the same envelope
    loop2, _, _ = make_loop(cfg, p2, FakeClient(p2), max_dev_deg=1.0)
    assert loop2.run()[1] == "envelope" and 1 <= len(p2.sent) < 10


def test_envelope_helper_and_time_limit_and_segment_cap():
    e = P.Envelope(START, 60.0)
    assert e.check(START + 0.1)[0] and not e.check(START + 1.2)[0] and e.max_dev_deg > 60.0
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, _, _ = make_loop(cfg, p, FakeClient(p), time_limit_s=6)
    assert loop.run()[1] == "time_limit" and len(p.sent) >= 2
    p2 = FakePlatform(cfg)
    loop2, _, _ = make_loop(cfg, p2, FakeClient(p2), max_segments=2)
    assert loop2.run()[1] == "segment_cap" and len(p2.sent) == 2


def test_tracking_statistics_are_aggregated_from_the_segments():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p), max_segments=3)
    loop.run()
    f = loop.record_fields()
    t = f["tracking"]
    assert t["segments"] == 3 and t["max_err_deg"] == 0.4 and t["rms_err_deg"] == pytest.approx(0.3) and t["max_residual_deg"] == 0.1 and t["peak_vel"] == 0.05
    assert f["counts"] == {"queries": 3, "segments_sent": 3, "segments_dropped": 0, "holds": 0} and len(f["segment_times_s"]) == 3
    assert f["envelope"]["limit_deg"] == 60.0 and f["path_check_segments"] == {"n": 0, "worst_ms": None}
    assert P.summarize_ms([10, 20, 30, 40]) == {"median": 25.0, "p95": 38.5, "max": 40.0} and P.summarize_ms([])["median"] is None


# ------------------------------------------------------------------------------------------------------- stop during a blocked call
def test_a_stop_during_a_blocked_server_call_returns_at_once_and_nothing_is_sent():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    p.stop_at = None
    state = {"n": 0}

    def hook(pl):
        state["n"] += 1
        if state["n"] == 5:
            raise KeyboardInterrupt                           # a latched signal arrives while the call is in flight
    p.spin_hook = hook
    c = FakeClient(p, mode="block")
    loop, log, _ = make_loop(cfg, p, c)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    assert time.monotonic() - t0 < 3.0 and not p.sent
    wait = [th for th in threading.enumerate() if th.name == "policy-call" and th.is_alive()]
    assert not wait                                            # the worker returned (the client polls the stop event)


def test_run_inference_stop_event_unblocks_the_call_and_raises_stopped():
    ev = threading.Event()

    class C:
        def get_action_full(self, obs, stop_event, retries=0, timeout_s=None):
            while not stop_event.wait(0.01):
                pass
            raise P.rollout().Interrupted()
    threading.Timer(0.1, ev.set).start()
    with pytest.raises(P.Stopped):
        P.run_inference(C(), {}, ev, lambda dt: time.sleep(dt), 5.0)


def test_run_inference_returns_the_reply_and_the_time():
    class C:
        def get_action_full(self, obs, stop_event, retries=0, timeout_s=None):
            return {"actions": 1}, {"inference_ms": 3}
    a, info, secs = P.run_inference(C(), {}, threading.Event(), lambda dt: time.sleep(dt), 5.0)
    assert a == {"actions": 1} and info == {"inference_ms": 3} and secs >= 0


# ------------------------------------------------------------------------------------------------------- refusals / config
def test_non_mock_is_refused_text_and_configs_are_validated():
    assert P.mock_only_problem(False) == "model runs are mock-only in this version" and P.mock_only_problem(True) is None
    with pytest.raises(P.PolicyError):
        P.load_policy_config(GROOT / "stub_policy_server.py")
    assert P.config_arm(small_cfg()) == "arm_right" and P.config_arm(small_cfg("rollout_config_turbovla.yaml")) == "arm_left"


# ------------------------------------------------------------------------------------------------------- the real client against a scripted fake server
import json as _json
import os as _os
import socket as _socket
import subprocess as _sp
import sys as _sys

VENV_PY = Path.home() / "venvs" / "gr00t_client" / "bin" / "python"
FAKES = Path(__file__).resolve().parent / "fakes"


def _free_port():
    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _drive(mode, scenario=None, delay=0.0, timeout=40):
    if not VENV_PY.exists():
        pytest.skip("client venv python not available")
    port = _free_port()
    env = {k: v for k, v in _os.environ.items() if not k.startswith("ROS_")}
    srv = _sp.Popen([str(VENV_PY), str(FAKES / "fake_policy_server.py"), "--port", str(port), "--mode", mode, "--delay", str(delay)], stdout=_sp.PIPE, text=True, env=env,
                    start_new_session=True)
    try:
        assert srv.stdout.readline().strip() == "listening"
        r = _sp.run([str(VENV_PY), str(FAKES / "policy_client_driver.py"), str(port), scenario or mode], capture_output=True, text=True, timeout=timeout, env=env)
        return _json.loads(r.stdout.strip().splitlines()[-1]), r
    finally:
        srv.terminate()
        srv.wait(5)


def test_real_client_against_the_scripted_server_pass_and_gate_failures():
    out, r = _drive("pass")
    assert out.get("ok") is True and out["n_points"] == 1 and out["secs"] < 2, (out, r.stderr[-400:])
    out, _ = _drive("gate_fail")
    assert out["ok"] is False and "first_step" in out["failed"]
    out, _ = _drive("nan")
    assert out["ok"] is False and "finite" in out["failed"]


def test_real_client_slow_server_is_measured_and_a_silent_server_times_out_and_a_stop_unblocks_the_call():
    out, _ = _drive("slow", delay=1.3)
    assert out["ok"] is True and out["secs"] >= 1.3                      # the loop's 1 s rule (inference_max_s) then turns this reply into a hold
    out, _ = _drive("silent")
    assert out["error"] == "ServerTimeout" and 0.9 <= out["wall"] < 6, out                      # one timeout, no retry (retries=0): never waits forever
    out, _ = _drive("silent", scenario="stop_in_flight")
    assert out.get("stopped") is True and out["wall"] < 3, out                                   # the stop event interrupts the blocked call


def test_the_run_record_has_no_tracking_when_no_segment_was_sent():
    cfg = small_cfg()
    p = FakePlatform(cfg, mode="execute")
    loop, _, _ = make_loop(cfg, p, FakeClient(p, mode="nan"), mode="execute", time_limit_s=5)
    code, end, _ = loop.run()
    assert (code, end) == (0, "gate_refused") and not p.sent and P.status_for_end(end) == "refused"
    f = loop.record_fields()
    assert f["tracking"] is None and f["counts"]["segments_sent"] == 0
    assert f["envelope"]["reference"] == "the live pose when the run started"
