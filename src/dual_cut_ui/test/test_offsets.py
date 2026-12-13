"""Per-arm side-cut offsets: validation, refusals, plan invalidation, read-back, persistence and the restore at UI start.

The executor side (the parameters, their ranges, clearing its own plan) is NOT part of this package: the fake bridge stands in."""
import json
import threading
import time

import pytest

from dual_cut_ui import bridge as B
from dual_cut_ui import offsets as O
from helpers import Env


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.close()


def setv(env, arm="left", toward=3.0, up=4.0, end_out=5.0, top_across=0.0, page="op", back_up=0.0):
    return env.act("set_side_cut_offsets", {"arm": arm, "toward_mm": toward, "up_mm": up, "end_out_mm": end_out, "top_across_mm": top_across, "back_up_mm": back_up}, page=page)


def view(env):
    return env.core.state("op")["offsets"]


def wait_for(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ------------------------------------------------------------------------------------------------ apply
def test_apply_writes_metres_to_that_arm_only_and_reports_the_executor_read_back(env):
    s, r = setv(env, "right", toward=3, up=4, end_out=5)
    assert s == 200 and r["ok"] is True and "Plan again" in r["message"]
    assert env.bridge.offset_writes == [("right", {"toward": 0.003, "up": 0.004, "end_out": 0.005, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False})]
    v = view(env)
    assert v["arms"]["right"]["held_mm"] == {"toward": 3.0, "up": 4.0, "end_out": 5.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}
    assert v["arms"]["left"]["held_mm"] == {"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}
    assert v["ranges_mm"] == {"toward": [-10.0, 15.0], "up": [-8.0, 10.0], "end_out": [-10.0, 10.0], "top_across": [-10.0, 10.0], "back_up": [-10.0, 10.0], "down_deg": [0.0, 30.0]}


def test_reset_writes_zero(env):
    setv(env)
    s, r = env.act("reset_side_cut_offsets", {"arm": "left"})
    assert s == 200 and r["ok"] is True
    assert env.bridge.offset_writes[-1] == ("left", {"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False})
    assert view(env)["arms"]["left"]["held_mm"] == {"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}


@pytest.mark.parametrize("args", [
    {"arm": "left", "toward_mm": 15.1, "up_mm": 0, "end_out_mm": 0},
    {"arm": "left", "toward_mm": -10.1, "up_mm": 0, "end_out_mm": 0},
    {"arm": "left", "toward_mm": 0, "up_mm": 10.1, "end_out_mm": 0},
    {"arm": "left", "toward_mm": 0, "up_mm": -8.1, "end_out_mm": 0},
    {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": 10.1},
    {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": -10.1},
    {"arm": "left", "toward_mm": "3", "up_mm": 0, "end_out_mm": 0},
    {"arm": "left", "toward_mm": True, "up_mm": 0, "end_out_mm": 0},
    {"arm": "left", "toward_mm": float("nan"), "up_mm": 0, "end_out_mm": 0},
    {"arm": "left", "toward_mm": 0, "up_mm": 0},
    {"arm": "both", "toward_mm": 0, "up_mm": 0, "end_out_mm": 0},
    {"toward_mm": 0, "up_mm": 0, "end_out_mm": 0},
])
def test_bad_values_are_refused_before_anything_is_sent(env, args):
    s, r = env.act("set_side_cut_offsets", args)
    assert s == 400 and r["ok"] is False
    assert env.bridge.count("set_side_cut_offsets") == 0


def test_range_limits_are_inclusive(env):
    s, _ = setv(env, toward=15.0, up=10.0, end_out=10.0)
    assert s == 200
    s, _ = setv(env, toward=-10.0, up=-8.0, end_out=-10.0)
    assert s == 200


def test_read_only_page_is_403(env):
    env.core.touch("other")
    s, r = setv(env, page="other")
    assert s == 403 and env.bridge.count("set_side_cut_offsets") == 0


def test_executor_rejection_is_reported_and_not_persisted(env, tmp_path):
    env.bridge.offset_ok = False
    s, r = setv(env)
    assert s == 409 and "NOT applied" in r["message"]
    assert not (tmp_path / "side_cut_offsets.json").exists()


# ------------------------------------------------------------------------------------------------ refusals
def test_refused_while_a_job_runs(env):
    ev = threading.Event()
    env.bridge.block["plan"] = ev
    assert env.act("plan")[0] == 200
    try:
        assert wait_for(lambda: env.core._job_running())
        s, r = setv(env)
        assert s == 409 and "job is running" in r["message"]
        assert env.bridge.count("set_side_cut_offsets") == 0
        assert view(env)["can_apply"] is False
    finally:
        ev.set()
        env.wait_job()


@pytest.mark.parametrize("state", [B.STATE_PLANNING, B.STATE_WAITING_BARRIER, B.STATE_EXECUTING])
def test_refused_while_the_coordinator_plans_or_executes(env, state):
    env.bridge.push_status(state=state, plan_seq=3, plan_retained=True, phase_validated=True)
    s, r = setv(env)
    assert s == 409 and "wait until it ends" in r["message"]
    assert env.bridge.count("set_side_cut_offsets") == 0


def test_refused_while_an_inspection_runs(env, monkeypatch):
    monkeypatch.setattr(env.core.insp, "running", lambda: True)
    s, r = setv(env)
    assert s == 409 and "inspection" in r["message"]
    assert env.bridge.count("set_side_cut_offsets") == 0


def test_refused_when_the_coordinator_status_is_stale(env):
    env.clock.advance(60.0)
    s, r = setv(env)
    assert s == 409 and "stale or missing" in r["message"]


# ------------------------------------------------------------------------------------------------ plan invalidation
def test_a_change_invalidates_the_retained_plan_until_a_new_plan(env):
    assert env.core.state("op")["cut"]["can_cut"] is True
    s, r = setv(env)
    assert s == 200
    st = env.core.state("op")
    assert st["cut"]["can_cut"] is False
    assert any("side-cut offsets changed" in b and "Plan again" in b for b in st["cut"]["blockers"])
    assert st["offsets"]["plan_invalid"] is True
    s, r = env.act("execute", {"plan_seq": 3})
    assert s == 409 and env.bridge.count("trigger") == 0
    env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=4, plan_retained=True, phase_validated=True)     # a new plan
    assert env.core.state("op")["cut"]["can_cut"] is True
    assert env.core.state("op")["offsets"]["plan_invalid"] is False


def test_a_failed_write_still_invalidates_the_plan(env):
    env.bridge.offset_ok = False
    setv(env)
    assert env.core.state("op")["cut"]["can_cut"] is False


# ------------------------------------------------------------------------------------------------ persistence
def test_last_applied_values_are_saved(env, tmp_path):
    setv(env, "left", 1.5, -2.0, 0.5)
    setv(env, "right", 3, 4, 5)
    data = json.loads((tmp_path / "side_cut_offsets.json").read_text())
    assert data["arms"] == {"left": {"toward": 1.5, "up": -2.0, "end_out": 0.5, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}, "right": {"toward": 3.0, "up": 4.0, "end_out": 5.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}}
    loaded, problem, _times = O.load(str(tmp_path / "side_cut_offsets.json"))
    assert problem == "" and loaded["left"]["up"] == -2.0


def test_saved_values_are_shown_but_not_applied_when_auto_restore_is_off(tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"left": {"toward": 3.0, "up": 4.0, "end_out": 5.0}}, {"left": 1700000000.0})
    env = Env(tmp_path, offsets_auto_restore=False)
    try:
        env.core.start()
        time.sleep(0.3)
        assert env.bridge.offset_writes == []                       # opt-in only: nothing was written
        v = view(env)["arms"]["left"]
        assert v["saved_mm"] == {"toward": 3.0, "up": 4.0, "end_out": 5.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False} and v["saved_at"] == 1700000000.0
        assert v["held_mm"] == {"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False} and v["differs_from_saved"] is True
        assert view(env)["arms"]["right"]["saved_mm"] is None
    finally:
        env.close()


def test_restore_saved_is_an_explicit_operator_action_with_the_apply_refusals(tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"left": {"toward": 3.0, "up": 4.0, "end_out": 5.0}})
    env = Env(tmp_path)
    try:
        s, r = env.act("restore_side_cut_offsets", {"arm": "right"})
        assert s == 409 and "no valid saved offsets" in r["message"] and env.bridge.offset_writes == []
        env.core.touch("other")
        assert env.act("restore_side_cut_offsets", {"arm": "left"}, page="other")[0] == 403
        env.bridge.push_status(state=B.STATE_EXECUTING, plan_seq=3, plan_retained=True, phase_validated=True)
        s, r = env.act("restore_side_cut_offsets", {"arm": "left"})
        assert s == 409 and env.bridge.offset_writes == []
        env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=3, plan_retained=True, phase_validated=True)
        s, r = env.act("restore_side_cut_offsets", {"arm": "left"})
        assert s == 200 and "Plan again" in r["message"]
        assert env.bridge.offset_writes == [("left", {"toward": 0.003, "up": 0.004, "end_out": 0.005, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False})]
        assert env.core.state("op")["cut"]["can_cut"] is False      # the plan is invalidated like after Apply
        assert view(env)["arms"]["left"]["differs_from_saved"] is False
    finally:
        env.close()


def test_apply_records_the_time_it_was_saved(env, tmp_path):
    setv(env, "left", 1, 2, 3)
    data = json.loads((tmp_path / "side_cut_offsets.json").read_text())
    assert "left" in data["saved_at_arm"]
    assert view(env)["arms"]["left"]["saved_at"] == data["saved_at_arm"]["left"]


def test_the_executors_combined_depth_refusal_is_passed_on_clearly(env):
    env.bridge.offset_ok = False
    s, r = setv(env, toward=15)
    assert s == 409 and "NOT applied" in r["message"]


def test_a_corrupt_file_is_reported_and_ignored(tmp_path):
    (tmp_path / "side_cut_offsets.json").write_text("{not json")
    env = Env(tmp_path)
    try:
        v = view(env)
        assert "unreadable" in v["file_problem"] and v["arms"]["left"]["saved_mm"] is None
    finally:
        env.close()


def test_an_out_of_range_saved_arm_is_not_restored(tmp_path):
    (tmp_path / "side_cut_offsets.json").write_text(json.dumps({"arms": {
        "left": {"toward": 99, "up": 0, "end_out": 0}, "right": {"toward": 1, "up": 0, "end_out": 0}}}))
    env = Env(tmp_path)
    try:
        v = view(env)
        assert "left:" in v["file_problem"]
        assert v["arms"]["left"]["saved_mm"] is None and v["arms"]["right"]["saved_mm"] == {"toward": 1.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}
    finally:
        env.close()


def test_no_persistence_when_the_file_is_disabled(tmp_path):
    env = Env(tmp_path, offsets_file="")
    try:
        assert setv(env)[0] == 200
        assert view(env)["persisted"] is False
        assert not (tmp_path / "side_cut_offsets.json").exists()
    finally:
        env.close()


# ------------------------------------------------------------------------------------------------ top across
def test_top_across_is_written_in_metres_shown_and_saved(env, tmp_path):
    s, r = setv(env, "left", 1, 2, 3, top_across=-4.0)
    assert s == 200 and env.bridge.offset_writes[-1] == ("left", {"toward": 0.001, "up": 0.002, "end_out": 0.003, "top_across": -0.004, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False})
    assert view(env)["arms"]["left"]["held_mm"]["top_across"] == -4.0
    data = json.loads((tmp_path / "side_cut_offsets.json").read_text())
    assert data["arms"]["left"]["top_across"] == -4.0


@pytest.mark.parametrize("v", [10.1, -10.1, "1", True, float("nan")])
def test_top_across_is_validated(env, v):
    s, r = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": 0, "top_across_mm": v})
    assert s == 400 and env.bridge.offset_writes == []


def test_top_across_limits_are_accepted(env):
    assert setv(env, top_across=10.0)[0] == 200 and setv(env, top_across=-10.0)[0] == 200


def test_files_without_top_across_load_as_zero(tmp_path):
    p = str(tmp_path / "old.json")
    (tmp_path / "old.json").write_text(json.dumps({"arms": {"left": {"toward": 1, "up": 2, "end_out": 3}}}))
    loaded, problem, _ = O.load(p)
    assert problem == "" and loaded["left"] == {"toward": 1.0, "up": 2.0, "end_out": 3.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}


def test_an_executor_without_top_across_is_unavailable_not_an_error(env):
    env.bridge.offsets["left"] = ({"toward": 0.001, "up": 0.0, "end_out": 0.0, "top_across": None, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}, env.clock())
    v = view(env)["arms"]["left"]
    assert v["known"] is True and v["held_mm"]["top_across"] is None and v["held_mm"]["toward"] == 1.0


def test_saved_values_are_auto_restored_once_per_executor_appearance(tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"right": {"toward": -0.5, "up": 6.5, "end_out": 5.0, "top_across": -3.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False}})
    env = Env(tmp_path, offsets_restore_period_s=0.02)
    try:
        env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=1, plan_retained=False, phase_validated=False)
        env.core.start()
        want = ("right", {"toward": -0.0005, "up": 0.0065, "end_out": 0.005, "top_across": -0.003, "back_up": 0.0, "down_deg": 0.0, "edge_lift": False})
        assert wait_for(lambda: want in env.bridge.offset_writes)
        assert [w for w in env.bridge.offset_writes if w[0] == "left"] == []      # nothing saved for the left arm
        n = len(env.bridge.offset_writes)
        # the executor keeps answering with OTHER values (manual param set): not overwritten again
        env.bridge.offsets["right"] = ({k: 0.0 for k in B.OFFSET_KEYS}, env.bridge.offsets["right"][1])
        time.sleep(0.2)
        assert len(env.bridge.offset_writes) == n
    finally:
        env.close()


def test_auto_restore_waits_while_refused(tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"left": {"toward": 3.0, "up": 4.0, "end_out": 0.0}})
    env = Env(tmp_path, offsets_restore_period_s=0.02)
    try:
        env.bridge.push_status(state=B.STATE_EXECUTING, plan_seq=1, plan_retained=True, phase_validated=True)
        env.core.start()
        time.sleep(0.2)
        assert env.bridge.offset_writes == []
        env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=1, plan_retained=True, phase_validated=True)
        assert wait_for(lambda: any(w[0] == "left" for w in env.bridge.offset_writes))
    finally:
        env.close()


# ------------------------------------------------------------------------------------------------ back up
def test_back_up_is_written_in_metres_shown_and_saved(env, tmp_path):
    s, r = setv(env, "right", 1, 2, 3, back_up=4.5)
    assert s == 200 and env.bridge.offset_writes[-1] == ("right", {"toward": 0.001, "up": 0.002, "end_out": 0.003, "top_across": 0.0, "back_up": 0.0045, "down_deg": 0.0, "edge_lift": False})
    assert view(env)["arms"]["right"]["held_mm"]["back_up"] == 4.5
    data = json.loads((tmp_path / "side_cut_offsets.json").read_text())
    assert data["arms"]["right"]["back_up"] == 4.5


@pytest.mark.parametrize("v", [10.1, -10.1, "1", True, float("nan")])
def test_back_up_is_validated(env, v):
    s, r = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": 0, "back_up_mm": v})
    assert s == 400 and env.bridge.offset_writes == []


def test_back_up_limits_are_accepted_and_missing_means_zero(env):
    assert setv(env, back_up=10.0)[0] == 200 and setv(env, back_up=-10.0)[0] == 200
    s, _ = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 1, "up_mm": 0, "end_out_mm": 0})
    assert s == 200 and env.bridge.offset_writes[-1][1]["back_up"] == 0.0


# ------------------------------------------------------------------------------------------------ blade down-angle (degrees, optional)
def setd(env, deg, arm="left", **kw):
    a = {"arm": arm, "toward_mm": 0, "up_mm": 0, "end_out_mm": 0, "down_deg": deg}
    a.update(kw)
    return env.act("set_side_cut_offsets", a)


def test_down_deg_is_written_in_degrees_not_metres_while_the_others_stay_metres(env, tmp_path):
    s, r = setd(env, 15.0, toward_mm=2)
    assert s == 200 and env.bridge.offset_writes[-1] == ("left", {"toward": 0.002, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 15.0, "edge_lift": False})
    v = view(env)
    assert v["arms"]["left"]["held_mm"]["down_deg"] == 15.0 and v["arms"]["left"]["held_mm"]["toward"] == 2.0
    assert v["units"]["down_deg"] == "deg" and v["units"]["toward"] == "mm" and v["ranges_mm"]["down_deg"] == [0.0, 30.0]
    assert json.loads((tmp_path / "side_cut_offsets.json").read_text())["arms"]["left"]["down_deg"] == 15.0


@pytest.mark.parametrize("v", [30.1, -0.1, 45, "5", True, None, float("nan"), float("inf")])
def test_down_deg_is_validated(env, v):
    s, r = setd(env, v)
    assert s == 400 and env.bridge.offset_writes == []


def test_down_deg_limits_accepted_and_missing_means_zero(env):
    assert setd(env, 0.0)[0] == 200 and setd(env, 30.0)[0] == 200
    s, _ = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 1, "up_mm": 0, "end_out_mm": 0})
    assert s == 200 and env.bridge.offset_writes[-1][1]["down_deg"] == 0.0


def test_reset_sets_down_deg_to_zero(env):
    setd(env, 12.0)
    s, _ = env.act("reset_side_cut_offsets", {"arm": "left"})
    assert s == 200 and env.bridge.offset_writes[-1][1]["down_deg"] == 0.0
    assert view(env)["arms"]["left"]["held_mm"]["down_deg"] == 0.0


def test_down_deg_is_restored_from_the_saved_file_and_old_files_load_as_zero(env, tmp_path):
    setd(env, 10.0)
    env.bridge.offsets["left"] = ({k: 0.0 for k in B.OFFSET_KEYS}, env.clock())
    s, _ = env.act("restore_side_cut_offsets", {"arm": "left"})
    assert s == 200 and env.bridge.offset_writes[-1][1]["down_deg"] == 10.0
    (tmp_path / "old.json").write_text(json.dumps({"arms": {"left": {"toward": 1, "up": 2, "end_out": 3, "top_across": 0, "back_up": 0}}}))
    loaded, problem, _ = O.load(str(tmp_path / "old.json"))
    assert problem == "" and loaded["left"]["down_deg"] == 0.0


def test_an_executor_without_the_down_deg_param_does_not_fail_the_other_keys(env):
    env.bridge.offsets["left"] = ({"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": None}, env.clock())
    v = view(env)["arms"]["left"]
    assert v["known"] is True and v["held_mm"]["down_deg"] is None
    assert setd(env, 0.0, toward_mm=3)[0] == 200                 # 0 is fine: the key is simply not written


def test_parse_angled_blade_line():
    t = "angled blade: requested down-angle 15.0 deg, achieved min 12.5 / median 14.8 / max 15.2 deg over 37 stations"
    assert O.parse_angled_blade(t) == {"requested": 15.0, "min": 12.5, "median": 14.8, "max": 15.2, "stations": 37}
    assert O.parse_angled_blade("angled blade: requested down-angle 0 deg, achieved min -0.5 / median 0 / max 1 deg over 3 stations")["min"] == -0.5
    assert O.parse_angled_blade("something else") is None and O.parse_angled_blade("") is None


LINE = "angled blade: requested down-angle 15.0 deg, achieved min 12.5 / median 14.8 / max 15.2 deg over 37 stations"


def test_the_achieved_angle_of_the_newest_plan_is_shown_per_arm(env):
    setd(env, 15.0)
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge.angled["left"] = (LINE, env.clock())
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    a = view(env)["arms"]["left"]["angled"]
    assert a["line"]["parsed"]["median"] == 14.8 and a["line"]["current"] is True and a["warning"] == ""
    assert view(env)["arms"]["right"]["angled"] == {"line": None, "warning": ""}


def test_a_line_older_than_the_plan_start_is_marked_as_an_earlier_plan_and_warns(env):
    setd(env, 15.0)
    env.bridge.set_ready()
    env.bridge.angled["left"] = (LINE, env.clock())
    env.core._plan_started = env.clock() + 10                    # a newer plan started after that line
    env.bridge._plan_report = ('{"ok": true}', env.clock() + 20)
    a = view(env)["arms"]["left"]["angled"]
    assert a["line"]["current"] is False and "NOT" in a["warning"]


def test_warning_when_the_angle_is_set_but_no_line_came_back_after_a_plan(env):
    setd(env, 10.0)
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    a = view(env)["arms"]["left"]["angled"]
    assert a["line"] is None and "no 'angled blade' line" in a["warning"] and "10 deg" in a["warning"]


def test_no_warning_without_angle_or_without_a_finished_plan(env):
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    assert view(env)["arms"]["left"]["angled"]["warning"] == ""          # angle 0
    setd(env, 10.0)                                                       # offsets change: the plan is gone
    env.bridge.push_status(state=B.STATE_IDLE, plan_seq=3, plan_retained=False, phase_validated=False)
    assert view(env)["arms"]["left"]["angled"]["warning"] == ""


def test_a_planning_status_stamps_the_plan_start(env):
    assert env.core._plan_started is None
    env.bridge.set_ready()
    t = env.clock()
    env.core._plan_started = None
    env.bridge.push_status(state=B.STATE_PLANNING, plan_seq=3, plan_retained=False, phase_validated=False)
    assert env.core._plan_started is not None and env.core._plan_started >= t


def test_rosout_logger_names_map_to_arms():
    rosout_arm = B.rosout_arm
    assert rosout_arm("arm_left.box_h_cut_executor") == "left" and rosout_arm("arm_right.box_h_cut_executor") == "right"
    assert rosout_arm("box_h_cut_executor") is None and rosout_arm("arm_left.other") is None and rosout_arm("dual_cut_coordinator") is None


def test_down_deg_keeps_the_operator_only_and_busy_refusals(env):
    env.core.state("op")
    s, _ = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": 0, "down_deg": 10, "edge_lift": False}, page="other")
    assert s == 403 and env.bridge.offset_writes == []
    env.bridge.push_status(state=B.STATE_EXECUTING, plan_seq=3, plan_retained=True, phase_validated=True)
    s, r = setd(env, 10.0)
    assert s == 409 and env.bridge.offset_writes == []


# ------------------------------------------------------------------------------------------------ measured lid lift switch (bool, optional)
ELINE = "side edge lift: on, snapshot lift +3.2 mm (file face left), operator up +1.0 mm, effective up +4.2 mm"


def setl(env, on, arm="left", **kw):
    a = {"arm": arm, "toward_mm": 0, "up_mm": 1, "end_out_mm": 0, "edge_lift": on}
    a.update(kw)
    return env.act("set_side_cut_offsets", a)


def test_edge_lift_is_a_bool_for_the_executor_parameter_and_shown_as_held(env, tmp_path):
    assert B.OFFSET_PARAMS["edge_lift"] == "left_cut_side_edge_lift_enabled" and "edge_lift" in B.OFFSET_BOOL_KEYS
    s, _ = setl(env, True)
    sent = env.bridge.offset_writes[-1][1]
    assert s == 200 and sent["edge_lift"] is True and sent["up"] == 0.001
    v = view(env)["arms"]["left"]
    assert v["held_mm"]["edge_lift"] is True and v["held_mm"]["up"] == 1.0
    assert view(env)["arms"]["right"]["held_mm"]["edge_lift"] is False
    assert json.loads((tmp_path / "side_cut_offsets.json").read_text())["arms"]["left"]["edge_lift"] is True


@pytest.mark.parametrize("bad", [1, 0, "true", 1.0, [True]])
def test_edge_lift_must_be_a_real_bool(env, bad):
    s, r = setl(env, bad)
    assert s == 400 and "edge_lift" in json.dumps(r) and env.bridge.offset_writes == []


def test_missing_edge_lift_in_a_request_or_an_old_saved_file_means_off(env, tmp_path):
    s, _ = env.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 0, "up_mm": 0, "end_out_mm": 0})
    assert s == 200 and env.bridge.offset_writes[-1][1]["edge_lift"] is False
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"version": 1, "arms": {"left": {"toward": 1.0, "up": 2.0, "end_out": 3.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 5.0}}}))
    loaded, problem, _ = O.load(str(path))
    assert problem == "" and loaded["left"]["edge_lift"] is False and loaded["left"]["down_deg"] == 5.0


def test_edge_lift_is_restored_and_reset(env, tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"left": {**B.OFFSET_ZERO, "toward": 1.0, "edge_lift": True}})
    env2 = Env(tmp_path, offsets_auto_restore=False)
    try:
        s, _ = env2.act("restore_side_cut_offsets", {"arm": "left"})
        assert s == 200 and env2.bridge.offset_writes[-1][1]["edge_lift"] is True and env2.bridge.offset_writes[-1][1]["toward"] == 0.001
        s, _ = env2.act("reset_side_cut_offsets", {"arm": "left"})
        assert s == 200 and env2.bridge.offset_writes[-1][1]["edge_lift"] is False
        assert env2.core.state("op")["offsets"]["arms"]["left"]["held_mm"]["edge_lift"] is False
    finally:
        env2.close()


def test_edge_lift_auto_restore_when_an_executor_appears(tmp_path):
    O.save(str(tmp_path / "side_cut_offsets.json"), {"right": {**B.OFFSET_ZERO, "edge_lift": True}})
    e = Env(tmp_path, offsets_restore_period_s=0.02)
    try:
        e.bridge.push_status(state=B.STATE_IDLE, plan_seq=0, plan_retained=False, phase_validated=False)
        e.core.start()
        assert wait_for(lambda: any(a == "right" and v["edge_lift"] is True for a, v in e.bridge.offset_writes))
    finally:
        e.close()


def test_an_executor_without_the_edge_lift_param_does_not_fail_the_other_keys(env):
    held = dict(B.OFFSET_ZERO)
    held["edge_lift"] = None
    env.bridge.offsets["left"] = ({**held}, env.clock())
    v = view(env)["arms"]["left"]
    assert v["known"] is True and v["held_mm"]["edge_lift"] is None


def test_parse_edge_lift_lines():
    p = O.parse_edge_lift(ELINE)
    assert p == {"on": True, "snapshot_mm": 3.2, "face": "left", "operator_up_mm": 1.0, "effective_up_mm": 4.2, "clamped_from_mm": None}
    p = O.parse_edge_lift("side edge lift: on, snapshot has no side_edge_lift_m (0 mm), operator up +1.0 mm, effective up +1.0 mm")
    assert p["snapshot_mm"] is None and p["effective_up_mm"] == 1.0 and p["clamped_from_mm"] is None
    p = O.parse_edge_lift("side edge lift: on, snapshot lift +3.2 mm (file face left), operator up +9.0 mm, effective up +10.0 mm (CLAMPED from +12.2 mm)")
    assert p["clamped_from_mm"] == 12.2 and p["effective_up_mm"] == 10.0
    assert O.parse_edge_lift("something else") is None and O.parse_edge_lift("") is None


def test_the_edge_lift_line_of_the_newest_plan_is_shown_per_arm(env):
    setl(env, True)
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge.edge_lift["left"] = (ELINE, env.clock())
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    a = view(env)["arms"]["left"]["edge_lift"]
    assert a["line"]["parsed"]["effective_up_mm"] == 4.2 and a["line"]["current"] is True and a["warning"] == ""
    assert view(env)["arms"]["right"]["edge_lift"] == {"line": None, "warning": ""}


def test_an_edge_lift_line_older_than_the_plan_start_is_an_earlier_plan_and_warns(env):
    setl(env, True)
    env.bridge.set_ready()
    env.bridge.edge_lift["left"] = (ELINE, env.clock())
    env.core._plan_started = env.clock() + 10
    env.bridge._plan_report = ('{"ok": true}', env.clock() + 20)
    a = view(env)["arms"]["left"]["edge_lift"]
    assert a["line"]["current"] is False and "NOT" in a["warning"]


def test_warning_when_the_switch_is_on_but_no_line_came_back_after_a_plan(env):
    setl(env, True)
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    a = view(env)["arms"]["left"]["edge_lift"]
    assert a["line"] is None and "no 'side edge lift' line" in a["warning"]


def test_warning_when_the_plan_says_the_snapshot_had_no_lift(env):
    setl(env, True)
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge.edge_lift["left"] = ("side edge lift: on, snapshot has no side_edge_lift_m (0 mm), operator up +1.0 mm, effective up +1.0 mm",
                                    env.clock())
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    a = view(env)["arms"]["left"]["edge_lift"]
    assert a["line"]["current"] is True and "NOTHING was added" in a["warning"]


def test_no_edge_lift_warning_when_off_or_when_no_plan_finished(env):
    env.bridge.set_ready()
    env.core._plan_started = env.clock() - 5
    env.bridge._plan_report = ('{"ok": true}', env.clock())
    assert view(env)["arms"]["left"]["edge_lift"]["warning"] == ""          # switch off
    setl(env, True)                                                          # offsets change: the plan is gone
    env.bridge.push_status(state=B.STATE_IDLE, plan_seq=3, plan_retained=False, phase_validated=False)
    assert view(env)["arms"]["left"]["edge_lift"]["warning"] == ""          # plan failed / none retained


def test_snapshot_lift_is_shown_before_planning(env):
    from helpers import write_snapshot
    assert view(env)["snapshot_lift_mm"] is None                                  # recorded snapshot has no field
    write_snapshot(env.snap, mutate=lambda d: d.__setitem__("side_edge_lift_m", {"left": 0.0032, "right": 0.0021}))
    got = view(env)["snapshot_lift_mm"]
    assert abs(got["left"] - 3.2) < 1e-9 and abs(got["right"] - 2.1) < 1e-9
    write_snapshot(env.snap, mutate=lambda d: d.__setitem__("side_edge_lift_m", {"left": 0.0032}))
    got = view(env)["snapshot_lift_mm"]
    assert abs(got["left"] - 3.2) < 1e-9 and got["right"] is None
