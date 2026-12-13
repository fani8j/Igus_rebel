"""The per-arm side-cut offsets card of the page, run under node with the stub DOM (skipped without node)."""
import os

from dual_cut_ui import bridge as B
from helpers import Env
from test_frontend_smoke import STATIC, needs_node, run_page


def offsets_state(tmp_path, held=None, restored=False):          # restored=True: a differing saved value exists (shows "Saved ...")
    e = Env(tmp_path)
    try:
        e.bridge.set_ready()
        if held:
            e.bridge.offsets["left"] = (held, e.clock())
        if restored:
            e.core._off_saved["left"] = {"toward": 1.0, "up": 1.0, "end_out": 1.0}
            e.core._off_saved_at["left"] = 1700000000.0
        st = e.core.state("op")
        st["cameras"] = {"scene": {}, "left_wrist": {}}
        return st
    finally:
        e.close()


@needs_node
def test_offsets_card_shows_the_read_back_and_posts_apply_and_reset(tmp_path):
    out = run_page(tmp_path, offsets_state(tmp_path, {"toward": 0.003, "up": 0.004, "end_out": 0.005, "top_across": -0.002, "back_up": 0.003, "down_deg": 15.0, "edge_lift": False}, restored=True))["off"]
    assert out["leftRb"] == "toward 3 mm, up 4 mm, end out 5 mm, top across -2 mm, back up 3 mm, blade down-angle 15 deg, add measured lid lift to up off" and out["rightRb"] == "toward 0 mm, up 0 mm, end out 0 mm, top across 0 mm, back up 0 mm, blade down-angle 0 deg, add measured lid lift to up off"
    assert out["leftIn"] == ["3", "4", "5", "-2", "3", "15"] and out["rightIn"] == ["0", "0", "0", "0", "0", "0"]
    assert out["summary"] == "(left non-zero)"
    assert "Saved (" in out["leftNote"] and "not applied automatically" in out["leftNote"] and out["rightNote"] == ""
    assert out["leftRestoreHidden"] is False and out["rightRestoreHidden"] is True
    assert out["noticeHidden"] is True and out["applyDisabled"] is False and out["resetDisabled"] is False
    assert out["rangePosts"] == 0 and "outside [-10, 15] mm" in out["rangeMsg"]          # 99 mm: refused by the page, nothing sent
    assert out["rangePostsDeg"] == 0 and "down deg 31 deg is outside [0, 30] deg" in out["rangeMsgDeg"]       # the angle is in degrees
    assert [p["action"] for p in out["allPosts"]] == ["set_side_cut_offsets", "reset_side_cut_offsets"]
    assert out["applyPosts"][0]["args"] == {"arm": "left", "toward_mm": 3, "up_mm": 4, "end_out_mm": 5, "top_across_mm": 2, "back_up_mm": 3, "down_deg": 15, "edge_lift": False}
    assert out["allPosts"][1]["args"] == {"arm": "right"}


@needs_node
def test_offsets_card_is_locked_while_the_coordinator_is_busy(tmp_path):
    e = Env(tmp_path)
    try:
        e.bridge.push_status(state=B.STATE_EXECUTING, plan_seq=3, plan_retained=True, phase_validated=True)
        e.bridge.set_health()
        e.bridge.set_gate_values(True)
        st = e.core.state("op")
        st["cameras"] = {"scene": {}}
    finally:
        e.close()
    out = run_page(tmp_path, st)["off"]
    assert out["applyDisabled"] is True and out["noticeHidden"] is False and "Locked" in out["notice"]


@needs_node
def test_offsets_card_invalid_plan_notice(tmp_path):
    e = Env(tmp_path)
    try:
        e.bridge.set_ready()
        assert e.act("set_side_cut_offsets", {"arm": "left", "toward_mm": 1, "up_mm": 0, "end_out_mm": 0})[0] == 200
        st = e.core.state("op")
        st["cameras"] = {"scene": {}}
    finally:
        e.close()
    out = run_page(tmp_path, st)["off"]
    assert "retained plan is invalid" in out["notice"]


def test_offsets_card_is_in_the_page_and_hidden_in_the_present_view():
    html = open(os.path.join(STATIC, "index.html")).read()
    for arm in ("left", "right"):
        for key in ("toward", "up", "end_out", "top_across", "back_up", "down_deg", "edge_lift"):
            assert f'id="off-{arm}-{key}"' in html
        assert f'id="off-{arm}-angled"' in html
        assert f'id="off-{arm}-edgelift"' in html
        assert f'id="off-{arm}-apply"' in html and f'id="off-{arm}-reset"' in html and f'id="off-{arm}-readback"' in html
    assert "top across (mm, + = toward box front)" in html
    assert "back up (mm, + = higher at the back corner)" in html
    assert "blade down-angle (deg)" in html and "right arm UNTESTED" in html
    assert "Plan again before Cut" in html
    assert "body.present #offsets-card" in open(os.path.join(STATIC, "style.css")).read()


@needs_node
def test_offsets_card_shows_the_achieved_blade_angle_and_the_warning(tmp_path):
    line = "angled blade: requested down-angle 15.0 deg, achieved min 12.5 / median 14.8 / max 15.2 deg over 37 stations"
    e = Env(tmp_path)
    try:
        e.bridge.set_ready()
        e.bridge.offsets["left"] = ({"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 15.0, "edge_lift": False}, e.clock())
        e.bridge.offsets["right"] = ({"toward": 0.0, "up": 0.0, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 10.0, "edge_lift": False}, e.clock())
        e.core._plan_started = e.clock() - 5
        e.bridge.angled["left"] = (line, e.clock())          # the right arm planned but returned no line
        e.bridge._plan_report = ('{"ok": true}', e.clock())
        st = e.core.state("op")
        st["cameras"] = {"scene": {}}
    finally:
        e.close()
    out = run_page(tmp_path, st)["off"]
    assert "last plan: requested 15 deg, achieved min 12.5 / median 14.8 / max 15.2 deg over 37 stations" in out["leftAngled"]
    assert "WARNING" not in out["leftAngled"] and "warn" not in out["leftAngledClass"]
    assert "WARNING" in out["rightAngled"] and "may NOT have been applied" in out["rightAngled"] and "warn" in out["rightAngledClass"]


def test_offsets_card_help_explains_the_lid_lift_switch_and_the_auto_restore():
    html = open(os.path.join(STATIC, "index.html")).read()
    assert "adds the lid height the camera measured at this side edge to" in html and "lower your manual up by about that much" in html
    assert "never applied by themselves" not in html and "offsets_auto_restore" in html and 'id="off-snapshot-lift"' in html


@needs_node
def test_offsets_card_shows_the_lid_lift_switch_line_warning_and_snapshot_lift(tmp_path):
    from helpers import write_snapshot
    line = "side edge lift: on, snapshot lift +3.2 mm (file face left), operator up +1.0 mm, effective up +4.2 mm"
    e = Env(tmp_path)
    try:
        e.bridge.set_ready()
        write_snapshot(e.snap, mutate=lambda d: d.__setitem__("side_edge_lift_m", {"left": 0.0032, "right": 0.0021}))
        on = {"toward": 0.0, "up": 0.001, "end_out": 0.0, "top_across": 0.0, "back_up": 0.0, "down_deg": 0.0, "edge_lift": True}
        e.bridge.offsets["left"] = (dict(on), e.clock())
        e.bridge.offsets["right"] = (dict(on), e.clock())
        e.core._plan_started = e.clock() - 5
        e.bridge.edge_lift["left"] = (line, e.clock())             # the right arm planned but returned no line
        e.bridge._plan_report = ('{"ok": true}', e.clock())
        st = e.core.state("op")
        st["cameras"] = {"scene": {}}
    finally:
        e.close()
    out = run_page(tmp_path, st)["off"]
    assert out["leftLiftChecked"] is True and out["rightLiftChecked"] is True
    assert "last plan: on, snapshot lift +3.2 mm (file face left), operator up +1.0 mm, effective up +4.2 mm" in out["leftLift"] and "WARNING" not in out["leftLift"]
    assert "WARNING" in out["rightLift"] and "may NOT have been added" in out["rightLift"]
    assert out["snapLift"] == "Lid lift in the snapshot: left +3.2 mm, right +2.1 mm"
