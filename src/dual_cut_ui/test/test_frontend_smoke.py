"""Runs the page script under node with a stub DOM against real state JSON (skipped without node), plus static layout checks."""
import json
import os
import re
import shutil
import subprocess

import pytest

from dual_cut_ui import bridge as B
from helpers import Env, read_data, old_placement_limits

NODE = shutil.which("node")
STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dual_cut_ui", "static")
APP = os.path.join(STATIC, "app.js")
SMOKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend_smoke.js")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def run_page(tmp_path, state, mode="", local_storage=None):
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state))
    env = dict(os.environ, SMOKE_LOCALSTORAGE=json.dumps(local_storage or {}))
    r = subprocess.run([NODE, SMOKE, APP, str(p), mode], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def full_state(tmp_path, report="sequence_plan_report.json"):
    e = Env(tmp_path)
    try:
        e.bridge._plan_report = (read_data(report), e.clock())
        e.bridge._exec_reports = [(read_data("sequence_exec_report.json"), e.clock())]
        e.bridge.results["plan"] = (True, json.loads(read_data(report))["message"])
        e.act("detect_and_plan")
        e.wait_job()
        e.bridge.set_ready()
        st = e.core.state("op")
        st["cameras"] = {"scene": {}, "left_gripper": {}, "left_wrist": {}}
        return st
    finally:
        e.close()


@needs_node
@pytest.mark.parametrize("report", ["sequence_plan_report.json", "side_first_report.json", "top_first_report.json"])
def test_page_renders_a_full_state_without_errors(tmp_path, report):
    out = run_page(tmp_path, full_state(tmp_path, report))
    assert out["pill"] == "PLANNED" and "planned" in out["pillClass"]
    assert "Ctrl L ✓" in out["chips"] and "Execution ON" in out["chips"] and "snapshot" in out["chips"]
    assert out["cutDisabled"] is False and out["enable"] == "true" and out["readback"] == "ENABLED"
    assert out["op"] == "You are the operator" and out["takeHidden"] is True
    assert out["calls"][0].startswith("GET /api/state")
    assert "Makespan" in out["result"] and "<svg" in out["result"] and "Placement (info)" in out["result"] and "Cut permission" in out["result"]
    assert "Snapshot age" in out["result"] and "Top cut L / R" in out["result"] and "Min cross" in out["result"]
    assert any('"software_stop"' in b for b in out["afterStop"]) and out["stopBanner"] == "sent"
    assert out["cutDialogOpen"] is True and "#3" in out["cutSummary"]
    assert set(out["tabs"]) == {"summary", "detection", "phases", "plan", "log", "inspection"}


@needs_node
def test_step_rows_are_short_and_the_plan_message_is_shown_once(tmp_path):
    st = full_state(tmp_path, "side_first_report.json")
    out = run_page(tmp_path, st)
    assert "Plan OK - makespan 91 s est." in out["steps"]
    msg = st["plan"]["message"]
    first = msg[:60]
    # the long coordinator message appears in the Plan tab only (not in the steps, summary, phases or log)
    assert first not in out["steps"] and first not in out["tabs"]["summary"] and first not in out["tabs"]["phases"]
    assert msg not in out["tabs"]["log"]
    assert out["tabs"]["plan"].count(first) == 1
    assert "Parallel phases take the longer arm, serial phases the sum" in out["tabs"]["phases"]
    assert "50.3 s" in out["tabs"]["phases"] or "50.2 s" in out["tabs"]["phases"]          # serial phase B: 23.0 + 27.3


@needs_node
def test_a_long_refusal_is_shortened_in_the_step_row(tmp_path):
    st = full_state(tmp_path)
    st["job"]["state"] = "failed"
    st["job"]["steps"][1].update(state="failed", detail="refused: " + "z" * 300)
    out = run_page(tmp_path, st)
    assert "z" * 150 not in out["steps"] and "…" in out["steps"]


@needs_node
def test_action_reply_stays_after_later_renders(tmp_path):
    out = run_page(tmp_path, full_state(tmp_path))
    assert out["lastAfterRearm"] == "Rearm: rearmed (plan cleared)" and "ok" in out["lastClass"]
    assert out["lastAfterRender"] == "Rearm: rearmed (plan cleared)"
    assert out["lastAfterStop"].startswith("Software stop: ")                      # replaced only by the NEXT action


@needs_node
def test_plan_not_retained_is_flagged_and_dimmed(tmp_path):
    st = full_state(tmp_path)
    st["coordinator"].update(plan_retained=False, plan_seq=0, state=B.STATE_IDLE, state_name="IDLE")
    out = run_page(tmp_path, st)
    assert "Plan not retained any more (rearm / new plan needed)" in out["tabs"]["summary"]
    assert 'class="dim"' in out["tabs"]["summary"]
    assert "Plan not retained any more" in out["tabs"]["phases"] and "Plan not retained any more" in out["tabs"]["plan"]
    st["coordinator"].update(plan_retained=True, state=B.STATE_PLANNED, state_name="PLANNED")
    out = run_page(tmp_path, st)
    assert "not retained" not in out["tabs"]["summary"] and 'class="dim"' not in out["tabs"]["summary"]


@needs_node
def test_failed_plan_report_is_flagged(tmp_path):
    st = full_state(tmp_path)
    st["plan"] = dict(st["plan"], ok=False, message="top seam coverage refused: GAP between the cuts")
    out = run_page(tmp_path, st)
    assert "The last plan attempt failed: top seam coverage refused" in out["tabs"]["summary"]


@needs_node
def test_stale_values_are_shown_as_unknown_never_as_good(tmp_path):
    st = full_state(tmp_path)
    st["coordinator"].update(online=False, state_name="COORDINATOR OFFLINE")
    st["gates"]["all_enabled"] = False
    out = run_page(tmp_path, st)
    assert "Execution ?" in out["chips"] and "Execution off" not in out["chips"]
    assert out["readback"] == "unknown" and "Close execution gates" in out["enableText"] and out["enable"] == "false"
    assert "joints ?" in out["chips"]
    st = full_state(tmp_path)                                              # coordinator alive, read-backs stale
    st["gates"]["fresh"] = False
    st["health"]["fresh"] = False
    out = run_page(tmp_path, st)
    assert "Execution ?" in out["chips"] and "Ctrl L ?" in out["chips"] and "HW R ?" in out["chips"]
    assert "Ctrl L ✓" not in out["chips"] and "Execution ON" not in out["chips"]


@needs_node
def test_page_renders_offline_stopped_and_read_only(tmp_path):
    st = full_state(tmp_path)
    st["coordinator"].update(online=False, state_name="COORDINATOR OFFLINE")
    st["operator"]["is_operator"] = False
    st["cut"] = {"can_cut": False, "blockers": ["read-only: you are not the operator", "a <b>tag</b>"]}
    st["plan"], st["svg"], st["job"], st["gates"], st["health"] = None, None, None, None, None
    st["snapshot"] = {"available": False, "error": "cannot read snapshot x"}
    out = run_page(tmp_path, st)
    assert out["pill"] == "COORDINATOR OFFLINE" and "offline" in out["pillClass"] and out["cutDialogOpen"] is False
    assert out["cutDisabled"] is True and "read-only: you are not the operator (+1 more" in out["why"]
    assert "cannot read snapshot x" in out["tabs"]["detection"] and out["op"] == "Read-only" and out["takeHidden"] is False
    assert "&lt;b&gt;tag&lt;/b&gt;" in out["tabs"]["plan"] and "<b>" not in out["tabs"]["plan"]
    st["coordinator"].update(online=True, state_name="STOPPED", stop_reason="software stop")
    out = run_page(tmp_path, st)
    assert out["pill"] == "STOPPED: software stop" and "stopped" in out["pillClass"]


@needs_node
def test_execution_progress_is_shown_while_running(tmp_path):
    st = full_state(tmp_path, "side_first_report.json")
    st["coordinator"].update(state=B.STATE_EXECUTING, state_name="EXECUTING", phase="B")
    st["execution"] = {"active": True, "phase": "B", "run_elapsed_s": 60.0, "phase_elapsed_s": 12.0}
    out = run_page(tmp_path, st)
    assert "Running phase B: 12 s of 50 s planned" in out["execLine"] and out["execLineHidden"] is False
    pres = run_page(tmp_path, st, "present")
    assert "Executing - phase B" in pres["result"] and "12 s of 50 s planned" in pres["result"] and "Run: 60 s of 91 s est." in pres["result"]


@needs_node
def test_presenter_view_shows_kpis_carton_and_progress_without_tabs(tmp_path):
    out = run_page(tmp_path, full_state(tmp_path), "present")
    assert out["op"] == "Presenter view" and out["takeHidden"] is True
    for needle in ("Makespan", "Top cut L / R", "Min cross", "Snapshot age", "Cut permission", "Placement (info)", "<svg", "Last run: phase A completed"):
        assert needle in out["result"] or needle in out["tabs"]["summary"], needle
    assert "lastAfterRearm" not in out                                       # no controls were exercised


def test_presenter_css_hides_every_control_but_software_stop():
    css = open(os.path.join(STATIC, "style.css")).read()
    assert re.search(r"body\.present \.ctl, body\.present \.opctl, body\.present #tabbar \{ display: none !important", css)
    html = open(os.path.join(STATIC, "index.html")).read()
    # every button in the page is either inside .ctl, marked opctl, a tab, a dialog button, the banner dismiss or the stop button
    for m in re.finditer(r"<button([^>]*)>", html):
        attrs = m.group(1)
        ok = ('opctl' in attrs or 'id="stop"' in attrs or 'class="tab"' in attrs or 'dlg-' in attrs or 'banner-' in attrs
              or 'id="det-toggle"' in attrs or 'id="cam-menu-btn"' in attrs)          # view-only: change what THIS page shows
        assert ok, attrs
    ctl = html[html.index('class="card ctl opctl"'):html.index('id="result"')]
    assert 'id="btn-dp"' in ctl and 'id="cut-btn"' in ctl and 'id="btn-enable"' in ctl


def test_layout_is_a_fixed_viewport_grid_without_horizontal_scroll():
    css = open(os.path.join(STATIC, "style.css")).read()
    assert re.search(r"body \{[^}]*height: 100vh[^}]*overflow: hidden", css)
    assert re.search(r"\* \{[^}]*overflow-wrap: anywhere", css)
    assert re.search(r"\.tabbody \{[^}]*overflow-y: auto; overflow-x: hidden", css)
    assert "pre.log { margin: 0; white-space: pre-wrap" in css
    assert "font-size: clamp(14px, 1.6vh, 20px)" in css                      # scales between 1366x768 and 1920x1080
    assert "#tile-large { flex: 1 1 0; min-height: 0; }" in css
    assert re.search(r"main \{[^}]*grid-template-rows: minmax\(0, 1fr\)", css)     # the row is capped to the viewport, so children cannot push it out
    html = open(os.path.join(STATIC, "index.html")).read()
    # the operator's controls sit in the first (non-scrolling) card of the right column, ahead of the scrolling result card
    assert html.index('id="btn-dp"') < html.index('id="btn-enable"') < html.index('id="cut-btn"') < html.index('id="result-body"')
    assert 'id="tabbar"' in html and html.count('data-tab=') == 6


def test_every_element_id_used_by_the_script_exists_in_the_page():
    js = open(APP).read()
    html = open(os.path.join(STATIC, "index.html")).read()
    used = set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js)) | set(re.findall(r"getElementById\('([A-Za-z0-9_-]+)'\)", js))
    ids = set(re.findall(r'id="([^"]+)"', html))
    assert used and not (used - ids), sorted(used - ids)
    assert 'id="stop"' in html and ">Software stop<" in html and "E-stop" not in html
    assert "/static/app.js" in html and "/static/style.css" in html


def test_camera_polling_rates_in_the_page():
    js = open(APP).read()
    assert "large: 125, small: 500" in js                                    # 8 Hz / 2 Hz
    assert "const others = names.filter((n) => n !== bigCam)" in js          # the big camera has no duplicate small tile
    assert "if (document.hidden || !S) return;" in js                        # no fetching while the tab is hidden


# ---- round 3 -------------------------------------------------------------------------------------------------------------
def test_dialogs_are_never_modal_and_the_top_bar_stays_above_the_backdrop():
    js = open(APP).read()
    css = open(os.path.join(STATIC, "style.css")).read()
    html = open(os.path.join(STATIC, "index.html")).read()
    assert "showModal" not in re.sub(r"//.*", "", js).replace("never showModal()", "")       # only the explanatory comment may mention it
    assert ".show()" in js and "openDlg('dlg-confirm')" in js and "openDlg('dlg-cut')" in js and "openDlg('dlg-image')" in js
    z = lambda sel: int(re.search(re.escape(sel) + r" \{[^}]*z-index: (\d+)", css).group(1))      # noqa: E731
    assert z(".topbar") > z("dialog") > z(".backdrop") > 0                                      # stop button above dialogs and backdrop
    assert re.search(r"\.topbar \{ position: relative; z-index", css)                          # z-index only works on a positioned element
    assert "dialog::backdrop" not in css                                                       # no top-layer backdrop
    assert 'id="backdrop"' in html
    # the stop button is in the top bar, not inside any dialog or the backdrop
    assert html.index('id="stop"') < html.index('id="backdrop"') < html.index('<dialog')
    assert not re.search(r"<dialog[^>]*>(?:(?!</dialog>).)*id=\"stop\"", html, re.S)


@needs_node
def test_software_stop_works_with_every_dialog_open(tmp_path):
    out = run_page(tmp_path, full_state(tmp_path))
    d = out["dialogs"]
    assert d["cut"] == {"open": True, "backdropShown": True, "stop": True, "stillOpen": True, "backdropGone": True}
    assert d["image"]["open"] and d["image"]["backdropShown"] and d["image"]["stop"] and d["image"]["closedByEsc"]
    assert d["confirm"]["open"] and d["confirm"]["backdropShown"] and d["confirm"]["stop"] and d["confirm"]["cancelledByBackdrop"]


def test_the_zoom_dialog_cannot_reach_the_top_bar():
    css = open(os.path.join(STATIC, "style.css")).read()
    assert "max-height: 78vh" in css and "top: 50%" in css and "dialog#dlg-image img { max-height: 60vh" in css


@needs_node
def test_last_action_shows_the_job_result_when_the_job_ends(tmp_path):
    st = full_state(tmp_path, "side_first_report.json")
    out = run_page(tmp_path, st)
    assert out["lastAfterJob"] == "Detect & plan: done - Plan OK - makespan 91 s est." and "ok" in out["lastAfterJobClass"]
    # a failed plan
    st["job"].update(state="failed", message="refused: gap")
    st["job"]["steps"][1].update(state="failed", detail="top seam coverage refused: GAP between the cuts")
    out = run_page(tmp_path, st)
    assert out["lastAfterJob"].startswith("Detect & plan: failed at Plan - top seam coverage refused") and "bad" in out["lastAfterJobClass"]
    # a failed detect
    st["job"]["steps"][0].update(state="failed", detail="prerequisite or recorder timeout: is the scene camera running?")
    st["job"]["steps"][1].update(state="skipped", detail="")
    out = run_page(tmp_path, st)
    assert "failed at Detect - prerequisite or recorder timeout" in out["lastAfterJob"]
    st["job"].update(state="cancelled")
    assert run_page(tmp_path, st)["lastAfterJob"] == "Detect & plan: cancelled"


def test_the_job_line_is_not_overwritten_by_a_newer_action():
    js = open(APP).read()
    assert "if (w.seq !== lastSeq) return;" in js and "jobWatch = { id: r.job" in js


@needs_node
def test_kpi_coverage_value_is_short_and_nowrap(tmp_path):
    out = run_page(tmp_path, full_state(tmp_path), "present")
    assert "0-85 / 82-100 %" in out["result"] and "0-85 % / 82-100 %" not in out["result"]
    css = open(os.path.join(STATIC, "style.css")).read()
    assert re.search(r"\.kpi \.v \{[^}]*white-space: nowrap", css)


def test_presenter_images_fill_the_column():
    css = open(os.path.join(STATIC, "style.css")).read()
    assert re.search(r"\.pview \{[^}]*grid-template-rows: minmax\(0, 1fr\) minmax\(0, 1fr\)", css)           # SVG and overlay: half each
    assert re.search(r"\.pview \.topdown svg, \.pview img\.thumb \{[^}]*width: 100%; height: 100%", css)


def test_top_bar_shows_the_lab_and_compal_logos():
    html = open(os.path.join(STATIC, "index.html")).read()
    brand = html[html.index('<div class="brand">'):html.index('id="state-pill"')]
    for src, alt in (("/static/lab_logo.png", "Hucenrotia Lab"), ("/static/compal_logo.svg", "Compal")):
        assert f'src="{src}"' in brand and f'alt="{alt}"' in brand
        assert os.path.isfile(os.path.join(STATIC, os.path.basename(src)))      # flat static/: installed by setup.py's glob
    svg = open(os.path.join(STATIC, "compal_logo.svg")).read().lower()
    assert svg.startswith("<svg") and not any(t in svg for t in ("<script", "onload", "javascript:", "foreignobject"))
    assert "Dual-arm cutting" in brand


def cam_state(tmp_path):
    st = full_state(tmp_path)
    st["cameras"] = {"scene": {}, "knife": {}, "left_wrist": {}, "left_gripper": {}}
    st["cameras_default_off"] = ["knife"]
    return st


@needs_node
@pytest.mark.parametrize("mode", ["", "present"])
def test_camera_menu_switches_cameras_on_and_off(tmp_path, mode):
    out = run_page(tmp_path, cam_state(tmp_path), mode)
    c = out["cams"]
    for n in ("scene", "knife", "left_wrist", "left_gripper"):                 # every camera has a checkbox, in every view
        assert f'data-cam="{n}"' in c["menu"]
    assert 'data-cam="knife"> knife' in c["menu"] and 'data-cam="scene" checked' in c["menu"]   # knife starts off (server default)
    assert 'data-cam="knife"' not in c["small"] and 'data-cam="left_wrist"' in c["small"] and c["large"].startswith("scene")
    assert c["afterSceneOff"]["large"] == "left wrist" and 'data-cam="left_wrist"' not in c["afterSceneOff"]["small"]
    assert sorted(json.loads(c["afterSceneOff"]["saved"])) == ["knife", "scene"]              # remembered in this browser
    assert c["allOff"]["large"] == "" and c["allOff"]["small"] == "" and "switched off" in c["allOff"]["nosig"]
    assert c["allOff"]["nosigHidden"] is False
    assert 'data-cam="knife"' in c["allOn"]["small"] and json.loads(c["allOn"]["saved"]) == []
    assert c["menuOpen"] and c["menuClosedByEsc"]


@needs_node
def test_the_browser_choice_wins_over_the_server_default(tmp_path):
    out = run_page(tmp_path, cam_state(tmp_path), local_storage={"dual_cut_ui.cameras_off": "[]"})
    assert 'data-cam="knife"' in out["cams"]["small"] and 'data-cam="knife" checked' in out["cams"]["menu"]
    out = run_page(tmp_path, cam_state(tmp_path), local_storage={"dual_cut_ui.cameras_off": "not json"})
    assert 'data-cam="knife"' not in out["cams"]["small"]                      # unreadable -> the server default


def test_camera_menu_is_not_an_operator_control():
    html = open(os.path.join(STATIC, "index.html")).read()
    btn = html[html.index('id="cam-menu-btn"') - 60:html.index('id="cam-menu-btn"') + 120]
    assert "opctl" not in btn                                                # viewers and the presenter view may use it


# ---------------------------------------------------------------- cut permission, placement notes, blocked-detection switch
def blocked_state(tmp_path, allowed_on=False, blocked=True):
    from helpers import write_snapshot
    e = Env(tmp_path, placement_limits=old_placement_limits())
    try:
        if blocked:
            write_snapshot(e.snap, mutate=lambda d: d.__setitem__("cut_permission", {
                "status": "blocked", "reasons": [{"code": "generic_seam_unconfirmed"}], "flags": []}))
        e.bridge.set_ready()
        if allowed_on:
            e.bridge._allow_blocked = (True, e.clock())
        st = e.core.state("op")
        st["cameras"] = {"scene": {}, "left_wrist": {}}
        return st
    finally:
        e.close()


@needs_node
def test_blocked_detection_is_prominent_and_the_switch_asks_first(tmp_path):
    out = run_page(tmp_path, blocked_state(tmp_path))
    assert out["perm"]["hidden"] is False and out["perm"]["cls"] == "permline bad"
    assert "BLOCKED" in out["perm"]["text"] and "generic_seam_unconfirmed" in out["perm"]["text"] and "Cut is refused" in out["perm"]["text"]
    assert out["allow"]["hidden"] is False and out["allow"]["text"] == "Allow blocked detection" and out["allow"]["checked"] == "false"
    assert out["allow"]["readback"] == "off" and out["allow"]["disabled"] is False
    assert out["cutDisabled"] is True and "BLOCKED" in out["why"]
    assert out["allowDialogTitle"] == "Cut a BLOCKED detection?" and "generic_seam_unconfirmed" in out["allowDialogText"]
    assert len(out["allowPosts"]) == 1 and json.loads(out["allowPosts"][0]) == {"action": "set_allow_blocked_detection", "args": {"enabled": True}}


@needs_node
def test_switch_off_needs_no_dialog(tmp_path):
    out = run_page(tmp_path, blocked_state(tmp_path, allowed_on=True))
    assert out["allow"]["checked"] == "true" and out["allow"]["readback"] == "ALLOWED" and "click to switch off" in out["allow"]["text"]
    assert "cut allowed by the switch" in out["perm"]["text"] and out["cutDisabled"] is False
    assert [json.loads(b)["args"] for b in out["allowPosts"]] == [{"enabled": False}]
    assert out["allowDialogTitle"] != "Cut a BLOCKED detection?"


@needs_node
def test_an_allowed_detection_shows_no_switch(tmp_path):
    out = run_page(tmp_path, blocked_state(tmp_path, blocked=False))
    assert out["perm"]["cls"] == "permline ok" and out["perm"]["text"] == "Detection: cut permission ALLOWED"
    assert out["allow"]["hidden"] is True


@needs_node
def test_placement_warning_is_shown_with_the_hint_and_says_it_blocks_nothing(tmp_path):
    out = run_page(tmp_path, blocked_state(tmp_path, blocked=False))          # the recorded snapshot: centre x 0.453
    assert out["place"]["hidden"] is False
    h = out["place"]["html"]
    assert "placement warning" in h and "Left face probably out of reach" in h and "toward -x" in h and "Information only: nothing is blocked" in h
    assert "Placement (info)" in out["result"] and "warning" in out["result"]
    det = out["tabs"]["detection"]
    assert "Left face reach" in det and "probably out of reach" in det and "Tested region" in det and "Right holder / table" in det
    assert out["cutDisabled"] is False                                          # the warning does not block Cut


@needs_node
def test_no_placement_warning_for_a_good_placement(tmp_path):
    from helpers import write_snapshot, Env as E2, old_placement_limits
    fix = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "placement_20261022.json")))["detections"]
    e = E2(tmp_path, placement_limits=old_placement_limits())
    try:
        write_snapshot(e.snap, mutate=lambda d: d.update(fix["t062904"]["snapshot"]))
        e.bridge.set_ready()
        st = e.core.state("op")
        st["cameras"] = {"scene": {}}
    finally:
        e.close()
    out = run_page(tmp_path, st)
    assert out["place"]["hidden"] is True and "in tested area" in out["result"]


@needs_node
def test_vla_link_is_shown_only_for_a_valid_local_url_and_a_hostile_value_never_becomes_an_href(tmp_path):
    st = full_state(tmp_path)
    good = "http://127.0.0.1:8097/?token=abc_DEF-123"
    for mode in ("", "present"):
        out = run_page(tmp_path, dict(st, vla_ui_url=good), mode)
        assert out["uiSwitchHidden"] is False and out["vlaHref"] == good
        for bad in (None, "", "javascript:alert(1)", "http://evil.example:8097/?token=abc", "http://127.0.0.1:8097/?token=a b",
                    "http://127.0.0.1:8097/?token=abc\"><img src=x>", "http://localhost:8097/?token=abc", "http://127.0.0.1:8097/x?token=abc",
                    "https://127.0.0.1:8097/?token=abc", 7, {"a": 1}):
            out = run_page(tmp_path, dict(st, vla_ui_url=bad), mode)
            assert out["uiSwitchHidden"] is True and out.get("vlaHref") is None, bad
    out = run_page(tmp_path, {k: v for k, v in st.items() if k != "vla_ui_url"})
    assert out["uiSwitchHidden"] is True and out.get("vlaHref") is None


def test_vla_link_markup_opens_in_a_new_tab_without_opener_and_has_no_static_href():
    html = open(os.path.join(STATIC, "index.html")).read()
    m = re.search(r'<a id="vla-link"[^>]*>', html)
    assert m and 'rel="noopener noreferrer"' in m.group(0) and 'target="_blank"' in m.group(0) and "href" not in m.group(0)
    assert 'id="ui-switch"' in html and "hidden" in re.search(r'<nav id="ui-switch"[^>]*>', html).group(0)
    assert "innerHTML" not in open(APP).read().split("function renderUiSwitch")[1].split("function renderTop")[0]


# ---- the Inspection tab ----------------------------------------------------------------------------------------------------
def insp_state(tmp_path, job=None, **over):
    st = full_state(tmp_path)
    ins = st["inspection"]
    ins["motion"] = {"on": True, "blockers": []}
    for k in ("before", "after"):                                  # full_state() has the CUT armed (gates ON); the inspection page is shown with them OFF
        ins["blockers"][k] = [b for b in ins["blockers"][k] if "execution gates are ON" not in b]
    ins.update(over)
    if job is not None:
        ins["job"] = job
    return st


def per_move_job(**over):
    job = {"id": "insp1_x", "stage": "before", "box_id": "boxA", "state": "running", "outcome": "", "exit_code": None, "execute": True, "real": False,
           "started_at": 1.0, "ended_at": None, "pid": 5, "stop_requested_at": None, "stop_wait_s": None, "stop_unconfirmed": False, "unconfirmed_detail": "", "refusal": "",
           "pending_prompt": {"id": 5, "kind": "per_move", "text": "t", "arm": "left", "label": "left_face", "duration_s": 12.0, "max_change_deg": 40.0, "views": None,
                              "preview_rel": "before/plan/preview_left_face.png"},
           "move": {"arm": "left", "label": "left_face", "phase": "gates", "reason": None},
           "captures": [{"view": "left_face", "arm": "left", "color_rel": "before/left_face_color.png", "pose_error_mm": 0.4, "pose_error_deg": 0.1}],
           "plan_views": {"left_face": {"view": "left_face", "arm": "left", "ok": True, "reused": False, "preview_rel": "before/plan/preview_left_face.png"},
                          "right_top_seam_1": {"view": "right_top_seam_1", "arm": "right", "ok": False, "reason": "none reachable", "reused": None, "preview_rel": None}},
           "plan_done": {"mode": "execute"}, "job_dir": "/x", "params": {}, "log": ["fake capture started", "move left: left_face"]}
    job.update(over)
    return job


@needs_node
def test_inspection_tab_idle_shows_mode_default_box_and_enabled_start_buttons(tmp_path):
    out = run_page(tmp_path, insp_state(tmp_path))["insp"]
    assert out["resultHidden"] is True and out["inspHidden"] is False
    assert out["mode"] == "mock" and "ok" in out["modeClass"] and out["status"] == "No inspection yet."
    assert out["box"].startswith("box_20") and out["before"] is False                       # operator, switch ON, no blockers: BEFORE enabled
    assert out["after"] is True and "AFTER" in out["why"] and "finished cut" in out["why"]       # AFTER needs a finished cut
    assert out["stopDisabled"] is True and out["prompt"] == "" and out["runLineHidden"] is True and out["unconfirmedHidden"] is True


@needs_node
def test_inspection_tab_real_cell_is_marked_and_switch_off_blocks_motion_not_plan(tmp_path):
    st = insp_state(tmp_path, real=True, motion={"on": False, "blockers": []})
    st["gates"]["all_enabled"] = True                                                              # the CUT's switch is irrelevant to the inspection page
    out = run_page(tmp_path, st)["insp"]
    assert out["mode"] == "REAL cell" and "bad" in out["modeClass"]
    assert out["before"] is True and "Enable inspection motion" in out["why"]                    # moving needs the inspection's own switch ON
    assert out["motionText"] == "Enable inspection motion" and out["motionChecked"] == "false" and out["motionRb"] == "off"
    assert out["motionPosts"] == [{"enabled": True}]                                              # a confirm dialog first, then the local switch


@needs_node
def test_motion_switch_is_blocked_while_a_coordinator_gate_is_on(tmp_path):
    msg = "the coordinator's execution gates are ON (execution_enabled): switch the Cut's 'Enable execution' off first"
    st = insp_state(tmp_path, motion={"on": False, "blockers": [msg]}, blockers={"before": [msg], "after": [msg]})
    out = run_page(tmp_path, st)["insp"]
    assert out["motionDisabled"] is True and "blocked: the coordinator's execution gates are ON" in out["motionRb"] and out["before"] is True
    assert out["motionPosts"] == []                                                               # a disabled switch sends nothing
    out = run_page(tmp_path, insp_state(tmp_path))["insp"]
    assert out["motionText"].startswith("Inspection motion ENABLED") and out["motionChecked"] == "true" and out["motionRb"] == "ENABLED"


@needs_node
def test_inspection_tab_after_is_enabled_after_a_cut_and_offered(tmp_path):
    st = insp_state(tmp_path, after_offer=True, cut_done={"count": 1, "at": 5.0}, blockers={"before": [], "after": []})
    out = run_page(tmp_path, st)["insp"]
    assert out["after"] is False and out["offerCardHidden"] is False and out["offerHidden"] is False
    st = insp_state(tmp_path, after_offer=False, cut_done={"count": 1, "at": 5.0}, blockers={"before": [], "after": []})
    assert run_page(tmp_path, st)["insp"]["offerCardHidden"] is True


@needs_node
def test_inspection_tab_is_read_only_for_a_non_operator(tmp_path):
    st = insp_state(tmp_path)
    st["operator"]["is_operator"] = False
    out = run_page(tmp_path, st)["insp"]
    assert out["before"] is True and out["after"] is True and "not the operator" in out["why"]


@needs_node
def test_per_move_prompt_with_preview_hold_to_confirm_and_answers(tmp_path):
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job()))["insp"]
    assert "Move left arm to left_face" in out["prompt"] and "HOLD TO GO" in out["prompt"] and 'data-pid="5"' in out["prompt"]
    assert "40 deg" in out["prompt"] and "12 s" in out["prompt"] and "Skip this move" in out["prompt"] and "Quit inspection" in out["prompt"]
    assert "disabled" not in out["prompt"].split("HOLD TO GO")[0].split("<button")[-1]            # the hold button is enabled (operator + switch on)
    assert "blob:x" in out["prompt"]                                                              # the planned view is shown once fetched
    assert out["status"].startswith("BEFORE boxA: running") and "left_face" in out["status"] and "final gates" in out["status"]
    assert out["runLineHidden"] is False and "boxA" in out["runText"] and out["stopDisabled"] is False
    assert "plan left_face" in out["plan"] and "right_top_seam_1: none reachable" in out["plan"] and "left_face (0.4 mm)" in out["caps"]
    assert "fake capture started" in out["log"]
    # hold-to-confirm: released after 0.5 s -> nothing; held 1.6 s -> ONE answer carrying hold_ms; a stale prompt id is never answered
    assert out["earlyRelease"] == {"posts": 0, "bar": "0"}
    assert out["midBar"] in ("40%", "47%", "53%", "60%")
    assert out["fullHold"] == [{"job": "insp1_x", "prompt_id": 5, "answer": "go", "hold_ms": 1500}]
    assert out["answers"][-1] == {"job": "insp1_x", "prompt_id": 5, "answer": "skip"}              # skip needs no hold
    assert out["staleHold"] == 0
    assert out["stopPosts"] == 1


@needs_node
def test_hold_is_disabled_without_the_execution_switch_and_after_a_stop(tmp_path):
    st = insp_state(tmp_path, job=per_move_job(), motion={"on": False, "blockers": []})
    out = run_page(tmp_path, st)["insp"]
    assert "disabled" in out["prompt"] and "Enable inspection motion" in out["prompt"]
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job(stop_requested_at=2.0)))["insp"]
    assert "STOP sent" in out["status"] and "disabled" in out["prompt"]


@needs_node
def test_real_move_confirmation_and_ack_prompts(tmp_path):
    pp = {"id": 2, "kind": "move_confirm_once", "text": "Type MOVE", "views": ["left_face", "right_face"], "arm": None, "label": None}
    out = run_page(tmp_path, insp_state(tmp_path, real=True, job=per_move_job(pending_prompt=pp, real=True)))["insp"]
    assert "REAL hardware: the arms WILL move" in out["prompt"] and "HOLD TO MOVE" in out["prompt"] and "left_face, right_face" in out["prompt"] and "Cancel inspection" in out["prompt"]
    assert out["fullHold"] == [{"job": "insp1_x", "prompt_id": 2, "answer": "move", "hold_ms": 1500}]
    pp = {"id": 9, "kind": "ack_unconfirmed", "text": "Type ACK"}
    job = per_move_job(pending_prompt=pp, stop_unconfirmed=True, unconfirmed_detail="left_face: stop could not be confirmed", stop_requested_at=3.0)
    out = run_page(tmp_path, insp_state(tmp_path, job=job))["insp"]
    assert "STOP UNCONFIRMED - USE THE E-STOP" in out["prompt"] and "ACK: remove the collision objects" in out["prompt"] and "HOLD" not in out["prompt"]
    assert out["unconfirmedHidden"] is False and out["bannerUnconfirmedHidden"] is False


@needs_node
def test_unconfirmed_stop_banner_stays_after_the_process_ended(tmp_path):
    job = per_move_job(state="ended", outcome="stop_unconfirmed", exit_code=4, pending_prompt=None, stop_unconfirmed=True, ended_at=9.0)
    out = run_page(tmp_path, insp_state(tmp_path, job=job))["insp"]
    assert out["bannerUnconfirmedHidden"] is False and "STOP UNCONFIRMED" in out["status"] and out["runLineHidden"] is True and out["prompt"] == ""
    job = per_move_job(state="ended", outcome="completed", exit_code=0, pending_prompt=None, ended_at=9.0)
    out = run_page(tmp_path, insp_state(tmp_path, job=job))["insp"]
    assert out["bannerUnconfirmedHidden"] is True and "finished" in out["status"] and out["stopDisabled"] is True and out["before"] is False


@needs_node
def test_start_posts_the_form_and_the_truth_form_roundtrip(tmp_path):
    out = run_page(tmp_path, insp_state(tmp_path))["insp"]
    s = out["startPosts"][0]
    assert s["stage"] == "before" and s["box_id"] == "boxA" and s["views"] == "all" and s["arms"] == ["left", "right"] and s["execute"] is True
    assert s["scale"] == 0.1 and s["assume_cut_done"] is False
    assert "Ground truth for boxA" in out["truthForm"] and out["truthForm"].count('class="tline"') == 3 and "ref left" in out["truthForm"] and "75 to 233" in out["truthForm"]
    assert 'value="441.2"' in out["truthForm"]
    # lines left on "skip" are not sent; "no" sends the uncut text; the 409 -> confirm -> overwrite retry
    first, second = out["truthPosts"]
    assert first["box_id"] == "boxA" and sorted(first["lines"]) == ["left_face", "top_seam"] and "overwrite" not in first
    assert first["lines"]["top_seam"] == {"fully_cut": True, "uncut_text": "", "note": "n", "length_mm": 441.2}
    assert first["lines"]["left_face"]["fully_cut"] is False and first["lines"]["left_face"]["uncut_text"] == "75-120"
    assert second["overwrite"] is True and out["truthMsg"].startswith("Saved: top_seam: FULLY CUT")


def test_inspection_html_css_and_presenter_view():
    html = open(os.path.join(STATIC, "index.html")).read()
    css = open(os.path.join(STATIC, "style.css")).read()
    for ident in ("insp-before", "insp-after", "insp-stop", "insp-stop-ctl", "insp-box", "insp-prompt", "insp-truth", "banner-unconfirmed", "insp-offer-card"):
        assert f'id="{ident}"' in html
    body = html[html.index('id="inspection-body"'):html.index("</main>")]
    for m in re.finditer(r"<button([^>]*)>", body):
        assert "opctl" in m.group(1), m.group(1)                                                  # every inspection button is hidden in the presenter view
    assert re.search(r"body\.present #inspection-body[^{]*\{ display: none !important", css)
    js = open(APP).read()
    assert "inspHoldStep" in js and "hold_ms: HOLD_MS" in js and "/api/inspection/answer" in js
    assert "showModal" not in re.sub(r"//.*", "", js).replace("never showModal()", "")


@needs_node
def test_presenter_view_never_shows_the_inspection(tmp_path):
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job()), "present")
    assert "insp" not in out and "HOLD" not in out["result"]


@needs_node
def test_a_stop_that_never_finishes_shows_not_confirmed_after_the_threshold(tmp_path):
    js = open(APP).read()
    assert re.search(r"const STOP_UNCONFIRMED_AFTER_S = 5;", js) and "stop_wait_s >= STOP_UNCONFIRMED_AFTER_S" in js and "stop_wait_s >= 5" not in js          # one constant
    moving = {"arm": "left", "label": "left_face", "phase": "moving", "reason": None}
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job(stop_requested_at=3.0, stop_wait_s=2.0, move=moving, pending_prompt=None)))["insp"]
    assert out["bannerUnconfirmedHidden"] is True and out["unconfirmedHidden"] is True and "STOP sent" in out["status"]        # only 2 s: not yet
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job(stop_requested_at=3.0, stop_wait_s=7.4, move=moving, pending_prompt=None)))["insp"]
    assert out["bannerUnconfirmedHidden"] is False and out["unconfirmedHidden"] is False
    assert out["bannerUnconfirmedText"] == "STOP not confirmed after 7 s - USE THE E-STOP" and out["unconfirmedText"] == out["bannerUnconfirmedText"]
    cancelled = dict(moving, phase="cancelled")
    out = run_page(tmp_path, insp_state(tmp_path, job=per_move_job(stop_requested_at=3.0, stop_wait_s=9.0, move=cancelled, pending_prompt=None)))["insp"]
    assert out["bannerUnconfirmedHidden"] is True                                          # the goal was cancelled: no alarm
    job = per_move_job(state="ended", outcome="stop_unconfirmed", exit_code=-11, pending_prompt=None, stop_unconfirmed=True, stop_requested_at=3.0)
    out = run_page(tmp_path, insp_state(tmp_path, job=job))["insp"]
    assert out["bannerUnconfirmedHidden"] is False and out["bannerUnconfirmedText"].startswith("STOP UNCONFIRMED - USE THE E-STOP")


@needs_node
def test_orphan_banner_and_stop_button(tmp_path):
    orphan = {"pid": 4242, "pgid": 4242, "box_id": "boxO", "stage": "after", "job_id": "j", "started_at": 1.0, "events_path": "/x"}
    out = run_page(tmp_path, insp_state(tmp_path, orphan=orphan))["insp"]
    assert out["orphanHidden"] is False and "ORPHAN inspection (after boxO, pid 4242)" in out["orphanText"] and "blocked" in out["orphanText"]
    assert out["orphanStopPosts"] == 1
    out = run_page(tmp_path, insp_state(tmp_path))["insp"]
    assert out["orphanHidden"] is True
    html = open(os.path.join(STATIC, "index.html")).read()
    assert 'id="orphan-stop"' in html and "Stop orphan inspection" in html


# ---- look (VLA-hub grey): contrast of the colour pairs, fonts referenced and present ----------------------------------------
def _css_tokens():
    css = open(os.path.join(STATIC, "style.css")).read()
    root = css[css.index(":root {"):css.index("}", css.index(":root {"))]
    return css, dict(re.findall(r"--([a-z0-9-]+): (#[0-9a-fA-F]{6})", root))


def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _ratio(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_look_text_colour_pairs_have_enough_contrast():
    _, t = _css_tokens()
    t["pill-exec"] = "#0f3a8a"
    t["enable-on"] = "#8a5a12"
    main = [("text", "bg"), ("text", "surface"), ("text", "topbar"), ("text", "surface-2"), ("text-strong", "bg")]
    other = [("text-2", "surface"), ("text-2", "bg"), ("text-2", "surface-3"), ("text-2", "topbar"), ("text-3", "surface"),
             ("accent", "topbar"), ("accent", "surface-2"), ("accent", "surface"), ("accent-soft-fg", "accent-soft"),
             ("ok-fg", "ok-soft"), ("ok-fg", "surface"), ("ok-fg", "topbar"), ("warn-fg", "warn-soft"), ("warn-fg", "surface"), ("warn-fg", "topbar"),
             ("bad-fg", "bad-soft"), ("bad-fg", "surface"), ("bad-fg", "topbar"),
             ("on-fill", "danger-fill"), ("on-fill", "danger-fill-hover"), ("on-fill", "danger-deep"), ("on-fill", "go-fill"), ("on-fill", "go-fill-hover"),
             ("on-fill", "accent-fill"), ("on-fill", "pill-exec"), ("on-fill", "enable-on"), ("warn-fg", "bg")]
    for fg, bg in main:
        assert _ratio(t[fg], t[bg]) >= 7.0, (fg, bg, _ratio(t[fg], t[bg]))
    for fg, bg in other:
        assert _ratio(t[fg], t[bg]) >= 4.5, (fg, bg, _ratio(t[fg], t[bg]))


def test_look_fonts_are_referenced_and_present_and_installed():
    css, _ = _css_tokens()
    fonts = os.path.join(STATIC, "fonts")
    for f in ("inter-latin-wght-normal.woff2", "jetbrains-mono-latin-wght-normal.woff2", "LICENSE-Inter.txt", "LICENSE-JetBrainsMono.txt"):
        assert os.path.isfile(os.path.join(fonts, f)), f
    assert css.count("/static/fonts/inter-latin-wght-normal.woff2") >= 1 and css.count("/static/fonts/jetbrains-mono-latin-wght-normal.woff2") >= 1
    assert "--font-ui" in css and "--font-mono" in css
    setup_py = open(os.path.join(os.path.dirname(STATIC), "..", "setup.py")).read()
    assert "ui_static/fonts" in setup_py


def test_look_every_state_pill_has_its_own_colour_and_stop_is_red():
    css, t = _css_tokens()
    fills = {}
    for st in ("idle", "planning", "planned", "executing", "stopped"):
        m = re.search(r"\.pill\.[a-z., .]*" + st + r"[a-z., .]* \{ background: ([^;]+);", css)
        assert m, st
        fills[st] = m.group(1)
    assert len(set(fills.values())) == 5, fills
    assert re.search(r"#stop \{ background: var\(--danger-fill\)", css) and t["danger-fill"] == "#d1242f"
