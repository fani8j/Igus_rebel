"""UI round 3 (2026-11-19): what kept the scores at 7/10.  The plan-only warning scoped to the Replay tab, the shared mock stack row, the one-line foreign
server, VH.help as a disclosure, the live job identity, "Set up run", table key columns and the bottom pager, the Add a model name hints.  Uses the stub-DOM
runner of test_frontend_smoke (frontend_smoke.js with a scenario file)."""
import json
import re
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_round3_scenario.js"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("round3_fe")
    w = build_world(tmp)
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    runs = cat.list_runs()
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": runs,
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    for d in api["/api/datasets"]:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
    for r in runs:
        api[canon("/api/run", {"id": r["id"]})] = cat.run_detail(r["id"]) if hasattr(cat, "run_detail") else {}
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


# ------------------------------------------------------------------------------------------------ 1. the plan-only line belongs to the Replay tab
def test_the_plan_only_warning_is_one_line_inside_the_replay_panel_and_not_above_the_tabs(R):
    s = R["scoped"]
    assert s["line"] == "Replay on the real robot is plan only (motion is off in config/targets.yaml)"
    assert s["inReplayPanel"] is True and s["inTabsCard"] is True                              # inside the Replay tab panel, below the tab bar
    assert s["scriptPanelHidden"] is False and s["replayPanelHidden"] is True                  # with the Terminal tab active nothing above it speaks of plan only
    assert "plan only" not in s["aboveTabs"].lower() and "REAL ROBOT" not in s["aboveTabs"]
    assert s["bannerHidden"] is True and s["badgeHidden"] is True                              # no page-wide banner or badge for a plan-only target
    assert s["planOnlyCount"] == 2                                                              # the line, and the short hint at Start (the old copies are gone)
    assert "Enable real motion" not in s["replayTabTitle"] and "mock robot" in s["replayTabTitle"]   # the title does not describe real motion that cannot happen here
    assert s["replayTabLabel"] == "Replay a recording · mock only (real: plan)"
    assert R["scopedMock"] == {"hidden": True, "text": ""}


def test_a_page_wide_alert_names_its_workflow(R):
    assert R["alerts"]["ros"].startswith("Replay and mock stack: ROS is not available")


# ------------------------------------------------------------------------------------------------ 2. the shared mock stack row
def test_the_mock_stack_row_is_under_the_status_strip_and_reachable_from_the_terminal_tab(R):
    m = R["mockRow"]
    assert m["exists"] and m["hidden"] is False and m["order"] is True
    assert m["inPanel"] is False and m["inTabsCard"] is False                                  # not in the Replay tab: all three tabs reach it
    assert m["ids"] == [True, True, True, True]                                                 # Start, Stop, the log fold and the log keep their ids
    assert m["text"].startswith("Mock stack")
    assert m["activeTabAfterChip"] == ["robot-tab-script"]                                      # the strip chip scrolls to the row; it no longer switches the tab
    s = R["mockStart"]
    assert s["disabled"] is False and s["tab"] == ["robot-tab-script"]
    assert s["posts"] == [{"action": "start_stack", "target": "mock"}]                          # the button behaves as before, with the Terminal tab active


# ------------------------------------------------------------------------------------------------ 3. the foreign server, once
def test_a_foreign_server_is_said_once_and_the_full_path_is_only_in_the_fold(R):
    f = R["foreign"]
    assert f["line"] == "Another server is running: wp_fast_3cams_v21_eef/checkpoint-4000"
    assert f["cardCount"] == 1                                                                  # no chip, no button hint, no second sentence
    assert f["outsideHasPath"] is False and f["outsideHasSystemctl"] is False
    assert f["foldHasPath"] is True and f["foldHasSystemctl"] is True and f["foldOpen"] is False
    assert f["chipGone"] is True and f["hintGone"] is True
    assert f["loadDisabled"] is True and f["switchShown"] is True                               # Load stays blocked, Switch is the action
    assert f["strip"] == "Inference server: another server running"                            # the strip chip stays


# ------------------------------------------------------------------------------------------------ 4. VH.help
def test_help_is_a_disclosure_with_enter_space_tap_escape_and_blur(R):
    h = R["help"]
    assert h["start"] == {"open": 0, "expanded": "false", "text": ""}
    assert h["title"] == "The long explanation." and h["aria"] == "The long explanation." and h["tab"] == "0"       # title and aria-label stay
    assert h["enter"] == {"open": 1, "expanded": "true", "text": "The long explanation."} and h["enterAgain"]["open"] == 0
    assert h["space"]["open"] == 1 and h["escape"] == {"open": 0, "expanded": "false", "text": ""}
    assert h["tap"]["open"] == 1 and h["blur"]["open"] == 0 and h["twoTaps"]["open"] == 0
    assert h["listenerKinds"] == ["blur", "click", "keydown"]                                   # only on the element: nothing global to leak on a page change
    assert h["after"] == {"title": "A new text.", "aria": "A new text."}


# ------------------------------------------------------------------------------------------------ 5. the live job identity
def test_the_running_job_shows_its_own_arm_source_and_target_and_says_when_the_form_differs(R):
    j = R["job"]
    assert "target mock" in j["identity"] and "right arm" in j["identity"] and "Source: dataset ds_clean episode 1" in j["identity"]
    assert j["sameHidden"] is True
    a = j["armDiffers"]
    assert a["hidden"] is False and a["text"] == "The form below shows a different selection than the running job."
    assert "right arm" in a["identity"]                                                          # the job keeps its own identity while the form shows the left arm
    assert j["epDiffers"]["hidden"] is False and j["back"]["hidden"] is True
    assert j["aboveForm"] is True                                                                # the job panel sits above the form, so "below" is true


# ------------------------------------------------------------------------------------------------ 6. headings
def test_the_model_page_heading_is_the_model_and_robot_is_in_the_breadcrumb(R):
    h = R["heading"]
    assert h["h1"] == "runA-10k" and h["crumb"] == "Robot/runA-10k" and h["hasRunAModel"] is False
    assert R["noModelHeading"].startswith("Robot replay")                                        # no model chosen: a sensible h1
    assert re.search(r"Outcome: (unknown|success|partial|fail)$", R["runPage"]["h1"])                 # the word next to the title is labelled


def test_set_up_run_does_not_wrap_and_says_where_it_leads():
    css = (STATIC / "style.css").read_text()
    assert re.search(r"a\.btnlink \{ white-space: nowrap; \}", css)
    assert "Set up run" in (STATIC / "common.js").read_text() and "Run on robot" not in (STATIC / "common.js").read_text().replace('// "Run on robot"', "")


# ------------------------------------------------------------------------------------------------ 7. tables
def test_the_runs_key_columns_never_wrap_and_the_pager_is_also_at_the_bottom(R):
    r = R["runs"]
    assert r["keep"] == ["Time", "Duration", "Outcome", ""]
    assert r["bottomPager"] is True and r["bottomText"] == r["topText"] and "match" in r["bottomText"]
    assert "more-on" not in r["cls"] and "more-on" in R["runsMore"]["cls"] and R["runsMore"]["keepCells"] is True      # More columns: the table grows, the wrapper scrolls
    css = (STATIC / "style.css").read_text()
    assert "th.keep, table.data td.keep { white-space: nowrap; min-width: max-content; }" in css and "table.data.more-on { max-width: none; }" in css


def test_the_models_button_and_headline_columns_are_key_columns(R):
    assert R["models"]["keep"] == ["Run", "Error vs holding still", "Last change"]


# ------------------------------------------------------------------------------------------------ 8. Add a model
def test_name_hints_decide_which_archives_look_like_models(R):
    looks = dict((n, v) for n, v in R["looks"])
    for n in ("ros_BT.tar.gz", "hm3d.tar.gz", "scripts.tar.gz", "OrbbecSDK_v2.tar.gz", "robot_sim.tar.gz", "random_data.tar.gz", "notes.zip"):
        assert looks[n] is False, n
    for n in ("wp_fast_3cams_v21_eef_pkg.tar", "new_mocap_flaps_norm.tgz", "groot_ckpt.tar.gz", "my_model.tar", "checkpoint-4000.tar"):
        assert looks[n] is True, n


# ------------------------------------------------------------------------------------------------ 9. dataset page
def test_the_dataset_page_has_no_jump_buttons_and_no_none_linked_row(R):
    d = R["dsPage"]
    assert d["gotoEpisodes"] is False and d["gotoQuality"] is False
    assert "Trained models" not in d["dts"] and "No model is linked to this dataset yet" in d["noModels"]
    assert R["dsPageLinked"]["gotoEpisodes"] is False and "Trained models" in R["dsPageLinked"]["dts"]
