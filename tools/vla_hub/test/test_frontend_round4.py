"""UI round 4 (2026-11-19): the page-level cue for the Terminal script's real target (strip item that links to the form, REAL ROBOT badge, cleared when the page is
left), the replay tab label while the real target can plan only, Models rows, the offline tile.  The form-side parts (sticky cue, final button labels, the names line
without domain / time) are in test_frontend_name_detect.py.  Uses the stub-DOM runner of test_frontend_smoke with frontend_round4_scenario.js."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_round4_scenario.js"
CSS = (STATIC / "style.css").read_text()


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("round4_fe")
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


def test_the_strip_item_appears_and_disappears_with_the_script_target(R):
    assert R["mock"]["strip"]["item"] is False and R["mock"]["cue"] is False
    assert R["real"]["strip"]["text"] == "Terminal script: REAL robot" and "bad" in R["real"]["strip"]["cls"]
    assert R["stillReal"]["strip"] is True                                                      # a status poll re-renders the strip: the item stays
    assert R["backToMock"]["strip"]["item"] is False
    assert R["realAgain"]["strip"] is True


def test_the_strip_item_selects_the_terminal_tab(R):
    k = R["link"]
    assert k["isButton"] is True and k["tabAfter"] == ["robot-tab-script"] and k["tabBefore"] == ["robot-tab-script"]


def test_the_badge_flag_is_set_for_the_real_script_target_and_cleared_on_leaving_the_page(R):
    assert R["mock"]["badge"]["hidden"] is True and R["mock"]["badge"]["flag"] is False
    b = R["real"]["badge"]
    assert b["hidden"] is False and b["text"] == "TERMINAL TARGET: REAL" and b["flag"] is True and b["strong"] is False     # strong only once a real moving run is active
    assert R["backToMock"]["badge"]["hidden"] is True and R["backToMock"]["badge"]["flag"] is False
    assert R["left"]["badge"]["hidden"] is True and R["left"]["badge"]["flag"] is False


def test_the_sticky_cue_exists_for_the_real_target_only_and_is_the_first_line_of_the_form(R):
    assert R["real"]["cue"] == "Real right arm: ROS domain 15, localhost 1" and R["real"]["cueFirst"] == "sr-real-cue"
    assert R["backToMock"]["cue"] is False
    rule = [line for line in CSS.splitlines() if line.startswith(".sr-real-cue")][0]
    assert "position: sticky" in rule and "position: sticky" in rule and "var(--hazard)" in rule      # the form scrolls inside main: sticky to main's top


def test_the_replay_tab_label_says_real_can_plan_while_motion_is_off(R):
    assert R["label"]["planOnly"] == "Replay a recording · mock only (real: plan)"
    assert R["label"]["motionEnabled"] == "Replay a recording · mock or real"             # today's behaviour when real motion is enabled
    assert R["label"]["noRealTarget"] == "Replay a recording · mock only"                  # no real target at all: unchanged


def test_models_rows_keep_the_backend_chips_on_one_line_and_clip_the_long_cells(R):
    m = R["models"]
    assert m["nowrapCells"] > 0 and m["ellipCells"] > 0                                           # the backend cell, and the clipped columns behind More columns
    assert m["metricInline"] > 0 and m["metricDiv"] == 0                                        # the metric sits beside the ratio, not under it
    assert m["ellipTitles"] is True


def test_models_css_clips_the_more_columns_and_keeps_one_line_rows():
    assert "td.nowrap .chip" in CSS and ".ratiocell" in CSS and "white-space: nowrap" in CSS


def test_a_model_without_offline_evaluation_says_so_once(R):
    seen = 0
    for mid, o in R["offline"].items():
        if o["section"]:                                        # the Offline evaluation section says "No offline evaluation for this model" ...
            assert o["tile"] is False, mid                      # ... so the tile of the same words is dropped
            seen += 1
    assert seen > 0
