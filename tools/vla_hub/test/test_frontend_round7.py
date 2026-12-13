"""UI round 7 (2026-11-20): frontend_round7_scenario.js under node with the stub DOM of frontend_smoke.js."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_round7_scenario.js"
CSS = (STATIC / "style.css").read_text()


def _rep(rid, title=None, date="2026-11-01", md=(), imgs=(), vids=(), rows=0):
    stats = {"source": "stats.csv", "n": rows, "columns": ["run", "queries"], "rows": [{"run": "r%d" % i, "queries": i} for i in range(min(rows, 100))]} if rows else None
    return {"id": rid, "kind": "folder", "path": "/x/" + rid, "title": title or rid, "date": date, "md_files": list(md), "images": list(imgs), "videos": list(vids), "stats": stats}


REPORTS = [_rep("20261105_carton_tables", "Carton tables", "2026-11-05", md=["README.md"], imgs=["a.png", "b.png"], vids=["v.mp4"], rows=25),
           _rep("20261104_carton_small", None, "2026-11-04", rows=4), _rep("20261101_videos_only", None, "2026-11-01", vids=["a.mp4", "b.mp4"]),
           {"id": "rep_a.md", "kind": "markdown", "path": "/x/rep_a.md", "title": "A text report", "date": "2026-10-30", "md_files": ["rep_a.md"], "images": [], "videos": [], "stats": None}] + \
          [_rep("2026100%d_misc_%d" % (i % 9, i), None, "2026-10-0%d" % (i % 9 + 1), md=["README.md"]) for i in range(20)]


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("round7_fe")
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
    api["/api/reports"] = REPORTS
    api[canon("/api/episode", {"episode": 1, "id": "ds_clean", "max_points": 2000})] = cat.episode_series("ds_clean", 1, 2000)
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


# ---------------------------------------------------------------- 1. Software stop
def test_stop_is_shown_when_idle_disabled_grey_and_neutral(R):
    b = R["stop"]["idle"]
    assert b["groupHidden"] is False and b["active"] is False
    assert b["disabled"] is True and b["aria"] == "true" and "idle" in b["cls"].split()
    assert b["title"] == "Nothing is running that the hub can stop. Not an emergency stop."
    assert b["capHidden"] is True and b["lineHidden"] is True
    assert '>Software stop</button>' in (STATIC / "index.html").read_text() and ".stopbtn.idle:disabled" in CSS and '#stop-group[data-active="1"]' in CSS and "#stop-group:not([hidden])" not in CSS


def test_stop_is_enabled_in_every_state_it_was_enabled_before(R):
    for k, b in R["stop"]["active"].items():
        assert b["active"] is True and b["disabled"] is False and b["aria"] == "false" and "idle" not in b["cls"].split(), k
        assert b["capHidden"] is False and b["cap"].endswith("Not an emergency stop.") or "E-STOP" in b["cap"], k
        assert b["title"] == "", k
    assert "Keep a hand on the E-STOP." in R["stop"]["active"]["real_replaying"]["cap"]
    assert R["stop"]["active"]["stack_only"]["cap"].startswith("No replay is running")
    assert R["stop"]["backIdle"]["disabled"] is True and R["stop"]["backIdle"]["active"] is False


def test_the_robot_page_enables_the_stop_at_once(R):
    b = R["stop"]["reported"]
    assert b["disabled"] is False and b["active"] is True


def test_the_state_line_goes_sent_ended_verified_not_verified_unknown(R):
    s = R["stop"]
    for k in ("verified", "notVerified", "unknown"):
        assert s[k]["sent"] == "Stop sent" and s[k]["still"] == "Stop sent", k
    assert s["verified"]["ended"]["line"] == "Stop sent. Process ended. Standstill verified" and s["verified"]["ended"]["lineCls"] == "stopstate"
    assert s["notVerified"]["ended"]["line"] == "Stop sent. Process ended. Standstill NOT verified: use the E-stop" and "bad" in s["notVerified"]["ended"]["lineCls"]
    assert s["unknown"]["ended"]["line"] == "Stop sent. Process ended"   # unknown only once a later poll still has no field
    assert s["noData"]["first"] == "Stop sent. Process ended" and s["noData"]["second"] == "Stop sent. Process ended. Standstill unknown"


def test_the_state_line_never_claims_ended_when_nothing_was_running_and_leaves_with_a_new_action(R):
    s = R["stop"]
    assert s["nothing"] == "Stop sent: nothing was running"
    assert s["leaves"]["had"].startswith("Stop sent. Process ended") and s["leaves"]["after"] == "" and s["leaves"]["hidden"] is True


def test_a_failed_stop_keeps_the_text_in_red(R):
    f = R["stop"]["failed"]
    assert f["flash"] == "Software stop FAILED: no answer - use the physical e-stop." and f["line"] == f["flash"] and "bad" in f["cls"] and f["posts"] == ["/api/robot/stop"]


# ---------------------------------------------------------------- 2. Reports
def test_reports_are_an_index_collapsed_by_default_with_a_count(R):
    r = R["rep"]
    assert r["n"] == 24 and r["count0"] == "24 reports" and r["open0"] == 0 and r["tables0"] == 0
    assert r["contents"]["20261105_carton_tables"] == "1 table \u00b7 1 text \u00b7 2 plots \u00b7 1 video"
    assert r["contents"]["20261104_carton_small"] == "1 table"
    assert r["names"]["20261105_carton_tables"] == "Carton tables" and r["names"]["20261104_carton_small"] == "Carton small"
    assert r["names"]["rep_a.md"] == "A text report"


def test_reports_filter_and_count(R):
    r = R["rep"]
    assert r["filtered"]["count"] == "2 of 24 reports" and r["filtered"]["ids"] == ["20261105_carton_tables", "20261104_carton_small"]
    assert r["filteredByFolder"] == ["rep_a.md"]
    assert r["none"] == {"count": "0 of 24 reports", "ids": []} and r["reset"] == "24 reports"


def test_an_open_report_shows_10_rows_then_show_all_and_remembers_being_open(R):
    r = R["rep"]
    assert r["preview"] == {"rows": 10, "showAll": ["Show all (25)"]} and r["all"] == {"rows": 25, "showAll": 0}
    assert r["openLabel"] == "Close"
    assert r["remembered"] == ["20261105_carton_tables"] and r["afterClose"] == 0


def test_a_video_only_report_says_so_and_is_not_a_dead_end(R):
    v = R["rep"]["videoOnly"]
    assert v["row"] == "video only" and "2 video(s) in this folder" in v["body"]


# ---------------------------------------------------------------- 3. Mock replay
def test_arriving_from_an_episode_plans_once_on_a_ready_mock_stack(R):
    r = R["replay"]
    assert r["auto"] == [{"ep": 1, "ds": "ds_clean", "target": "mock"}] and r["summary"] is True and r["autoAfterPolls"] == 1
    assert r["startLabel"] == "Confirm and start replay (mock)" and r["startDisabled"] is False
    assert r["plainAuto"] == 0


def test_auto_plan_waits_for_the_stack_and_never_fires_on_the_real_target(R):
    r = R["replay"]
    assert r["noStack"] == {"plans": 0, "hint": "Start the mock stack (above), then Plan."} and r["stackUp"] == 1
    assert r["real"]["plans"] == 0 and r["real"]["startLabel"] == "Start replay"


def test_the_merged_card_sends_the_same_requests_in_the_same_order(R):
    r = R["replay"]
    assert r["merged"]["seq"] == ["start", "confirm"] and r["manualSeq"] == ["plan", "start", "confirm"]
    assert r["merged"]["confirm"] == [{"action": "confirm", "step": "confirm", "nonce": r["merged"]["nonce"]}]
    assert r["manualConfirm"] == [{"action": "confirm", "step": "confirm", "nonce": "n1"}]
    # another publisher on the controller topic: no confirmation is sent for the operator, the Confirm button is still there
    assert r["blocked"] == {"posts": ["plan", "start"], "btn": True}
    # the approach and replay steps stay holds and nothing else is sent for them
    assert r["merged"]["approachHold"] is True and r["merged"]["approachNoAuto"] == 1 and r["merged"]["replayHold"] is True
    assert r["merged"]["total"] == ["start", "confirm"]


# ---------------------------------------------------------------- 4. Dataset linking and statistics
def test_an_unlinked_model_has_the_link_row_under_the_summary_and_it_opens_in_place(R):
    k = R["link"]
    u = k["unlinked"]
    assert u["tag"] == "DETAILS" and u["open"] is False and u["underSummary"] is True and u["boxes"] >= 1
    assert u["summary"].startswith("Trained on: not linked") and "Link datasets" in u["summary"] and k["editBtn"] is False
    assert k["opened"]["open"] is True and k["closedAgain"]["open"] is False


def test_link_1_in_the_address_opens_the_editor(R):
    assert R["link"]["queryOpens"]["open"] is True


def test_a_linked_model_has_an_edit_link_in_its_summary_that_opens_the_same_editor(R):
    L = R["link"]["linked"]
    assert L["edit"] == "Edit" and L["fold"]["open"] is False and L["fold"]["summary"] == "Edit dataset links" and L["afterEdit"] is True
    assert R["link"]["save"] == [{"section": "models", "id": "runA-10k", "fields": ["dataset_ids", "notes"]}]


def test_the_dataset_page_regions_rail_with_cards_and_notes_main_column_with_episodes(R):
    o = R["dsOrder"]
    assert o["cardsInRail"] and o["notesInRail"] and o["episodesInMain"]                # E4: cards and notes are the right rail, the episodes the main column
    assert o["statsOutsideBody"] and o["statsHidden"]                                   # the statistics sit above the two columns and are closed by default
    q, s, b = o["pageOrder"]
    assert o["qualityOutsideBody"] and 0 <= q < s < b                                   # quality strip, then the (closed) statistics, then the body


def test_the_dataset_without_models_links_to_each_candidate_with_the_editor_open(R):
    n = R["dsNone"]
    assert n["links"] and all(h.endswith("?link=1") for h in n["links"])
    assert n["candidatesInDisclosure"] is True and n["candidatesInRail"] and n["notesInRail"]       # E4: the candidate list is a closed disclosure in the rail, next to the notes


# ---------------------------------------------------------------- 5. Small
def test_models_have_a_name_filter(R):
    m = R["mf"]
    assert m["has"] and 0 < m["filtered"] < m["all"] and m["none"] <= 1 and m["noneText"] and m["back"] == m["all"]


def test_the_episode_page_says_mock_robot_and_an_unreplayable_run_says_why(R):
    assert R["ep"]["label"] == "Replay on mock robot"
    assert R["runWhy"]["button"] is False and R["runWhy"]["why"]
    if "runOk" in R:
        assert R["runOk"]["why"] is False and R["runOk"]["label"] == "Replay on mock robot"
