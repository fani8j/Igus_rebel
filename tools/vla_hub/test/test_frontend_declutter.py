"""UI declutter of the Datasets, Models, Add a model and Runs pages (2026-11-19): Runs paging (filter and sort before the page is cut), the "More columns"
toggles, the one run history of the model page, hidden empty facts, the order of the archives on the Add a model page.  Uses the stub-DOM runner of
test_frontend_smoke (frontend_smoke.js with a scenario file)."""
import copy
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
SCENARIO = HERE / "frontend_declutter_scenario.js"
N_SYN = 30                                           # synthetic runs of runA-10k on top of the 8 runs of the fixture world: 38 runs, 31 of them with model_id runA-10k


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("declutter_fe")
    w = build_world(tmp)
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    runs = cat.list_runs()
    base = next(r for r in runs if r["id"] == "20261110_100000")
    replay = next(r for r in runs if r["kind"] == "replay")
    extra = []
    for i in range(N_SYN):
        r = copy.deepcopy(base)
        r.update(id=f"syn_{i:02d}", started_iso=f"2026-10-{(i % 28) + 1:02d}T08:{i:02d}:00", outcome=["success", "partial", "fail", "unknown"][i % 4])
        extra.append(r)
    rp = copy.deepcopy(replay)
    rp.update(id="syn_replay", source_run_id="20261110_100000", source_model_id="runA-10k", started_iso="2026-10-30T10:00:00")
    extra.append(rp)
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": runs + extra,
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    for d in api["/api/datasets"]:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    out["scenario"]["_linked"] = sorted(x["id"] for x in runs + extra if x.get("model_id") == "runA-10k")
    out["scenario"]["_history"] = sorted(x["id"] for x in runs + extra if (x.get("model_id") == "runA-10k" and x["kind"] != "replay") or (x["kind"] == "replay" and x.get("source_model_id") == "runA-10k"))
    out["scenario"]["_total"] = len(runs + extra)
    return out["scenario"]


# ------------------------------------------------------------------------------------------------ Runs list
def test_runs_default_columns_are_the_six_that_matter_and_the_rest_is_hidden(R):
    d = R["runsDefault"]
    assert d["heads"] == ["Time", "Model / source", "Instruction / flap", "Duration", "End status", "Outcome", ""]
    assert d["hasMoreBtn"] is True
    for name in ("Kind", "Config / target", "Target / mode", "Arm", "Queries / passed / refused / sent", "Latency"):
        assert name in d["moreHidden"], name


def test_runs_time_is_one_short_line(R):
    assert re.fullmatch(r"\d{1,2} [A-Z][a-z]{2}( \d{4})? \d{2}:\d{2}", R["runsTime"]["text"]) and R["runsTime"]["lines"] == 1 and "nowrap" in R["runsTime"]["cls"]


def test_runs_list_is_paged_25_rows_and_says_how_many_match(R):
    n = R["_total"]
    assert n > 25
    assert R["runsDefault"]["count"] == f"{n} runs match" and R["runsDefault"]["rows"] == 25 and R["runsDefault"]["page"] == "Page 1 of 2"
    p2 = R["runsPage2"]
    assert p2["page"] == "Page 2 of 2" and p2["rows"] == n - 25 and p2["prevEnabled"] is True and p2["nextDisabled"] is True
    assert R["runsBack"] == {"page": "Page 1 of 2", "rows": 25}


def test_the_filter_is_applied_before_the_page_is_cut(R):
    k = len(R["_linked"])                                                  # runs of runA-10k
    f = R["runsFilterModel"]
    assert f["count"] == f"{k} runs match" and f["rows"] == 25 and f["page"] == "Page 1 of 2"
    assert R["runsFilterModelP2"] == {"page": "Page 2 of 2", "rows": k - 25}
    assert R["runsFilterReset"]["page"] == "Page 1 of 2" and R["runsFilterReset"]["count"] == f"{R['_total']} runs match"          # a new filter starts at page 1
    t = R["runsFilterText"]
    assert t["count"] == "10 runs match" and t["rows"] == 10 and t["noPager"] is True                # syn_00 .. syn_09: no paging buttons for one page
    assert R["runsFilterNone"]["count"] == "0 runs match" and "No run matches the filter" in R["runsFilterNone"]["text"]


def test_sorting_is_applied_to_all_rows_before_the_page_is_cut(R):
    s = R["runsSortOldest"]
    assert s["page"] == "Page 1 of 2" and s["first"].startswith("21 Sep")                 # the bag run (21 Sep) is the oldest of ALL runs, not of the first page


def test_runs_more_columns_toggle_shows_hides_and_is_remembered(R):
    assert R["runsMoreOn"]["pressed"] == "true" and "Kind" in R["runsMoreOn"]["heads"] and "Duration" in R["runsMoreOn"]["heads"] and "Config / target" in R["runsMoreOn"]["heads"]
    assert R["runsMoreOn"]["heads"][:6] == R["runsDefault"]["heads"][:6]
    assert R["runsMoreKept"]["pressed"] == "true" and R["runsMoreKept"]["heads"] == R["runsMoreOn"]["heads"]          # a new render of the page keeps it
    assert R["runsMoreKept"]["rowCells"] == len(R["runsMoreOn"]["heads"])
    assert R["runsMoreOff"]["pressed"] == "false" and R["runsMoreOff"]["heads"] == R["runsDefault"]["heads"]


def test_the_link_marker_shows_only_for_a_guess_and_the_target_not_recorded_is_muted(R):
    c = R["runsChips"]
    assert c["folder"] == 0 and c["chipsWithGuess"] == 0                                       # no "folder name" chip in every row any more
    assert set(c["markers"]) == {"?"} and len(c["markers"]) >= 2   # round 6: a small marker with the word "guess" in its title, not underlined text
    #                       # the seed-linked rollout runs
    assert "guess" not in R["runsShaRow"] and "runA-10k" in R["runsShaRow"]                   # a link matched by the checkpoint hash has no marker
    assert R["runsNotRecorded"] is True, R["runsShaCells"]


# ------------------------------------------------------------------------------------------------ Datasets and Models lists
def test_datasets_list_default_columns_and_more_columns(R):
    d = R["dsDefault"]
    assert d["heads"] == ["Name", "Kind", "Arm(s)", "Episodes", "Duration", "Trained models"]          # E5: duration is a default column (a narrow page hides it in CSS until More columns)
    assert d["armCells"] == [] and "left+right" in d["armHeadTitle"]
    assert R["dsMoreOn"]["heads"][:6] == d["heads"] and "Cameras" in R["dsMoreOn"]["heads"] and "Tasks" in R["dsMoreOn"]["heads"] and "Notes" in R["dsMoreOn"]["heads"]
    assert R["dsMoreKept"]["heads"] == R["dsMoreOn"]["heads"] and R["dsMoreOff"]["heads"] == d["heads"]
    assert R["dsNoHint"] is True


def test_models_list_has_no_legends_its_headline_column_is_in_the_default_columns_and_the_definitions_are_help(R):
    m = R["modelsList"]
    assert m["noLegend"] is True and m["noLegendText"] is True
    assert "Error vs holding still" in m["heads"] and "Gate pass" in m["heads"] and "Last change" in m["heads"] and "Inference profiles / configs" not in m["heads"]
    assert "Below 1 means better than doing nothing" in m["ratioTitle"] and "Gate pass = share of evaluated frames" in m["gateTitle"]
    assert any("Below 1 means better than doing nothing" in t for t in m["helps"])
    assert "Last change" in R["modelsMoreOn"]["heads"] and "Trained on" in R["modelsMoreOn"]["heads"]
    assert m["autoChips"] == 0 and "auto guess" in m["markers"]                           # a small marker, not a chip
    assert m["chartSubs"] == 1


def test_run_on_robot_links_say_where_they_lead(R):
    m = R["modelsList"]
    assert m["runLinks"] and all(t == "Set up run ›" for t in m["runLinks"]) and m["runLinkTitle"] == "Opens the Robot page for this model; nothing starts"
    assert R["model"]["runLink"] == ["Set up run ›"] and R["model"]["hint"] == "Inference server, terminal script, mock client."


# ------------------------------------------------------------------------------------------------ Model page
def test_the_model_page_has_one_run_history_with_five_runs_and_show_all(R):
    m = R["model"]
    assert m["tables"] == 1 and "Real runs" not in m["h2"]                              # the second "Real runs" table is gone
    assert m["rows"] == 5
    n = len(R["_history"])
    assert m["allBtn"] == f"Show all ({n})"
    assert m["allLink"] == f"All runs of this model ({len(R['_linked'])}) ›" and m["allHref"] == "#/runs?model=runA-10k"
    a = R["modelAll"]
    assert a["rows"] == n and a["btn"] == "Show only the newest 5"
    assert R["modelAllKept"]["rows"] == n and R["modelFewAgain"]["rows"] == 5             # remembered over a new render


def test_the_one_history_has_every_run_the_second_table_had_and_its_fields_and_links(R):
    ids = set(R["modelAll"]["ids"])
    assert set(R["_linked"]) <= ids                                                    # every run of the old "Real runs" table is in the history
    assert "syn_replay" in ids                                                         # ... plus the replays of its runs
    assert sorted(ids) == R["_history"]
    m = R["model"]
    assert {"Queries", "Date", "Target"} <= set(m["headTexts"])                          # the query count of the old table is a column now
    assert m["openLinks"] == 5                                                         # a direct link to the run page in every row


def test_the_model_page_folds_the_details_and_shows_no_dash_rows(R):
    m = R["model"]
    assert m["dashFacts"] == 0
    folds = {f["summary"].split(" (")[0]: f["open"] for f in m["folds"]}
    for name in ("Training setup and files", "Checkpoints", "Inference profiles and rollout configs"):
        assert name in folds and folds[name] is False, name
    assert "Arm" in m["dts"] and "Offline error" in m["dts"] and "Checkpoint" in m["dts"]
    assert "Not comparable between GR00T and TurboVLA." in m["summaryText"] and "Checkpoint" in m["summaryText"]


def test_a_model_without_runs_has_one_line_and_a_tile_without_data_says_only_not_recorded(R):
    n = R["modelNoRuns"]
    assert n["line"] == "No runs on the robot yet" and n["tables"] == 0 and n["tiles"] is False                  # ONE line: no tiles, no empty table
    one = R["modelNoRunsOne"]
    assert one["allLink"] is False and one["tileIds"] == []                                                # no "All runs (0)" link either
    t = R["tiles"]["tracking"]                                                                             # a model WITH runs: a tile without data still says only "not recorded"
    assert t["text"] == "Tracking errornot recorded" and "missing" in t["cls"] and t["subs"] == 0 and "only robot replays" in t["title"]


def test_dataset_page_puts_cards_and_notes_in_the_rail_and_the_episodes_in_the_main_column(R):
    d = R["dsPage"]
    # E4: the cards and notes are the right rail, the quality strip is above the two columns, the episodes are the main column, the statistics start closed
    assert d["label"] and d["cardsInRail"] and d["saveInRail"] and d["qualityAboveBody"] and d["episodesInMain"] and d["metaAfterBody"] and d["statsClosed"]
    assert d["compact"] == 1 and d["runBtn"] and all(t == "Set up run ›" for t in d["runBtn"])
    assert R["dsNoRuns"]["line"] == "No runs on the robot yet"


# ------------------------------------------------------------------------------------------------ facts
def test_a_fact_row_with_an_empty_value_is_not_shown_unless_asked(R):
    assert R["facts"]["default"] == ["a", "f"]
    assert R["facts"]["keep"] == ["a", "b", "c", "d"] and R["facts"]["keepDd"] == ["x", "-", "-", "-"]


# ------------------------------------------------------------------------------------------------ Add a model
def test_add_a_model_lists_the_model_archives_first_and_the_others_under_a_fold(R):
    a = R["add"]
    assert a["looks"] == ["new_model.tar", "checkpoint_x.tgz", "OrbbecSDK_v2.0.tar.gz", "robot_sim.tar.gz", "notes.zip"]          # models first, in the folder's order
    assert a["foldLooks"] == ["OrbbecSDK_v2.0.tar.gz", "robot_sim.tar.gz", "notes.zip"] and a["foldSummary"] == "Other archives in Downloads (3)" and a["foldOpen"] is False
    assert set(a["buttons"]) == {"Inspect archive"} and a["hasFilter"] is True and a["modelTables"] == 2


def test_the_filename_filter_narrows_both_lists_and_keeps_its_text(R):
    f = R["addFilter"]
    assert f["looks"] == ["OrbbecSDK_v2.0.tar.gz"] and f["foldLooks"] == ["OrbbecSDK_v2.0.tar.gz"] and f["value"] == "orbbec"
    assert f["noModels"] == "No model archive matches the filter."
    assert R["addFilterCleared"]["looks"][0] == "new_model.tar" and len(R["addFilterCleared"]["looks"]) == 5


def test_an_incompatible_model_leads_with_one_line_and_the_details_are_folded(R):
    i = R["addIncompat"]
    assert "Cannot run yet: no compatible run settings." in i["notices"]
    assert i["foldSummary"] == "Compatibility details" and i["foldOpen"] is False
    assert "wp_by_rounds_v21_eef" in i["foldText"] and "takes an extra input: goal_onehot" in i["foldText"] and "You can still add it" in i["foldText"]
    assert i["hasGo"] is True                                                           # the model can still be added


def test_the_looks_like_a_model_rule():
    src = (STATIC / "model_import.js").read_text()
    assert "Inspect archive" in src and "Look inside" not in src.replace("Looking inside", "")
