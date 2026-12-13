"""Software stop state line (2026-11-20): frontend_stopline_scenario.js under node with the stub DOM of frontend_smoke.js."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_stopline_scenario.js"
CSS = (STATIC / "style.css").read_text()


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stopline_fe")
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
    api["/api/reports"] = []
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


V = "Stop sent. Process ended. Standstill verified"


def test_1_a_stale_finished_job_with_another_run_id_never_gives_verified(R):
    s = R["stale"]
    assert s["manager"]["text"] == "Stop sent" and s["manager2"]["text"] == "Stop sent"          # not ended: its own run id never came back
    assert "verified" not in s["script"]["text"].replace("NOT verified", "") and s["script"]["text"] == "Stop sent. Process ended. Standstill unknown: check the arm"


def test_2_the_stopped_job_ends_verified(R):
    assert R["ok"]["first"]["text"] == "Stop sent" and R["ok"]["end"]["text"] == V and R["ok"]["end"]["cls"] == "stopstate" and R["ok"]["end"]["x"] is True


def test_3_not_verified_is_bad_and_stays_after_61_s(R):
    n = R["notVerified"]
    assert n["end"]["text"] == "Stop sent. Process ended. Standstill NOT verified: use the E-stop" and "bad" in n["end"]["cls"].split() and n["end"]["x"] is False
    assert n["after61"]["text"] == n["end"]["text"] and n["after61"]["hidden"] is False


def test_4_cancel_not_confirmed_is_bad_true_adds_nothing(R):
    assert R["cancel"]["end"]["text"] == V + ". Cancel NOT confirmed: use the E-stop" and "bad" in R["cancel"]["end"]["cls"].split()
    assert R["cancelTrue"]["end"]["text"] == V


def test_5_a_real_script_run_says_check_the_arm_in_warn_style_until_dismissed(R):
    r = R["realScript"]
    assert r["still"]["text"] == "Stop sent"
    assert r["end"]["text"] == "Stop sent. Process ended. Standstill unknown: check the arm" and "warn" in r["end"]["cls"].split() and r["end"]["x"] is False
    assert r["after61"]["text"] == r["end"]["text"]
    assert r["dismissed"]["hidden"] is True and r["dismissed"]["strip"] is True and "warn" not in r["dismissed"]["cls"].split()


def test_6_a_mock_script_run_is_plain_unknown_and_clears_after_60_s(R):
    m = R["mockScript"]
    assert m["end"]["text"] == "Stop sent. Process ended. Standstill unknown" and m["end"]["cls"] == "stopstate" and m["end"]["x"] is True
    assert m["after30"]["hidden"] is False and m["after61"]["hidden"] is True


def test_7_stop_sent_is_only_shown_when_something_was_signalled(R):
    assert R["nothing"]["text"] == "Stop sent: nothing was running"
    assert R["agents"]["text"] == "Stop sent to the arm controller (no job process)"


def test_8_a_new_action_clears_an_ok_line_and_keeps_a_bad_one(R):
    assert R["newOk"]["before"]["text"] == V and R["newOk"]["after"]["hidden"] is True
    b = R["newBad"]
    assert "NOT verified" in b["before"]["text"] and b["after"]["text"] == b["before"]["text"] and b["frozen"]["text"] == b["before"]["text"]
    assert b["replaced"]["text"] == "Stop sent: nothing was running"


def test_9_the_failure_text_is_unchanged_and_never_clears(R):
    f = R["failed"]
    assert f["flash"] == "Software stop FAILED: no answer - use the physical e-stop." and f["line"]["text"] == f["flash"] and "bad" in f["line"]["cls"].split()
    assert f["after61"]["text"] == f["flash"]


def test_the_line_has_its_own_strip_and_a_dismiss_button():
    html = (STATIC / "index.html").read_text()
    assert 'id="stop-strip"' in html and 'id="stop-dismiss"' in html and 'title="Dismiss"' in html
    # its own row of the top bar, outside the stop group: the Software stop button must not move when the line appears
    head = html[html.index('id="stop-group"'):html.index("</header>")]
    assert head.index('id="refresh"') < head.index('id="stop-strip"')
    assert ".stopstrip { order: 30; flex: 1 0 100%;" in CSS and ".stopstate.warn" in CSS and "ellipsis" not in CSS.split(".stopstrip")[1].split("\n")[0]
