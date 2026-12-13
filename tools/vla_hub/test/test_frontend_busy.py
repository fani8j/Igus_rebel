"""Busy state of every button (2026-11-26): frontend_busy_scenario.js under node with the stub DOM of frontend_smoke.js."""
import json
import subprocess

import pytest

from fixtures import build_world, make_groot_checkpoint
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_busy_scenario.js"
CSS = (STATIC / "style.css").read_text()
COMMON = (STATIC / "common.js").read_text()


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("busy_fe")
    w = build_world(tmp)
    make_groot_checkpoint(w.groot, "modelX", step=200, wrist="wrist_right")
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    runs = cat.list_runs()
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": runs,
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    for d in api["/api/datasets"]:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
    api["/api/reports"] = []
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    assert r.stdout.strip(), "node ended with no output (a request gate was never released?) " + r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_1_pressed_button_is_busy_until_the_post_settles_ok_and_error(R):
    assert R["postsDuring"] == 1
    for k in ("during", "duringErr"):
        assert "is-busy" in R[k]["cls"] and R[k]["busy"] == "true" and R[k]["disabled"] is True
    for k in ("afterOk", "afterErr"):
        assert "is-busy" not in R[k]["cls"] and R[k]["busy"] is None and R[k]["disabled"] is False
    assert R["stayedDisabled"] is True                               # a control that was disabled before the press goes back to disabled


def test_2_second_click_while_busy_sends_no_second_post(R):
    assert R["secondClicks"] == 1


def test_3_stop_controls_stay_enabled_and_send_again(R):
    assert R["cancel"]["posts"] == 2 and R["cancel"]["state"]["disabled"] is False and "is-busy" in R["cancel"]["state"]["cls"]
    assert R["cancelAfter"]["busy"] is None
    assert R["stop"]["posts"] == 2
    for k in ("first", "second"):
        assert R["stop"][k]["disabled"] is False and R["stop"][k]["busy"] == "true"
    assert R["stopAfter"]["busy"] is None


def test_4_busy_over_a_chain_stays_until_the_second_request_settles(R):
    assert R["chain1"]["busy"] == "true" and R["chain2"]["busy"] == "true" and R["chain2"]["disabled"] is True
    assert R["chain3"]["busy"] is None and R["chain3"]["disabled"] is False


def test_5_activity_bar_only_for_a_slow_press_started_request(R):
    assert R["barPoll"] is True                                      # hidden: a background poll never shows it
    assert R["barBefore"] is True and R["barLong"] is False and R["barAfter"] is True
    assert R["barShort"] is True


def test_6_cancel_copy_polls_at_once_and_says_cancelling(R):
    c = R["cancelCopy"]
    assert c["pollsAtOnce"] >= 1 and c["said"] == "Cancelling..." and c["enabled"] is True
    assert c["stillSaid"] is True and c["goneWhenChanged"] is True


def test_static_pieces():
    assert "is-busy" in CSS and "prefers-reduced-motion" in CSS and ".activity-bar" in CSS and "button:active" in CSS and "focus-visible" in CSS
    assert "VH.busy" in COMMON
    html = (STATIC / "index.html").read_text()
    assert 'id="activity-bar"' in html and 'id="global-stop" type="button" data-no-busy' in html
