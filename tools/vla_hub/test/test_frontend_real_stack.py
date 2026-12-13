"""The "Real robot driver" card of the Robot page (start / stop with inline confirmations, prefilled fields, every state).  Uses the stub-DOM runner of
test_frontend_smoke (frontend_smoke.js with a scenario file), like test_frontend_copies."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_real_stack_scenario.js"
START = ("Start the real robot driver on domain {d}? The arms are connected and their controllers start; nothing moves until a program sends a motion. "
         "Keep the E-stop within reach.")
STOP = "Stopping the driver while the arm moves stops it where it is: is the arm standing still?"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("real_stack_fe")
    w = build_world(tmp)
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": cat.list_runs(),
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_no_card_without_a_real_launch_target(R):
    assert R["absent"] is True


def test_the_idle_card_shows_the_command_the_unit_and_the_prefilled_fields(R):
    i = R["idle"]
    assert "Real robot driver" in i["text"] and "not running" in i["text"]
    assert "ros2 launch rebel_dual_table_description dual_table.launch.py hardware_protocol:=rebel" in i["text"]
    assert "vla-real-stack" in i["text"] and "systemctl --user stop vla-real-stack" in i["text"] and "restart of this hub does not stop it" in i["text"]
    assert (i["domain"], i["local"]) == ("11", "1") and "from config/targets.yaml" in i["text"]          # the path is in the tooltip
    assert i["startDisabled"] is False and i["stopDisabled"] is True


def test_the_remembered_values_prefill_the_fields(R):
    assert (R["last"]["domain"], R["last"]["local"]) == ("15", "0") and "values of the last start" in R["last"]["text"]


def test_nothing_starts_without_the_confirmation(R):
    assert R["confirmStart"]["confirm"] is True and R["postsBeforeConfirm"] == []
    assert R["confirmStartText"] == START.format(d=11)
    assert R["afterCancel"] == {"confirm": False, "posts": []}


def test_typing_survives_a_poll_and_invalid_values_cannot_be_started(R):
    assert R["typedKept"] == {"domain": "186", "same": True}
    assert R["invalid"] == {"startDisabled": True, "msgHidden": False} and R["invalidText"]["startDisabled"] is True
    assert R["valid"] == {"startDisabled": False, "msgHidden": True}


def test_confirming_posts_one_start_with_the_typed_values(R):
    assert R["confirmStart186"] == START.format(d=186)
    assert R["startPosts"] == [{"action": "start_real_stack", "domain_id": 186, "localhost_only": 0}]
    assert "waiting for its ros2_control_node" in R["afterStart"]


def test_a_refusal_of_the_server_is_shown_on_the_card(R):
    assert R["refused"].startswith("Not started: A real ros2_control_node of this user is already running (pid 4001, domain 11)")


def test_starting_running_and_failed_states(R):
    assert "starting" in R["starting"]["text"] and "ROS domain 186" in R["starting"]["text"] and R["starting"]["log"] == "launching"
    assert R["starting"]["startDisabled"] is True and R["starting"]["stopDisabled"] is False and R["starting"]["fieldsDisabled"] is True
    r = R["running"]
    assert "Running: ros2_control_node pid 5001, ROS domain 186, since Wed 2026-11-18 10:00:00 CST." in r["text"] and r["log"] == "[ros2_control_node] ready"
    f = R["failed"]
    assert "ended without a stop request" in f["text"] and f["log"] == "[ERROR] cannot connect to 192.168.3.11" and f["startDisabled"] is False


def test_stop_needs_the_confirmation_and_posts_one_stop(R):
    assert R["confirmStop"]["confirm"] is True and R["confirmStopText"] == STOP
    assert R["stopPostsBefore"] == [] and R["stopCancel"] == []
    assert R["stopPosts"] == [{"action": "stop_real_stack"}]


def test_a_stack_started_outside_the_hub_has_no_stop(R):
    o = R["outside"]
    assert "Running outside the hub: domain 11" in o["text"] and "Stop it in its terminal." in o["text"] and "Launch settings:ROS domain id" in o["text"]      # round 6: the two domains are labelled apart
    assert "(pid 4001). Stop it in its terminal." in o["text"] and "A real stack started outside the hub is running" not in o["text"]      # one line, no repeat
    assert o["stopDisabled"] is True and o["startDisabled"] is True and "running outside the hub" in o["text"]


def test_a_read_only_page_cannot_start_or_stop(R):
    r = R["readonly"]
    assert r["startDisabled"] is True and r["stopDisabled"] is True and "take control" in r["text"]
