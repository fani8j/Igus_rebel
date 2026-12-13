"""LAN access in the page shell (2026-11-18): the local page shows "LAN access on: <url>" in the side panel, a page opened through the
LAN address shows "Opened over the network from <ip>" in the top bar, and without --lan neither appears."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_lan_scenario.js"


def run(tmp, lan):
    w = build_world(tmp)
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    ov = ctx.overview()
    if lan is not None:
        ov["hub"]["lan"] = lan
    api = {"/api/overview": ov, "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": cat.list_runs(),
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps({"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == []
    return out["scenario"]


def test_lan_off_shows_nothing(tmp_path):
    s = run(tmp_path, None)
    assert s["noteHidden"] and "LAN" not in s["chips"]


def test_local_page_shows_the_open_address(tmp_path):
    s = run(tmp_path, {"on": True, "url": "http://192.168.50.46:8097", "via_lan": False, "client_ip": "127.0.0.1"})
    assert "LAN: 192.168.50.46:8097" in s["chips"] and "http" not in s["chips"] and s["noteHidden"]         # one line, no scheme inside the chip
    assert any("LAN access on: http://192.168.50.46:8097" in t for t in s["chipTitles"])                   # the full URL is the title
    assert "token" not in s["chips"]


def test_page_opened_over_the_network_says_so(tmp_path):
    s = run(tmp_path, {"on": True, "url": "http://192.168.50.46:8097", "via_lan": True, "client_ip": "192.168.50.77"})
    assert s["noteHidden"] is False and s["note"] == "Opened over the network from 192.168.50.77"
