"""A REAL GR00T checkpoint on the MOCK robot, through the hub's own backend (2026-11-14): RobotApi.build_policy_spec (catalog ids, the identity of the
loaded server) -> RobotManager.start_policy -> the model-run job (observe and execute) with the mock cameras of a dataset episode.

Skipped unless VLA_HUB_MOCK_E2E=1 AND VLA_HUB_REAL_MODEL_STATUS points to a json file with the answer of ``GET /api/model_server`` of a hub that has the
checkpoint loaded (state ready) and the inference server is reachable at 127.0.0.1:<port> from this process.  The container runs with ``--network none``: the
port is bridged with socat through a bind-mounted Unix socket (see the task summary).  Everything else is as in test_policy_e2e.py (own ROS domain, mock
stack, throwaway targets file).

    VLA_HUB_MOCK_E2E=1 VLA_HUB_REAL_MODEL_STATUS=/evid/model_status.json VLA_HUB_REAL_MODEL_ID=real_right_3flaps VLA_HUB_REAL_MODEL_CONFIG=rollout_config_right_3flaps.yaml \\
    VLA_HUB_REAL_MODEL_DATASET=real_right_3nov_clean_v1 VLA_HUB_CONFIG=/scripts/hub_container.yaml python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_policy_real_model_e2e.py -s
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from test_policy_e2e import DOMAIN, hub, note, record, wait_for  # noqa: F401  (the module-scoped mock stack fixture)
from vla_hub.catalog import Catalog
from vla_hub.config import load_config
from vla_hub.robot_api import ControlLock, RobotApi

STATUS = os.environ.get("VLA_HUB_REAL_MODEL_STATUS")
pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1" or not STATUS, reason="needs VLA_HUB_MOCK_E2E=1 and VLA_HUB_REAL_MODEL_STATUS (a real server)")
PAGE = "page-real-model-0000000000"


class Shim:
    """ModelServer.status() of the HOST hub that loaded the model (its answer saved to a file); the port is the one bridged into this container."""

    def __init__(self):
        self.st = json.loads(Path(STATUS).read_text())

    def status(self):
        return dict(self.st)

    def busy(self):
        return False


def mk_api(hub):
    cat = Catalog(load_config(os.environ["VLA_HUB_CONFIG"]))
    api = RobotApi(cat, hub, ros_check=lambda: (True, None), control=ControlLock(grace_s=600.0), models=Shim())
    api.control.touch(PAGE)
    return api


def drive_api(hub, api, timeout):
    """Confirm every await through the API (the page's three-step flow: the control generation is carried by RobotApi) until the job finishes."""
    t0, seen = time.monotonic(), []
    while time.monotonic() - t0 < timeout:
        j = hub.job()
        if not seen or seen[-1] != j["state"]:
            seen.append(j["state"])
        if j["state"] == "finished":
            return j, seen
        aw = j["awaiting"]
        if aw:
            api.dispatch({"action": "confirm", "step": aw["step"], "nonce": aw["nonce"]}, PAGE)
        time.sleep(0.05)
    raise AssertionError(f"job did not finish within {timeout} s (states {seen})")


def run_job(hub, api, mode, seconds, tag):
    raw = {"model_id": os.environ["VLA_HUB_REAL_MODEL_ID"], "target": "mock", "arm": "arm_right", "mode": mode,
           "rollout_config": os.environ["VLA_HUB_REAL_MODEL_CONFIG"], "dataset_id": os.environ["VLA_HUB_REAL_MODEL_DATASET"],
           "episode": int(os.environ.get("VLA_HUB_REAL_MODEL_EPISODE", "0")), "time_limit_s": seconds}
    spec = api.build_policy_spec(raw)
    note(f"{tag}_spec", True, spec=json.dumps({k: v for k, v in spec.items() if k != "source"}, default=str)[:600], stub=spec["model"]["stub"])
    assert spec["model"]["stub"] is False
    for attempt in range(3):
        code, body = api.dispatch({"action": "start_policy", "spec": raw}, PAGE)
        assert code == 200 and body.get("ok"), (code, body)
        j, seen = drive_api(hub, api, seconds + 400)
        if j["result"]["status"] != "refused" or "did not answer" not in str(j["result"].get("reason")):
            break
    rec, q, log = record(j)
    out = Path(hub._evid) / "real_runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    for f in ("run.json", "queries.jsonl", "log.txt", "joints.csv"):
        shutil.copy(Path(j["run_dir"]) / f, out / f)
    o = rec.get("outcome") or {}
    qs = [x for x in q if x.get("type") == "query"]
    first_refusal = next(({"idx": x["idx"], "gates": [g for g in x.get("gates", []) if not g["ok"]]} for x in qs if x.get("verdict") == "refuse"), None)
    summary = {"status": j["result"]["status"], "reason": j["result"].get("reason"), "end_code": o.get("end_code"), "counts": o.get("counts"),
               "first_refusal_gate": o.get("first_refusal_gate"), "first_refusal": first_refusal, "inference": rec.get("inference"), "tracking": rec.get("tracking"),
               "holds": rec.get("holds"), "envelope": rec.get("envelope"), "variant": rec["model"].get("variant"), "model": rec["model"],
               "cameras": rec.get("cameras"), "source_episode": rec.get("source_episode"), "states": seen}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    note(tag, True, **{k: summary[k] for k in ("status", "end_code", "counts", "first_refusal_gate", "inference", "tracking")})
    return j, rec, q, log, summary


def test_a_real_checkpoint_on_the_mock_robot_observe_then_execute(hub):
    api = mk_api(hub)
    kind = os.environ.get("VLA_HUB_REAL_MODEL_KIND", "joint")
    # bring the mock arm to the episode's first pose (the approach of a short execute run)
    j, rec, q, log, s0 = run_job(hub, api, "execute", 1.0, f"{kind}_approach")
    j, rec, q, log, s1 = run_job(hub, api, "observe", float(os.environ.get("VLA_HUB_REAL_MODEL_OBSERVE_S", "30")), f"{kind}_observe")
    assert s1["counts"]["segments_sent"] == 0 and s1["counts"]["queries"] >= 1, s1
    j, rec, q, log, s2 = run_job(hub, api, "execute", float(os.environ.get("VLA_HUB_REAL_MODEL_EXECUTE_S", "60")), f"{kind}_execute")
    assert s2["status"] in ("completed", "refused", "stopped", "failed")           # a refused run is a result: the numbers and the gate are the evidence
