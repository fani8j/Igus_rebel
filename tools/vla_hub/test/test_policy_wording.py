"""Fix round 1 (2026-11-13): run status wording (completed / stopped / refused / failed), statistics of refused runs, stub runs, observe never
approaches, the unload never fails falsely (that one is in test_model_server.py)."""
import json
from pathlib import Path

import pytest

from test_policy_stats import mid_of, policy_record
from vla_hub.catalog import Catalog, model_run_stats
from vla_hub.robot import policy_core as P
from vla_hub.util import END_STATUS, status_for_end


def test_status_follows_how_the_run_ended():
    assert status_for_end("time_limit") == "completed" and status_for_end("segment_cap") == "completed"
    assert status_for_end("stopped") == "stopped"
    assert status_for_end("gate_refused") == "refused" and status_for_end("path_check_refused") == "refused"
    assert status_for_end("hold_limit") == "failed" and status_for_end("envelope") == "failed"
    assert status_for_end("goal_ended") == "failed" and status_for_end(None) == "failed" and status_for_end("whatever") == "failed"   # never "completed" by default
    assert P.status_for_end is status_for_end and P.END_STATUS is END_STATUS


def test_every_end_code_the_loop_can_raise_has_a_status():
    src = (Path(P.__file__)).read_text()
    import re
    codes = set(re.findall(r'RunEnd\(\s*(?:0|out\["code"\]),\s*"([a-z_]+)"', src))
    assert {"time_limit", "segment_cap", "hold_limit", "envelope", "gate_refused", "path_check_refused", "goal_ended"} <= codes
    for c in codes:
        assert c in END_STATUS or c == "goal_ended", c


def test_records_and_lists_say_refused_failed_completed(world):
    cat = Catalog(world.config())
    mid = mid_of(cat)
    for rid, end in (("20261113_100000_policy_mock", "time_limit"), ("20261113_100100_policy_mock", "gate_refused"), ("20261113_100200_policy_mock", "hold_limit"),
                     ("20261113_100300_policy_mock", "envelope"), ("20261113_100400_policy_mock", "stopped")):
        policy_record(world.store, rid, mid, status="completed", end_code=end)               # records written before the fix: "completed" for every end
    cat.refresh()
    got = {r["id"][-15:-12] + "_" + r["end_code"]: r["status"] for r in cat.list_runs() if r["kind"] == "policy"}
    assert got == {"100_time_limit": "completed", "101_gate_refused": "refused", "102_hold_limit": "failed", "103_envelope": "failed", "104_stopped": "stopped"} or \
        sorted(got.values()) == ["completed", "failed", "failed", "refused", "stopped"]
    by_end = {r["end_code"]: r for r in cat.list_runs() if r["kind"] == "policy"}
    assert by_end["gate_refused"]["status"] == "refused" and by_end["gate_refused"]["abnormal"] is True and by_end["time_limit"]["abnormal"] is False
    st = next(m for m in cat.list_models() if m["id"] == mid)["run_stats"]
    e = st["inference"]["ended"]                                                          # the world's own rollout logs add to completed / refused
    assert e["failed"] == 2 and e["stopped"] >= 1 and e["refused"] >= 1 and e["completed"] >= 1 and set(e) == {"completed", "stopped", "refused", "failed", "unfinished", "not_recorded"}
    assert st["policy"]["status"] == {"completed": 1, "stopped": 1, "refused": 1, "failed": 2}


def test_a_refused_run_with_no_segment_counts_as_refused_and_has_no_tracking_error(world):
    cat = Catalog(world.config())
    mid = mid_of(cat)
    d = policy_record(world.store, "20261113_110000_policy_mock", mid, status="refused", end_code="gate_refused", sent=0, rms=77.0, mx=88.0)
    rec = json.loads((d / "run.json").read_text())
    rec["tracking"] = {"segments": 0, "max_err_deg": 88.0, "rms_err_deg": 77.0, "max_residual_deg": 0.0, "peak_vel": 0.0}      # even a bad old record must not count
    (d / "run.json").write_text(json.dumps(rec))
    policy_record(world.store, "20261113_110100_policy_mock", mid, status="completed", end_code="time_limit", rms=0.5, mx=1.0)
    cat.refresh()
    st = next(m for m in cat.list_models() if m["id"] == mid)["run_stats"]
    assert st["policy"]["status"]["refused"] == 1 and st["policy"]["status"]["completed"] == 1
    t = st["tracking_error_deg"]
    assert t["max"] < 10.0 and t["rms_n"] == 1 and t["rms_mean"] == 0.5          # neither the refused run's 88 / 77 deg nor a zero shows up


def test_stub_runs_are_listed_with_the_stub_flag_and_excluded_from_every_count():
    runs = [{"id": "s1", "kind": "policy", "model_id": "m", "stub": True, "mode": "execute", "status": "completed", "end_code": "time_limit", "sent": 3,
             "latency_ms_median": 1.0, "tracking": {"segments": 3, "max_err_deg": 9.0, "rms_err_deg": 9.0}},
            {"id": "s2", "kind": "policy", "model_id": "m", "stub": True, "mode": "observe", "status": "refused", "end_code": "gate_refused", "sent": 0}]
    st = model_run_stats("m", runs, lambda rid: "success")
    assert st["policy"]["count"] == 0 and st["policy"]["stub"] == 2 and st["policy"]["status"] == {"completed": 0, "stopped": 0, "refused": 0, "failed": 0}
    assert st["inference"]["count"] == 0 and st["inference"]["ended"]["completed"] == 0 and st["inference"]["ended"]["refused"] == 0
    assert st["outcomes"] == {"success": 0, "partial": 0, "fail": 0, "unknown": 0} and st["tracking_error_deg"]["n"] == 0 and st["inference_ms"]["n"] == 0


def test_observe_never_has_an_approach_whatever_the_distance_to_the_episode_start():
    import math
    tol = math.radians(0.5)
    assert P.needs_approach(False, 3.0, tol) is False and P.needs_approach(False, 0.0, tol) is False
    assert P.needs_approach(True, 3.0, tol) is True and P.needs_approach(True, 0.0, tol) is False and P.needs_approach(True, tol, tol) is False


def test_the_job_uses_that_one_decision_and_observe_has_no_approach_confirmation():
    src = (Path(P.__file__).parent / "policy_job.py").read_text()
    assert "PCORE.needs_approach(execute," in src and "confirm_approach" in src
    assert src.count("confirm_approach(") == 1 and src.index("PCORE.needs_approach(execute,") < src.index("confirm_approach(")
    assert "start = q0 if execute else live" in src                                  # observe: the reference is the live pose, never the episode's first pose
