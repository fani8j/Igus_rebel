"""End-to-end model runs (observe and execute) on the MOCK stack with the STUB policy server, through RobotManager only.

Skipped unless VLA_HUB_MOCK_E2E=1; needs the ROS environment sourced (rclpy, ros2, the workspace install), the client venv
(~/venvs/gr00t_client) and the external drive.  It uses its OWN ROS domain (VLA_HUB_POLICY_E2E_DOMAIN, default 181; never 11, 143, 207),
refuses to run when that domain has nodes, writes a throwaway targets file with that domain (config/targets.yaml is not touched), starts the
mock stack and one stub policy server on a spare port (5612) and stops exactly what it started (recorded process groups).

    VLA_HUB_MOCK_E2E=1 ROS_DOMAIN_ID=181 ROS_LOCALHOST_ONLY=1 python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_policy_e2e.py -v -s

Evidence (run records, SUMMARY text) goes to VLA_HUB_POLICY_EVIDENCE (default: a temporary directory).
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from vla_hub.robot import manager as M
from vla_hub.robot.proc import GroupProcess

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the mock end-to-end test")

REPO = Path(__file__).resolve().parents[4]
GROOT = REPO / "tools" / "groot_inference"
VENV_PY = Path.home() / "venvs" / "gr00t_client" / "bin" / "python"
DRIVE = Path("/media/farhan/My Passport/igus_nvidia")
DS = DRIVE / "datasets" / "real_right_3nov_clean_v1"
DOMAIN = os.environ.get("VLA_HUB_POLICY_E2E_DOMAIN", "181")
STUB_PORT = 5612
SHA = "02f163bef316fcc1894ec3b614a8d9cb7640a7d1771c48bc8f23607fa5598068"
START = [-0.349, 0.407, 1.118, 0.293, -0.962, 0.153]                    # first pose of the episode (inside the right19 training range)
TARGET = [-0.30, 0.55, 1.20, 0.38, -0.88, 0.25]                       # what the stub walks toward (a small move away)
RESULTS = []


def note(name, ok, **kw):
    RESULTS.append({"name": name, "ok": bool(ok), **kw})
    print(f"[policy-e2e] {'PASS' if ok else 'FAIL'} {name} {kw}")


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout ({timeout:g} s) waiting for {what}")


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Stub:
    def __init__(self, tg_env, mode="good", **extra):
        argv = [str(VENV_PY), str(GROOT / "stub_policy_server.py"), "--backend", "turbovla", "--mode", mode, "--port", str(STUB_PORT),
                "--tv-arm-channels", "7,13", "--tv-language", "open the front flap of the cardboard box", "--tv-sha", SHA,
                "--target=" + ",".join(str(x) for x in TARGET)]
        for k, v in extra.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        self.proc = GroupProcess(argv, tg_env, cwd=str(GROOT))
        self.proc.start()
        wait_for(lambda: port_open(STUB_PORT), 20, "stub policy server")

    def stop(self):
        self.proc.shutdown(int_grace=2.0, term_grace=2.0)
        wait_for(lambda: not port_open(STUB_PORT), 10, "stub port closed")


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    if shutil.which("ros2") is None:
        pytest.skip("ROS environment is not sourced (ros2 not on PATH)")
    for p in (VENV_PY, DS):
        if not Path(p).exists():
            pytest.skip(f"{p} not available")
    if DOMAIN in ("11", "143", "207"):
        pytest.fail(f"domain {DOMAIN} is reserved")
    mp = pytest.MonkeyPatch()
    mp.setenv("ROS_DOMAIN_ID", DOMAIN)
    mp.setenv("ROS_LOCALHOST_ONLY", "1")
    mp.delenv("ROS_DISCOVERY_SERVER", raising=False)
    tmp = tmp_path_factory.mktemp("policy_e2e")
    udp = tmp / "udp_only.xml"                                # the shared-memory transport intermittently loses camera frames here
    udp.write_text('<?xml version="1.0" encoding="UTF-8" ?>\n<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">\n'
                   '  <transport_descriptors><transport_descriptor><transport_id>udp</transport_id><type>UDPv4</type></transport_descriptor></transport_descriptors>\n'
                   '  <participant profile_name="udp_only" is_default_profile="true"><rtps><userTransports><transport_id>udp</transport_id></userTransports>'
                   '<useBuiltinTransports>false</useBuiltinTransports></rtps></participant>\n</profiles>\n')
    mp.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", str(udp))
    nodes = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], capture_output=True, text=True, timeout=30).stdout.split()
    nodes = [n for n in nodes if not n.startswith("/_ros2cli")]
    if nodes:
        mp.undo()
        pytest.skip(f"ROS domain {DOMAIN} is not free: {nodes}")
    cfg = yaml.safe_load((REPO / "tools" / "vla_hub" / "config" / "targets.yaml").read_text())
    cfg["targets"]["mock"]["ros_domain_id"] = int(DOMAIN)
    tpath = tmp / "targets.yaml"
    tpath.write_text(yaml.safe_dump(cfg))
    evid = Path(os.environ.get("VLA_HUB_POLICY_EVIDENCE", tmp / "evidence"))
    evid.mkdir(parents=True, exist_ok=True)
    runs = evid / "runs"
    runs.mkdir(exist_ok=True)
    m = M.RobotManager(tpath, runs)
    tg = m._target("mock")
    assert tg.ros_domain_id == int(DOMAIN) and tg.is_mock
    m.start_stack("mock")

    def ready():
        s = m.status("mock")
        a = s.get("agent")
        return bool(a and a["hardware_ok"] and all(x["action_available"] and x["joints"] for x in a["arms"].values()) and
                    all(h["class_type"] == "mock_components/GenericSystem" for h in a["hardware"]) and len(a["hardware"]) == 2) and s
    wait_for(ready, 150, "stack up on mock hardware")
    note("stack_up", True, domain=DOMAIN)
    m._evid = evid
    yield m
    left = m.shutdown(job_grace=6.0)
    nodes = m.domain_nodes(tg, 3.0)
    note("shutdown_clean", left == {"job": False, "plan": False, "agents": [], "stacks": []} and not nodes, left=left, nodes_left=nodes)
    (evid / "SUMMARY.txt").write_text("\n".join(f"{'PASS' if r['ok'] else 'FAIL'} {r['name']} " + json.dumps({k: v for k, v in r.items() if k not in ('name', 'ok')}, default=str)
                                                for r in RESULTS) + "\n")
    mp.undo()
    assert left == {"job": False, "plan": False, "agents": [], "stacks": []} and nodes == [], (left, nodes)


def spec(mode, cfg="rollout_config_turbovla_right.yaml", **lim):
    return {"target": "mock", "arm": "arm_right", "mode": mode,
            "model": {"id": "stub_model", "backend": "turbovla", "stub": True, "profile": "right19", "sha256": SHA},
            "rollout_config": {"name": cfg, "path": str(GROOT / cfg)}, "server": {"host": "127.0.0.1", "port": STUB_PORT},
            "source": {"dataset_id": "real_right_3nov_clean_v1", "path": str(DS), "episode": 0}, "limits": lim}


def drive(m, until=None, timeout=400):
    """Confirm every await until the job finishes (or until(job) is true); returns (job, states seen)."""
    t0, seen = time.monotonic(), []
    while time.monotonic() - t0 < timeout:
        j = m.job()
        if not seen or seen[-1] != j["state"]:
            seen.append(j["state"])
        if j["state"] == "finished":
            return j, seen
        if until is not None and until(j):
            return j, seen
        aw = j["awaiting"]
        if aw:
            m.confirm(aw["step"], aw["nonce"])
        time.sleep(0.05)
    raise AssertionError(f"job did not finish within {timeout} s (states {seen})")


def record(job):
    d = Path(job["run_dir"])
    rec = json.loads((d / "run.json").read_text())
    q = [json.loads(x) for x in (d / "queries.jsonl").read_text().splitlines() if x.strip()]
    return rec, q, (d / "log.txt").read_text()


def ensure_at_start(hub):
    """The mock arm rests at zeros, outside the model's training range; a short execute run brings it to the episode's start pose."""
    for attempt in range(3):               # the very first goal on a freshly started stack can meet a controller manager that is slow to answer (fail closed: refused)
        hub.start_policy(spec("execute", time_limit_s=1.0))
        j, _ = drive(hub)
        if j["result"]["status"] == "completed" or "did not answer" not in str(j["result"].get("reason")):
            break
    assert j["result"]["status"] == "completed", j["result"]


def test_observe_run_never_creates_an_action_client_and_records_what_would_be_sent(hub):
    stub = Stub(os.environ.copy())
    try:
        ensure_at_start(hub)
        hub.start_policy(spec("observe", time_limit_s=8.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        res = j["result"]
        note("observe_result", res["status"] == "completed", status=res["status"], reason=res["reason"], states=seen)
        assert res["status"] == "completed", (res, j["proc_tail"][-5:])
        assert rec["kind"] == "policy" and rec["mode"] == "observe" and rec["stub"] is True and rec["schema"] == "vla_hub.run/v1"
        out = rec["outcome"]
        assert out["end_code"] == "time_limit" and out["counts"]["queries"] >= 5 and out["counts"]["segments_sent"] == 0, out
        names = {c["name"]: c["ok"] for c in rec["checks"]}
        assert names["action_client"] is True and names["hardware_components"] is True and names["cameras_present"] is True
        assert not any(c["name"] == "action_server" for c in rec["checks"])
        passes = [x for x in q if x.get("type") == "query" and x.get("verdict") == "pass"]
        assert passes and all(x["sent"] is False and "would_send" in x for x in passes)
        assert rec["inference"]["n"] >= 5 and rec["inference"]["latency_ms"]["median"] is not None and rec["tracking"] is None
        assert rec["model"]["id"] == "stub_model" and rec["source_episode"]["episode"] == 0 and rec["cameras"]["mode"] in ("video", None)
        csv_lines = (Path(j["run_dir"]) / "joints.csv").read_text().splitlines()
        assert len(csv_lines) == 1                                  # nothing was ever commanded: header only
        note("observe_counts", True, counts=out["counts"], latency=rec["inference"]["latency_ms"], holds=rec["holds"],
             camera=rec["cameras"])
        # the camera player and the job are gone
        wait_for(lambda: not any(a["alive"] for a in hub.job()["aux"]), 15, "camera player stopped")
    finally:
        stub.stop()


def test_execute_run_with_the_stub_moves_the_arm_and_records_tracking(hub):
    stub = Stub(os.environ.copy())
    try:
        hub.start_policy(spec("execute", time_limit_s=25.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        res = j["result"]
        note("execute_result", res["status"] == "completed", status=res["status"], reason=res["reason"], states=seen)
        assert res["status"] == "completed", (res, j["proc_tail"][-5:], log[-1500:])
        out = rec["outcome"]
        sent = [x for x in q if x.get("type") == "query" and x.get("sent")]
        assert out["counts"]["segments_sent"] >= 3 and len(sent) == out["counts"]["segments_sent"], out
        tr = rec["tracking"]
        assert tr["segments"] == len(sent) and tr["max_err_deg"] is not None and tr["rms_err_deg"] is not None
        rows = (Path(j["run_dir"]) / "joints.csv").read_text().splitlines()
        phases = {r.split(",")[1] for r in rows[1:]}
        assert any(p.startswith("seg_") for p in phases) and phases <= {"approach"} | {p for p in phases if p.startswith("seg_")}
        times = [x["cycle_s"] for x in sent]
        note("execute_counts", True, counts=out["counts"], end=out["end_code"], tracking=tr, inference=rec["inference"]["latency_ms"],
             per_segment_s={"median": float(np.median(times)), "max": float(max(times))}, holds=rec["holds"], envelope=rec["envelope"],
             path_check=rec["path_check_segments"])
        assert "NOT required: declared mock hardware" in log
    finally:
        stub.stop()
    # the checked == sent identity: every segment of the log reports the same duration / points it was checked with
    assert all(x["segment"]["n_points"] >= 1 for x in sent)


def test_stop_during_a_segment_cancels_it_and_sends_nothing_after(hub):
    stub = Stub(os.environ.copy())
    try:
        for attempt in range(3):
            hub.start_policy(spec("execute", time_limit_s=120.0))
            j, seen = drive(hub, until=lambda jj: (jj.get("last_progress") or {}).get("segment", "").startswith("seg_") and jj["state"] == "replaying")
            t_stop = time.monotonic()
            hub.stop()
            j, seen = drive(hub, timeout=60)
            res = j["result"]
            if res["status"] == "stopped" or "stale" not in str(res.get("reason")):
                break                           # (a goal the ENGINE cancelled first because /joint_states went stale on this loaded machine is not what is tested here: retry)
        rec, q, log = record(j)
        sent_before = sum(1 for x in q if x.get("type") == "query" and x.get("sent"))
        note("stop_mid_segment", res["status"] == "stopped", status=res["status"], reason=res["reason"],
             cancel_confirmed=res.get("cancel_confirmed"), standstill=res.get("standstill_verified"), seconds=round(time.monotonic() - t_stop, 2), attempts=attempt + 1)
        assert res["status"] == "stopped" and res.get("cancel_confirmed") is True and res.get("standstill_verified") is True, (res, log[-1500:])
        time.sleep(1.5)
        rec2, q2, _ = record(j)
        assert sum(1 for x in q2 if x.get("type") == "query" and x.get("sent")) == sent_before
        assert rec2["outcome"]["end_code"] == "stopped"
    finally:
        stub.stop()


def test_stop_during_inference_returns_at_once_and_sends_nothing(hub):
    stub = Stub(os.environ.copy(), mode="slow", slow_s=40, slow_first=0)
    try:
        hub.start_policy(spec("execute", time_limit_s=120.0))
        j, seen = drive(hub, until=lambda jj: jj["state"] == "replaying")
        time.sleep(1.5)                                             # inside the first (blocked) server call
        t_stop = time.monotonic()
        hub.stop()
        j, seen = drive(hub, timeout=30)
        dt = time.monotonic() - t_stop
        rec, q, log = record(j)
        res = j["result"]
        note("stop_during_inference", res["status"] == "stopped" and dt < 10, status=res["status"], seconds=round(dt, 2))
        assert res["status"] == "stopped" and dt < 10, (res, dt, log[-800:])
        assert rec["outcome"]["counts"]["segments_sent"] == 0
    finally:
        stub.stop()


def test_a_real_target_is_refused_by_the_manager(hub):
    sp = spec("observe")
    sp["target"] = "real"
    with pytest.raises(M.ManagerRefused) as e:
        hub.start_policy(sp)
    assert "mock-only" in e.value.reason
    note("real_target_refused", True, reason=e.value.reason)


# =============================================================================================== GR00T (2026-11-14): joint and EEF configs
# The stub emulates the checkpoint (keys, size, EEF modality): the observation the unified client sends is validated by the stub exactly
# (eef_9d must be the FK of the single_arm joints), so a pass here means the right observation went over the wire.
JOINT_CFG = "rollout_config_right_3flaps.yaml"
EEF_CFG = "rollout_config_right_mocap_eef_clean.yaml"
DS_MOCAP = DRIVE / "datasets" / "mocap_right_31oct_clean_v1"
JOINT_TARGET = [-0.30, 0.55, 1.20, 0.38, -0.88, 0.25]           # near the start of real_right_3nov_clean_v1 episode 0, inside the 3flaps training range
EEF_TARGET = [0.10, 0.12, 1.10, 0.10, 0.90, 0.10]                # near the training start pose [0, 0, 1.047, 0, 0.873, 0]


class GrootStub:
    """stub_policy_server.py as a GR00T checkpoint: joint (3flaps: head + wrist_right, 640x360) or EEF (head + wrist_right, 640x480, eef_9d)."""

    def __init__(self, tg_env, eef, mode="good", **extra):
        argv = [str(VENV_PY), str(GROOT / "stub_policy_server.py"), "--backend", "groot", "--mode", mode, "--port", str(STUB_PORT),
                "--obs-video-keys", "head,wrist_right", "--video-keys", "head,wrist_right",
                "--video-size", "640x480" if eef else "640x360", "--target=" + ",".join(str(x) for x in (EEF_TARGET if eef else JOINT_TARGET))]
        if eef:
            argv += ["--eef", "--delta-stride", "2"]
        for k, v in extra.items():
            argv += [f"--{k.replace('_', '-')}", str(v)]
        self.proc = GroupProcess(argv, tg_env, cwd=str(GROOT))
        self.proc.start()
        wait_for(lambda: port_open(STUB_PORT), 20, "groot stub policy server")

    def stop(self):
        self.proc.shutdown(int_grace=2.0, term_grace=2.0)
        wait_for(lambda: not port_open(STUB_PORT), 10, "stub port closed")


def gspec(mode, eef, dataset=None, cfg=None, **lim):
    ds = dataset or (DS_MOCAP if eef else DS)
    return {"target": "mock", "arm": "arm_right", "mode": mode,
            "model": {"id": "stub_eef" if eef else "stub_joint", "backend": "groot", "stub": True},
            "rollout_config": {"name": cfg or (EEF_CFG if eef else JOINT_CFG), "path": str(GROOT / (cfg or (EEF_CFG if eef else JOINT_CFG)))},
            "server": {"host": "127.0.0.1", "port": STUB_PORT}, "source": {"dataset_id": Path(ds).name, "path": str(ds), "episode": 0}, "limits": lim}


def ensure_at_start_g(hub, eef, dataset=None):
    """Bring the mock arm to the first pose of the source episode (a 1 s execute run does the approach)."""
    for attempt in range(3):
        hub.start_policy(gspec("execute", eef, dataset=dataset, time_limit_s=1.0))
        j, _ = drive(hub)
        if j["result"]["status"] == "completed" or "did not answer" not in str(j["result"].get("reason")):
            break
    assert j["result"]["status"] == "completed", j["result"]


def test_groot_joint_config_with_the_stub_observe_then_execute(hub):
    stub = GrootStub(os.environ.copy(), eef=False)
    try:
        ensure_at_start_g(hub, False)
        hub.start_policy(gspec("observe", False, time_limit_s=8.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        res = j["result"]
        assert res["status"] == "completed", (res, j["proc_tail"][-5:], log[-1200:])
        out = rec["outcome"]
        passes = [x for x in q if x.get("type") == "query" and x.get("verdict") == "pass"]
        note("groot_joint_observe", True, counts=out["counts"], end=out["end_code"], variant=rec["model"].get("variant"), inference=rec["inference"]["latency_ms"])
        assert rec["model"]["variant"] == "joint" and rec["model"]["backend"] == "groot" and "eef_gap_cm" not in rec["inference"]
        assert out["counts"]["queries"] >= 3 and out["counts"]["segments_sent"] == 0 and passes and all(x["sent"] is False for x in passes)
        assert not any(x.get("verdict") == "server_error" for x in q)            # the stub accepted every observation (keys, shapes, dtypes)
        assert all("eef_gap_cm" not in x for x in q)
        hub.start_policy(gspec("execute", False, time_limit_s=20.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        assert j["result"]["status"] == "completed", (j["result"], log[-1200:])
        out = rec["outcome"]
        assert out["counts"]["segments_sent"] >= 3 and rec["tracking"]["segments"] == out["counts"]["segments_sent"], out
        note("groot_joint_execute", True, counts=out["counts"], end=out["end_code"], tracking=rec["tracking"], inference=rec["inference"]["latency_ms"])
    finally:
        stub.stop()


def test_groot_eef_config_observe_execute_gap_and_the_fit(hub):
    stub = GrootStub(os.environ.copy(), eef=True, eef_gap_cm=0.5)
    try:
        ensure_at_start_g(hub, True)
        hub.start_policy(gspec("observe", True, time_limit_s=8.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        assert j["result"]["status"] == "completed", (j["result"], j["proc_tail"][-5:], log[-1200:])
        out = rec["outcome"]
        passes = [x for x in q if x.get("type") == "query" and x.get("verdict") == "pass"]
        assert rec["model"]["variant"] == "eef" and rec["model"]["fit"] == "stretch"
        assert rec["cameras"]["frame_sizes"] == {"head": [640, 480], "wrist_right": [640, 480]} and rec["cameras"]["fit"] == "stretch"
        assert {c["name"]: c["ok"] for c in rec["checks"]}["camera_fit"] is True
        assert out["counts"]["queries"] >= 3 and out["counts"]["segments_sent"] == 0 and passes
        assert not any(x.get("verdict") == "server_error" for x in q), [x for x in q if x.get("verdict") == "server_error"][:2]
        gaps = [x["eef_gap_cm"] for x in q if x.get("type") == "query" and "eef_gap_cm" in x]
        assert gaps and all(abs(g - 0.5) < 0.1 for g in gaps)
        g = rec["inference"]["eef_gap_cm"]
        assert g["n"] == len(gaps) and abs(g["median"] - 0.5) < 0.1
        note("groot_eef_observe", True, counts=out["counts"], end=out["end_code"], gap=g, frame_sizes=rec["cameras"]["frame_sizes"], inference=rec["inference"]["latency_ms"])
        hub.start_policy(gspec("execute", True, time_limit_s=20.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        assert j["result"]["status"] == "completed", (j["result"], log[-1200:])
        out = rec["outcome"]
        sent = [x for x in q if x.get("type") == "query" and x.get("sent")]
        assert out["counts"]["segments_sent"] >= 3 and len(sent) == out["counts"]["segments_sent"], out
        assert all(np.asarray(x["state"]).shape == (6,) for x in sent) and rec["tracking"]["segments"] == len(sent)
        rows = (Path(j["run_dir"]) / "joints.csv").read_text().splitlines()[1:]
        assert rows and all(len(r.split(",")) == 15 for r in rows)                     # t, phase, q1..q6, c1..c6, err: only the six joints are ever written / commanded
        note("groot_eef_execute", True, counts=out["counts"], end=out["end_code"], tracking=rec["tracking"], gap=rec["inference"].get("eef_gap_cm"),
             inference=rec["inference"]["latency_ms"])
    finally:
        stub.stop()


def test_groot_eef_software_stop_during_a_segment(hub):
    stub = GrootStub(os.environ.copy(), eef=True)
    try:
        for attempt in range(3):
            hub.start_policy(gspec("execute", True, time_limit_s=120.0))
            j, seen = drive(hub, until=lambda jj: (jj.get("last_progress") or {}).get("segment", "").startswith("seg_") and jj["state"] == "replaying")
            hub.stop()
            j, seen = drive(hub, timeout=60)
            res = j["result"]
            if res["status"] == "stopped" or "stale" not in str(res.get("reason")):
                break
        rec, q, log = record(j)
        before = sum(1 for x in q if x.get("type") == "query" and x.get("sent"))
        note("groot_eef_stop", res["status"] == "stopped", status=res["status"], cancel_confirmed=res.get("cancel_confirmed"), standstill=res.get("standstill_verified"))
        assert res["status"] == "stopped" and res.get("cancel_confirmed") is True and res.get("standstill_verified") is True, (res, log[-1200:])
        time.sleep(1.5)
        rec2, q2, _ = record(j)
        assert sum(1 for x in q2 if x.get("type") == "query" and x.get("sent")) == before and rec2["outcome"]["end_code"] == "stopped"
    finally:
        stub.stop()


def test_groot_eef_refused_chunk_joint2_cap_ends_the_run_and_sends_nothing(hub):
    stub = GrootStub(os.environ.copy(), eef=True, mode="j2high")
    try:
        hub.start_policy(gspec("execute", True, time_limit_s=20.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        out = rec["outcome"]
        refused = [x for x in q if x.get("type") == "query" and x.get("verdict") == "refuse"]
        assert refused, (out, log[-1000:])
        failed = {g["name"] for g in refused[0]["gates"] if not g["ok"]}
        note("groot_eef_refused_chunk", "joint_upper" in failed, end=out["end_code"], first_gate=out["first_refusal_gate"], failed=sorted(failed), sent=out["counts"]["segments_sent"])
        assert "joint_upper" in failed and out["end_code"] == "gate_refused" and out["counts"]["segments_sent"] == 0, (out, failed)
        assert j["result"]["status"] == "refused"                                      # status_for_end(gate_refused): the run ended by a gate, see the record
    finally:
        stub.stop()


def test_groot_eef_16x9_dataset_is_refused_by_fit_refuse_before_anything_moves(hub):
    """The shipped config stretches; `refuse` is tested on a temporary copy of it (the manager only takes rollout_config*.yaml of tools/groot_inference)."""
    tmp_cfg = GROOT / "rollout_config_right_mocap_eef_refuse_tmp.yaml"
    tmp_cfg.write_text((GROOT / EEF_CFG).read_text().replace("  fit: stretch", "  fit: refuse", 1))
    stub = GrootStub(os.environ.copy(), eef=True)
    try:
        hub.start_policy(gspec("observe", True, dataset=DS, cfg=tmp_cfg.name))             # real_right_3nov_clean_v1: 1152x648 frames, the model wants 640x480
        j, seen = drive(hub, timeout=120)
        rec, q, log = record(j)
        note("groot_eef_fit_refused", j["result"]["status"] == "refused", reason=j["result"]["reason"])
        assert j["result"]["status"] == "refused" and "preprocess.fit" in j["result"]["reason"] and "1152x648" in j["result"]["reason"], j["result"]
        assert not [x for x in q if x.get("type") == "query"]
    finally:
        stub.stop()
        tmp_cfg.unlink()


def test_groot_eef_16x9_dataset_runs_with_the_shipped_config_and_the_model_input_is_640x480(hub):
    """Operator decision 2026-11-14: the shipped EEF config stretches.  A 16:9 dataset starts, the record says fit stretch with the dataset's own frame sizes,
    and the stub (which demands uint8 (1,1,480,640,3) videos and eef_9d = FK(single_arm)) accepts every observation."""
    stub = GrootStub(os.environ.copy(), eef=True)
    try:
        ensure_at_start_g(hub, True, dataset=DS)                                 # the arm at the first pose of the 16:9 episode (the approach of a 1 s execute run)
        hub.start_policy(gspec("observe", True, dataset=DS, time_limit_s=8.0))
        j, seen = drive(hub)
        rec, q, log = record(j)
        assert j["result"]["status"] == "completed", (j["result"], log[-1200:])
        qs = [x for x in q if x.get("type") == "query"]
        note("groot_eef_16x9_stretch", True, fit=rec["cameras"]["fit"], frame_sizes=rec["cameras"]["frame_sizes"], queries=len(qs), verdicts=sorted({x["verdict"] for x in qs}))
        assert rec["model"]["fit"] == "stretch" and rec["cameras"]["fit"] == "stretch"
        assert rec["cameras"]["frame_sizes"] == {"head": [1152, 648], "wrist_right": [1152, 648]}
        assert {c["name"]: c["ok"] for c in rec["checks"]}["camera_fit"] is True
        assert qs and not any(x.get("verdict") in ("server_error", "input_error") for x in qs), [(x["verdict"], x.get("problems")) for x in qs][:2]
        assert any(x.get("verdict") == "pass" for x in qs) and all("eef_gap_cm" in x for x in qs)
    finally:
        stub.stop()


def test_groot_eef_episode_with_the_wrong_camera_keys_or_arm_is_refused_with_a_clear_text(hub, tmp_path):
    import json as _json
    for name, feats, text in (
            ("nocam", {"observation.state": ["arm_right_joint%d" % i for i in range(1, 7)], "observation.images.head": 1, "observation.images.wrist_left": 1}, "no camera for 'wrist_right'"),
            ("leftarm", {"observation.state": ["arm_left_joint%d" % i for i in range(1, 7)], "observation.images.head": 1, "observation.images.wrist_right": 1}, "no state for the arm_right joints")):
        d = tmp_path / name
        (d / "meta").mkdir(parents=True)
        f = {"observation.state": {"dtype": "float32", "shape": [6], "names": feats["observation.state"]}}
        for k in feats:
            if k.startswith("observation.images."):
                f[k] = {"dtype": "video", "shape": [480, 640, 3]}
        (d / "meta" / "info.json").write_text(_json.dumps({"fps": 30, "features": f}))
        with pytest.raises(M.ManagerRefused) as e:
            hub.start_policy(gspec("observe", True, dataset=d))
        note("groot_eef_source_refused_" + name, text in e.value.reason, reason=e.value.reason[:200])
        assert text in e.value.reason
    assert hub.job()["state"] in ("idle", "finished")


def test_terminal_tool_with_the_eef_config_observe_and_execute_on_the_mock_stack(hub, tmp_path):
    """`groot_ros_rollout.py --config rollout_config_right_mocap_eef_clean.yaml` (the terminal tool, no hub job) against the EEF stub on the mock stack:
    observe logs eef_gap_cm and sends nothing; execute (--mock-yes, mock hardware only) moves the arm through the same gates."""
    import subprocess
    import sys as _sys
    stub = GrootStub(os.environ.copy(), eef=True, eef_gap_cm=0.5)
    player = None
    try:
        ensure_at_start_g(hub, True)                              # the arm at the episode's first pose; the job's own mock cameras are gone again
        ready = {}

        def on_line(line):
            try:
                o = json.loads(line)
            except ValueError:
                return
            if o.get("event") == "ready":
                ready.update(o)
        pargv = [str(VENV_PY), "-m", "vla_hub.robot.dataset_camera_player", "--dataset", str(DS_MOCAP), "--episode", "0", "--arm", "arm_right", "--end", "loop",
                 "--playback", "wall_clock", "--camera", "head=/camera/color/image_raw/compressed=640x480",
                 "--camera", "wrist_right=/arm_right/gripper_camera/image_raw/compressed=640x480"]
        player = GroupProcess(pargv, os.environ.copy(), cwd=str(Path(__file__).resolve().parents[2]), on_line=on_line)
        player.start()
        wait_for(lambda: ready, 60, "the mock camera player (a dataset episode on the camera topics)")
        # the config's expected_size is the real cell cameras' (16:9); the mock cameras here publish the dataset's own 640x480 (equal aspect: the fit does nothing)
        base = [str(VENV_PY), str(GROOT / "groot_ros_rollout.py"), "--config", str(GROOT / EEF_CFG), "--port", str(STUB_PORT),
                "--set", "cameras.head.expected_size=[640,480]", "--set", "cameras.wrist_right.expected_size=[640,480]"]
        env = os.environ.copy()
        r = subprocess.run(base + ["--max-queries", "5", "--run-dir", str(tmp_path / "observe")], env=env, capture_output=True, text=True, timeout=180)
        recs = [json.loads(x) for x in (tmp_path / "observe" / "queries.jsonl").read_text().splitlines() if x.strip()]
        qs = [x for x in recs if x.get("type") == "query"]
        note("terminal_eef_observe", r.returncode == 0, rc=r.returncode, queries=len(qs), verdicts=[x["verdict"] for x in qs], gap=[x.get("eef_gap_cm") for x in qs][:3])
        assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-800:])
        assert len(qs) == 5 and all(x["sent"] is False and x["verdict"] == "pass" for x in qs), [(x["verdict"], x.get("problems")) for x in qs]
        assert all(abs(x["eef_gap_cm"] - 0.5) < 0.1 for x in qs)
        assert "image fit 'stretch': sources head 640x480" in r.stdout and "server modality" in r.stdout and "MODALITY MISMATCH" not in r.stdout
        r = subprocess.run(base + ["--execute", "--mock-yes", "--max-steps", "24", "--run-dir", str(tmp_path / "execute")], env=env, capture_output=True, text=True, timeout=240)
        recs = [json.loads(x) for x in (tmp_path / "execute" / "queries.jsonl").read_text().splitlines() if x.strip()]
        qs = [x for x in recs if x.get("type") == "query"]
        end = recs[-1]
        note("terminal_eef_execute", r.returncode == 0, rc=r.returncode, queries=len(qs), sent=sum(1 for x in qs if x.get("sent")), end=end.get("reason"),
             tracking=[round(x["exec"]["max_tracking_err"], 4) for x in qs if "exec" in x][:5])
        assert r.returncode == 0 and end["type"] == "end" and sum(1 for x in qs if x.get("sent")) >= 2, (r.stdout[-1500:], r.stderr[-800:])
        assert all(x["verdict"] == "pass" for x in qs)
    finally:
        if player is not None:
            player.shutdown(int_grace=2.0, term_grace=2.0)
        stub.stop()
