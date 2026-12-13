"""End-to-end on the MOCK stack, through RobotManager only (as the web server will use it).

Skipped unless VLA_HUB_MOCK_E2E=1.  Needs the ROS environment sourced (rclpy, ros2) and the external drive mounted.  It starts
the mock stack on the mock domain (143) of config/targets.yaml, refuses to start if that domain has foreign nodes, and stops
everything it started.  Evidence (run records, job logs, stack log, SUMMARY.txt) goes to VLA_HUB_E2E_EVIDENCE.

    VLA_HUB_MOCK_E2E=1 python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_mock_e2e.py -v -s
"""
import csv
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from lerobot_episode import load_episode
from vla_hub.robot import manager as M
from vla_hub.robot import run_source as S
from vla_hub.robot import targets as T
from vla_hub.robot.proc import GroupProcess

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the mock end-to-end test")

REPO = Path(__file__).resolve().parents[4]
EVID = Path(os.environ.get("VLA_HUB_E2E_EVIDENCE", REPO / "scan_results" / "vla_hub_mock_replay_20261111"))
DRIVE = Path("/media/farhan/My Passport/igus_nvidia")
DS_RIGHT = DRIVE / "datasets" / "mocap_right_31oct_clean_v1"
DS_LEFT = DRIVE / "datasets" / "flap_top_open_clean_v2_9ep"
RUN = DRIVE / "groot" / "runs" / "20261110_014952"
FAKES = Path(__file__).resolve().parent / "fakes"
RESULTS = []
RESOLVED = []
TRAVEL = {}

PATH_TOL_DEG = 1.5          # measured path vs recorded path (smoothing deviation limit is 1.0 deg + tracking error)
FINAL_TOL_DEG = 0.5         # final error vs the last trajectory point
TRACK_TOL_DEG = 2.0         # worst tracking error reported by the controller feedback
STOP_SETTLE_TOL_S = 1.5     # joint velocity back to ~0 after stop()
SPEED_EPS = 0.01            # rad/s counted as "moving"


def note(name, ok, **numbers):
    RESULTS.append({"name": name, "ok": bool(ok), **numbers})
    print(f"[e2e] {'PASS' if ok else 'FAIL'} {name} {numbers}")


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout ({timeout:g} s) waiting for {what}")


class Logger:
    """Subscribe-only /joint_states logger (a ROS node on the mock domain) for independent stop / motion evidence."""

    def __init__(self, tg, path):
        self.path = path
        self.proc = GroupProcess([sys.executable, str(FAKES / "joint_logger.py"), str(path)], T.env_for(tg), cwd=str(FAKES))
        self.proc.start()
        wait_for(lambda: path.exists() and path.stat().st_size > 2000, 30, "joint logger samples")

    def data(self):
        rows = []
        for line in self.path.read_text().splitlines():
            p = line.split()
            if len(p) == 13:
                rows.append([float(x) for x in p])
        a = np.asarray(rows)
        return a[:, 0], a[:, 1:7], a[:, 7:13]

    def stop(self):
        self.proc.shutdown(int_grace=3.0, term_grace=2.0)


def window_motion(logger, arm, t0, t1):
    """max over joints of (max - min) of the arm's joints in [t0, t1]."""
    t, ql, qr = logger.data()
    q = qr if arm == "arm_right" else ql
    sel = (t >= t0) & (t <= t1)
    return float((q[sel].max(0) - q[sel].min(0)).max()) if sel.sum() > 1 else float("nan")


def travel_after(logger, arm, t_stop, horizon=3.0):
    """max joint |q(rest) - q(t_stop)| [rad]: how far the arm still travelled after the stop call (nearest samples)."""
    t, ql, qr = logger.data()
    q = qr if arm == "arm_right" else ql
    i0 = int(np.argmin(np.abs(t - t_stop)))
    i1 = int(np.argmin(np.abs(t - (t_stop + horizon))))
    return float(np.abs(q[i1] - q[i0]).max())


def settle_time(logger, arm, t_stop, horizon=4.0, win=0.05):
    """Independent stop evidence from the joint logger (~40 Hz, speed over >= `win` s windows).  Returns
    (seconds after t_stop until the last sample with speed > SPEED_EPS, drift of the joints afterwards [rad], peak speed before the
    stop, seconds of rest observed, trace of (t - t_stop, speed) from -0.2 s to +0.6 s)."""
    t, ql, qr = logger.data()
    q = qr if arm == "arm_right" else ql
    sel = (t >= t_stop - 0.5) & (t <= t_stop + horizon)
    t, q = t[sel], q[sel]
    j = np.searchsorted(t, t + win)
    ok = j < len(t)
    v = np.zeros(len(t))
    v[ok] = (np.abs(q[j[ok]] - q[ok]).max(1)) / (t[j[ok]] - t[ok])
    after = t >= t_stop
    moving = np.flatnonzero(after & (v > SPEED_EPS))
    last_move = (t[moving[-1]] + win - t_stop) if len(moving) else 0.0
    t_rest = t_stop + last_move
    rest = q[t >= t_rest + 0.02]
    drift = float((rest.max(0) - rest.min(0)).max()) if len(rest) > 2 else float("nan")
    tr = [(round(float(a - t_stop), 3), round(float(b), 4)) for a, b in zip(t, v) if -0.2 <= a - t_stop <= 0.6]
    return float(last_move), drift, float(v[(t < t_stop)].max() if (t < t_stop).any() else 0.0), float(t[-1] - t_rest), tr


@pytest.fixture(scope="module")
def hub():
    if shutil.which("ros2") is None:
        pytest.skip("ROS environment is not sourced (ros2 not on PATH)")
    for p in (DS_RIGHT, DS_LEFT, RUN):
        if not p.exists():
            pytest.skip(f"{p} not available (external drive)")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fakes"))
    import domain_rules
    domain_rules.require_test_domain()      # G8: the pytest process itself must carry an explicit allowed test domain + localhost-only
    EVID.mkdir(parents=True, exist_ok=True)
    runs = EVID / "runs"
    runs.mkdir(exist_ok=True)
    m = M.RobotManager(T.DEFAULT_CONFIG, runs)
    tg = m._target("mock")
    assert tg.ros_domain_id != 11 and tg.allow_motion
    m.start_stack("mock")                           # refuses (ManagerRefused with the node list) when the domain is not free

    def ready():
        s = m.status("mock")
        a = s.get("agent")
        return bool(a and a["hardware_ok"] and all(x["action_available"] and x["joints"] for x in a["arms"].values()) and
                    all(h["class_type"] == "mock_components/GenericSystem" for h in a["hardware"]) and len(a["hardware"]) == 2) and s
    st = wait_for(ready, 120, "stack up: agent reports both arms on mock hardware")
    note("stack_up", True, hardware=[(h["name"], h["class_type"], h["state"]) for h in st["agent"]["hardware"]], domain=st["agent"]["domain"],
         nodes=st["agent"]["node_count"])
    lg = Logger(tg, EVID / "joint_log_all.txt")
    m._logger = lg
    yield m
    lg.stop()
    left = m.shutdown(job_grace=6.0)
    nodes = m.domain_nodes(tg, 3.0)
    note("shutdown_clean", left == {"job": False, "plan": False, "agents": [], "stacks": []} and not nodes, left=left, nodes_left=nodes)
    lines = ["VLA_HUB MOCK E2E SUMMARY", f"date {time.strftime('%Y-%m-%d %H:%M:%S')}  domain {tg.ros_domain_id}  evidence {EVID}", ""]
    for r in RESULTS:
        lines.append(f"{'PASS' if r['ok'] else 'FAIL'}  {r['name']}")
        lines += [f"        {k} = {v}" for k, v in r.items() if k not in ("name", "ok")]
    lines += ["", "SPEEDS RESOLVED (speed 1.0 refused by the 0.40 rad/s^2 default; the refusal's suggestion was used):"]
    lines += [f"  {json.dumps(r)}" for r in RESOLVED]
    (EVID / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    assert left == {"job": False, "plan": False, "agents": [], "stacks": []} and nodes == [], (left, nodes)


# ------------------------------------------------------------------------------------------------ helpers
def spec(arm="arm_right", path=DS_RIGHT, **kw):
    src = {"type": "dataset", "path": str(path), "episode": 0, "signal": "state"}
    sl = {k: kw.pop(k) for k in ("start_s", "end_s") if k in kw}
    return {"target": "mock", "arm": arm, "source": src, "slice": sl, "speed": kw.pop("speed", 1.0), **kw}


def resolve(m, sp):
    """The default --max-acc is 0.40 now: where speed 1.0 is refused, use the speed the refusal suggests (never a loosened limit)."""
    try:
        m.plan(sp)
        return sp
    except M.ManagerRefused as e:
        sug = (e.detail or {}).get("suggested_speed")
        if not sug:
            raise
        RESOLVED.append({"source": str(sp["source"].get("path")), "slice": sp.get("slice"), "refused_at": sp.get("speed"), "reason": e.reason,
                         "suggested_speed": sug})
        sp = dict(sp, speed=sug)
        m.plan(sp)                                          # must pass at the suggestion
        return sp


def run_source_spec(signal, speed=1.0):
    return {"target": "mock", "arm": "arm_right", "source": {"type": "run", "path": str(RUN), "signal": signal}, "speed": speed}


def await_job(m, state, timeout=120):
    return wait_for(lambda: (m.job() if m.job()["state"] == state else None), timeout, f"job state {state} (now {m.job()['state']})")


def confirm_pending(m, step):
    j = m.job()
    aw = j["awaiting"]
    assert aw and aw["step"] == step, (step, aw)
    r = m.confirm(step, aw["nonce"])
    assert r["ok"], r
    return aw


def drive_all(m, timeout=400):
    """Confirm every await until the job finishes; returns (final job, states seen)."""
    t0, seen = time.monotonic(), []
    while time.monotonic() - t0 < timeout:
        j = m.job()
        if not seen or seen[-1] != j["state"]:
            seen.append(j["state"])
        if j["state"] == "finished":
            return j, seen
        aw = j["awaiting"]
        if aw:
            m.confirm(aw["step"], aw["nonce"])
        time.sleep(0.05)
    raise AssertionError(f"job did not finish within {timeout} s (states {seen})")


def read_record(run_dir):
    d = Path(run_dir)
    rec = json.loads((d / "run.json").read_text())
    with open(d / "joints.csv") as f:
        rows = list(csv.DictReader(f))
    return rec, rows, (d / "log.txt").read_text()


def path_error_deg(ref_q, meas_q):
    """Worst over reference samples of the max-norm distance to the nearest measured sample [deg] (geometric path following)."""
    worst = 0.0
    for a in range(0, len(ref_q), 64):
        d = np.abs(ref_q[a:a + 64, None, :] - meas_q[None, :, :]).max(2).min(1)
        worst = max(worst, float(d.max()))
    return float(np.degrees(worst))


def check_record(rec, rows, log, run_dir, expect_approach=True):
    assert rec["schema"] == "vla_hub.run/v1" and rec["kind"] == "replay" and rec["target"] == "mock" and rec["status"] == "completed"
    assert rec["exit_code"] == 0 and rec["started_iso"] and rec["ended_iso"] and rec["id"] == Path(run_dir).name
    assert rec["files"] == {"joint_log": "joints.csv", "log": "log.txt", "videos": {}}
    comps = rec["hardware"]["components"]
    assert comps and all(c["class_type"] == "mock_components/GenericSystem" and c["state"] == "active" for c in comps)
    names = {c["name"]: c["ok"] for c in rec["checks"]}
    for must in ("speed", "joint_series", "dynamics", "env_ros_domain_id", "env_ros_localhost_only", "target_allows_motion",
                 "domain_not_real_for_mock", "hardware_components", "action_server", "joint_states_fresh"):
        assert names.get(must) is True, (must, names)
    assert rec["approach"].get("performed") is bool(expect_approach) or not expect_approach
    assert rec["replay"]["duration_s"] and rec["replay"]["final_err_deg"] is not None and rec["replay"]["status"] == 4
    assert rows and list(rows[0]) == ["t_s", "phase", *[f"q{i}" for i in range(1, 7)], *[f"c{i}" for i in range(1, 7)], "track_err_deg"]
    assert {r["phase"] for r in rows} == ({"approach", "replay"} if expect_approach else {"replay"})
    assert "[replay] result: status=SUCCEEDED" in log and "[job] result completed" in log
    assert "hardware feedback check: NOT required" in log and "does not apply to mock hardware" in log
    t = np.array([float(r["t_s"]) for r in rows])
    assert np.all(np.diff(t) > 0) and np.isfinite(np.array([[float(r[f"q{i}"]) for i in range(1, 7)] for r in rows])).all()


def measured_replay(rows):
    return np.array([[float(r[f"q{i}"]) for i in range(1, 7)] for r in rows if r["phase"] == "replay"])


def full_replay(m, name, sp, ref_q, expect_approach=True):
    sp = resolve(m, sp)
    plan = m.plan(sp)
    info = m.start(sp)
    name = f"{name}_at_speed{sp['speed']}"
    j, seen = drive_all(m)
    assert j["result"]["status"] == "completed", j["result"]
    want = ["awaiting_confirm", "approach_wait", "approaching", "replay_wait", "replaying", "finished"] if expect_approach else \
        ["awaiting_confirm", "replay_wait", "replaying", "finished"]
    assert [s for s in seen if s in want] == want, seen
    rec, rows, log = read_record(info["run_dir"])
    check_record(rec, rows, log, info["run_dir"], expect_approach)
    meas = measured_replay(rows)
    perr = path_error_deg(ref_q, meas)
    ttrk = max(float(r["track_err_deg"]) for r in rows if r["track_err_deg"] != "")
    n_rows, total = len(rows), (rec["approach"].get("duration_s") or 0) + rec["replay"]["duration_s"]
    assert perr <= PATH_TOL_DEG, f"measured path deviates {perr:.2f} deg from the recorded one (tol {PATH_TOL_DEG})"
    assert rec["replay"]["final_err_deg"] <= FINAL_TOL_DEG and ttrk <= TRACK_TOL_DEG and rec["replay"]["worst_track_err_deg"] <= TRACK_TOL_DEG
    assert n_rows / total >= 10, f"only {n_rows} rows in {total:.0f} s"
    note(name, True, plan_duration_s=round(plan["duration_s"], 2), peak_vel=round(plan["peak_vel"], 3), peak_acc=round(plan["peak_acc"], 3),
         approach_s=rec["approach"].get("duration_s") and round(rec["approach"]["duration_s"], 1),
         approach_arrival_deg=rec["approach"].get("arrival_err_deg"), replay_s=round(rec["replay"]["duration_s"], 1),
         worst_track_err_deg=round(ttrk, 3), final_err_deg=round(rec["replay"]["final_err_deg"], 3), path_follow_err_deg=round(perr, 3),
         tolerances=f"path<={PATH_TOL_DEG} final<={FINAL_TOL_DEG} track<={TRACK_TOL_DEG}", csv_rows=n_rows,
         csv_rate_hz=round(n_rows / total, 1), run_dir=info["run_dir"], states=seen)
    return rec, rows


# ------------------------------------------------------------------------------------------------ a-c replays
def test_a_dataset_replay_right_arm(hub):
    ep = load_episode(DS_RIGHT, 0)
    rec, rows = full_replay(hub, "a_dataset_right_state", spec(), ep.arm("arm_right", "state"))
    assert rec["status"] == "completed" and rows


@pytest.mark.parametrize("signal", ["measured", "commanded"])
def test_b_inference_run_replay(hub, signal):
    t, q, arm, _ = S.load_run(RUN, signal)
    assert arm == "arm_right"
    full_replay(hub, f"b_run_{signal}", run_source_spec(signal), q)


def test_c_dataset_replay_left_arm(hub):
    ep = load_episode(DS_LEFT, 0)
    right_before = hub._logger.data()[2][-1]
    t_start = time.time()
    full_replay(hub, "c_dataset_left_state", spec("arm_left", DS_LEFT), ep.arm("arm_left", "state"))
    assert window_motion(hub._logger, "arm_right", t_start, time.time()) < 1e-3, "the right arm moved during a left-arm replay"
    assert np.abs(hub._logger.data()[2][-1] - right_before).max() < 1e-3


# ------------------------------------------------------------------------------------------------ d stop / abort
def test_d1_stop_during_approach(hub):
    lg = hub._logger
    sp = resolve(hub, spec(speed=1.0))
    hub.start(sp)
    wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "confirm", 60, "confirm await")
    confirm_pending(hub, "confirm")
    wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "approach", 30, "approach await")
    confirm_pending(hub, "approach")
    j = wait_for(lambda: (hub.job() if hub.job()["last_progress"] and hub.job()["last_progress"]["phase"] == "approach"
                          and hub.job()["last_progress"]["t"] > 3.0 else None), 60, "approach running for 3 s")
    t_stop = time.time()
    r = hub.stop()
    call_s = time.time() - t_stop
    assert call_s < 0.2 and r["job_signalled"]
    j = await_job(hub, "finished", 20)
    assert j["result"]["status"] == "stopped", j["result"]
    time.sleep(2.5)
    settle, drift, vpeak, rest_s, trace = settle_time(lg, "arm_right", t_stop)
    assert settle <= STOP_SETTLE_TOL_S and drift < 0.003 and rest_s >= 1.5, (settle, drift, rest_s)
    rec, rows, log = read_record(j["run_dir"])
    assert rec["status"] == "stopped" and rec["approach"]["status"] == 5 and "CANCEL" in log
    cancels = [c for c in hub.status("mock")["agent_cancels"]]
    TRAVEL["d1"] = travel_after(lg, "arm_right", t_stop)
    note("d1_stop_during_approach", True, travel_after_stop_rad=round(TRAVEL["d1"], 5), stop_call_s=round(call_s, 4), velocity_zero_after_s=round(settle, 2), drift_after_rad=round(drift, 5),
         peak_speed_before_rad_s=round(vpeak, 3), status=j["result"]["status"], reason=j["result"]["reason"], agent_cancel_events=len(cancels),
         speed_trace_t_after_stop_vs_rad_s=trace)


def test_d2_new_job_after_stop_then_stop_during_replay(hub):
    lg = hub._logger
    sp = resolve(hub, spec(start_s=0.0, end_s=12.0))
    hub.plan(sp)
    hub.start(sp)                                            # a new job can start right after a stop
    wait_for(lambda: hub.job()["awaiting"], 60, "await")
    confirm_pending(hub, "confirm")
    wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "approach", 30, "approach await")
    confirm_pending(hub, "approach")
    wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "replay", 120, "replay await")
    confirm_pending(hub, "replay")
    wait_for(lambda: (hub.job()["last_progress"] or {}).get("phase") == "replay" and hub.job()["last_progress"]["t"] > 4.0, 60, "replay running")
    t_stop = time.time()
    r = hub.stop()
    call_s = time.time() - t_stop
    assert call_s < 0.2
    j = await_job(hub, "finished", 20)
    assert j["result"]["status"] == "stopped", j["result"]
    time.sleep(2.5)
    settle, drift, vpeak, rest_s, trace = settle_time(lg, "arm_right", t_stop)
    assert settle <= STOP_SETTLE_TOL_S and drift < 0.003 and rest_s >= 1.5, (settle, drift, rest_s)
    rec, rows, log = read_record(j["run_dir"])
    assert rec["status"] == "stopped" and rec["replay"]["status"] == 5 and rec["approach"]["performed"] is True
    TRAVEL["d2"] = travel_after(lg, "arm_right", t_stop)
    note("d2_stop_during_replay", True, travel_after_stop_rad=round(TRAVEL["d2"], 5), stop_call_s=round(call_s, 4), velocity_zero_after_s=round(settle, 2), drift_after_rad=round(drift, 5),
         peak_speed_before_rad_s=round(vpeak, 3), status=j["result"]["status"], reason=j["result"]["reason"],
         speed_trace_t_after_stop_vs_rad_s=trace)
    r2 = hub.stop()                                           # stop in state `finished`: harmless
    assert r2["ok"]


def displace(hub, delta=0.2):
    """Move the mock right arm away from the replay start pose with a SEPARATE goal (so the next job needs an approach)."""
    p = GroupProcess([sys.executable, str(FAKES / "nudge.py"), "arm_right", str(delta)], T.env_for(hub._target("mock")), cwd=str(FAKES))
    p.start()
    assert p.wait_exited(40) and any("nudged" in l for l in p.tail), list(p.tail)
    p.shutdown(int_grace=1.0, term_grace=1.0)
    time.sleep(0.5)


def test_d3_abort_at_each_await_sends_nothing(hub):
    lg = hub._logger
    out = {}
    for step in ("confirm", "approach", "replay"):
        sp = resolve(hub, spec(start_s=0.0, end_s=12.0))
        displace(hub)                                         # an approach is needed whatever the previous test left behind
        hub.start(sp)
        order = ["confirm", "approach", "replay"]
        for s in order[:order.index(step)]:
            wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == s, 60, f"{s} await")
            confirm_pending(hub, s)
            if s == "approach":
                wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "replay", 120, "replay await")
        wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == step, 60, f"{step} await")
        time.sleep(0.5)
        t0 = time.time()
        assert hub.abort()["ok"]
        j = await_job(hub, "finished", 20)
        time.sleep(1.0)
        moved = window_motion(lg, "arm_right", t0, time.time())
        assert j["result"]["status"] == "stopped" and moved < 1e-3, (step, j["result"], moved)
        rec, rows, log = read_record(j["run_dir"])
        phases = {r["phase"] for r in rows}
        expect = {"confirm": set(), "approach": set(), "replay": {"approach"}}[step]
        assert phases == expect and rec["replay"].get("status") is None, (step, phases)
        out[step] = {"reason": j["result"]["reason"], "motion_after_await_rad": round(moved, 6), "phases_logged": sorted(phases)}
        wait_for(lambda: not hub.job()["alive"], 10, "job process gone")
    note("d3_abort_at_each_await", True, **{f"abort_at_{k}": v for k, v in out.items()})


# ------------------------------------------------------------------------------------------------ e refusals
def test_e1_wrong_ros_domain_in_the_job_env_is_refused(hub):
    lg = hub._logger
    hub._env_hook = lambda tg, env: {**env, "ROS_DOMAIN_ID": "144"}
    try:
        t0 = time.time()
        info = hub.start(resolve(hub, spec(start_s=0.0, end_s=12.0)))
        j, seen = drive_all(hub, 60)
    finally:
        hub._env_hook = None
    assert j["result"]["status"] == "refused" and "ROS_DOMAIN_ID" in j["result"]["reason"] and "awaiting_confirm" not in seen
    rec, rows, log = read_record(info["run_dir"])
    assert rec["status"] == "refused" and {c["name"]: c["ok"] for c in rec["checks"]}["env_ros_domain_id"] is False and rows == []
    assert "ROS_DOMAIN_ID='144'" in log and window_motion(lg, "arm_right", t0, time.time()) < 1e-3
    note("e1_wrong_domain_env", True, status=j["result"]["status"], reason=j["result"]["reason"], states=seen)


def test_e2_real_target_plan_works_start_refuses_and_nothing_runs_on_domain_11(hub):
    plan = hub.plan(resolve(hub, spec(arm="arm_right", path=DS_RIGHT) | {"target": "real"}))
    assert plan["duration_s"] > 10 and plan["motion_allowed"] is False
    before = set(hub._agents)
    with pytest.raises(M.ManagerRefused, match="does not allow motion"):
        hub.start(spec() | {"target": "real"})
    with pytest.raises(M.ManagerRefused):
        hub.start_stack("real")
    s = hub.status("real")
    assert s["available"] is False and set(hub._agents) == before == {"mock"}
    real_env = T.env_for(hub._target("real"))
    # every process this manager owns carries the mock domain, none carries 11
    procs = {"agent": hub._agents["mock"].pid, "stack": hub._stacks["mock"]["proc"].pid, "logger": hub._logger.proc.pid}
    doms = {}
    for name, pid in procs.items():
        env = dict(kv.split("=", 1) for kv in Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0") if "=" in kv)
        doms[name] = env.get("ROS_DOMAIN_ID")
    assert set(doms.values()) == {"143"}, doms
    assert hub.offline_env().get("ROS_DOMAIN_ID") is None
    note("e2_real_target", True, plan_only_ok=True, start_refused=True, env_manager_would_use_for_real=
         {"ROS_DOMAIN_ID": real_env["ROS_DOMAIN_ID"], "ROS_LOCALHOST_ONLY": real_env["ROS_LOCALHOST_ONLY"]},
         plan_env_domain="(unset)", process_domains=doms, agents=sorted(hub._agents))


def test_e3_expected_hardware_mismatch_is_refused_with_nothing_sent(hub, monkeypatch):
    lg = hub._logger
    monkeypatch.setenv("PATCH_EXPECTED_HW", "Igus/Rebel")                  # the stack reports mock_components/GenericSystem
    old = hub.job_argv
    hub.job_argv = [sys.executable, str(FAKES / "patched_job.py")]
    try:
        t0 = time.time()
        info = hub.start(resolve(hub, spec(start_s=0.0, end_s=12.0)))
        j, seen = drive_all(hub, 60)
    finally:
        hub.job_argv = old
    assert j["result"]["status"] == "refused" and "awaiting_confirm" not in seen, (j["result"], seen)
    rec, rows, log = read_record(info["run_dir"])
    names = {c["name"]: c for c in rec["checks"]}
    assert names["hardware_components"]["ok"] is False and "mock_components/GenericSystem" in names["hardware_components"]["detail"]
    assert rows == [] and window_motion(lg, "arm_right", t0, time.time()) < 1e-3 and rec["approach"] == {} and rec["replay"] == {}
    note("e3_hardware_mismatch", True, status=j["result"]["status"], reason=j["result"]["reason"][:200], states=seen)


# ------------------------------------------------------------------------------------------------ review fixes
def to_replay_await(hub, sp):
    hub.start(sp)
    wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "confirm", 60, "confirm await")
    confirm_pending(hub, "confirm")
    j = wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] in ("approach", "replay") and hub.job(), 30, "next await")
    if j["awaiting"]["step"] == "approach":
        confirm_pending(hub, "approach")
        wait_for(lambda: hub.job()["awaiting"] and hub.job()["awaiting"]["step"] == "replay", 120, "replay await")


def test_f_stop_as_early_as_possible_after_the_replay_confirmation(hub):
    lg = hub._logger
    sp = resolve(hub, spec(start_s=0.0, end_s=12.0))
    to_replay_await(hub, sp)
    aw = hub.job()["awaiting"]
    t_conf = time.time()
    assert hub.confirm("replay", aw["nonce"])["ok"]
    t_stop = time.time()
    r = hub.stop()                                              # immediately: while the job is in its last pose check / goal acceptance
    call_s = time.time() - t_stop
    j = await_job(hub, "finished", 20)
    assert j["result"]["status"] == "stopped", j["result"]
    time.sleep(2.5)
    settle, drift, vpeak, rest_s, trace = settle_time(lg, "arm_right", t_stop)
    trav = travel_after(lg, "arm_right", t_stop)
    total = window_motion(lg, "arm_right", t_conf, time.time())
    rec, rows, log = read_record(j["run_dir"])
    replay_rows = [x for x in rows if x["phase"] == "replay"]
    bound = max(0.01, 3 * TRAVEL.get("d2", 0.0))
    assert call_s < 0.2 and settle <= STOP_SETTLE_TOL_S and drift < 0.003 and trav <= bound, (call_s, settle, drift, trav, bound)
    assert rec["status"] == "stopped" and rec["replay"].get("status") in (None, 5)
    note("f_stop_right_after_replay_confirmation", True, stop_call_s=round(call_s, 4), confirm_to_stop_s=round(t_stop - t_conf, 4),
         travel_after_stop_rad=round(trav, 5), normal_stop_travel_d2_rad=round(TRAVEL.get("d2", float("nan")), 5), bound_rad=round(bound, 4),
         total_motion_since_confirm_rad=round(total, 5), velocity_zero_after_s=round(settle, 2), replay_rows_logged=len(replay_rows),
         replay_goal_status=rec["replay"].get("status"), reason=j["result"]["reason"], status=j["result"]["status"])


def test_g_arm_moved_during_the_replay_confirmation_wait_is_refused_with_nothing_sent(hub):
    lg = hub._logger
    sp = resolve(hub, spec(start_s=0.0, end_s=12.0))
    to_replay_await(hub, sp)
    aw = hub.job()["awaiting"]
    nudge = GroupProcess([sys.executable, str(FAKES / "nudge.py"), "arm_right", "0.05"], T.env_for(hub._target("mock")), cwd=str(FAKES))
    nudge.start()
    assert nudge.wait_exited(40), "nudge did not finish"
    nudge.shutdown(int_grace=1.0, term_grace=1.0)
    assert any("nudged" in l for l in nudge.tail), list(nudge.tail)
    time.sleep(0.5)
    t_after_nudge = time.time()
    assert hub.confirm("replay", aw["nonce"])["ok"]
    j = await_job(hub, "finished", 30)
    time.sleep(1.0)
    moved = window_motion(lg, "arm_right", t_after_nudge, time.time())
    rec, rows, log = read_record(j["run_dir"])
    assert j["result"]["status"] == "refused" and "replay NOT started" in j["result"]["reason"] and moved < 1e-3, (j["result"], moved)
    assert not any(x["phase"] == "replay" for x in rows) and rec["replay"] == {}
    note("g_arm_moved_during_confirmation_wait", True, status=j["result"]["status"], reason=j["result"]["reason"][:260],
         motion_after_nudge_rad=round(moved, 6), replay_rows_logged=0, nudge=list(nudge.tail)[-1])


def test_i_hardware_state_topic_matching_through_real_dds(hub, monkeypatch):
    """The production requirement rule keeps the mock arm exempt (see every other case), so the REQUIRED path can not be reached
    through the controller on mock hardware.  This case exercises the real topic discovery / subscription / matching / health code
    over DDS with fake publishers; only the ownership query of this ONE runner instance is replaced by a 'real plugin' answer."""
    import replay_episode as R
    import hw_owner as HW
    monkeypatch.setenv("ROS_DOMAIN_ID", "143")                 # explicit: this process creates a node on the MOCK domain
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    tg = hub._target("mock")
    names = [f"arm_right_joint{i}" for i in range(1, 7)]
    real_comps = [{"name": "arm_right_hw", "type": "system", "class_type": "Igus/Rebel", "state_id": 3, "state": "active",
                   "interfaces": [f"{n}/position" for n in names]}]
    args = R.build_parser().parse_args(["-", "--arm", "arm_right"])
    pubs = []

    def publisher(topic, component, mode="healthy"):
        p = GroupProcess([sys.executable, str(FAKES / "hw_state_pub.py"), topic, component, mode], T.env_for(tg), cwd=str(FAKES))
        p.start()
        pubs.append(p)

    def runner():
        r = R.Runner(args, names, "/arm_right_trajectory_controller/follow_joint_trajectory")
        r._query_components = lambda: (real_comps, None)
        return r
    try:
        publisher("/fake_right/hardware_state", "arm_right_hw")
        publisher("/fake_other/hardware_state", "arm_left_hw")
        time.sleep(2.0)
        r = runner()
        try:
            r.setup_hardware_health()
            assert r.hw_required and r.hw_topic == "/fake_right/hardware_state"
            r.wait_state(5.0)
            r.hw_health_check(time.monotonic(), 3.0, "e2e")                                # healthy + advancing over DDS
            q = R.confirm_pose(r, "e2e", r.q(), 0.02, "x")
            note("i_hw_topic_matching_dds", True, selected=r.hw_topic, owner=r.hw_owner, health_check="passed over DDS")
        finally:
            r.shutdown()
            del r
            gc.collect()                                   # the DDS participant goes away with the last reference
        publisher("/fake_right_dup/hardware_state", "arm_right_hw")                       # a second topic for the same component
        time.sleep(2.0)
        r = runner()
        try:
            with pytest.raises(R.Abort) as e:
                r.setup_hardware_health()
            msg = str(e.value)
            del e                                          # the traceback would keep the runner (and its DDS node) alive
            assert "2 ([" in msg
            note("i_hw_two_candidates_refused", True, message=msg[:200])
        finally:
            r.shutdown()
            del r
            gc.collect()
    finally:
        for p in pubs:
            p.shutdown(int_grace=2.0, term_grace=1.0)


def test_j_job_without_the_mock_declaration_refuses_with_nothing_sent(hub):
    """No --mock-hardware: the HardwareState health check is required whatever the controller manager says, and the mock stack has
    no hardware_state topic, so the job must refuse before it asks anything or sends anything."""
    lg = hub._logger
    old = hub.job_argv
    hub.job_argv = [sys.executable, str(FAKES / "undeclared_job.py")]
    try:
        t0 = time.time()
        info = hub.start(resolve(hub, spec(start_s=0.0, end_s=12.0)))
        j, seen = drive_all(hub, 90)
    finally:
        hub.job_argv = old
    assert j["result"]["status"] == "refused" and "HardwareState" in j["result"]["reason"], j["result"]
    assert "awaiting_confirm" not in seen
    rec, rows, log = read_record(info["run_dir"])
    assert rows == [] and rec["approach"] == {} and rec["replay"] == {} and "REQUIRED" in log and "not declared" in log
    assert window_motion(lg, "arm_right", t0, time.time()) < 1e-3
    note("j_no_mock_declaration_refused", True, status=j["result"]["status"], reason=j["result"]["reason"][:220], states=seen)
