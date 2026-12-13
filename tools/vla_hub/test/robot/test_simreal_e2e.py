"""End-to-end of the REAL code path on the dual-table MOCK stack (domain 143): a test-only target `simreal` (expected hardware
Igus/Rebel, allow_motion true, the full real config of the committed `real` target) driven through RobotManager only, with the real
guard process, the real replay job and fakes for what the mock stack cannot provide: hardware evidence (fake controller manager
namespace /fake_cm, HardwareState publishers, a fake robot_description), a scriptable GetStateValidity server and scriptable
intruders.  Production code has no "pretend real" switch: the only config keys used are `controller_manager` and
`robot_description_topic` (per-target namespaces, documented in config/targets.yaml).

Skipped unless VLA_HUB_MOCK_E2E=1.  Needs the sourced ROS environment (rclpy, ros2), the install of this workspace and the external
drive.  It refuses to run when domain 143 has foreign nodes and stops everything it started.  Evidence (SUMMARY.txt, run records,
logs) goes to VLA_HUB_E2E_EVIDENCE (default scan_results/vla_hub_phase4_20261111).

    cd tools/vla_hub && source /opt/ros/humble/setup.bash && source <repo>/install/setup.bash && \\
    ROS_DOMAIN_ID=143 ROS_LOCALHOST_ONLY=1 VLA_HUB_MOCK_E2E=1 VLA_HUB_E2E_EVIDENCE=<dir> nice -n 19 \\
    python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_simreal_e2e.py -v -s
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from vla_hub.robot import manager as M
from vla_hub.robot import targets as T
from vla_hub.robot.proc import GroupProcess

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the simreal end-to-end test")

REPO = Path(__file__).resolve().parents[4]
EVID = Path(os.environ.get("VLA_HUB_E2E_EVIDENCE", REPO / "scan_results" / "vla_hub_phase4_20261111"))
DRIVE = Path("/media/farhan/My Passport/igus_nvidia")
DS_LEFT = DRIVE / "datasets" / "flap_top_open_clean_v2_9ep"
DS_RIGHT = DRIVE / "datasets" / "mocap_right_31oct_clean_v1"
FAKES = Path(__file__).resolve().parent / "fakes"
RESULTS = []
STOPS = []
EXTRA = {"controller_manager": "/fake_cm", "robot_description_topic": "/fake_robot_description",
         "collision_check": {"service": "/check_state_validity", "required": True, "step_deg": 0.5,
                             "canary": {"arm_left": [3.0, 0.0, 0.0, 0.0, 0.0, 0.0], "arm_right": [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]}},
         "limits": {"approach_max_deg": 90.0, "enable_ttl_s": 900.0}}


def note(name, ok, **numbers):
    RESULTS.append({"name": name, "ok": bool(ok), **numbers})
    print(f"[simreal] {'PASS' if ok else 'FAIL'} {name} {numbers}")


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout ({timeout:g} s) waiting for {what}")


def sim_config(tmp, extra=None):
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    sim = json.loads(json.dumps(raw["targets"]["real"]))
    sim.update(ros_domain_id=143, allow_motion=True, recorder=None)       # round 5: the committed `real` target has a camera recorder; this e2e has no cameras
    sim.update(extra if extra is not None else EXTRA)
    raw["targets"]["simreal"] = sim
    p = Path(tmp) / "targets.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def ros_env(tg=None):
    return {**os.environ, "ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1"}


def nodes_on_domain():
    r = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], env=ros_env(), capture_output=True, text=True, timeout=60)
    return [n for n in r.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")]


class Logger:
    def __init__(self, path):
        self.path = path
        self.proc = GroupProcess([sys.executable, str(FAKES / "joint_logger.py"), str(path)], ros_env(), cwd=str(FAKES))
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

    def settle(self, arm, t_stop, horizon=4.0, win=0.05, eps=0.01):
        """(seconds until the last sample with speed > eps after t_stop, drift afterwards [rad], travel from t_stop to rest [rad])."""
        t, ql, qr = self.data()
        q = qr if arm == "arm_right" else ql
        sel = (t >= t_stop - 0.5) & (t <= t_stop + horizon)
        t, q = t[sel], q[sel]
        j = np.searchsorted(t, t + win)
        ok = j < len(t)
        v = np.zeros(len(t))
        v[ok] = (np.abs(q[j[ok]] - q[ok]).max(1)) / (t[j[ok]] - t[ok])
        moving = np.flatnonzero((t >= t_stop) & (v > eps))
        last = (t[moving[-1]] + win - t_stop) if len(moving) else 0.0
        rest = q[t >= t_stop + last + 0.02]
        drift = float((rest.max(0) - rest.min(0)).max()) if len(rest) > 2 else float("nan")
        i0 = int(np.argmin(np.abs(t - t_stop)))
        return float(last), drift, float(np.abs(q[-1] - q[i0]).max())

    def moved(self, arm, t0, t1):
        t, ql, qr = self.data()
        q = qr if arm == "arm_right" else ql
        sel = (t >= t0) & (t <= t1)
        return float((q[sel].max(0) - q[sel].min(0)).max()) if sel.sum() > 1 else float("nan")


class Procs:
    """Helper processes of the test (fakes, intruders) on domain 143; only OUR recorded groups are ever signalled."""

    def __init__(self):
        self.items = []

    def start(self, argv, log=None):
        p = GroupProcess([sys.executable, *argv], ros_env(), cwd=str(FAKES), log_path=str(log) if log else None)
        p.start()
        self.items.append(p)
        return p

    def stop(self, p):
        p.shutdown(int_grace=2.0, term_grace=2.0)
        if p in self.items:
            self.items.remove(p)

    def stop_all(self):
        for p in list(self.items):
            self.stop(p)


@pytest.fixture(scope="module")
def sim():
    if shutil.which("ros2") is None:
        pytest.skip("ROS environment is not sourced (ros2 not on PATH)")
    for p in (DS_LEFT, DS_RIGHT):
        if not p.exists():
            pytest.skip(f"{p} not available (external drive)")
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "runs").mkdir(exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fakes"))
    import domain_rules
    domain_rules.require_test_domain()      # G8: the pytest process itself must carry an explicit allowed test domain + localhost-only
    foreign = nodes_on_domain()
    if foreign:
        pytest.skip(f"ROS domain 143 is not free: {foreign}")
    xdg = tempfile.mkdtemp(prefix="vlahub", dir="/tmp")
    old_xdg = os.environ.get("XDG_RUNTIME_DIR")
    os.environ["XDG_RUNTIME_DIR"] = xdg
    tmp = Path(tempfile.mkdtemp(prefix="simreal_cfg", dir="/tmp"))
    cfg = sim_config(tmp)
    m = M.RobotManager(cfg, EVID / "runs", stop_term_after_s=6.0, stop_kill_after_s=10.0)
    procs = Procs()
    ctl = tmp / "world.ctl"
    ctl.write_text("")
    m.start_stack("mock")                                                   # the dual-table mock stack, started through the mock target
    world = procs.start([str(FAKES / "fake_world.py"), str(ctl)], EVID / "fake_world.log")

    def mock_ready():
        a = m.status("mock").get("agent")
        return bool(a and a["hardware_ok"] and all(x["action_available"] and x["joints"] for x in a["arms"].values()))
    wait_for(mock_ready, 120, "mock stack up")
    lg = Logger(EVID / "joint_log_all.txt")

    def real_ready():
        s = m.status("simreal")
        r = s.get("real") or {}
        return bool(r.get("guard", {}).get("healthy") and r.get("checks") and all(c["ok"] for c in r["checks"])) and s

    st = wait_for(real_ready, 90, "guard up with every authority check ok")
    note("stack_and_guard_up", True, guard_pid=st["real"]["guard"]["pid"], checks=[c["name"] for c in st["real"]["checks"]], domain=143)
    w = types_ns(m=m, procs=procs, ctl=ctl, lg=lg, tmp=tmp, cfg=cfg, world=world)
    yield w
    lg.stop()
    procs.stop_all()
    left = m.shutdown(job_grace=8.0)
    nodes = nodes_on_domain()
    note("shutdown_clean", left == {"job": False, "plan": False, "agents": [], "stacks": []} and not nodes, left=left, nodes_left=nodes)
    lines = ["VLA_HUB SIMREAL E2E SUMMARY (real code path on the MOCK stack, domain 143; mock-tested only)",
             f"date {time.strftime('%Y-%m-%d %H:%M:%S')}  evidence {EVID}", ""]
    for r in RESULTS:
        lines.append(f"{'PASS' if r['ok'] else 'FAIL'}  {r['name']}")
        lines += [f"        {k} = {v}" for k, v in r.items() if k not in ("name", "ok")]
    lines += ["", "STOP SCENARIOS (independent evidence from the joint logger + the job / guard numbers):"]
    lines += [f"  {json.dumps(s)}" for s in STOPS]
    (EVID / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    if old_xdg is None:
        os.environ.pop("XDG_RUNTIME_DIR", None)
    else:
        os.environ["XDG_RUNTIME_DIR"] = old_xdg
    assert left == {"job": False, "plan": False, "agents": [], "stacks": []} and nodes == [], (left, nodes)


@pytest.fixture(autouse=True)
def clean_after_each_scenario(request):
    """A failing scenario must not leave a running job, an enabled switch or an intruder behind for the next one."""
    failed_before = request.session.testsfailed
    yield
    if "sim" not in request.fixturenames:
        return
    w = request.getfixturevalue("sim")
    failed = request.session.testsfailed > failed_before         # the call phase of THIS test failed (its report precedes teardown)
    if failed:
        dump_guard(w, request.node.name, "scenario_failed")
    try:
        if w.m.job()["state"] not in ("idle", "finished"):
            w.m.stop()
            wait_for(lambda: w.m.job()["state"] in ("finished", "idle"), 60, "cleanup: job end")
        w.m.disable_real("test cleanup")
    except Exception as e:                                       # noqa: BLE001
        print("[simreal] cleanup problem:", e)
    try:
        gs = ((w.m.status("simreal").get("real") or {}).get("guard") or {})
        if gs.get("running") and gs.get("state") not in (None, "free") and not failed:
            # the guard is not free at the end of a scenario that passed: keep what decides why (a later scenario would fail on it)
            time.sleep(2.0)
            gs = ((w.m.status("simreal").get("real") or {}).get("guard") or {})
            if gs.get("state") not in (None, "free"):
                dump_guard(w, request.node.name, "guard_not_free_at_teardown")
    except Exception as e:                                       # noqa: BLE001
        print("[simreal] guard state check problem:", e)


def dump_guard(w, test_name, why):
    """Round 5 (1.2): when a scenario fails or the guard is not free at its teardown, save the guard process' last output lines
    (GroupProcess.tail: its events incl. cancel / unresolved / core_error) and its last status object (checks, lease.state,
    unresolved.detail with the settle facts) into the evidence folder."""
    try:
        d = EVID / "guard_dumps" / f"{time.strftime('%H%M%S')}_{test_name}_{why}"
        d.mkdir(parents=True, exist_ok=True)
        ap = w.m._agents.get("simreal")
        tail = list(ap.tail) if ap is not None else []
        (d / "guard_tail.txt").write_text("\n".join(tail) + "\n")
        with w.m._lock:
            info = dict(w.m._agent_info.get("simreal") or {})
        st = info.get("status")
        (d / "guard_status.json").write_text(json.dumps({"why": why, "test": test_name, "guard_pid": getattr(ap, "pid", None),
                                                          "guard_alive": bool(ap and ap.alive()), "status": st,
                                                          "manager_real_block": w.m.status("simreal").get("real"),
                                                          "events": list(info.get("events") or [])}, indent=1, default=str))
        print(f"[simreal] guard dump written: {d}")
    except Exception as e:                                       # noqa: BLE001
        print("[simreal] guard dump failed:", e)


class types_ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ------------------------------------------------------------------------------------------------ helpers
def spec(arm="arm_left", end_s=12.0, speed=0.85, path=None):
    ds = path or (DS_LEFT if arm == "arm_left" else DS_RIGHT)
    return {"target": "simreal", "arm": arm, "source": {"type": "dataset", "path": str(ds), "episode": 0, "signal": "state"},
            "slice": {"start_s": 0.0, "end_s": end_s}, "speed": speed}


def ctl_write(w, **o):
    with open(w.ctl, "a") as f:
        f.write(json.dumps(o) + "\n")


def park(w, force=False):
    """Both mock arms back at the zero pose (the previous scenario leaves the arm wherever it stopped); real enable must be off."""
    t, ql, qr = w.lg.data()
    if not force and max(float(np.abs(ql[-1]).max()), float(np.abs(qr[-1]).max())) < 0.01:
        return
    assert not w.m.status("simreal")["real"]["enabled"], "park needs the enable switch off"
    p = w.procs.start([str(FAKES / "goto.py"), "8", *(["--force"] if force else [])])
    try:
        wait_for(lambda: not p.alive(), 60, "goto exit")
    finally:
        w.procs.stop(p)
    time.sleep(1.0)
    t, ql, qr = w.lg.data()
    assert max(float(np.abs(ql[-1]).max()), float(np.abs(qr[-1]).max())) < 0.01, (ql[-1], qr[-1])


def checks_clean(w, timeout=40):
    """Two consecutive fresh guard status polls with every authority check ok (an intruder that left the graph is gone)."""
    def ok():
        r = w.m.status("simreal")["real"]
        return bool(r["checks"]) and all(c["ok"] for c in r["checks"])
    wait_for(ok, timeout, "authority checks ok")
    time.sleep(0.8)
    wait_for(ok, timeout, "authority checks ok (again)")


def reset_world(w):
    w.m.disable_real("test: reset")
    ctl_write(w, hw={"arm_left": "healthy", "arm_right": "healthy"}, validity={"now_bad": False, "bad": None, "delay_s": 0.0, "joint": "arm_left_joint1"},
              cm={"controllers_inactive": False})
    time.sleep(0.4)
    park(w)
    checks_clean(w)


def enable(w, arm="arm_left"):
    def ok():
        try:
            return w.m.enable_real("simreal", arm)
        except M.ManagerRefused as e:
            enable.last = e
            return None
    enable.last = None
    r = wait_for(ok, 30, "enable (last refusal: %s)" % (enable.last,))
    return r


def await_state(m, step, timeout=120):
    return wait_for(lambda: (m.job()["awaiting"] if m.job()["awaiting"] and m.job()["awaiting"]["step"] == step else None), timeout, f"await {step}")


def confirm(m, step, epoch):
    aw = await_state(m, step)
    r = m.confirm(step, aw["nonce"], epoch=epoch)
    assert r["ok"], r
    return aw


def finished(m, timeout=120):
    return wait_for(lambda: m.job() if m.job()["state"] == "finished" else None, timeout, "job finished")


def read_record(run_dir):
    d = Path(run_dir)
    return json.loads((d / "run.json").read_text()), (d / "log.txt").read_text() if (d / "log.txt").exists() else ""


def drive_all(m, epoch, timeout=300):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        j = m.job()
        if j["state"] == "finished":
            return j
        aw = j["awaiting"]
        if aw:
            m.confirm(aw["step"], aw["nonce"], epoch=epoch)
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def start_job(w, sp, arm=None):
    reset_world(w)
    r = enable(w, arm or sp["arm"])
    info = w.m.start(sp, epoch=r["epoch"])
    return r["epoch"], info


def to_replay(w, sp):
    epoch, info = start_job(w, sp)
    confirm(w.m, "confirm", epoch)
    await_state(w.m, "approach")
    confirm(w.m, "approach", epoch)
    await_state(w.m, "replay", 180)
    return epoch, info


def run_replay_phase(w, sp, phase_wait_s=3.0):
    """start -> confirm x3 -> the replay runs for `phase_wait_s`.  Returns (epoch, info)."""
    epoch, info = to_replay(w, sp)
    confirm(w.m, "replay", epoch)
    wait_for(lambda: (w.m.job()["last_progress"] or {}).get("phase") == "replay" and w.m.job()["last_progress"]["t"] > phase_wait_s, 90, "replay running")
    return epoch, info


def settle_after(w):
    """Wait for the job + disable, return the run record."""
    j = finished(w.m)
    wait_for(lambda: not w.m.status("simreal")["real"]["enabled"], 10, "enable off")
    return j


# ------------------------------------------------------------------------------------------------ a. the full replay
def test_a_full_replay_through_enable_start_confirm_x3_completed_with_all_checks_recorded(sim):
    w = sim
    sp = spec()
    plan = w.m.plan(sp)
    assert plan["real"] is True and plan["path_check"]["ok"] is None and plan["path_check"]["required"] is True
    t_wall = time.time()
    epoch, info = start_job(w, sp)
    aw = await_state(w.m, "confirm")
    assert aw["path_check"]["ok"] is True and aw["path_check"]["checked_states"] > 100 and aw["real"] is True
    assert w.m.status("simreal")["real"]["enabled"] is True
    j = drive_all(w.m, epoch)
    assert j["result"]["status"] == "completed", j["result"]
    wait_for(lambda: not w.m.status("simreal")["real"]["enabled"], 10, "enable off after the job")
    rec, log = read_record(info["run_dir"])
    names = {c["name"]: c["ok"] for c in rec["checks"]}
    for must in ("env_ros_domain_id", "env_ros_localhost_only", "target_allows_motion", "target_real_ready", "guard_secret", "hardware_components",
                 "action_server", "joint_states_fresh", "guard_connected", "path_check"):
        assert names.get(must) is True, (must, names)
    assert all(c["class_type"] == "Igus/Rebel" and c["state"] == "active" for c in rec["hardware"]["components"])
    assert rec["path_check"]["joints_sent"] >= 12 and set(rec["path_check"]["other_arm_deg"]) == {f"arm_right_joint{i}" for i in range(1, 7)}
    assert "canary reported invalid" in rec["path_check"]["detail"]
    assert rec["path_check"]["ok"] and set(rec["path_check"]["stages"]) == {"approach", "replay"} and rec["path_check"]["checked_states"] > 200
    assert rec["approach"]["performed"] is True and rec["replay"]["status"] == 4 and rec["replay"]["final_err_deg"] < 0.5
    assert rec["replay"]["goal_uuid"] and rec["replay"]["sent"] is True and [o["label"] for o in rec["lease_outcomes"]] == ["approach", "replay"]
    assert all(o["delivered"] and o["terminal_status"] == 4 for o in rec["lease_outcomes"])
    assert rec["status"] == "completed" and rec["standstill_verified"] is None and rec["worst_plan_dev_deg"] is not None
    assert "hardware feedback check: REQUIRED" in log and "lease gen" in log
    note("a_full_replay_completed", True, run_dir=info["run_dir"], epoch=epoch, checked_states=rec["path_check"]["checked_states"],
         path_check_detail=rec["path_check"]["detail"][:160], worst_plan_dev_deg=round(rec["worst_plan_dev_deg"], 3),
         worst_track_err_deg=rec["replay"]["worst_track_err_deg"], replay_s=round(rec["replay"]["duration_s"], 1))


# ------------------------------------------------------------------------------------------------ b. intruders before the enable
@pytest.mark.parametrize("mode,arm,check", [("pub", "arm_left", "trajectory_publishers"), ("client", "arm_right", "goal_clients"),
                                            ("movejoint", "arm_left", "goal_clients"), ("coordinator", "arm_left", "forbidden_nodes")])
def test_b_intruder_before_the_enable_refuses_it_with_the_named_check(sim, mode, arm, check):
    w = sim
    reset_world(w)
    p = w.procs.start([str(FAKES / "intruder.py"), mode, arm, str(w.tmp / "intruder.ctl")])
    try:
        def refused():
            try:
                w.m.enable_real("simreal", "arm_left")
                w.m.disable_real("test")
                return None
            except M.ManagerRefused as e:
                return e if check in e.reason else None                       # wait until THIS intruder is on the graph
        e = wait_for(refused, 40, f"enable refused for {mode}")
        assert check in e.reason and any(c["name"] == check and not c["ok"] for c in e.detail["checks"]), (e.reason, e.detail)
    finally:
        w.procs.stop(p)
    checks_clean(w)
    note(f"b_enable_refused_{mode}", True, refusal=e.reason[:200])


def test_b_foreign_goal_on_the_other_arm_and_the_other_arm_moving_refuse_the_enable(sim):
    w = sim
    reset_world(w)
    (w.tmp / "goal.ctl").write_text("go")
    p = w.procs.start([str(FAKES / "intruder.py"), "goal", "arm_right", str(w.tmp / "goal.ctl")])
    try:
        def refused():
            try:
                w.m.enable_real("simreal", "arm_left")
                w.m.disable_real("test")
                return None
            except M.ManagerRefused as e:
                return e if "foreign_goals" in e.reason else None
        e = wait_for(refused, 40, "enable refused for a foreign goal")
        names = {c["name"] for c in e.detail["checks"] if not c["ok"]}
        assert "foreign_goals" in names
        time.sleep(1.0)
        left_moving = w.m.status("simreal")["real"]["checks"]
        other = [c for c in left_moving if c["name"] == "other_arm_still"]
        note("b_enable_refused_foreign_goal_other_arm_moving", True, refusal=e.reason[:240], failed_checks=sorted(names), other_arm_still=other)
    finally:
        w.procs.stop(p)
        w.m.stop()                                                           # cancel-all on the mock agent: the foreign goal ends
        reset_world(w)


def test_b_foreign_motion_the_status_topic_cannot_show_is_caught_by_the_controller_holding_check_e3(sim):
    """Synchronize on exited publisher, graph removal and live moving controller evidence before asserting the named refusal.
    A long test-only trajectory leaves enough time for discovery on this host; reset_world overrides it in finally.
    """
    w = sim
    reset_world(w)
    (w.tmp / "tm.ctl").write_text("go")
    p = w.procs.start([str(FAKES / "intruder.py"), "topicmove", "arm_right", str(w.tmp / "tm.ctl"), "120"])
    try:
        # the intruder re-publishes (bounded) until ITS OWN joint-state subscription shows joint1 moving, then prints the marker and exits;
        # "topicmove FAILED" = the controller never moved although the message was sent repeatedly (reported as such, not as a product result)
        wait_for(lambda: any("topicmove published" in l or "topicmove FAILED" in l for l in p.tail), 90, "trajectory published")
        assert any("topicmove published" in l for l in p.tail), "the intruder's trajectory never took effect in the controller: " + " | ".join(list(p.tail)[-5:])
        wait_for(lambda: p.returncode is not None, 20, "one-shot publisher exited")
        assert p.returncode == 0, p.returncode
        def evidence_ready():
            checks = w.m.status("simreal")["real"]["checks"]
            by_name = {c["name"]: c for c in checks}
            return (by_name.get("trajectory_publishers", {}).get("ok") is True
                    and by_name.get("controller_holding:arm_right", {}).get("ok") is False)
        wait_for(evidence_ready, 40, "publisher gone and controller reference moving")
        nm = {c["name"]: c for c in w.m.status("simreal")["real"]["checks"]}
        assert nm.get("foreign_goals", {}).get("ok") is True and nm.get("goal_clients", {}).get("ok") is True, nm    # no action goal / client exists
        measured_motion = wait_for(lambda: w.lg.moved("arm_right", time.time() - 3.0, time.time()) > 0.002,
                                   40, "independent logger confirms foreign motion")
        assert measured_motion
        with pytest.raises(M.ManagerRefused) as exc:
            w.m.enable_real("simreal", "arm_left")
        bad = [c["name"] for c in exc.value.detail["checks"] if not c["ok"]]
        assert "controller_holding:arm_right" in bad
        assert "trajectory_publishers" not in bad
        note("b_foreign_topic_motion_refused", True, failed_checks=bad, refusal=exc.value.reason[:300])
    finally:
        w.procs.stop(p)
        # Even near zero the long topic trajectory remains active: override it before cleanup.
        w.m.disable_real("test: topic motion cleanup")
        park(w, force=True)
        reset_world(w)


@pytest.mark.parametrize("mode,arm", [("client", "arm_right"), ("coordinator", "arm_left")])
def test_c_intruder_during_the_replay_cancels_the_goal_with_a_verified_standstill_and_switches_the_enable_off(sim, mode, arm):
    w = sim
    epoch, info = run_replay_phase(w, spec(end_s=20.0))
    t0 = time.time()
    p = w.procs.start([str(FAKES / "intruder.py"), mode, arm, str(w.tmp / "none.ctl")])
    try:
        j = settle_after(w)
    finally:
        w.procs.stop(p)
    t_end = time.time()
    rec, log = read_record(info["run_dir"])
    r = j["result"]
    # whichever detector wins (the guard's revocation, or the engine's own stale-state watchdog under load): never completed, failed, the goal
    # cancelled with a decoded result, standstill verified; the path that fired is recorded
    detector = "guard_revocation" if "guard revoked" in r["reason"] else "engine_stale_state" if "stale" in r["reason"] else "other"
    assert r["status"] == "failed" and detector != "other" and r["standstill_verified"] is True, r
    assert rec["replay"]["status"] == 5 and rec["replay"]["cancel_confirmed"] is True and rec["cancel_confirmed"] is True
    assert w.m.status("simreal")["real"]["enabled"] is False
    settle, drift, travel = w.lg.settle("arm_left", t0)
    note(f"c_intruder_{mode}_during_replay", True, detector=detector, status=r["status"], reason=r["reason"][:200], intruder_start_to_job_end_s=round(t_end - t0, 2),
         time_to_standstill_s=r["time_to_standstill_s"], travel_after_stop_deg=r["travel_after_stop_deg"], logger_drift_rad=round(drift, 5),
         guard_events=[e["event"] for e in (rec.get("guard_report") or {}).get("events", [])] if rec.get("guard_report") else None)


# ------------------------------------------------------------------------------------------------ d. collisions and limits
def test_d_collision_on_the_approach_is_refused_with_nothing_sent(sim):
    w = sim
    reset_world(w)
    ctl_write(w, validity={"bad": [30.0, 35.0], "joint": "arm_left_joint3"})           # the approach sweeps joint3 0 -> 60 deg
    time.sleep(0.5)
    t0 = time.time()
    epoch, info = None, None
    r = enable(w)
    info = w.m.start(spec(), epoch=r["epoch"])
    j = finished(w.m, 120)
    wait_for(lambda: not w.m.status("simreal")["real"]["enabled"], 10, "enable off")
    rec, log = read_record(info["run_dir"])
    assert j["result"]["status"] == "refused" and "collision" in j["result"]["reason"] and "arm_left_link4 <-> carton" in j["result"]["reason"], j["result"]
    assert rec["path_check"]["ok"] is False and "approach" in rec["path_check"]["detail"] and rec["approach"] == {} and rec["replay"] == {}
    assert not any(row.split(",")[1] in ("approach", "replay") for row in (Path(info["run_dir"]) / "joints.csv").read_text().splitlines()[1:])
    assert w.lg.moved("arm_left", t0, time.time()) < 1e-3 and not rec.get("lease_outcomes")        # nothing moved, no lease was ever requested
    note("d_collision_on_the_approach", True, reason=j["result"]["reason"][:260], states_seen="refused before the first confirmation")
    reset_world(w)


def test_d_collision_on_the_replay_path_is_refused_before_the_approach(sim):
    w = sim
    reset_world(w)
    plan = w.m.plan(spec())
    q = np.asarray(plan["preview"]["q"])                                              # replay path, rad
    dev = np.degrees(np.abs(q - q[0]).max(0))
    jn = int(np.argmax(dev))                                                           # the joint that moves most during the replay
    vals = np.degrees(q[:, jn])
    band = [float(vals.min() + 0.6 * (vals.max() - vals.min())), float(vals.max() + 1.0)]
    app_vals = np.degrees(np.linspace(0, q[0][jn], 50))
    assert not ((app_vals >= band[0]) & (app_vals <= band[1])).any(), "test setup: the band must not be on the approach path"
    ctl_write(w, validity={"bad": band, "joint": f"arm_left_joint{jn + 1}"})
    time.sleep(0.5)
    t0 = time.time()
    r = enable(w)
    info = w.m.start(spec(), epoch=r["epoch"])
    j = finished(w.m, 120)
    rec, log = read_record(info["run_dir"])
    assert j["result"]["status"] == "refused" and "collision at t=" in j["result"]["reason"] and "replay" in j["result"]["reason"], j["result"]
    assert rec["approach"] == {} and rec["replay"] == {} and rec["path_check"]["stages"].get("approach", {}).get("ok") is True   # approach was fine, replay refused
    assert w.lg.moved("arm_left", t0, time.time()) < 1e-3
    note("d_collision_on_the_replay_path_refused_before_the_approach", True, joint=jn + 1, band_deg=[round(b, 1) for b in band], reason=j["result"]["reason"][:260])
    reset_world(w)
    wait_for(lambda: not w.m.status("simreal")["real"]["enabled"], 10, "enable off")


def test_d_service_missing_or_the_current_state_in_collision_is_refused(sim):
    w = sim
    reset_world(w)
    ctl_write(w, validity={"now_bad": True})
    time.sleep(0.3)
    r = enable(w)
    info = w.m.start(spec(), epoch=r["epoch"])
    j = finished(w.m, 120)
    assert j["result"]["status"] == "refused" and "in collision NOW" in j["result"]["reason"], j["result"]
    note("d_current_state_in_collision_refused", True, reason=j["result"]["reason"][:200])
    reset_world(w)


# ------------------------------------------------------------------------------------------------ f. software stop
@pytest.mark.parametrize("where", ["approach", "replay"])
def test_f_software_stop_during_the_approach_and_during_the_replay_gives_stopped_with_standstill_fields(sim, where):
    w = sim
    sp = spec(end_s=15.0)
    if where == "approach":
        epoch, info = start_job(w, sp)
        confirm(w.m, "confirm", epoch)
        confirm(w.m, "approach", epoch)
        wait_for(lambda: (w.m.job()["last_progress"] or {}).get("phase") == "approach" and w.m.job()["last_progress"]["t"] > 3.0, 90, "approach running")
    else:
        epoch, info = run_replay_phase(w, sp, 4.0)
    t_stop = time.time()
    r = w.m.stop()
    call_s = time.time() - t_stop
    assert call_s < 0.3 and r["job_signalled"] and r["real_targets"] == ["simreal"]
    j = settle_after(w)
    res = j["result"]
    time.sleep(1.0)
    rec, log = read_record(info["run_dir"])
    settle, drift, travel = w.lg.settle("arm_left", t_stop)
    assert res["status"] == "stopped" and res["standstill_verified"] is True and res["cancel_confirmed"] is True, res
    assert rec["status"] == "stopped" and rec["standstill_verified"] is True and rec["travel_after_stop_deg"] is not None
    assert rec[where]["status"] == 5 and drift < 0.003
    # the guard reconciled: nothing unresolved, lease free
    wait_for(lambda: w.m.status("simreal")["real"]["guard"]["state"] == "free", 20, "guard free")
    s = {"scenario": f"software stop during the {where}", "stop_call_s": round(call_s, 4), "stop_to_job_finished_s": round(j["finished"] - t_stop, 2),
         "time_to_standstill_s": res["time_to_standstill_s"], "travel_after_stop_deg": res["travel_after_stop_deg"],
         "max_excursion_deg": res["max_excursion_deg"], "logger_velocity_zero_after_s": round(settle, 2), "logger_travel_after_stop_deg": round(float(np.degrees(travel)), 3),
         "reason": res["reason"]}
    STOPS.append(s)
    note(f"f_software_stop_during_{where}", True, **{k: v for k, v in s.items() if k != "scenario"})


# ------------------------------------------------------------------------------------------------ g. killed processes
@pytest.mark.parametrize("where", ["approach", "replay"])
def test_g_job_killed_by_its_pid_the_guard_cancels_by_uuid_verifies_standstill_and_the_manager_records_it(sim, where):
    w = sim
    sp = spec(end_s=15.0)
    if where == "approach":
        epoch, info = start_job(w, sp)
        confirm(w.m, "confirm", epoch)
        confirm(w.m, "approach", epoch)
        wait_for(lambda: (w.m.job()["last_progress"] or {}).get("phase") == "approach" and w.m.job()["last_progress"]["t"] > 3.0, 90, "approach running")
    else:
        epoch, info = run_replay_phase(w, sp, 4.0)
    pid = w.m._job.proc.pid
    t_kill = time.time()
    os.kill(pid, signal.SIGKILL)                                                      # the job's own recorded pid (group leader)
    j = wait_for(lambda: w.m.job() if w.m.job()["state"] == "finished" else None, 60, "job finished after SIGKILL")
    wait_for(lambda: w.m.status("simreal")["real"]["guard"]["state"] == "free", 30, "guard free")
    res = j["result"]
    time.sleep(1.0)
    settle, drift, travel = w.lg.settle("arm_left", t_kill)
    assert res["status"] == "stopped" and "the guard cancelled the goal" in res["reason"] and res["standstill_verified"] is True, res
    rep = res["guard_report"]
    assert any(e["event"] == "revoked" and e["terminal_seen"] and e["standstill_verified"] for e in rep["events"]), rep
    rec, _ = read_record(info["run_dir"])
    assert rec.get("guard_report") and rec["status"] == "stopped" and drift < 0.003
    assert w.m.status("simreal")["real"]["enabled"] is False
    s = {"scenario": f"job SIGKILL during the {where}", "kill_to_manager_result_s": round(j["finished"] - t_kill, 2),
         "time_to_standstill_s": res["time_to_standstill_s"], "travel_after_stop_deg": res["travel_after_stop_deg"],
         "logger_velocity_zero_after_s": round(settle, 2), "logger_travel_after_kill_deg": round(float(np.degrees(travel)), 3), "reason": res["reason"]}
    STOPS.append(s)
    note(f"g_job_killed_during_{where}", True, **{k: v for k, v in s.items() if k != "scenario"})


def test_g_guard_killed_during_the_replay_the_job_cancels_and_reports(sim):
    w = sim
    epoch, info = run_replay_phase(w, spec(end_s=20.0), 3.0)
    gpid = w.m._agents["simreal"].pid
    t_kill = time.time()
    os.kill(gpid, signal.SIGKILL)                                                     # the guard's own recorded pid
    j = finished(w.m, 90)
    res = j["result"]
    rec, log = read_record(info["run_dir"])
    time.sleep(1.0)
    settle, drift, travel = w.lg.settle("arm_left", t_kill)
    assert res["status"] in ("failed", "stopped") and "guard" in res["reason"] and res["standstill_verified"] is True, res
    assert rec["replay"]["status"] == 5 and rec["replay"]["cancel_confirmed"] is True and drift < 0.003
    assert w.m.status("simreal")["real"]["enabled"] is False
    s = {"scenario": "guard SIGKILL during the replay", "kill_to_job_finished_s": round(j["finished"] - t_kill, 2),
         "time_to_standstill_s": res["time_to_standstill_s"], "travel_after_stop_deg": res["travel_after_stop_deg"],
         "logger_velocity_zero_after_s": round(settle, 2), "reason": res["reason"]}
    STOPS.append(s)
    note("g_guard_killed_during_replay", True, status=res["status"], **{k: v for k, v in s.items() if k != "scenario"})
    # the manager restarts the guard lazily (5 s cooldown) so later scenarios work again
    w.m._agent_last_start["simreal"] = -1e9
    wait_for(lambda: w.m.status("simreal")["real"]["guard"]["running"] and w.m.status("simreal")["real"]["guard"]["healthy"]
             and all(c["ok"] for c in w.m.status("simreal")["real"]["checks"]), 90, "guard restarted")


# ------------------------------------------------------------------------------------------------ h. the topic hijack
@pytest.mark.parametrize("mode", ["hijack1", "hijack2"])
def test_h_topic_hijack_during_the_replay_is_failed_never_completed(sim, mode):
    w = sim
    (w.tmp / "hj.ctl").write_text("")
    epoch, info = run_replay_phase(w, spec(end_s=20.0), 3.0)
    (w.tmp / "hj.ctl").write_text("go")
    p = w.procs.start([str(FAKES / "intruder.py"), mode, "arm_left", str(w.tmp / "hj.ctl")])
    t0 = time.time()
    try:
        j = settle_after(w)
    finally:
        w.procs.stop(p)
    res = j["result"]
    rec, log = read_record(info["run_dir"])
    time.sleep(1.0)
    drift = w.lg.moved("arm_left", time.time() - 1.0, time.time())
    reason = res["reason"]
    path = ("engine_cancel_not_confirmed" if "already ended" in reason or "NOT confirmed" in reason else
            "engine_anomaly" if "NOT a success" in reason else "guard_revocation" if "guard revoked" in reason else "other")
    assert res["status"] == "failed" and res["status"] != "completed" and rec["status"] == "failed", res         # never completed
    assert w.m.status("simreal")["real"]["enabled"] is False                                                     # enable off
    if path == "guard_revocation":
        assert res["standstill_verified"] is True and rec["replay"]["status"] in (4, 5, 6)
    elif path == "engine_anomaly":
        assert rec["replay"]["status"] == 4 and drift < 0.003                                                    # the arm stands still
    else:                                                                                                       # E7: cancel answered, result missing
        assert res["standstill_verified"] is True and rec["replay"].get("cancel_confirmed") is False and drift < 0.003
    note(f"h_{mode}", True, status=res["status"], path=path, reason=reason[:240], replay_goal_status=rec["replay"].get("status"),
         worst_plan_dev_deg=rec.get("worst_plan_dev_deg"), standstill_verified=res.get("standstill_verified"), arm_drift_rad=round(drift, 5))


# ------------------------------------------------------------------------------------------------ i. server gone (stdin EOF)
def test_i_server_stdin_eof_for_job_and_guard_during_a_goal_cancels_it(sim):
    w = sim
    epoch, info = run_replay_phase(w, spec(end_s=20.0), 3.0)
    job_proc, guard_proc = w.m._job.proc, w.m._agents["simreal"]
    t0 = time.time()
    job_proc.close_stdin()
    guard_proc.close_stdin()
    wait_for(lambda: not job_proc.alive(), 60, "job exit")
    wait_for(lambda: not guard_proc.alive(), 60, "guard exit after reconciling")
    t_exit = time.time()
    time.sleep(1.0)
    rec, log = read_record(info["run_dir"])
    settle, drift, travel = w.lg.settle("arm_left", t0)
    assert rec["status"] == "stopped" and rec["replay"]["status"] == 5 and rec["standstill_verified"] is True and drift < 0.003, rec
    s = {"scenario": "stdin EOF for job and guard", "eof_to_both_exited_s": round(t_exit - t0, 2), "time_to_standstill_s": rec["time_to_standstill_s"],
         "travel_after_stop_deg": rec["travel_after_stop_deg"], "logger_velocity_zero_after_s": round(settle, 2)}
    STOPS.append(s)
    note("i_stdin_eof_job_and_guard", True, **{k: v for k, v in s.items() if k != "scenario"}, job_status=rec["status"])
    # the manager notices both are gone; a fresh guard is started on demand
    wait_for(lambda: w.m.job()["state"] == "finished", 30, "manager sees the job end")
    w.m._agent_last_start["simreal"] = -1e9
    wait_for(lambda: w.m.status("simreal")["real"]["guard"]["running"] and w.m.status("simreal")["real"]["guard"]["healthy"]
             and all(c["ok"] for c in w.m.status("simreal")["real"]["checks"]), 90, "guard restarted")


# ------------------------------------------------------------------------------------------------ j. frozen robot data
def test_j_frozen_hardware_state_with_live_joint_states_is_not_a_verified_standstill_and_failed(sim):
    w = sim
    epoch, info = run_replay_phase(w, spec(end_s=20.0), 3.0)
    ctl_write(w, hw={"arm_left": "frozen"})                                           # fresh /joint_states, status_sequence stands
    j = settle_after(w)
    res = j["result"]
    rec, log = read_record(info["run_dir"])
    assert res["status"] == "failed" and res["standstill_verified"] is False and "E-STOP" in res["reason"], res
    assert "not proven live" in (rec["replay"].get("standstill_detail") or "") or "frozen" in (rec["replay"].get("standstill_detail") or ""), rec["replay"]
    note("j_frozen_hardware_state_not_verified", True, status=res["status"], reason=res["reason"][:240], standstill_detail=rec["replay"].get("standstill_detail", "")[:200])
    reset_world(w)


# ------------------------------------------------------------------------------------------------ k. take-over, late confirm
def test_k_takeover_during_an_await_aborts_with_nothing_sent_and_during_motion_stops(sim):
    w = sim
    t0 = time.time()
    epoch, info = start_job(w, spec(end_s=12.0))
    confirm(w.m, "confirm", epoch)
    aw = await_state(w.m, "approach")
    out = w.m.control_changed("another page took over")
    assert out["action"] == "stopped"
    j = settle_after(w)
    rec, log = read_record(info["run_dir"])
    assert j["result"]["status"] == "stopped" and rec["approach"] == {} and rec["replay"] == {} and w.lg.moved("arm_left", t0, time.time()) < 1e-3
    assert not rec.get("lease_outcomes")                                                  # no lease was ever requested: nothing sent
    late = w.m.confirm("approach", aw["nonce"], epoch=epoch)                              # a late confirm with the old nonce / epoch
    assert late["ok"] is False
    note("k_takeover_during_await_nothing_sent", True, status=j["result"]["status"], reason=j["result"]["reason"], late_confirm=late["reason"])
    epoch, info = run_replay_phase(w, spec(end_s=20.0), 3.0)
    t1 = time.time()
    out = w.m.control_changed("controlling page silent")
    j = settle_after(w)
    assert out["action"] == "stopped" and j["result"]["status"] == "stopped" and j["result"]["standstill_verified"] is True
    r2 = enable(w)                                                                                   # retries: the ended job's node may linger on the graph
    assert w.m.confirm("replay", "x", epoch=epoch)["ok"] is False and r2["epoch"] > epoch                       # old epoch is dead
    w.m.disable_real("test")
    note("k_takeover_during_motion_stops", True, status=j["result"]["status"], time_to_standstill_s=j["result"]["time_to_standstill_s"],
         travel_after_stop_deg=j["result"]["travel_after_stop_deg"])


# ------------------------------------------------------------------------------------------------ l. the committed real target
def test_l_committed_real_target_plan_only_works_enable_refused_and_no_process_on_domain_11(sim):
    w = sim
    committed = M.RobotManager(T.DEFAULT_CONFIG, EVID / "runs_real_committed")
    try:
        plan = committed.plan({**spec(), "target": "real"})
        assert plan["real"] is True and plan["motion_allowed"] is False and plan["path_check"]["ok"] is None
        with pytest.raises(M.ManagerRefused, match="does not allow motion"):
            committed.enable_real("real", "arm_left")
        with pytest.raises(M.ManagerRefused):
            committed.start({**spec(), "target": "real"}, epoch=1)
        assert not committed._agents and committed._job is None
        st = committed.status("real")
        assert st["available"] is False and st["real"]["guard"]["running"] is False
    finally:
        committed.shutdown(job_grace=1.0)
    doms = {}
    out = subprocess.run(["ps", "-eo", "pid"], capture_output=True, text=True).stdout.split()[1:]
    for pid in out:
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if any(e.startswith("VLA_HUB_GUARD_SECRET=") or e == "PYTHONPATH=" + str(Path(__file__).resolve().parents[2]) for e in env):
            doms[pid] = next((e for e in env if e.startswith("ROS_DOMAIN_ID=")), "ROS_DOMAIN_ID=(unset)")
    assert all(v in ("ROS_DOMAIN_ID=143", "ROS_DOMAIN_ID=(unset)") for v in doms.values()), doms
    note("l_committed_real_target", True, plan_only_ok=True, enable_refused=True, no_agent_started=True, hub_processes_domains=sorted(set(doms.values())))


# ------------------------------------------------------------------------------------------------ m. approach longer than the limit (last: needs its own manager)
def test_m_approach_longer_than_the_limit_is_refused(sim):
    w = sim
    reset_world(w)                                                                     # park both arms at zero: the start pose is 60 deg away
    ap = w.m._agents.pop("simreal")                                                   # release the arm locks: the old guard quits first
    w.m.disable_real("test: second manager")
    ap.send({"cmd": "quit"})
    wait_for(lambda: not ap.alive(), 40, "first guard exit")
    tmp2 = Path(tempfile.mkdtemp(prefix="simreal_cfg2", dir="/tmp"))
    cfg = sim_config(tmp2, {**EXTRA, "limits": {"approach_max_deg": 30.0, "enable_ttl_s": 900.0}})
    m2 = M.RobotManager(cfg, EVID / "runs_tight")
    try:
        wait_for(lambda: (m2.status("simreal").get("real") or {}).get("guard", {}).get("healthy") and all(c["ok"] for c in m2.status("simreal")["real"]["checks"]), 90, "guard 2")
        t0 = time.time()

        def en2():                                                    # a fresh guard needs 0.5 s of joint history before the other arm "stands still"
            try:
                return m2.enable_real("simreal", "arm_left")
            except M.ManagerRefused:
                return None
        r = wait_for(en2, 30, "enable on the second guard")
        m2.start(spec(), epoch=r["epoch"])
        j = wait_for(lambda: m2.job() if m2.job()["state"] == "finished" else None, 120, "refusal")
        assert j["result"]["status"] == "refused" and "limit 30 deg" in j["result"]["reason"], j["result"]
        assert w.lg.moved("arm_left", t0, time.time()) < 1e-3
        note("m_approach_longer_than_limit_refused", True, reason=j["result"]["reason"][:240])
    finally:
        m2.shutdown(job_grace=2.0)
    w.m._agent_last_start["simreal"] = -1e9
