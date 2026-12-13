"""The path check against a REAL move_group (plan-only) next to the dual-table MOCK stack on domain 143 (no fakes, no guard).

Skipped unless VLA_HUB_MOCK_E2E=1.  Starts (own sessions, recorded process groups, stopped by group only) the mock stack
(`dual_table.launch.py hardware_protocol:=mock_hardware`) and `move_group.launch.py hardware_protocol:=mock_hardware use_gui:=false
allow_trajectory_execution:=false`; refuses to run when domain 143 has foreign nodes.  Evidence: VLA_HUB_E2E_EVIDENCE/movegroup/.

    ROS_DOMAIN_ID=143 ROS_LOCALHOST_ONLY=1 VLA_HUB_MOCK_E2E=1 nice -n 19 python3 -m pytest -p no:anyio -p no:cacheprovider \\
        test/robot/test_movegroup_e2e.py -v -s
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from vla_hub.robot import pathcheck as P
from vla_hub.robot import targets as T
from vla_hub.robot.proc import GroupProcess

import replay_episode as R
from lerobot_to_plan import DEFAULT_URDF, urdf_limits

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the move_group e2e")

REPO = Path(__file__).resolve().parents[4]
EVID = Path(os.environ.get("VLA_HUB_E2E_EVIDENCE", REPO / "scan_results" / "vla_hub_phase4_20261111")) / "movegroup"
ENV = {**os.environ, "ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1"}
ARMS = {"arm_left": [f"arm_left_joint{i}" for i in range(1, 7)], "arm_right": [f"arm_right_joint{i}" for i in range(1, 7)]}
ALL = ARMS["arm_left"] + ARMS["arm_right"]
NOTES = {}


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture(scope="module")
def mg():
    if shutil.which("ros2") is None:
        pytest.skip("ROS not sourced")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fakes"))
    import domain_rules
    domain_rules.require_test_domain()      # G8: the pytest process itself must carry an explicit allowed test domain + localhost-only
    EVID.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], env=ENV, capture_output=True, text=True, timeout=60)
    if [n for n in r.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")]:
        pytest.skip(f"domain 143 not free: {r.stdout.split()}")
    os.environ.update(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="1")
    mock = T.load_targets(T.DEFAULT_CONFIG)["mock"]
    procs = []
    stack = GroupProcess(["nice", "-n", "19", *mock.stack_launch], ENV, cwd=str(REPO), log_path=str(EVID / "stack.log"))
    stack.start()
    procs.append(stack)
    moveg = GroupProcess(["nice", "-n", "19", "ros2", "launch", "rebel_dual_table_moveit_config", "move_group.launch.py",
                          "hardware_protocol:=mock_hardware", "use_gui:=false", "allow_trajectory_execution:=false"], ENV, cwd=str(REPO),
                         log_path=str(EVID / "move_group.log"))
    moveg.start()
    procs.append(moveg)
    (EVID / "pgids.txt").write_text(f"stack {stack.pgid}\nmove_group {moveg.pgid}\n")
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    rclpy.init()
    node = rclpy.create_node("vla_hub_movegroup_e2e")
    ex = SingleThreadedExecutor()
    ex.add_node(node)

    def spin(dt):
        ex.spin_once(timeout_sec=dt)
    src = P.StateSource(node, "/joint_states", spin)
    cli = P.MoveItClient(node, "/check_state_validity", spin)
    t0 = time.monotonic()
    wait_for(lambda: (spin(0.05), cli.cli.service_is_ready() and all(n in src.rx for n in ALL))[1], 240, "move_group + joint states")
    NOTES["move_group_ready_s"] = round(time.monotonic() - t0, 1)
    yield type("MG", (), {"node": node, "spin": spin, "src": src, "cli": cli})
    node.destroy_node()
    rclpy.shutdown()
    for p in reversed(procs):
        p.shutdown(int_grace=15.0, term_grace=5.0)
    (EVID / "NOTES.json").write_text(json.dumps(NOTES, indent=1))


def validity(mg, arm, q):
    names, base = mg.src.snapshot(ALL)
    vals = dict(zip(names, base))
    for n, v in zip(ARMS[arm], q):
        vals[n] = float(v)
    fut = mg.cli.begin(names, [vals[n] for n in names], arm)
    wait_for(lambda: (mg.spin(0.01), fut.done())[1], 20, "validity answer")
    return mg.cli.result(fut)


def committed_canary():
    return T.load_targets(T.DEFAULT_CONFIG)["real"].collision_check["canary"]


def test_canary_per_arm_is_inside_the_limits_and_collides(mg):
    lim = urdf_limits(Path(DEFAULT_URDF))
    for arm, q in committed_canary().items():
        q = np.asarray(q)
        assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1]), (arm, "outside the joint limits")
        valid, contacts = validity(mg, arm, q)
        assert valid is False and contacts, (arm, "the committed canary does not collide in the real scene")
        NOTES[f"canary_{arm}"] = {"q_deg": [round(math.degrees(x), 1) for x in q], "contacts": contacts[:4]}
        print(f"[movegroup] canary {arm}: invalid, contacts {contacts[:4]}")


def run(mg, arm, tt, pos, vel, needed=ALL, src=None, canary=True, step=0.5):
    return P.run_path_check("replay", tt, pos, vel, step_deg=step, group=arm, arm_names=ARMS[arm], source=src or mg.src, client=mg.cli,
                            spin=mg.spin, needed=needed, canary=committed_canary()[arm] if canary else None)


def live(mg, arm):
    names, base = mg.src.snapshot(ALL)
    return np.array([base[names.index(n)] for n in ARMS[arm]])


def test_a_clearly_free_path_is_valid_with_the_canary_trusted(mg):
    q0 = live(mg, "arm_left")
    q1 = q0 + np.radians([20, 0, 0, 0, 0, 0])
    tt, pos, vel, _ = R.approach_points(q0, q1, 0.1)
    t0 = time.monotonic()
    r = run(mg, "arm_left", tt, pos, vel)
    assert r["ok"] and "canary reported invalid" in r["detail"] and r["joints_sent"] >= 12
    NOTES["free_path"] = {"states": r["checked_states"], "seconds": round(time.monotonic() - t0, 2)}


def find_cross_collision(mg):
    """A left-arm state that collides with the RIGHT arm's current pose (contact bodies of both arms, no table)."""
    lim = urdf_limits(Path(DEFAULT_URDF))
    lo, hi = lim[:, 0] + math.radians(5), lim[:, 1] - math.radians(5)
    for j1 in np.linspace(lo[0], hi[0], 13):
        for j2 in np.linspace(lo[1], hi[1], 7):
            for j3 in np.linspace(lo[2], hi[2], 5):
                q = np.array([j1, j2, j3, 0, 0, 0.0])
                valid, contacts = validity(mg, "arm_left", q)
                if not valid and any(("arm_right" in a or "arm_right" in b) for a, b in contacts):
                    return q, contacts
    return None, None


def test_a_path_into_the_other_arms_current_pose_is_refused_with_the_contact_bodies(mg):
    q, contacts = find_cross_collision(mg)
    if q is None:
        pytest.skip("no left-arm state colliding with the right arm was found in the grid (reported, not forced)")
    q0 = live(mg, "arm_left")
    tt, pos, vel, _ = R.approach_points(q0, q, 0.2)
    with pytest.raises(P.PathCheckError) as e:
        run(mg, "arm_left", tt, pos, vel)
    assert "collision at t=" in str(e.value) and "arm_right" in str(e.value)               # a contact body of the OTHER arm is named
    NOTES["cross_collision"] = {"q_deg": [round(math.degrees(x), 1) for x in q], "refusal": str(e.value)[:300]}
    print("[movegroup] refusal:", str(e.value)[:300])


class LeftOnly(P.StateSource):
    def __init__(self, real):
        self.pos = {n: v for n, v in real.pos.items() if n in ARMS["arm_left"]}
        self.rx = {n: v for n, v in real.rx.items() if n in ARMS["arm_left"]}
        self.spin = real.spin


def test_other_arm_joints_missing_is_refused(mg):
    q0 = live(mg, "arm_left")
    tt, pos, vel, _ = R.approach_points(q0, q0 + np.radians([10, 0, 0, 0, 0, 0]), 0.1)
    src = LeftOnly(mg.src)
    src.last_old = []
    with pytest.raises(P.PathCheckError) as e:
        run(mg, "arm_left", tt, pos, vel, src=src)
    assert "missing" in str(e.value) and "arm_right_joint1" in str(e.value)


def test_how_long_a_60_s_replay_path_takes_to_check(mg):
    q0 = live(mg, "arm_left")
    t = np.linspace(0, 60.0, 121)
    s = (1 - np.cos(np.pi * t / 60.0)) / 2
    amp = np.radians([100, 40, 60, 120, 40, 150])   # ~150 deg of the largest joint: a long real replay (the dataset replays are ~300 states per 15 s)
    pos = q0 + np.outer(s, amp)
    vel = np.gradient(pos, t, axis=0)
    t0 = time.monotonic()
    r = run(mg, "arm_left", t, pos, vel)
    dt = time.monotonic() - t0
    NOTES["check_60s_path"] = {"states": r["checked_states"], "seconds": round(dt, 1), "states_per_s": round(r["checked_states"] / dt, 1)}
    print(f"[movegroup] 60 s path: {r['checked_states']} states in {dt:.1f} s")
    assert r["ok"] and dt < P.CHECK_TIMEOUT_S
