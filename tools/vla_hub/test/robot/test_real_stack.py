"""The "Start the real robot driver" button (vla_hub/robot/real_stack.py, robot_api actions start_real_stack / stop_real_stack).

Nothing here starts the real driver: the runner is a fake that records argv, /proc is a temporary directory, the unit is a fake name."""
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from vla_hub import robot_api as RA
from vla_hub.robot import real_stack as RS
from vla_hub.robot import script_run as SR
from vla_hub.robot import targets as T

REAL_ARGV = ["ros2", "launch", "rebel_dual_table_description", "dual_table.launch.py", "hardware_protocol:=rebel"]


def real_target():
    return T.load_targets(T.DEFAULT_CONFIG)["real"]


class Sys:
    """Fake systemctl / systemd-run / journalctl."""

    def __init__(self):
        self.calls = []
        self.active = "inactive"
        self.env = ""
        self.since = "Wed 2026-11-18 10:00:00 CST"
        self.journal = ["line one", "line two"]
        self.fail_start = False
        self.fail_stop = False

    def __call__(self, argv, timeout=10.0):
        self.calls.append(list(argv))
        if argv[0] == "systemd-run":
            if self.fail_start:
                return 1, "", "Failed to start transient service unit"
            self.active = "active"
            self.env = next(a for a in argv if a.startswith("--setenv=ROS_DOMAIN_ID=")).split("=", 2)[2]
            self.env = " ".join(a.split("=", 1)[1] for a in argv if a.startswith("--setenv="))
            return 0, "", ""
        if argv[:3] == ["systemctl", "--user", "show"]:
            return 0, f"ActiveState={self.active}\nSubState=x\nMainPID=0\nActiveEnterTimestamp={self.since}\nEnvironment={self.env}\nLoadState=loaded\n", ""
        if argv[:3] == ["systemctl", "--user", "stop"]:
            if self.fail_stop:
                return 1, "", "denied"
            self.active = "inactive"
            return 0, "", ""
        if argv[0] == "journalctl":
            return 0, "\n".join(self.journal) + "\n", ""
        raise AssertionError(argv)


def add_node(root, pid, domain, local="1", mock=False, unit=False, params_dir=None):
    d = Path(root) / str(pid)
    d.mkdir(parents=True)
    pf = Path(params_dir or root) / f"params_{pid}.yaml"
    pf.write_text("robot_description: '<plugin>" + ("mock_components/GenericSystem" if mock else "Igus/Rebel") + "</plugin>'")
    (d / "cmdline").write_bytes(f"/opt/ros/humble/lib/controller_manager/ros2_control_node\0--ros-args\0--params-file\0{pf}\0".encode())
    (d / "environ").write_bytes(f"ROS_DOMAIN_ID={domain}\0ROS_LOCALHOST_ONLY={local}\0".encode())
    (d / "cgroup").write_text("0::/user.slice/app.slice/" + (RS.UNIT + ".service" if unit else "other.scope") + "\n")


@pytest.fixture
def env(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (tmp_path / "params").mkdir()
    sysm = Sys()
    mem = {"ros": None, "saved": []}
    rs = RS.RealStack(real_target(), wrapper="/repo/tools/vla_hub/run_real_stack.sh", repo_root="/repo", runner=sysm, proc_root=str(proc),
                      recall=lambda: mem["ros"], remember=lambda d, l: mem["saved"].append((d, l)), uid=os.getuid(), clock=lambda: 1e9 + len(sysm.calls) * 100)
    return type("E", (), {"rs": rs, "sys": sysm, "proc": proc, "mem": mem, "params": tmp_path / "params"})


# ------------------------------------------------------------------------------------------------------------------ config
def test_shipped_real_target_has_the_exact_argv_and_motion_stays_off():
    r = real_target()
    assert list(r.stack_launch) == REAL_ARGV and r.allow_motion is False and r.can_start_real_stack() and not r.can_start_stack()
    assert yaml.safe_load(T.DEFAULT_CONFIG.read_text())["targets"]["real"]["allow_motion"] is False


@pytest.mark.parametrize("bad", [["bash", "-c", "ros2 launch a b"], ["sh", "-c", "x"], ["ros2", "run", "a", "b"], ["python3", "x.py"],
                                 ["ros2", "launch", "a", "b", "--", "bash"], ["/usr/bin/ros2", "launch", "a", "b"]])
def test_a_shell_or_non_launch_argv_on_a_real_target_is_refused(bad):
    d = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    d["targets"]["real"]["stack_launch"] = bad
    with pytest.raises(T.TargetError):
        T.parse_targets(d)


def test_the_wrapper_is_a_repo_file_that_only_runs_ros2_launch():
    w = RS.WRAPPER
    assert w.is_file() and os.access(w, os.X_OK)
    txt = w.read_text()
    assert "/opt/ros/humble/setup.bash" in txt and "install/setup.bash" in txt and 'exec "$@"' in txt
    import subprocess
    r = subprocess.run([str(w), "bash", "-c", "echo hi"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 2 and "only 'ros2 launch" in r.stderr


# ------------------------------------------------------------------------------------------------------------------ start
def test_start_runs_exactly_the_systemd_run_argv_and_remembers_the_values(env):
    r = env.rs.start(186, 1, client_ip="192.168.3.50")
    assert r["state"] == "starting" and r["domain_id"] == 186
    argv = env.sys.calls[-1]
    assert argv == ["systemd-run", "--user", "--quiet", "--unit=vla-real-stack", "--collect", "--working-directory=/repo",
                    "--property=TimeoutStopSec=30", "--setenv=ROS_DOMAIN_ID=186", "--setenv=ROS_LOCALHOST_ONLY=1", "--",
                    "/repo/tools/vla_hub/run_real_stack.sh", *REAL_ARGV]
    assert env.mem["saved"] == [(186, 1)]


@pytest.mark.parametrize("dom,loc", [(-1, 1), (233, 1), ("11", 1), (True, 1), (1.5, 1), (None, 1), (186, 2), (186, True), (186, "1"), (186, None)])
def test_bad_values_are_refused_and_nothing_runs(env, dom, loc):
    with pytest.raises(RS.RealStackError) as e:
        env.rs.start(dom, loc)
    assert e.value.status == 400 and not any(c[0] == "systemd-run" for c in env.sys.calls)


def test_start_is_refused_while_a_non_mock_ros2_control_node_runs(env):
    add_node(env.proc, 4001, 11, unit=False)
    with pytest.raises(RS.RealStackError, match=r"only one real stack per cell.*pid 4001|pid 4001.*only one real stack"):
        env.rs.start(186, 1)
    assert not any(c[0] == "systemd-run" for c in env.sys.calls)


def test_a_node_whose_hardware_cannot_be_told_counts_as_real(env):
    d = env.proc / "4002"
    d.mkdir()
    (d / "cmdline").write_bytes(b"/x/ros2_control_node\0--params-file\0/nonexistent/params.yaml\0")
    (d / "environ").write_bytes(b"ROS_DOMAIN_ID=77\0ROS_LOCALHOST_ONLY=1\0")
    with pytest.raises(RS.RealStackError, match="only one real stack"):
        env.rs.start(186, 1)


def test_start_is_refused_when_any_ros2_control_node_runs_on_the_chosen_domain(env):
    add_node(env.proc, 4003, 186, mock=True)
    with pytest.raises(RS.RealStackError, match="domain 186"):
        env.rs.start(186, 1)
    env.rs.start(187, 1)                                         # a mock stack elsewhere does not block


def test_start_is_refused_when_the_unit_is_active(env):
    env.sys.active = "active"
    with pytest.raises(RS.RealStackError, match="already active"):
        env.rs.start(186, 1)
    assert not any(c[0] == "systemd-run" for c in env.sys.calls)


def test_a_failing_systemd_run_is_reported_and_nothing_is_remembered(env):
    env.sys.fail_start = True
    with pytest.raises(RS.RealStackError, match="did not start"):
        env.rs.start(186, 1)
    assert env.mem["saved"] == []


# ------------------------------------------------------------------------------------------------------------------ stop
def test_stop_stops_only_the_unit_and_only_when_it_is_active(env):
    with pytest.raises(RS.RealStackError, match="nothing to stop"):
        env.rs.stop()
    env.rs.start(186, 1)
    env.rs.stop(client_ip="127.0.0.1")
    assert env.sys.calls[-1] == ["systemctl", "--user", "stop", "vla-real-stack"]
    assert env.rs.status(fresh=True)["state"] == "not_running"      # a requested stop is not a failure


def test_a_stack_started_outside_the_hub_is_never_stopped(env):
    add_node(env.proc, 4001, 11, unit=False)
    with pytest.raises(RS.RealStackError, match=r"started outside the hub is running \(pid 4001, domain 11\): stop it in its terminal\."):
        env.rs.stop()
    assert not any(c[:3] == ["systemctl", "--user", "stop"] for c in env.sys.calls)


def test_a_failed_stop_is_reported(env):
    env.rs.start(186, 1)
    env.sys.fail_stop = True
    with pytest.raises(RS.RealStackError, match="failed"):
        env.rs.stop()


def test_confirmation_texts(env):
    st = env.rs.status(fresh=True)
    assert st["stop_confirm"] == "Stopping the driver while the arm moves stops it where it is: is the arm standing still?"
    assert st["start_confirm"].format(domain=186) == ("Start the real robot driver on domain 186? The arms are connected and their controllers start; "
                                                       "nothing moves until a program sends a motion. Keep the E-stop within reach.")


# ------------------------------------------------------------------------------------------------------------------ status
def test_status_states(env):
    st = env.rs.status(fresh=True)
    assert st["state"] == "not_running" and st["command"] == " ".join(REAL_ARGV) and st["unit"] == "vla-real-stack"
    env.rs.start(186, 1)
    st = env.rs.status(fresh=True)                                        # unit active, no node yet
    assert st["state"] == "starting" and st["domain_id"] == 186 and st["journal"] == ["line one", "line two"]
    add_node(env.proc, 5001, 186, unit=True)
    st = env.rs.status(fresh=True)
    assert (st["state"], st["pid"], st["domain_id"], st["since"]) == ("running", 5001, 186, "Wed 2026-11-18 10:00:00 CST") and st["outside"] == []
    env.sys.active = "inactive"                                           # the unit vanished without a stop request
    env.sys.journal = ["boom"]
    st = env.rs.status(fresh=True)
    assert st["state"] == "failed" and st["journal"] == ["boom"] and st["domain_id"] == 186
    assert env.rs.status(fresh=True)["state"] == "failed"                 # stays until the next start


def test_status_outside_the_hub(env):
    add_node(env.proc, 4001, 11)
    add_node(env.proc, 4002, 143, mock=True)
    st = env.rs.status(fresh=True)
    assert st["state"] == "outside" and st["pid"] == 4001 and st["domain_id"] == 11 and st["outside"] == [{"pid": 4001, "domain_id": 11}]
    assert "stop it in its terminal" in st["text"]


def test_status_unknown_when_systemctl_does_not_answer(env):
    env.rs.runner = lambda argv, timeout=10.0: (1, "", "no bus")
    assert env.rs.status(fresh=True)["state"] == "unknown"


def test_defaults_are_the_last_used_values_else_the_config(env):
    assert env.rs.defaults() == {"domain_id": 11, "localhost_only": 1, "source": "config"}
    env.mem["ros"] = {"domain_id": 15, "localhost_only": 0}
    assert env.rs.defaults() == {"domain_id": 15, "localhost_only": 0, "source": "last"}
    env.mem["ros"] = {"domain_id": "x", "localhost_only": 5}
    assert env.rs.defaults()["source"] == "config"


def test_the_status_is_cached_briefly_and_the_journal_is_read_rarely(env):
    env.rs.start(186, 1)
    ticks = [1e9]
    env.rs.clock = lambda: ticks[0]
    env.rs.status(fresh=True)
    n = len(env.sys.calls)
    for _ in range(5):
        env.rs.status()
    assert len(env.sys.calls) == n
    ticks[0] += 3.0
    env.rs.status()
    shows = [c for c in env.sys.calls[n:] if c[:3] == ["systemctl", "--user", "show"]]
    jours = [c for c in env.sys.calls[n:] if c[0] == "journalctl"]
    assert len(shows) == 1 and len(jours) == 0                           # journal TTL 5 s


def test_the_journal_command(env):
    env.rs.journal_tail(force=True)
    assert env.sys.calls[-1] == ["journalctl", "--user", "-u", "vla-real-stack", "-n", "40", "-o", "cat", "--no-pager"]


# ------------------------------------------------------------------------------------------------------------------ API
class FakeMgr:
    def __init__(self):
        self.state = "idle"

    def job(self):
        return {"state": self.state}

    def policy_active(self):
        return False


class FakeScript:
    def __init__(self, active=False):
        self.on = active

    def active(self):
        return self.on

    def active_info(self):
        return {"target": "real"} if self.on else None


@pytest.fixture
def api(env):
    a = object.__new__(RA.RobotApi)
    a.control = RA.ControlLock()
    a.manager, a.script, a.real_stack = FakeMgr(), FakeScript(), env.rs
    a.pid = a.control.take("A" * 22, False) and "A" * 22
    return a


def test_the_actions_are_whitelisted_need_control_and_are_not_local_only():
    assert RA.ACTIONS["start_real_stack"] == ("domain_id", "localhost_only") and RA.ACTIONS["stop_real_stack"] == ()
    assert {"start_real_stack", "stop_real_stack"} <= RA.NEEDS_CONTROL


def test_dispatch_needs_control_and_validates(api, env):
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, "B" * 22)
    assert code == 403 and not any(c[0] == "systemd-run" for c in env.sys.calls)
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 999, "localhost_only": 1}, api.pid)
    assert code == 400
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1, "argv": ["x"]}, api.pid)
    assert code == 400 and "unexpected field" in body["message"]
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid, "192.168.3.50")
    assert code == 200 and body["real_stack"]["state"] == "starting"
    code, body = api.dispatch({"action": "stop_real_stack"}, api.pid, "192.168.3.50")
    assert code == 200


def test_the_start_and_stop_are_logged_with_the_client_ip(api):
    import logging
    msgs = []

    class H(logging.Handler):                      # the hub's logger does not propagate to the root: attach to it directly
        def emit(self, record):
            msgs.append((record.levelno, record.getMessage()))
    h, lg = H(level=logging.INFO), logging.getLogger("vla_hub")
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid, "10.1.2.3")
        api.dispatch({"action": "stop_real_stack"}, api.pid, "10.1.2.4")
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    assert all(lv == logging.INFO for lv, _ in msgs)
    msgs = [m for _, m in msgs]
    assert any("START" in m and "10.1.2.3" in m for m in msgs) and any("STOP" in m and "10.1.2.4" in m for m in msgs)


def test_start_is_refused_while_a_script_run_or_robot_job_is_active(api, env):
    api.script.on = True
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid)
    assert code == 409 and "script run" in body["message"]
    api.script.on = False
    api.manager.state = "replaying"
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid)
    assert code == 409 and "job" in body["message"]
    assert not any(c[0] == "systemd-run" for c in env.sys.calls)


def test_the_refusals_of_the_stack_reach_the_page_as_409(api, env):
    add_node(env.proc, 4001, 11)
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid)
    assert code == 409 and "only one real stack" in body["message"] and body["refused"] is True
    code, body = api.dispatch({"action": "stop_real_stack"}, api.pid)
    assert code == 409 and "stop it in its terminal" in body["message"]


def test_no_button_without_a_real_launch_target(api):
    api.real_stack = None
    code, body = api.dispatch({"action": "start_real_stack", "domain_id": 186, "localhost_only": 1}, api.pid)
    assert code == 409 and "not available" in body["message"]


# ------------------------------------------------------------------------------------------------------------------ remembered values (script_run.py)
def test_the_values_are_remembered_in_the_script_card_section_and_survive(tmp_path):
    sr = SR.ScriptRunner(None, tmp_path, {}, lambda: [], lambda: {"state": "idle"})
    assert sr.recall_target_ros("real") is None
    sr.remember_target_ros("real", 15, 0)
    f = tmp_path / "script_runs" / "last_settings.json"
    d = json.loads(f.read_text())
    assert d["targets"]["real"]["ros"] == {"domain_id": 15, "localhost_only": 0} and not (tmp_path / "script_runs" / "last_settings.json.tmp").exists()
    assert sr.last_settings("m")["targets"]["real"]["ros"] == {"domain_id": 15, "localhost_only": 0}      # what the script card pre-fills
    sr2 = SR.ScriptRunner(None, tmp_path, {}, lambda: [], lambda: {"state": "idle"})
    assert sr2.recall_target_ros("real") == {"domain_id": 15, "localhost_only": 0}
