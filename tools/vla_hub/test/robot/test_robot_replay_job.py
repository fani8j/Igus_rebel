"""replay_job without ROS: plan-only, refusals, protocol (nonce), recorder handling, hardware evaluation."""
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

import replay_episode as R
from test_lerobot_to_plan import FPS, make_dataset
from test_replay_episode import rest_to_rest
from vla_hub.robot import hwcheck as H
from vla_hub.robot import replay_job as J
from vla_hub.robot import targets as T

HUB = Path(__file__).resolve().parents[2]


def job_env(**over):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROS_")}
    env["PYTHONPATH"] = str(HUB)
    env.update(over)
    return env


def run_job(args, env=None, stdin=None, timeout=60):
    p = subprocess.run([sys.executable, "-m", "vla_hub.robot.replay_job", *args], cwd=HUB, env=env or job_env(), capture_output=True,
                       text=True, timeout=timeout, input=stdin if stdin is not None else "")
    events = [json.loads(line) for line in p.stdout.splitlines()]            # stdout must be protocol lines ONLY
    return p, events


@pytest.fixture
def ds(tmp_path):
    t, q = rest_to_rest(30.0)
    return make_dataset(tmp_path / "ds", q)


def test_plan_only_is_offline_json_only_and_carries_a_preview(ds, tmp_path):
    out = tmp_path / "never"
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--plan-only", "--out", str(out)])
    assert p.returncode == 0, p.stderr
    assert [e["event"] for e in ev] == ["plan", "result"] and ev[1]["status"] == "completed" and ev[1]["exit_code"] == 0
    plan = ev[0]
    assert plan["duration_s"] == pytest.approx(30.2, abs=0.5) and plan["peak_vel"] < 0.35 and plan["peak_acc"] < 0.40
    assert [c["name"] for c in plan["checks"]] == ["speed", "joint_series", "trajectory_limits", "deviation", "dynamics"]
    assert all(c["ok"] for c in plan["checks"])
    pv = plan["preview"]
    assert len(pv["t"]) == len(pv["q"]) <= J.PREVIEW_POINTS and len(pv["q"][0]) == 6 and pv["t"][-1] == pytest.approx(plan["duration_s"])
    assert len(plan["start_pose_deg"]) == 6 and plan["source"]["type"] == "dataset"
    assert not out.exists()                                                    # plan-only writes no record


def test_plan_only_is_the_only_thing_allowed_for_the_real_target(ds):
    p, ev = run_job(["--target", "real", "--arm", "arm_left", "--dataset", str(ds), "--plan-only"])
    assert p.returncode == 0 and ev[0]["event"] == "plan" and ev[0]["motion_allowed"] is False


def test_real_target_motion_is_refused_before_anything_starts(ds, tmp_path):
    out = tmp_path / "run_real"
    p, ev = run_job(["--target", "real", "--arm", "arm_left", "--dataset", str(ds), "--out", str(out)])      # env: no ROS_* at all
    res = ev[-1]
    assert p.returncode == R.EXIT_REFUSED and res["status"] == "refused" and "does not allow motion" in res["reason"]
    rec = json.loads((out / "run.json").read_text())
    assert rec["status"] == "refused" and rec["schema"] == "vla_hub.run/v1" and rec["exit_code"] == 2
    names = {c["name"]: c["ok"] for c in rec["checks"]}
    assert names["target_allows_motion"] is False and names["env_ros_domain_id"] is False
    assert len((out / "joints.csv").read_text().splitlines()) == 1                      # header only: no goal, no samples
    assert not any(e["event"] in ("await", "progress") for e in ev)


def test_wrong_domain_env_is_refused_for_a_mock_target(ds, tmp_path):
    out = tmp_path / "run_wrong"
    env = job_env(ROS_DOMAIN_ID="144", ROS_LOCALHOST_ONLY="1")          # the mock target needs 143
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--out", str(out)], env=env)
    assert p.returncode == 2 and ev[-1]["status"] == "refused" and "ROS_DOMAIN_ID" in ev[-1]["reason"]
    rec = json.loads((out / "run.json").read_text())
    assert {c["name"]: c["ok"] for c in rec["checks"]}["env_ros_domain_id"] is False
    assert not any(e["event"] == "await" for e in ev)
    # and localhost-only unset / 0
    out2 = tmp_path / "run_wrong2"
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--out", str(out2)],
                    env=job_env(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="0"))
    assert ev[-1]["status"] == "refused" and "ROS_LOCALHOST_ONLY" in ev[-1]["reason"]


def test_run_directory_must_be_new_or_empty(ds, tmp_path):
    out = tmp_path / "busy"
    out.mkdir()
    (out / "something").write_text("x")
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--out", str(out)])
    assert p.returncode == 2 and ev[-1]["status"] == "refused" and "not empty" in ev[-1]["reason"]
    assert [x.name for x in out.iterdir()] == ["something"]


def test_limits_are_not_loosened_and_the_suggested_speed_is_reported(ds):
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--plan-only", "--max-vel", "0.05",
                     "--approach-vel", "0.04"])
    res = ev[-1]
    assert p.returncode == 2 and res["status"] == "refused" and "would pass" in res["reason"] and res["suggested_speed"] is not None
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--plan-only", "--speed", "1.2"])
    assert ev[-1]["status"] == "refused" and "needs --allow-faster" in ev[-1]["reason"]
    p, ev = run_job(["--target", "mock", "--arm", "arm_right", "--dataset", str(ds), "--plan-only"])       # right arm all zeros
    assert ev[-1]["status"] == "refused" and "all zeros" in ev[-1]["reason"]


def test_unknown_flags_cannot_redirect_the_action(ds):
    for flag in (["--action", "/arm_right_trajectory_controller/follow_joint_trajectory"], ["--execute"], ["--state-topic", "/x"]):
        p = subprocess.run([sys.executable, "-m", "vla_hub.robot.replay_job", "--target", "mock", "--arm", "arm_left", "--dataset", str(ds),
                            "--plan-only", *flag], cwd=HUB, env=job_env(), capture_output=True, text=True)
        assert p.returncode == 2 and "unrecognized arguments" in p.stderr


def test_run_source_plan_and_arm_mismatch(tmp_path):
    rows = [{"type": "meta", "mode": "execute", "config": {"policy": {"backend": "groot"}, "ros": {"joints": [f"arm_right_joint{i}" for i in range(1, 7)]},
                                                           "cameras": {}, "model": {"fps": 15}, "execution": {"max_joint_vel": 0.1}}}]
    t, q = rest_to_rest(30.0)
    t, q = t[::10], q[::10]
    for i, (tt, qq) in enumerate(zip(t, q)):
        rows.append({"type": "query", "idx": i, "t_wall": 1.7e9 + float(tt), "state": qq.tolist()})
    d = tmp_path / "run"
    d.mkdir()
    (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    p, ev = run_job(["--target", "mock", "--arm", "arm_right", "--run", str(d), "--plan-only"])
    assert ev[0]["event"] == "plan" and ev[0]["source"]["type"] == "run" and ev[0]["source"]["arm_source"] == "joint names"
    p, ev = run_job(["--target", "mock", "--arm", "arm_left", "--run", str(d), "--plan-only"])
    assert ev[-1]["status"] == "refused" and "not arm_left" in ev[-1]["reason"]


# ---------------------------------------------------------------- protocol: nonce, steps, abort
def make_job(tmp_path, recorder=None):
    d = tmp_path / "targets.yaml"
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    raw["targets"]["mock"]["recorder"] = recorder
    d.write_text(yaml.safe_dump(raw))
    tg = T.load_targets(d)["mock"]
    a = J.build_parser().parse_args(["--target", "mock", "--arm", "arm_left", "--dataset", "-", "--out", str(tmp_path / "out")])
    buf = io.StringIO()
    job = J.Job(a, tg, J.Proto(buf))
    job.out = tmp_path / "out"
    job.out.mkdir()
    job.logfh = open(job.out / "log.txt", "w")
    job.rec = J.Record(job.out, {"checks": [], "files": {"videos": {}}})
    return job, buf


def last_event(buf, name, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        for line in buf.getvalue().splitlines():
            e = json.loads(line)
            if e["event"] == name:
                return e
        time.sleep(0.01)
    raise AssertionError(f"no {name} event")


def test_confirm_must_echo_step_and_nonce_of_the_pending_await(tmp_path):
    job, buf = make_job(tmp_path)
    c = J.Confirmer(job)
    ctx = {"live": np.zeros(6), "start": np.ones(6) * 0.1, "diff": np.ones(6) * 0.1, "max_diff_rad": 0.1, "pubs": []}
    out = {}
    job.cmdq.put({"cmd": "confirm", "step": "confirm", "nonce": "stale-from-before-the-await"})     # older than the await
    th = threading.Thread(target=lambda: out.update(r=c.confirm_replay(ctx)))
    th.start()
    ev = last_event(buf, "await")
    assert ev["step"] == "replay" and len(ev["nonce"]) == 16 and ev["max_diff_deg"] == pytest.approx(math.degrees(0.1))
    job.cmdq.put({"cmd": "confirm", "step": "approach", "nonce": ev["nonce"]})          # right nonce, wrong step
    job.cmdq.put({"cmd": "confirm", "step": "replay", "nonce": "0" * 16})               # right step, wrong nonce
    job.cmdq.put({"cmd": "confirm", "step": "replay"})                                  # no nonce
    time.sleep(0.5)
    assert th.is_alive() and "r" not in out                                             # still waiting: nothing was accepted
    job.cmdq.put({"cmd": "confirm", "step": "replay", "nonce": ev["nonce"]})
    th.join(3)
    assert out["r"] is True
    job.logfh.flush()
    log = (job.out / "log.txt").read_text()
    assert log.count("ignored confirm") >= 3
    # a second await has a different nonce: the old nonce can not answer it
    def second():
        try:
            out.update(r2=c.confirm_approach(ctx))
        except R.Abort as e:
            out.update(abort=e)
    th = threading.Thread(target=second)
    th.start()
    time.sleep(0.2)
    job.cmdq.put({"cmd": "confirm", "step": "approach", "nonce": ev["nonce"]})
    time.sleep(0.4)
    assert th.is_alive()
    job.abort_flag.set()
    th.join(3)
    assert not th.is_alive() and "r2" not in out and out["abort"].code == R.EXIT_INTERRUPTED


def test_abort_while_waiting_raises_abort_with_nothing_sent(tmp_path):
    job, buf = make_job(tmp_path)
    err = {}

    def wait():
        try:
            J.Confirmer(job).confirm_start({"live": np.zeros(6), "start": np.zeros(6), "diff": np.zeros(6), "max_diff_rad": 0.0})
        except R.Abort as e:
            err["e"] = e
    th = threading.Thread(target=wait)
    th.start()
    last_event(buf, "await")
    job.abort_flag.set()
    th.join(3)
    assert err["e"].code == R.EXIT_INTERRUPTED and "nothing was sent" in str(err["e"])
    assert job.recorder is None                                                         # recorder is started only after the confirmation


# ---------------------------------------------------------------- recorder
DUMMY = ("import signal, sys, time, pathlib\n"
         "out = pathlib.Path(sys.argv[1])\n"
         "def stop(*a):\n"
         "    (out / 'cam.mp4').write_bytes(b'fake')\n"
         "    sys.exit(0)\n"
         "signal.signal(signal.SIGINT, stop)\n"
         "(out / 'started').write_text('1')\n"
         "while True: time.sleep(0.05)\n")


def test_recorder_started_in_its_own_group_stopped_with_sigint_and_videos_listed(tmp_path):
    script = tmp_path / "rec.py"
    script.write_text(DUMMY)
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script), "{out_dir}"])
    job.start_recorder()
    rp = job.recorder
    t0 = time.monotonic()
    while not (job.out / "started").exists() and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    assert (job.out / "started").exists()
    assert rp.pgid == rp.pid and os.getpgid(rp.pid) == rp.pid and rp.pid != os.getpgid(0)         # its own session / group
    assert job.rec.d["recorder"]["pgid"] == rp.pgid
    job.stop_recorder()
    assert not rp.anything_alive() and rp.returncode == 0
    assert job.rec.d["files"]["videos"] == {"cam": "cam.mp4"} and job.rec.d["recorder"]["group_gone"] is True
    job.stop_recorder()                                                                          # idempotent


def test_recorder_that_ignores_sigint_is_escalated_and_a_bad_recorder_is_only_a_warning(tmp_path):
    script = tmp_path / "stubborn.py"
    script.write_text("import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                      "while True: time.sleep(0.05)\n")
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script)])
    job.recorder_grace = (0.3, 0.3)
    job.start_recorder()
    rp = job.recorder
    time.sleep(0.3)
    t0 = time.monotonic()
    job.stop_recorder()
    assert time.monotonic() - t0 < 5 and not rp.anything_alive()                                # SIGKILL to that group only
    (tmp_path / "b").mkdir()
    job2, _ = make_job(tmp_path / "b", recorder=["/nonexistent/recorder-binary"])
    job2.start_recorder()
    assert job2.recorder is None and any("recorder failed to start" in w for w in job2.rec.d["warnings"])


# round 5 (2.2): the recorder's own summary goes into the run record and every configured camera without a video is a warning
CAM_REC = ("import json, signal, sys, time, pathlib\n"
           "out = pathlib.Path(sys.argv[1])\n"
           "def stop(*a):\n"
           "    (out / 'scene.mp4').write_bytes(b'fake')\n"
           "    (out / 'recorder_summary.json').write_text(json.dumps({'cameras': {'scene': {'frames': 30, 'file': 'scene.mp4'},\n"
           "        'gripper_left': {'frames': 0, 'reason': 'no frame was received on /l (the topic is silent or does not exist)'}}}))\n"
           "    sys.exit(0)\n"
           "signal.signal(signal.SIGINT, stop)\n"
           "(out / 'started').write_text('1')\n"
           "while True: time.sleep(0.05)\n")
CAM_ARGS = ["--camera", "scene=/camera/color/image_raw/compressed", "--camera", "gripper_left=/l"]


def test_the_recorder_summary_is_in_the_record_and_a_camera_without_a_video_is_a_warning_round5(tmp_path):
    script = tmp_path / "rec.py"
    script.write_text(CAM_REC)
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script), "{out_dir}", *CAM_ARGS])
    job.start_recorder()
    t0 = time.monotonic()
    while not (job.out / "started").exists() and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    job.stop_recorder()
    d = job.rec.d
    assert d["files"]["videos"] == {"scene": "scene.mp4"}
    assert d["recorder"]["cameras"]["scene"]["frames"] == 30 and d["recorder"]["cameras"]["gripper_left"]["frames"] == 0
    w = d["warnings"]
    assert len(w) == 1 and "gripper_left" in w[0] and "no video was saved" in w[0] and "topic is silent" in w[0]
    assert not any("scene" in x for x in w)


def test_a_recorder_that_wrote_no_summary_warns_for_every_configured_camera_round5(tmp_path):
    script = tmp_path / "crash.py"
    script.write_text("import sys, time\nsys.exit(3)\n")
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script), "{out_dir}", *CAM_ARGS])
    job.start_recorder()
    time.sleep(0.5)
    job.stop_recorder()
    w = job.rec.d["warnings"]
    assert len(w) == 2 and all("no video was saved" in x and "no summary" in x for x in w) and "recorder" in job.rec.d and "cameras" not in job.rec.d["recorder"]
    (tmp_path / "b").mkdir()
    job2, _ = make_job(tmp_path / "b", recorder=["/nonexistent/recorder-binary", *CAM_ARGS])
    job2.start_recorder()
    w2 = job2.rec.d["warnings"]
    assert any("recorder failed to start" in x for x in w2) and sum("no video was saved" in x for x in w2) == 2


def test_the_recorder_gets_the_hub_on_its_python_path_round5(tmp_path):
    script = tmp_path / "pp.py"
    script.write_text("import os, sys, pathlib\npathlib.Path(sys.argv[1], 'pp.txt').write_text(os.environ.get('PYTHONPATH', ''))\n")
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script), "{out_dir}"])
    job.start_recorder()
    t0 = time.monotonic()
    while not (job.out / "pp.txt").exists() and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    job.stop_recorder()
    root = str(Path(J.__file__).resolve().parents[2])
    assert (job.out / "pp.txt").read_text().split(os.pathsep)[0] == root and (Path(root) / "vla_hub" / "robot" / "camera_recorder.py").is_file()


def test_the_committed_real_target_records_the_three_cell_cameras_and_still_forbids_motion_round5():
    tgs = T.load_targets()
    real = tgs["real"]
    assert real.allow_motion is False and tgs["mock"].recorder is None
    argv = list(real.recorder)
    assert argv[:3] == ["python3", "-m", "vla_hub.robot.camera_recorder"] and "{out_dir}" in argv
    cams = J.Job.configured_cameras(argv)
    assert cams == {"scene": "/camera/color/image_raw/compressed", "gripper_left": "/arm_left/gripper_camera/image_raw/compressed",
                    "gripper_right": "/arm_right/gripper_camera/image_raw/compressed"}
    assert "--fps" in argv


def test_no_recorder_by_default():
    assert T.load_targets()["mock"].recorder is None


# ---------------------------------------------------------------- hardware evaluation (pure)
def comp(name, cls, state_id=3, joints=()):
    return {"name": name, "type": "system", "class_type": cls, "state_id": state_id, "state": {3: "active", 2: "inactive"}[state_id],
            "interfaces": [f"{j}/position" for j in joints]}


R_JOINTS = [f"arm_right_joint{i}" for i in range(1, 7)]
L_JOINTS = [f"arm_left_joint{i}" for i in range(1, 7)]


def test_hardware_every_owner_must_report_the_expected_plugin_and_be_active():
    mock = "mock_components/GenericSystem"
    comps = [comp("arm_right_hw", mock, joints=R_JOINTS), comp("arm_left_hw", mock, joints=L_JOINTS)]
    assert H.evaluate_hardware(comps, R_JOINTS, mock)["ok"]
    r = H.evaluate_hardware(comps, R_JOINTS, "Igus/Rebel")                       # mismatch -> refused
    assert not r["ok"] and "mock_components/GenericSystem" in r["detail"] and "Igus/Rebel" in r["detail"]
    mixed = [comp("arm_right_hw", "Igus/Rebel", joints=R_JOINTS), comp("arm_left_hw", mock, joints=L_JOINTS)]
    assert not H.evaluate_hardware(mixed, R_JOINTS, mock)["ok"]                  # the arm's owner is real
    assert H.evaluate_hardware(mixed, L_JOINTS, mock)["ok"]                      # another arm's component is irrelevant
    inactive = [comp("arm_right_hw", mock, 2, R_JOINTS)]
    assert "not active" in H.evaluate_hardware(inactive, R_JOINTS, mock)["detail"]
    assert not H.evaluate_hardware([], R_JOINTS, mock)["ok"]


def test_hardware_unknown_ownership_is_a_refusal_not_a_check_of_everything():
    mock = "mock_components/GenericSystem"
    comps = [comp("a", mock), comp("b", mock)]                                     # no interfaces listed: ownership unknown
    r = H.evaluate_hardware(comps, R_JOINTS, mock)
    assert not r["ok"] and "not claimed by any component" in r["detail"]
    # all six joints must be claimed: five are not enough
    assert not H.evaluate_hardware([comp("a", mock, joints=R_JOINTS[:5])], R_JOINTS, mock)["ok"]
    assert H.evaluate_hardware([comp("a", mock, joints=R_JOINTS)], R_JOINTS, mock)["ok"]


def test_unconfirmed_stop_is_failed_not_stopped(tmp_path):
    job, buf = make_job(tmp_path)
    job.on_event("goal_result", {"label": "replay", "status": None, "code": None, "text": "no result received",
                                 "reason": "Ctrl-C / signal", "worst_err_deg": 0.3, "cancel_confirmed": False})
    out = job.map_result(R.EXIT_FAILED, None)
    assert out == R.EXIT_FAILED
    rec = job.rec.d
    assert rec["status"] == "failed" and rec["cancel_confirmed"] is False and rec["replay"]["cancel_confirmed"] is False
    assert "stop requested" in rec["reason"] and "NOT confirmed" in rec["reason"]
    ev = last_event(buf, "result")
    assert ev["status"] == "failed" and ev["cancel_confirmed"] is False


def test_confirmed_stop_stays_stopped(tmp_path):
    job, buf = make_job(tmp_path)
    job.on_event("goal_result", {"label": "replay", "status": 5, "code": 0, "text": "", "reason": "Ctrl-C / signal",
                                 "worst_err_deg": 0.3, "cancel_confirmed": True, "standstill_verified": True,
                                 "time_to_standstill_s": 0.4, "travel_after_stop_deg": 0.2, "max_excursion_deg": 0.2})
    job.map_result(R.EXIT_INTERRUPTED, None)
    assert job.rec.d["status"] == "stopped" and job.rec.d["replay"]["cancel_confirmed"] is True
    assert job.rec.d["standstill_verified"] is True and job.rec.d["travel_after_stop_deg"] == 0.2 and job.rec.d["cancel_confirmed"] is True


def test_stop_without_verified_standstill_is_failed_with_an_estop_hint(tmp_path):
    job, buf = make_job(tmp_path)
    job.on_event("goal_result", {"label": "replay", "status": 5, "code": 0, "text": "", "reason": "Ctrl-C / signal", "sent": True,
                                 "worst_err_deg": 0.3, "cancel_confirmed": True, "standstill_verified": False,
                                 "standstill_detail": "the arm is still moving"})
    job.map_result(R.EXIT_INTERRUPTED, None)
    assert job.rec.d["status"] == "failed" and "E-STOP" in job.rec.d["reason"] and job.rec.d["standstill_verified"] is False


def test_succeeded_but_anomalous_goal_is_failed(tmp_path):
    job, buf = make_job(tmp_path)
    job.on_event("goal_result", {"label": "replay", "status": 4, "code": 0, "text": "", "reason": None, "worst_err_deg": 0.3,
                                 "anomaly": "the arm is 20 deg from the end of the plan"})
    job.map_result(R.EXIT_FAILED, None)
    assert job.rec.d["status"] == "failed" and "NOT a success" in job.rec.d["reason"]


def test_replay_job_module_never_loosens_defaults_or_forwards_execute_flags():
    text = (HUB / "vla_hub/robot/replay_job.py").read_text()
    assert '"--execute"' not in text and '"--offline"' not in text
    ra = R.build_parser().parse_args(["-"])
    assert (ra.max_vel, ra.max_acc, ra.max_dev_deg, ra.max_jump_deg, ra.limit_margin_deg, ra.approach_vel) == (0.35, 0.40, 1.0, 5.7, 2.0, 0.10)


def _await_for(tmp_path, method, ctx):
    tmp_path.mkdir(parents=True)
    job, buf = make_job(tmp_path)
    job.speed = 0.5
    th = threading.Thread(target=lambda: getattr(J.Confirmer(job), method)(ctx), daemon=True)
    th.start()
    ev = last_event(buf, "await")
    job.abort_flag.set()
    th.join(3)
    return ev


def test_each_await_carries_exactly_the_values_of_its_step(tmp_path):
    live, start = np.radians([0, 0, 0, 0, 0, 0.0]), np.radians([0, 0, 0, 0, 0, 20.0])
    dq = np.abs(live - start)
    # step 1 (replay_episode: duration_s = REPLAY duration): approach needed? replay duration; no approach duration
    e1 = _await_for(tmp_path / "a", "confirm_start", {"live": live, "start": start, "diff": dq, "max_diff_rad": float(dq.max()), "pubs": ["/other"], "duration_s": 49.0})
    assert e1["step"] == "confirm" and e1["replay_duration_s"] == 49.0 and e1["approach_needed"] is True and e1["other_publishers"] == ["/other"]
    assert e1["diff_deg"] == [0, 0, 0, 0, 0, 20.0] and e1["max_diff_deg"] == pytest.approx(20.0)
    assert "approach_duration_s" not in e1 and "duration_s" not in e1
    # step 2: approach duration, peak velocity, max joint travel, per-joint difference (computed: the ask carries no diff)
    e2 = _await_for(tmp_path / "b", "confirm_approach", {"live": live, "start": start, "max_diff_rad": float(dq.max()), "duration_s": 16.0, "peak_vel": 0.25, "peak_acc": 0.4})
    assert e2["approach_duration_s"] == 16.0 and e2["peak_vel"] == 0.25 and e2["max_joint_travel_deg"] == pytest.approx(20.0)
    assert e2["diff_deg"] == [0, 0, 0, 0, 0, 20.0] and "replay_duration_s" not in e2
    # step 3: replay duration and the remaining distance to the start pose
    e3 = _await_for(tmp_path / "c", "confirm_replay", {"live": live, "start": start, "max_diff_rad": 0.002, "duration_s": 49.0})
    assert e3["replay_duration_s"] == 49.0 and e3["remaining_distance_deg"] == pytest.approx(math.degrees(0.002)) and "approach_duration_s" not in e3
    # no approach needed: within the tolerance
    e4 = _await_for(tmp_path / "d", "confirm_start", {"live": start, "start": start, "diff": np.zeros(6), "max_diff_rad": 0.0, "pubs": [], "duration_s": 49.0})
    assert e4["approach_needed"] is False
    # what is replayed, in every step
    for e in (e1, e2, e3):
        assert e["source_info"] == {"type": "dataset", "label": "dataset - episode 0", "signal": "state", "arm": "arm_left", "start_s": 0.0, "end_s": None, "speed": 0.5}


def test_goal_records_separate_planned_from_executed_time_and_final_error_only_on_success(tmp_path):
    job, buf = make_job(tmp_path)
    q = [0.0] * 6
    # a replay goal planned for 49 s, stopped after ~20 s
    job.on_event("goal", {"label": "replay", "tt": np.array([0.0, 49.0]), "pos": np.zeros((2, 6)), "vel": np.zeros((2, 6)), "total": 49.0})
    for el in (1.0, 10.0, 20.4):
        job.on_event("sample", {"label": "replay", "t": el, "total": 49.0, "q": q, "track_err_rad": 0.001})
    job.on_event("goal_result", {"label": "replay", "status": 5, "code": 0, "text": "", "worst_err_deg": 0.21, "reason": "Ctrl-C / signal"})
    r = job.replay
    assert r["planned_duration_s"] == 49.0 and r["executed_s"] == pytest.approx(20.4) and r["duration_s"] == pytest.approx(20.4)
    assert r["worst_track_err_deg"] == 0.21 and "final_err_deg" not in r                       # a stopped goal has no final error
    # a completed approach: executed = planned, arrival error added by approach_done
    job.on_event("goal", {"label": "approach", "tt": np.array([0.0, 15.7]), "pos": np.zeros((2, 6)), "vel": np.zeros((2, 6)), "total": 15.7})
    job.on_event("sample", {"label": "approach", "t": 15.0, "total": 15.7, "q": q, "track_err_rad": 0.0})
    job.on_event("goal_result", {"label": "approach", "status": 4, "code": 0, "text": "ok", "worst_err_deg": 0.05, "reason": None})
    job.on_event("approach_done", {"arrival_err_rad": 0.0, "duration_s": 15.7})
    a = job.approach
    assert a["planned_duration_s"] == 15.7 and a["executed_s"] == 15.7 and a["duration_s"] == 15.7 and a["arrival_err_deg"] == 0.0
    # an approach stopped half-way
    (tmp_path / "b").mkdir()
    job2, _ = make_job(tmp_path / "b")
    job2.on_event("goal", {"label": "approach", "tt": np.array([0.0, 15.7]), "pos": np.zeros((2, 6)), "vel": np.zeros((2, 6)), "total": 15.7})
    job2.on_event("sample", {"label": "approach", "t": 7.3, "total": 15.7, "q": q, "track_err_rad": 0.0})
    job2.on_event("goal_result", {"label": "approach", "status": 5, "code": 0, "text": "", "worst_err_deg": 0.1, "reason": "Ctrl-C / signal"})
    assert job2.approach["executed_s"] == pytest.approx(7.3) and job2.approach["planned_duration_s"] == 15.7 and "arrival_err_deg" not in job2.approach


def test_first_question_carries_the_approach_estimate(tmp_path):
    job, buf = make_job(tmp_path)
    job.approach_vel = 0.1
    live, start = np.zeros(6), np.radians([0, 0, 60.0, 0, 50.0, 0])
    th = threading.Thread(target=lambda: J.Confirmer(job).confirm_start({"live": live, "start": start, "max_diff_rad": float(np.abs(start).max()), "pubs": [], "duration_s": 49.0}), daemon=True)
    th.start()
    ev = last_event(buf, "await")
    job.abort_flag.set()
    th.join(3)
    assert ev["approach_needed"] is True and ev["approach_estimate_s"] == pytest.approx(R.approach_points(live, start, 0.1)[0][-1]) and ev["approach_estimate_s"] > 15.0


# ---------------------------------------------------------------- round 3: the mock declaration and the status table
@pytest.fixture(autouse=True)
def _restore_signals():
    import signal
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, h in old.items():
        signal.signal(sig, h)


def test_job_declares_mock_hardware_only_for_a_mock_target(tmp_path):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q)
    targets = T.load_targets()
    for name, expect in (("mock", True), ("real", False)):
        a = J.build_parser().parse_args(["--target", name, "--arm", "arm_left", "--dataset", str(ds), "--plan-only"])
        a.signal = "state"
        plan = J.Plan(a, targets[name])
        plan.build()
        assert plan.rargs.mock_hardware is expect, name
    # a target whose expected hardware is not the mock plugin never gets the flag, whatever its name
    import dataclasses
    other = dataclasses.replace(targets["mock"], expected_hardware="Igus/Rebel")
    a = J.build_parser().parse_args(["--target", "mock", "--arm", "arm_left", "--dataset", str(ds), "--plan-only"])
    a.signal = "state"
    plan = J.Plan(a, other)
    plan.build()
    assert plan.rargs.mock_hardware is False


def _goal_result(job, **kw):
    d = {"label": "replay", "status": 5, "code": 0, "text": "", "worst_err_deg": 0.2, "reason": None, "cancel_confirmed": None}
    d.update(kw)
    job.on_event("goal_result", d)


@pytest.mark.parametrize("name,setup,code,msg,status", [
    ("completed", dict(status=4), 0, None, "completed"),
    ("confirmed signal stop", dict(reason="Ctrl-C / signal", cancel_confirmed=True, standstill_verified=True), R.EXIT_INTERRUPTED, None, "stopped"),
    ("confirmed watchdog cancel", dict(reason="tracking error 9 deg", cancel_confirmed=True, standstill_verified=True), R.EXIT_ABORTED, None, "failed"),
    ("unconfirmed cancel", dict(reason="Ctrl-C / signal", cancel_confirmed=False, status=None), R.EXIT_FAILED, None, "failed"),
    ("refused before sending", {}, R.EXIT_REFUSED, "replay NOT started: the arm is 2.9 deg from the expected pose", "refused"),
    ("goal rejected", {}, R.EXIT_FAILED, "replay: goal not accepted by /a (controller inactive?)", "failed"),
    ("acceptance unknown", {}, R.EXIT_FAILED, "replay: goal acceptance unknown: cancel sent for goal u ... E-STOP", "failed"),
])
def test_map_result_table(tmp_path, name, setup, code, msg, status):
    job, buf = make_job(tmp_path)
    if setup:
        _goal_result(job, **setup)
    job.map_result(code, msg)
    assert job.rec.d["status"] == status, (name, job.rec.d["status"], job.rec.d["reason"])
    if name == "unconfirmed cancel":
        assert job.rec.d["cancel_confirmed"] is False and "NOT confirmed" in job.rec.d["reason"]
    ev = last_event(buf, "result")
    assert ev["status"] == status


def test_the_hub_recorder_is_waited_for_until_it_reports_that_it_records_round5(tmp_path):
    script = tmp_path / "slowrec.py"
    script.write_text("import time, sys\ntime.sleep(1.2)\nprint('camera_recorder: recording x', flush=True)\ntime.sleep(30)\n")
    # an argv of the hub's recorder module is recognised by its module name; the dummy script has to look like it
    job, _ = make_job(tmp_path, recorder=[sys.executable, str(script), "-m", "vla_hub.robot.camera_recorder"])
    t0 = time.monotonic()
    job.start_recorder()
    waited = time.monotonic() - t0
    job.recorder_grace = (0.3, 0.3)
    job.stop_recorder()
    assert 1.2 <= waited < 4.0, waited
    # any other recorder is not waited for
    (tmp_path / "b").mkdir()
    job2, _ = make_job(tmp_path / "b", recorder=[sys.executable, str(script)])
    t0 = time.monotonic()
    job2.start_recorder()
    assert time.monotonic() - t0 < 0.8
    job2.recorder_grace = (0.3, 0.3)
    job2.stop_recorder()
