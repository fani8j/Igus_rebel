"""Script run (vla_hub/robot/script_run.py): profile / target validation, the argv of every model and mode (the wp_by_rounds model against the
colleague's run_infer.sh), every refusal, the sha256 check, and the process behaviour with a FAKE script (keys, output offsets, prompts, Stop
escalation, heartbeat loss, the run record).  No ROS, no robot, no GPU: the fake script is a few lines of Python."""
import copy
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import script_run as S
from vla_hub.robot import targets as T

HUB = Path(__file__).resolve().parents[2]
FAKE = HUB / "test" / "robot" / "fakes" / "fake_infer_script.py"
GROOT = HUB.parent / "groot_inference"
DRIVE_GUIDE = Path("/media/farhan/My Passport/igus_nvidia/groot/guides/wp_by_rounds_v21_eef")
WP = "wp_by_rounds_v21_eef"
NEW = "new_mocap_flaps_norm"
RC = {WP: "rollout_config_right_wp_by_rounds_eef.yaml", "mocap_right_all_flaps_10ep_eef": "rollout_config_right_mocap_eef_clean.yaml",
      "mocap_right_flaps_segmented_eef": "rollout_config_right_mocap_eef_segmented.yaml",
      "new_mocap_flaps_segmented_rebel_lid_eef": "rollout_config_right_new_mocap_eef_segmented.yaml"}
BASE_ENV = {"PATH": os.environ.get("PATH", ""), "AMENT_PREFIX_PATH": "/fake/ros"}


def shipped_data():
    return yaml.safe_load((HUB / "config" / "script_runs.yaml").read_text())


def fake_data(script_path=None):
    """The shipped file with every script version pointing at one stand-in script (no drive, no colleague code) and no pinned extra files."""
    d = shipped_data()
    path = str(script_path or FAKE)
    for sc in d["scripts"].values():
        sc.update(path=path, sha256=S.sha256_of(path), files={})
    d["python"] = sys.executable
    for m in d["models"].values():
        m.pop("guide_dir", None)
    return d


def fake_profiles(tmp_path=None, **over):
    d = fake_data()
    d.update(over)
    return S.parse_profiles(d)


def models_list():
    return [{"id": mid, "arm": "right", "inference_profiles": [{"kind": "rollout_config", "name": f, "file": str(GROOT / f)}]} for mid, f in RC.items()]


def ready(mid=WP, port=5599, **kw):
    d = {"state": "ready", "model": mid, "port": port, "identity": {"checkpoint": "ckpt-6000"}, "stub": False}
    d.update(kw)
    return d


@pytest.fixture
def make(tmp_path):
    made = []

    def f(profiles=None, targets=None, server=None, others=lambda: None, probe=None, env=None, **kw):
        r = S.ScriptRunner(profiles or fake_profiles(), tmp_path / "store", targets or T.load_targets(T.DEFAULT_CONFIG), models_list,
                           server or (lambda: ready()), others, probe or (lambda: {"generation": 1, "silent_s": 0.0}),
                           base_env=dict(BASE_ENV, **(env or {})), int_grace_s=kw.pop("int_grace_s", 0.5), term_grace_s=kw.pop("term_grace_s", 0.5),
                           monitor_s=0.05, **kw)
        made.append(r)
        return r
    yield f
    for r in made:                                                 # never leave a fake script behind
        try:
            if r.proc is not None:
                r.proc.shutdown(int_grace=0.5, term_grace=0.5)
        except Exception:                                          # noqa: BLE001
            pass


def spec(model=WP, target="mock", mode="test", **kw):
    return dict({"model_id": model, "target": target, "mode": mode}, **kw)


def wait_for(fn, timeout=8.0, what="condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {what}")


def wait_finished(r, timeout=8.0):
    wait_for(lambda: r.status(0)["state"] == "finished", timeout, "the run to finish")
    return r.status(0)


# ---------------------------------------------------------------------------------------------------------------- profiles
def test_the_shipped_profiles_load_with_the_guides_four_modes_and_four_models():
    P = S.load_profiles()
    assert list(P.modes) == ["test", "step_half", "cont_half", "full"]
    assert P.modes["test"]["moves"] is False and all(P.modes[m]["moves"] for m in ("step_half", "cont_half", "full"))
    n09, n15 = P.scripts["nov09"], P.scripts["nov15"]
    assert n09["sha256"] == "f40a4af0a7c3be0e2052c2f7ed20f295c9d33c4de136505b0b75f3a50bd0f705" and n09["path"].endswith("rebel_flap_gr00t/gr00t_real_infer.py")
    assert n09["files"] == {"rebel_fk.py": "3f1c625e5a13c305912801640a1cbfabbb9f28ea5e2ba0e645e4f3d654919186"} and n09["features"] == ()
    assert n15["sha256"] == "2f1f7e1016526a503695505448f29ca20d70a5f268e673665a1012574166ed1d" and set(n15["files"]) == {"rebel_fk.py", "flap_monitor.py"}
    assert n15["features"] == ("goal_onehot", "start_pose") and "placeholder" in n15["note"] and n15["path"].endswith("run_as_received/gr00t_real_infer.py")
    assert [P.models[m]["script"] for m in RC] == ["nov09"] * 4 and P.models[NEW]["script"] == "nov15"
    assert set(P.models) == set(RC) | {NEW}
    assert P.models["mocap_right_flaps_segmented_eef"]["flaps"] and not P.models[WP]["flaps"]
    assert P.python.endswith("venvs/gr00t_client/bin/python3") and P.default_script == "nov09"


@pytest.mark.parametrize("mut,frag", [
    (lambda d: d.update(extra=1), "unknown top-level"),
    (lambda d: d["scripts"]["nov09"].update(sha256="abc"), "sha256"),
    (lambda d: d["scripts"]["nov09"].update(path="relative.py"), "absolute"),
    (lambda d: d["scripts"]["nov09"].update(bogus=1), "scripts.nov09 must be"),
    (lambda d: d.pop("scripts"), "scripts must"),
    (lambda d: d.update(default_script="nope"), "default_script"),
    (lambda d: d.pop("python"), "python must"),
    (lambda d: d["scripts"]["nov15"]["files"].update({"sub/x.py": "0" * 64}), "plain Python file name"),
    (lambda d: d["scripts"]["nov15"]["files"].update({"../x.py": "0" * 64}), "plain Python file name"),
    (lambda d: d["scripts"]["nov15"]["files"].update({"x.txt": "0" * 64}), "plain Python file name"),
    (lambda d: d["scripts"]["nov15"]["files"].update({"x.py": "abc"}), "64 lowercase hex"),
    (lambda d: d["scripts"]["nov15"]["files"].update({"gr00t_real_infer.py": "0" * 64}), "the script itself"),
    (lambda d: d["scripts"]["nov15"].update(features=["bogus"]), "features"),
    (lambda d: d["scripts"]["nov15"].update(note=""), "note"),
    (lambda d: d["scripts"].update({"Bad Name": d["scripts"]["nov09"]}), "bad script name"),
    (lambda d: d["models"][WP].update(script="nope"), "is not one of the scripts"),
    (lambda d: d["models"][NEW].update(script="nov09"), "goal_onehot feature"),
    (lambda d: d["models"][NEW].update(flaps=False), "needs flaps: true"),
    (lambda d: d["models"][NEW].update(args=["--model-type", "clean", "--goal-onehot"]), "needs --model-type segmented"),
    (lambda d: d["models"][NEW].update(args=["--model-type", "segmented", "--goal-onehot", "--instruction", "x"]), "exclude each other"),
    (lambda d: d["models"][WP].update(args=["--model-type", "clean", "--max-steps", "0"]), "--max-steps needs"),
    (lambda d: d["models"][WP].update(args=["--model-type", "clean", "--max-steps", "5", "--max-steps", "6"]), "twice"),
    (lambda d: d["modes"]["test"].update(moves=True), "moves must be true exactly"),
    (lambda d: d["modes"]["full"].update(moves=False), "moves must be true exactly"),
    (lambda d: d["modes"]["full"].update(args=["--execute", "--rm-rf"]), "not allowed"),
    (lambda d: d["modes"]["full"].pop("label"), "exactly label"),
    (lambda d: d["modes"].update({"Bad Name": d["modes"]["test"]}), "bad mode name"),
    (lambda d: d["models"][WP].update(args=["--model-type", "weird"]), "--model-type"),
    (lambda d: d["models"][WP].update(args=["--model-type", "clean", "--execute"]), "not allowed"),
    (lambda d: d["models"][WP].update(flaps="yes"), "flaps"),
    (lambda d: d["models"][WP].update(guide_dir="relative"), "guide_dir"),
    (lambda d: d["models"][WP].update(args=["--model-type", "clean", "--instruction", "x {run_dir}"]), "run_dir"),
    (lambda d: d["models"][WP].update(unknown=1), "mapping with args"),
    (lambda d: d.update(models={}), "models must"),
])
def test_profile_validation_fails_closed(mut, frag):
    d = copy.deepcopy(shipped_data())
    mut(d)
    with pytest.raises(S.ProfileError, match=frag):
        S.parse_profiles(d)


def test_an_unreadable_profile_file_is_an_error(tmp_path):
    with pytest.raises(S.ProfileError):
        S.load_profiles(tmp_path / "nope.yaml")
    (tmp_path / "bad.yaml").write_text("a: [1, 2")
    with pytest.raises(S.ProfileError):
        S.load_profiles(tmp_path / "bad.yaml")


# ---------------------------------------------------------------------------------------------------------------- targets
def test_allow_script_runs_is_a_checked_optional_bool_default_false_and_the_committed_file_sets_it_for_mock_and_real():
    tg = T.load_targets(T.DEFAULT_CONFIG)
    assert tg["mock"].allow_script_runs is True and tg["real"].allow_script_runs is True
    assert tg["real"].allow_motion is False                       # the hub's own replay engine stays off on the real target
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    del raw["targets"]["mock"]["allow_script_runs"]
    assert T.parse_targets(raw)["mock"].allow_script_runs is False
    raw["targets"]["mock"]["allow_script_runs"] = "yes"
    with pytest.raises(T.TargetError, match="allow_script_runs"):
        T.parse_targets(raw)


# ---------------------------------------------------------------------------------------------------------------- argv
def expected_argv(model, mode_args, names=None, port=5599, run_dir="RD", flaps=None):
    n = {"joint_states_topic": "/joint_states", "arm_prefix": "arm_right_", "head_topic": "/camera/color/image_raw/compressed",
         "wrist_topic": "/arm_right/gripper_camera/image_raw/compressed", "controller": "/arm_right_trajectory_controller/follow_joint_trajectory"}
    n.update(names or {})
    P = shipped_data()["models"][model]["args"]
    out = list(P) + ["--joint-states-topic", n["joint_states_topic"], "--arm-prefix", n["arm_prefix"], "--head-topic", n["head_topic"],
                     "--wrist-topic", n["wrist_topic"], "--controller", n["controller"], "--port", str(port), "--log-dir", f"{run_dir}/real_infer_logs"]
    if flaps:
        out += ["--goal-sequence", ",".join(flaps)]
    return out + [a.replace("{run_dir}", run_dir) for a in mode_args]


@pytest.mark.parametrize("model", list(RC))
@pytest.mark.parametrize("mode", ["test", "step_half", "cont_half", "full"])
def test_argv_of_every_model_and_mode(make, model, mode):
    r = make(server=lambda: ready(model))
    pv = r.preview(spec(model, "mock", mode))
    assert pv["problems"] == [] and pv["ok"] is True
    margs = shipped_data()["modes"][mode]["args"]
    flaps = ["LidFront"] if model in ("mocap_right_flaps_segmented_eef", "new_mocap_flaps_segmented_rebel_lid_eef") else None
    assert pv["argv"][0] == sys.executable and pv["argv"][1] == str(FAKE)
    assert pv["argv"][2:] == expected_argv(model, margs, port=5599, run_dir=pv["run_dir"], flaps=flaps)
    assert pv["cwd"] == str(FAKE.parent)
    assert pv["env"] == {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}
    assert pv["moves"] is (mode != "test")
    assert shlex.split(pv["command_line"].split("&& ", 1)[1])[2:] == pv["argv"]        # the one copyable line is the argv, quoted


def test_flaps_and_speed_are_applied_and_validated(make):
    r = make(server=lambda: ready("mocap_right_flaps_segmented_eef"))
    pv = r.preview(spec("mocap_right_flaps_segmented_eef", "mock", "cont_half", flaps=["LidRight", "LidFront"], speed=0.25))
    i = pv["argv"].index("--goal-sequence")
    assert pv["argv"][i + 1] == "LidRight,LidFront"
    assert pv["argv"][pv["argv"].index("--speed-scale") + 1] == "0.25"
    one = r.preview(spec("mocap_right_flaps_segmented_eef", "mock", "step_half", speed=1.0))["argv"]
    assert one[one.index("--speed-scale") + 1] == "1.0"
    for bad, frag in [(dict(flaps=["LidFront"]), "no flap choice"), (dict(speed=0.3), "speed must be"), (dict(speed=True), "speed must be"),
                      (dict(mode="full", speed=0.5), "no --speed-scale"), (dict(mode="test", speed=0.5), "no --speed-scale")]:
        sp = spec(WP, "mock", "step_half")
        sp.update(bad)
        with pytest.raises(S.ScriptRunError, match=frag):
            r.preview(sp)
    for flaps in ([], ["LidFront", "LidFront"], ["LidUp"], "LidFront", [1]):
        with pytest.raises(S.ScriptRunError, match="flaps must be"):
            r.preview(spec("mocap_right_flaps_segmented_eef", "mock", "test", flaps=flaps))


def test_names_ros_and_domain_rules_real_editable_mock_fixed(make):
    r = make()
    names = {"joint_states_topic": "/js", "arm_prefix": "arm_x_", "head_topic": "/h/compressed", "wrist_topic": "/w", "controller": "/c/follow_joint_trajectory"}
    pv = r.preview(spec(WP, "real", "test", names=names, ros={"domain_id": 188, "localhost_only": 0}))
    assert pv["argv"][2:] == expected_argv(WP, shipped_data()["modes"]["test"]["args"], names=names, run_dir=pv["run_dir"])
    assert pv["env"] == {"ROS_DOMAIN_ID": "188", "ROS_LOCALHOST_ONLY": "0"} and pv["ros_editable"] and pv["names_editable"]
    assert pv["defaults"]["head_topic"] == "/camera/color/image_raw/compressed" and pv["defaults"]["arm_prefix"] == "arm_right_"
    default = r.preview(spec(WP, "real", "test"))
    assert default["env"] == {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "1"}              # what the file says; the form can edit it
    mock = r.preview(spec(WP, "mock", "test"))
    assert not mock["ros_editable"] and not mock["names_editable"]
    for bad, frag in [(dict(names={"head_topic": "no slash"}), "names.head_topic"), (dict(names={"arm_prefix": "arm_right"}), "names.arm_prefix"),
                      (dict(names={"controller": "/c/other"}), "names.controller"), (dict(names={"x": "/y"}), "names must be"),
                      (dict(names={"head_topic": 5}), "must be a text"), (dict(ros={"domain_id": 999}), "domain_id"),
                      (dict(ros={"domain_id": True}), "domain_id"), (dict(ros={"localhost_only": 2}), "localhost_only"), (dict(ros={"x": 1}), "ros must be")]:
        sp = spec(WP, "real", "test")
        sp.update(bad)
        with pytest.raises(S.ScriptRunError, match=frag):
            r.preview(sp)
    with pytest.raises(S.ScriptRunError, match="fixed on the mock"):
        r.preview(spec(WP, "mock", "test", names={"head_topic": "/other"}))
    with pytest.raises(S.ScriptRunError, match="fixed on the mock"):
        r.preview(spec(WP, "mock", "test", ros={"domain_id": 5}))
    assert r.preview(spec(WP, "mock", "test", names=r.preview(spec(WP, "mock", "test"))["defaults"]))["ok"]        # the unchanged defaults are accepted


def test_the_wp_by_rounds_argv_matches_the_guides_run_infer_sh_line_by_line(make):
    """The colleague's run_infer.sh passes (before "$@") exactly the tokens the hub builds; the names are the file's own values."""
    f = DRIVE_GUIDE / "run_infer.sh"
    if not f.is_file():
        pytest.skip("the drive with the colleague's guide is not mounted")
    text = f.read_text()
    var = {k: v for k, v in (ln.split("=", 1) for ln in text.splitlines() if ln[:1].isupper() and "=" in ln and ln.split("=", 1)[0].isidentifier())}
    var = {k: v.strip().strip('"') for k, v in var.items()}
    exec_block = text.split("exec ", 1)[1].split('"$@"')[0].replace("\\\n", " ")
    toks = []
    for t in shlex.split(exec_block):
        for k in sorted(var, key=len, reverse=True):
            t = t.replace("$" + k, var[k].replace("$HOME", os.path.expanduser("~")))
        toks.append(t)
    assert toks[0].endswith("python3") and toks[1] == "gr00t_real_infer.py"
    names = {"joint_states_topic": var["JOINT_STATES_TOPIC"], "arm_prefix": var["ARM_PREFIX"], "head_topic": var["HEAD_TOPIC"],
             "wrist_topic": var["WRIST_TOPIC"], "controller": var["CONTROLLER"]}
    pv = make().preview(spec(WP, "real", "step_half", names=names))
    mine = pv["argv"][2:]
    theirs = toks[2:]
    for i, tok in enumerate(theirs):                               # line by line: every token of run_infer.sh is where the hub puts it
        assert mine[i] == tok, f"token {i}: hub {mine[i]!r} != run_infer.sh {tok!r}"
    assert mine[len(theirs):len(theirs) + 4] == ["--port", "5599", "--log-dir", f"{pv['run_dir']}/real_infer_logs"]
    assert mine[len(theirs) + 4:] == ["--execute", "--step", "--speed-scale", "0.5", "--go-start"]          # the guide's "Step 8" line


def test_the_guides_four_commands_are_the_four_modes():
    f = DRIVE_GUIDE / "run_infer.sh"
    expected = {"test": "--snapshot snap", "step_half": "--execute --step --speed-scale 0.5 --go-start", "cont_half": "--execute --speed-scale 0.5 --go-start",
                "full": "--execute --go-start"}
    P = S.load_profiles()
    for m, args in expected.items():
        got = " ".join(a.replace("{run_dir}/snap", "snap") for a in P.modes[m]["args"])
        assert got == args
    if f.is_file():
        for args in expected.values():
            assert f"./run_infer.sh {args}" in f.read_text()


# ---------------------------------------------------------------------------------------------------------------- refusals
def dg(r, sp):
    """The spec_digest of the preview of ``sp`` (what the page sends back with a confirmed start)."""
    return r.preview(sp)["spec_digest"]


def codes(fn, *a, **kw):
    with pytest.raises(S.ScriptRunError) as e:
        fn(*a, **kw)
    return e.value


def test_malformed_and_unknown_requests_are_refused_with_the_right_status(make):
    r = make()
    assert codes(r.preview, "x").status == 400
    assert codes(r.preview, dict(spec(), extra=1)).status == 400
    assert codes(r.preview, spec(model=None)).status == 400
    e = codes(r.preview, spec(model="some_other_model"))
    assert e.status == 404 and e.extra.get("no_profile") and "no script-run profile" in e.message
    assert codes(r.preview, spec(target="nope")).status == 404
    assert codes(r.preview, spec(mode="nope")).status == 400
    r2 = S.ScriptRunner(None, "/nonexistent-store", {}, models_list, lambda: ready(), problem="bad file")
    assert "script runs are not available: bad file" in codes(r2.preview, spec()).message
    assert r2.status()["available"] is False


def test_blocking_problems_are_listed_and_start_refuses_with_a_clear_sentence(make, tmp_path):
    cases = []
    r = make(server=lambda: {"state": "idle"})
    cases.append((r, "no inference server is ready"))
    r = make(server=lambda: ready("mocap_right_all_flaps_10ep_eef", checkpoint="ckpt-A"))
    cases.append((r, "is for model 'mocap_right_all_flaps_10ep_eef'"))
    r = make(server=lambda: ready(port=None))
    cases.append((r, "reports no port"))
    r = make(others=lambda: "a hub robot job (replay or model run) is active: stop it first")
    cases.append((r, "hub robot job"))
    r = make(env={"AMENT_PREFIX_PATH": ""})
    cases.append((r, "ROS is not sourced"))
    for runner, frag in cases:
        pv = runner.preview(spec())
        assert pv["ok"] is False and any(frag in p for p in pv["problems"]), (frag, pv["problems"])
        assert frag in codes(runner.start, spec()).message
        assert not runner.active()
    P = fake_data()
    P["python"] = str(tmp_path / "no-python")
    r = make(profiles=S.parse_profiles(P))
    assert "python of the client environment not found" in codes(r.start, spec()).message


def test_the_server_check_names_the_checkpoint_that_runs(make):
    r = make(server=lambda: ready("mocap_right_all_flaps_10ep_eef", identity={"checkpoint": "/x/checkpoint-3200"}))
    msg = codes(r.start, spec()).message
    assert "checkpoint /x/checkpoint-3200" in msg and "not 'wp_by_rounds_v21_eef'" in msg


def test_sha256_mismatch_and_missing_script_are_refused(make, tmp_path):
    script = tmp_path / "gr00t_real_infer.py"
    script.write_text("print('original')\n")
    d = fake_data(script)
    r = make(profiles=S.parse_profiles(d))
    assert r.preview(spec())["ok"]
    script.write_text("print('patched')\n")                         # another file than the tested one
    pv = r.preview(spec())
    assert not pv["ok"] and "not the tested" in pv["problems"][0] and "refusing to run another file" in pv["problems"][0]
    assert "refusing to run another file" in codes(r.start, spec()).message
    assert not (tmp_path / "store" / "script_runs").exists()
    script.unlink()                                                # drive not mounted
    assert "is not readable (is the drive mounted?)" in codes(r.start, spec()).message
    # rebel_fk.py next to the script is checked too
    d["scripts"]["nov09"]["files"] = {"rebel_fk.py": "0" * 64}
    script.write_text("print('original')\n")
    d["scripts"]["nov09"]["sha256"] = S.sha256_of(str(script))
    (tmp_path / "rebel_fk.py").write_text("x = 1\n")
    r = make(profiles=S.parse_profiles(d))
    assert "rebel_fk.py next to the script has sha256" in codes(r.start, spec()).message
    (tmp_path / "rebel_fk.py").unlink()
    assert "rebel_fk.py next to the script is not readable" in codes(r.start, spec()).message


def test_a_mode_that_moves_needs_the_target_flag_the_confirmation_and_is_refused_otherwise(make):
    tg = T.load_targets(T.DEFAULT_CONFIG)
    import dataclasses
    tg["mock"] = dataclasses.replace(tg["mock"], allow_script_runs=False)
    r = make(targets=tg)
    pv = r.preview(spec(mode="step_half"))
    assert not pv["ok"] and "does not allow script runs that move the arm" in pv["problems"][0]
    assert "allow_script_runs" in codes(r.start, spec(mode="step_half"), True).message
    assert r.preview(spec(mode="test"))["ok"]                      # the not-moving test is allowed on any target
    assert wait_started(r, spec(mode="test"))
    r.stop()
    wait_finished(r)
    r = make()
    before = sorted(os.listdir(r.base_dir))
    e = codes(r.start, spec(mode="step_half"))
    assert e.status == 409 and e.extra.get("needs_confirmation") and "needs the confirmation" in e.message
    assert codes(r.start, spec(mode="step_half"), "yes").status == 409     # only the boolean true counts
    assert codes(r.start, spec(mode="step_half"), 1).status == 409
    assert not r.active() and sorted(os.listdir(r.base_dir)) == before          # a refused start creates no run folder


def wait_started(r, sp, **kw):
    out = r.start(sp, **kw)
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "the first output")
    return out


# ---------------------------------------------------------------------------------------------------------------- process
def test_the_script_runs_on_a_pty_in_its_own_session_with_the_ros_environment_and_the_record(make, tmp_path):
    mark = tmp_path / "mark"
    r = make(env={"FAKE_MARK_DIR": str(mark), "ROS_DOMAIN_ID": "77", "ROS_LOCALHOST_ONLY": "0", "ROS_DISCOVERY_SERVER": "1.2.3.4:1"})
    out = r.start(spec(mode="test"), generation=1)
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "the prompt")
    env = json.loads((mark / "env.json").read_text())
    assert env == {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}                       # the target's values, never the inherited ones
    tty = json.loads((mark / "tty.json").read_text())
    assert tty["stdin"] and tty["stdout"] and tty["cwd"] == str(FAKE.parent)
    assert tty["pgid"] == tty["sid"] == r.proc.pid != os.getpgrp()                           # its own session and group
    argv = json.loads((mark / "argv.json").read_text())
    assert argv[1:] == r.status(0)["argv"][2:]
    assert (Path(out["run_dir"]) / "snap" / "head.png").is_file()
    r.stop()
    st = wait_finished(r)
    rec = json.loads((Path(out["run_dir"]) / "command.json").read_text())
    for k in ("argv", "cwd", "env", "target", "model_id", "server", "mode", "started_iso", "ended_iso", "exit_code", "end_kind", "ended_by", "keys", "script"):
        assert k in rec, k
    assert rec["model_id"] == WP and rec["target"] == "mock" and rec["mode"] == "test" and rec["server"]["port"] == 5599
    assert rec["server"]["identity"] == {"checkpoint": "ckpt-6000"} and rec["env"] == {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}
    assert rec["exit_code"] == 130 and rec["end_kind"] == "stopped" and "Stop now (Ctrl+C)" in rec["ended_by"] and rec["state"] == "finished"
    assert (Path(out["run_dir"]) / "console.log").read_text().startswith("[fake_infer]")
    assert "Ctrl-C" in (Path(out["run_dir"]) / "console.log").read_text()
    assert (Path(out["run_dir"]) / "real_infer_logs" / "real_infer_fake.jsonl").is_file()
    assert st["snap"] == ["head.png", "wrist_right.png"]
    assert sorted(p.name for p in Path(out["run_dir"]).parent.iterdir()) == [out["run_id"], S.LAST_SETTINGS_FILE]  # nothing else is written (the last settings are remembered, 2026-11-17)


def test_prompts_without_a_newline_are_visible_and_the_prompt_flag_follows_them(make):
    r = make()
    r.start(spec(mode="test"))
    st = wait_for(lambda: (lambda s: s if s["prompt"] else None)(r.status(0)), 8, "the prompt flag")
    assert st["prompt"].strip().startswith("Press Enter") and not st["out"]["text"].endswith("\n")
    r.key("enter")
    wait_for(lambda: "tick" in r.status(0)["out"]["text"], 8, "output after Enter")
    assert r.status(0)["prompt"] is None


def test_keys_are_written_as_the_script_expects_and_recorded(make):
    r = make(server=lambda: ready("mocap_right_flaps_segmented_eef"))
    out = r.start(spec("mocap_right_flaps_segmented_eef", mode="test"))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "the prompt")
    r.key("enter")
    wait_for(lambda: "key ''" in r.status(0)["out"]["text"], 8, "Enter received as an empty line")
    r.key("n")
    wait_for(lambda: "next flap" in r.status(0)["out"]["text"], 8, "n received")
    r.key("q")
    st = wait_finished(r)
    assert "stopping on q" in st["out"]["text"] and st["exit_code"] == 0 and st["end_kind"] == "finished" and "ended by itself" in st["ended_by"]
    assert [k["key"] for k in st["keys"]] == ["enter", "n", "q"] and all(k["t_rel_s"] >= 0 for k in st["keys"])
    assert [k["key"] for k in json.loads((Path(out["run_dir"]) / "command.json").read_text())["keys"]] == ["enter", "n", "q"]
    assert codes(r.key, "enter").status == 409                     # nothing runs any more


def test_key_refusals(make):
    r = make()
    assert "no script run is running" in codes(r.key, "enter").message
    r.start(spec(WP, mode="test"), generation=1)
    assert codes(r.key, "x", 1).status == 400
    assert "n (next flap) is for models with a flap choice" in codes(r.key, "n", 1).message
    assert "holds its keys" in codes(r.key, "enter", 2).message
    assert r.key("enter", 1)["key"] == "enter"
    r.stop()
    assert "being stopped" in codes(r.key, "q", 1).message or "no script run" in codes(r.key, "q", 1).message
    wait_finished(r)


def test_output_offsets_are_incremental_and_keep_the_whole_run(make):
    r = make()
    r.start(spec(mode="test"))
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "first output")
    a = r.status(0)["out"]
    b = r.status(a["to"])["out"]
    assert b["from"] == a["to"] and b["text"] == "" or b["text"].startswith(a["text"][-0:] or "")
    r.key("enter")
    wait_for(lambda: r.status(a["to"])["out"]["to"] > a["to"], 8, "more output")
    c = r.status(a["to"])["out"]
    full = r.status(0)["out"]
    assert full["text"] == a["text"] + c["text"][: len(full["text"]) - len(a["text"])]       # the page's accumulated text is the prefix of the whole
    assert c["from"] == a["to"] and not c["reset"] and r.status("junk")["out"]["from"] == 0 and r.status(-5)["out"]["from"] == 0
    r.stop()
    wait_finished(r)
    assert r.status(0)["out"]["text"].startswith(a["text"])        # a finished run keeps its output for the page


def test_the_output_cap_drops_the_head_in_memory_and_says_so(make, monkeypatch):
    monkeypatch.setattr(S, "OUT_CAP_CHARS", 60)
    r = make()
    r.start(spec(mode="test"))
    wait_for(lambda: r.status(0)["out"]["base"] > 0, 8, "the cap to bite")
    o = r.status(0)["out"]
    assert o["reset"] is True and o["from"] == o["base"]
    r.stop()
    wait_finished(r)


def test_stop_sends_ctrl_c_once_and_is_idempotent_and_a_second_run_can_follow(make):
    r = make(env={"FAKE_INT_DELAY": "0.3"})
    assert r.stop()["message"] == "no script run is active"
    r.start(spec(mode="test"))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    first = r.stop()
    assert first["signalled"] is True
    assert r.status(0)["state"] == "stopping"
    assert r.stop()["signalled"] is False and "already sent" in r.stop()["message"]
    st = wait_finished(r)
    assert st["end_kind"] == "stopped" and st["exit_code"] == 130 and "trajectory cancelled" in st["out"]["text"]
    assert not r.active()
    r.start(spec(mode="test"))                                     # the next run starts with a fresh output
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "output of run two")
    assert r.status(0)["run_id"] != st["run_id"] and "Ctrl-C" not in r.status(0)["out"]["text"]
    r.stop()
    wait_finished(r)


def test_stop_escalates_to_sigterm_then_sigkill_and_says_so_in_words(make):
    r = make(env={"FAKE_IGNORE_INT": "1", "FAKE_IGNORE_TERM": "1"}, int_grace_s=0.4, term_grace_s=0.4)
    r.start(spec(mode="test"))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    r.stop()
    st = wait_for(lambda: (lambda s: s if s["note"] and "SIGTERM was sent" in s["note"] else None)(r.status(0)), 8, "the SIGTERM note")
    assert "the script did not exit after Ctrl+C" in st["note"] and "press the E-stop if the arm moves" in st["note"]
    assert "a trajectory that was already sent may still finish" in st["note"]
    st = wait_finished(r)
    assert st["end_kind"] == "killed" and st["exit_code"] == -9 and "SIGKILL" in st["ended_by"] and "E-stop" in st["ended_by"]
    rec = json.loads((Path(st["run_dir"]) / "command.json").read_text())
    assert rec["end_kind"] == "killed" and rec["exit_code"] == -9


def test_a_script_that_ignores_ctrl_c_but_not_sigterm_is_ended_by_sigterm(make):
    r = make(env={"FAKE_IGNORE_INT": "1"}, int_grace_s=0.4, term_grace_s=10.0)
    r.start(spec(mode="test"))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    r.stop()
    st = wait_finished(r)
    assert st["end_kind"] == "terminated" and st["exit_code"] == -15 and "SIGTERM" in st["ended_by"] and "E-stop" in st["ended_by"]


def test_a_script_that_exits_at_once_is_recorded_as_failed_with_its_exit_code(make):
    r = make(env={"FAKE_EXIT": "3"})
    r.start(spec(mode="test"))
    st = wait_finished(r)
    assert st["end_kind"] == "failed" and st["exit_code"] == 3 and "exit code 3" in st["ended_by"] and "exiting at once" in st["out"]["text"]
    r = make(env={"FAKE_EXIT": "0"})
    r.start(spec(mode="test"))
    st = wait_finished(r)
    assert st["end_kind"] == "finished" and st["exit_code"] == 0


def test_one_run_at_a_time_and_not_beside_a_hub_robot_job(make):
    busy = {"v": None}
    r = make(others=lambda: busy["v"])
    r.start(spec(mode="test"))
    assert "another script run is active" in codes(r.start, spec(mode="test")).message
    assert r.preview(spec(mode="test"))["ok"] is False
    assert r.active_info()["target"] == "mock" and r.active_info()["moves"] is False
    r.stop()
    wait_finished(r)
    busy["v"] = "a hub robot job (replay or model run) is active: stop it first"
    assert "hub robot job" in codes(r.start, spec(mode="test")).message
    assert r.active_info() is None


def test_a_run_that_moves_stops_when_the_controlling_page_goes_silent_and_records_why(make):
    state = {"gen": 4, "silent": 0.0}
    r = make(probe=lambda: {"generation": state["gen"], "silent_s": state["silent"]}, heartbeat_silence_s=0.5)
    r.start(spec(mode="step_half"), confirmed=True, generation=4, expect_digest=dg(r, spec(mode="step_half")))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    time.sleep(0.4)
    assert r.status(0)["state"] == "running"                       # the heartbeat is fine
    state["silent"] = 0.6
    st = wait_finished(r)
    assert st["end_kind"] == "stopped" and st["stop_requested"]["why"] == "heartbeat" and "stopped answering for more than 0.5 s" in st["ended_by"]
    assert "Ctrl-C" in st["out"]["text"]


def test_a_run_that_moves_stops_when_another_page_takes_control(make):
    state = {"gen": 4}
    r = make(probe=lambda: {"generation": state["gen"], "silent_s": 0.0})
    r.start(spec(mode="cont_half"), confirmed=True, generation=4, expect_digest=dg(r, spec(mode="cont_half")))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    state["gen"] = 5
    st = wait_finished(r)
    assert st["stop_requested"]["why"] == "control_moved" and "another page took over" in st["ended_by"]


def test_a_run_started_without_a_control_generation_is_not_ended_for_a_control_change(make):
    r = make(probe=lambda: {"generation": 7, "silent_s": 0.0})
    r.start(spec(mode="step_half"), confirmed=True, expect_digest=dg(r, spec(mode="step_half")))             # no generation (no ControlLock): only the silence rule applies
    time.sleep(0.5)
    assert r.status(0)["state"] == "running"
    r.stop()
    wait_finished(r)


def test_a_test_run_does_not_need_the_heartbeat(make):
    r = make(probe=lambda: {"generation": 99, "silent_s": 999.0}, heartbeat_silence_s=0.2)
    r.start(spec(mode="test"), generation=1)
    time.sleep(0.8)
    assert r.status(0)["state"] == "running"
    r.stop()
    wait_finished(r)


def test_shutdown_sends_ctrl_c_and_reports_nothing_left(make):
    r = make(env={"FAKE_INT_DELAY": "0.2"})
    r.start(spec(mode="test"))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "prompt")
    assert r.shutdown(5.0) == {"left": False}
    st = r.status(0)
    assert st["state"] == "finished" and st["stop_requested"]["why"] == "hub_shutdown" and "hub was shut down" in st["ended_by"]
    assert "start" and "shutting down" in codes(r.start, spec(mode="test")).message
    assert r.shutdown() == {"left": False}


def test_history_lists_past_runs_newest_first_with_how_they_ended(make):
    cur = {"m": WP}
    r = make(server=lambda: ready(cur["m"]))
    r.start(spec(mode="test"))
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "output")
    r.stop()
    a = wait_finished(r)
    time.sleep(1.1)
    cur["m"] = "mocap_right_all_flaps_10ep_eef"
    r.start(spec("mocap_right_all_flaps_10ep_eef", mode="test"))
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "output")
    r.stop()
    wait_finished(r)
    h = r.history()
    assert [x["model"] for x in h] == ["mocap_right_all_flaps_10ep_eef", WP] and h[1]["run_id"] == a["run_id"]
    assert h[0]["mode"] == "test" and h[0]["end_kind"] == "stopped" and h[0]["target"] == "mock" and h[0]["has_snap"] is True and "Stop now" in h[0]["ended_by"]


def test_media_paths_come_from_the_profile_and_the_run_list_only(make, tmp_path):
    d = fake_data()
    d["models"][WP]["guide_dir"] = str(tmp_path / "guide")
    r = make(profiles=S.parse_profiles(d))
    g = tmp_path / "guide"
    assert r.media_path("guide", model=WP) == str(g / "Guide_EN.html")
    assert r.media_path("ref", model=WP, name="train_head_start.jpg") == str(g / "reference" / "train_head_start.jpg")
    for bad in [("ref", None, WP, "../../etc/passwd"), ("ref", None, WP, "other.jpg"), ("ref", None, "mocap_right_all_flaps_10ep_eef", "train_head_start.jpg"),
                ("guide", None, "nope", None), ("snap", "../x", None, "head.png"), ("snap", "20261115_101010", None, "../../x.png"), ("snap", None, None, "head.png"),
                ("console", "a/b", None, None), ("what", "20261115_101010", WP, "head.png"), ("ref", None, ["x"], "train_head_start.jpg")]:
        assert r.media_path(bad[0], run=bad[1], model=bad[2], name=bad[3]) is None, bad
    assert r.media_path("snap", run="20261115_101010", name="head.png") == str(r.base_dir / "20261115_101010" / "snap" / "head.png")
    assert r.media_path("console", run="20261115_101010_2") == str(r.base_dir / "20261115_101010_2" / "console.log")


def test_detect_stacks_reads_only_ros2_control_node_processes_of_this_user(tmp_path):
    root = tmp_path / "proc"
    for pid, argv0, env in [(101, "/opt/ros/humble/lib/controller_manager/ros2_control_node", "ROS_DOMAIN_ID=15\0ROS_LOCALHOST_ONLY=0\0PATH=/x\0"),
                            (102, "/usr/bin/python3", "ROS_DOMAIN_ID=9\0"), (103, "ros2_control_node", "PATH=/x\0")]:
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes((argv0 + "\0--ros-args\0").encode())
        (d / "environ").write_bytes(env.encode())
    (root / "self").mkdir()
    got = S.detect_stacks(str(root))
    assert got == [{"pid": 101, "ros_domain_id": "15", "ros_localhost_only": "0"}, {"pid": 103, "ros_domain_id": None, "ros_localhost_only": None}]
    assert S.detect_stacks(str(root), uid=os.getuid() + 1) == []
    assert S.detect_stacks(str(tmp_path / "missing")) == []


def test_the_preview_lists_checks_modes_targets_guide_and_the_stacks(make, tmp_path):
    root = tmp_path / "proc"
    d = root / "7"
    d.mkdir(parents=True)
    (d / "cmdline").write_bytes(b"/x/ros2_control_node\0")
    (d / "environ").write_bytes(b"ROS_DOMAIN_ID=15\0ROS_LOCALHOST_ONLY=0\0")
    r = make(proc_root=str(root))
    pv = r.preview(spec(WP, "real", "step_half"))
    assert [m["id"] for m in pv["profile"]["modes"]] == ["test", "step_half", "cont_half", "full"]
    assert [m["moves"] for m in pv["profile"]["modes"]] == [False, True, True, True] and pv["profile"]["flaps"] is False
    assert pv["stacks"] == [{"pid": 7, "ros_domain_id": "15", "ros_localhost_only": "0"}]
    assert {t["name"] for t in pv["targets"]} == {"mock", "real"} and pv["needs_confirmation"] is True and pv["guide"] is None
    assert {c["id"] for c in pv["checks"]} >= {"server", "script", "python", "ros_env", "one_run", "no_job", "target_flag", "ros_domain", "cameras"} - {"cameras"}
    assert pv["target_ros"] == {"ros_domain_id": 11, "ros_localhost_only": 1}
    assert [c["id"] for c in pv["checks"] if not c["ok"]] == ["ros_stack", "names_on_robot"]                  # E: a warning (found 15 / 0, wanted 11 / 1), not a block


# ================================================================================================= 2026-11-16: script versions, run options, foreign server
NEW_RC = "rollout_config_right_new_mocap_norm_eef.yaml"
NEW_ARGS_TOKENS = ["--model-type", "segmented", "--goal-onehot"]


def new_models(tmp_path=None, steps=None):
    ml = models_list()
    ml.append({"id": NEW, "arm": "right", "backend": "groot", "steps": steps or [],
               "inference_profiles": [{"kind": "rollout_config", "name": NEW_RC, "file": str(GROOT / NEW_RC)}]})
    return ml


@pytest.fixture
def make_new(tmp_path):
    made = []

    def f(profiles=None, server=None, steps=None, **kw):
        r = S.ScriptRunner(profiles or fake_profiles(), tmp_path / "store", T.load_targets(T.DEFAULT_CONFIG), lambda: new_models(steps=steps),
                           server or (lambda: ready(NEW)), lambda: None, lambda: {"generation": 1, "silent_s": 0.0},
                           base_env=dict(BASE_ENV), int_grace_s=0.5, term_grace_s=0.5, monitor_s=0.05, **kw)
        made.append(r)
        return r
    yield f
    for r in made:
        try:
            if r.proc is not None:
                r.proc.shutdown(int_grace=0.5, term_grace=0.5)
        except Exception:                                          # noqa: BLE001
            pass


def test_the_four_old_models_come_out_token_for_token_as_before(make):
    """Regression: the commands of the four models on the 9 Nov script are exactly what they were before script versions existed."""
    wp = ["--model-type", "clean", "--instruction", "open the front, back and right flaps of the cardboard box", "--max-steps", "3500"]
    tail = ["--joint-states-topic", "/joint_states", "--arm-prefix", "arm_right_", "--head-topic", "/camera/color/image_raw/compressed",
            "--wrist-topic", "/arm_right/gripper_camera/image_raw/compressed", "--controller", "/arm_right_trajectory_controller/follow_joint_trajectory",
            "--port", "5599", "--log-dir"]
    mode = ["--execute", "--speed-scale", "0.5", "--go-start"]
    want = {WP: wp, "mocap_right_all_flaps_10ep_eef": ["--model-type", "clean"],
            "mocap_right_flaps_segmented_eef": ["--model-type", "segmented"], "new_mocap_flaps_segmented_rebel_lid_eef": ["--model-type", "segmented"]}
    for mid, margs in want.items():
        r = make(server=lambda mid=mid: ready(mid))
        pv = r.preview(spec(mid, "mock", "cont_half"))
        flaps = ["--goal-sequence", "LidFront"] if "segmented" in margs else []
        assert pv["argv"] == [sys.executable, str(FAKE), *margs, *tail, f"{pv['run_dir']}/real_infer_logs", *flaps, *mode], mid
        assert pv["script"]["name"] == "nov09" and pv["options"]["go_start"] is True and "--goal-onehot" not in pv["argv"] and not any(a.startswith("--start-pose") for a in pv["argv"])


def test_the_new_model_command_has_the_goal_onehot_flag_and_the_other_script(make_new):
    r = make_new()
    pv = r.preview(spec(NEW, "real", "cont_half", flaps=["LidBack"]))
    assert pv["ok"], pv["problems"]
    assert next(c for c in pv["checks"] if c["id"] == "script")["text"].startswith("the script is the tested file (script version 15 Nov 2026")
    a = pv["argv"]
    assert a[2:5] == NEW_ARGS_TOKENS and a.count("--goal-onehot") == 1 and "--instruction" not in a
    assert a[a.index("--goal-sequence") + 1] == "LidBack" and a[a.index("--speed-scale") + 1] == "0.5" and "--go-start" in a and "--execute" in a
    assert pv["script"]["name"] == "nov15" and pv["script"]["features"] == ["goal_onehot", "start_pose"] and "placeholder" in pv["script"]["note"]
    assert pv["options"] == {"go_start": True, "max_steps": 1500, "max_steps_from": "script default", "speed_scale": 0.5, "start_pose": None, "first_motion": "training_start"}
    assert any(c["id"] == "script_note" and not c["blocking"] and not c["ok"] and "placeholder" in c["text"] for c in pv["checks"])      # a limitation is not "ok", and it does not block
    assert pv["profile"]["start_pose"] is True and pv["profile"]["goal_onehot"] is True


def test_the_mock_camera_prerequisite_is_a_note_not_a_passed_check(make_new):
    """note_mock is a prerequisite (round 3): ok False, not blocking, short text; script_note is the same kind.  Neither may land under "N checks ok"."""
    r = make_new()
    pv = r.preview(spec(NEW, "mock", "test"))
    assert pv["ok"], pv["problems"]
    nm = next(c for c in pv["checks"] if c["id"] == "note_mock")
    assert nm["ok"] is False and nm["blocking"] is False
    assert nm["text"] == "Needs images on both camera topics; the terminal script does not start camera playback."
    sn = next(c for c in pv["checks"] if c["id"] == "script_note")
    assert sn["ok"] is False and sn["blocking"] is False
    assert not any(c["id"] in ("note_mock", "script_note") and c["ok"] for c in pv["checks"])
    pr = r.preview(spec(NEW, "real", "test"))
    assert not any(c["id"] == "note_mock" for c in pr["checks"])                                 # a real target has no mock camera note


def test_script_version_is_per_model_and_the_run_record_has_its_name_path_and_hashes(make_new, tmp_path):
    d = fake_data()
    other = tmp_path / "nov15" / "gr00t_real_infer.py"
    other.parent.mkdir()
    other.write_text("print('nov15')\n")
    (other.parent / "rebel_fk.py").write_text("fk = 1\n")
    d["scripts"]["nov15"].update(path=str(other), sha256=S.sha256_of(str(other)), files={"rebel_fk.py": S.sha256_of(str(other.parent / "rebel_fk.py"))})
    r = make_new(profiles=S.parse_profiles(d), server=lambda: ready(WP))
    assert r.preview(spec(WP, "mock", "test"))["argv"][1] == str(FAKE)                                   # old model: nov09
    r2 = make_new(profiles=S.parse_profiles(d))
    pv = r2.preview(spec(NEW, "mock", "test"))
    assert pv["argv"][1] == str(other) and pv["cwd"] == str(other.parent) and pv["ok"]
    r2.start(spec(NEW, "mock", "test"))
    rec = json.loads((Path(r2.status(0)["run_dir"]) / "command.json").read_text())
    assert rec["script"]["name"] == "nov15" and rec["script"]["path"] == str(other) and rec["script"]["sha256"] == S.sha256_of(str(other))
    assert rec["script"]["files"] == {"rebel_fk.py": S.sha256_of(str(other.parent / "rebel_fk.py"))} and rec["options"]["first_motion"] is None


def test_every_pinned_file_is_checked_and_the_sentence_names_the_file(make_new, tmp_path):
    d = fake_data()
    folder = tmp_path / "scr"
    folder.mkdir()
    script = folder / "gr00t_real_infer.py"
    script.write_text("print('x')\n")
    files = {"rebel_fk.py": "fk = 1\n", "flap_monitor.py": "class FlapMonitor: pass\n"}
    for n, t in files.items():
        (folder / n).write_text(t)
    d["scripts"]["nov15"].update(path=str(script), sha256=S.sha256_of(str(script)), files={n: S.sha256_of(str(folder / n)) for n in files})
    r = make_new(profiles=S.parse_profiles(d))
    assert r.preview(spec(NEW, "mock", "test"))["ok"]
    (folder / "flap_monitor.py").write_text("class FlapMonitor: ...the colleague's real file\n")           # the placeholder was replaced, the yaml not updated yet
    pv = r.preview(spec(NEW, "mock", "test"))
    assert not pv["ok"] and "flap_monitor.py next to the script has sha256" in pv["problems"][0] and "refusing to run it" in pv["problems"][0]
    assert "flap_monitor.py" in codes(r.start, spec(NEW, "mock", "test")).message and not (tmp_path / "store" / "script_runs").exists()
    d["scripts"]["nov15"]["files"]["flap_monitor.py"] = S.sha256_of(str(folder / "flap_monitor.py"))       # the operator pinned the new hash: no restart needed
    r2 = make_new(profiles=S.parse_profiles(d))
    assert r2.preview(spec(NEW, "mock", "test"))["ok"]
    (folder / "flap_monitor.py").unlink()
    pv = r2.preview(spec(NEW, "mock", "test"))
    assert not pv["ok"] and "flap_monitor.py next to the script is not readable" in pv["problems"][0]
    (folder / "rebel_fk.py").write_text("fk = 2\n")
    (folder / "flap_monitor.py").write_text("class FlapMonitor: ...the colleague's real file\n")
    assert "rebel_fk.py next to the script has sha256" in r2.preview(spec(NEW, "mock", "test"))["problems"][0]


def test_the_profile_file_is_re_read_for_every_preview_so_a_new_hash_needs_no_restart(make_new, tmp_path):
    d = fake_data()
    f = tmp_path / "script_runs.yaml"
    f.write_text(yaml.safe_dump(d))
    r = make_new(profiles=S.load_profiles(f), profiles_loader=lambda: S.load_profiles(f))
    assert r.preview(spec(NEW, "mock", "test"))["ok"]
    d["scripts"]["nov15"]["sha256"] = "0" * 64
    f.write_text(yaml.safe_dump(d))
    assert "not the tested 000000000000" in r.preview(spec(NEW, "mock", "test"))["problems"][0]


def test_an_imported_profile_naming_a_missing_script_is_ignored_with_a_warning_and_one_with_a_script_is_kept(capsys, caplog):
    d = fake_data()
    ok = {"args": ["--model-type", "segmented", "--goal-onehot"], "flaps": True, "script": "nov15"}
    bad = {"args": ["--model-type", "segmented"], "flaps": True, "script": "gone"}
    nofeat = {"args": ["--model-type", "segmented", "--goal-onehot"], "flaps": True, "script": "nov09"}
    P = S.parse_profiles(d, {"imp_ok": ok, "imp_bad": bad, "imp_nofeat": nofeat, "imp_plain": {"args": ["--model-type", "clean"], "flaps": False}})
    warn = capsys.readouterr().err + caplog.text                 # the warning goes to the vla_hub logger (stderr only without pytest's log capture)
    assert P.models["imp_ok"]["script"] == "nov15" and P.models["imp_plain"]["script"] == "nov09"
    assert "imp_bad" not in P.models and "imp_nofeat" not in P.models
    assert "imp_bad" in warn and "is not one of the scripts" in warn and "goal_onehot feature" in warn


# ---- go_start / max_steps / start_pose
def test_go_start_false_removes_the_flag_and_true_is_todays_command(make_new):
    r = make_new()
    on = r.preview(spec(NEW, "mock", "cont_half", go_start=True))["argv"]
    default = r.preview(spec(NEW, "mock", "cont_half"))["argv"]
    off = r.preview(spec(NEW, "mock", "cont_half", go_start=False))
    assert on[2:] == default[2:] and "--go-start" in default and "--go-start" not in off["argv"]
    i = default.index("--go-start")
    assert off["argv"][2:] == default[2:i] + default[i + 1:]                                          # nothing else changed
    assert off["options"]["go_start"] is False and off["options"]["first_motion"] == "none"
    assert "--go-start" not in r.preview(spec(NEW, "mock", "full", go_start=False))["argv"]
    for bad in ("no", 0, 1, [True]):
        with pytest.raises(S.ScriptRunError, match="go_start must be true or false"):
            r.preview(spec(NEW, "mock", "cont_half", go_start=bad))
    with pytest.raises(S.ScriptRunError, match="has no --go-start"):                                  # the test mode has none
        r.preview(spec(NEW, "mock", "test", go_start=False))
    assert r.preview(spec(NEW, "mock", "test"))["options"]["go_start"] is None


def test_max_steps_replaces_the_profile_value_or_is_appended_and_never_doubled(make_new, make):
    r = make_new(server=lambda: ready(WP))
    pv = r.preview(spec(WP, "mock", "cont_half"))
    assert pv["options"]["max_steps"] == 3500 and pv["options"]["max_steps_from"] == "model profile" and pv["argv"].count("--max-steps") == 1
    pv = r.preview(spec(WP, "mock", "cont_half", max_steps=600))
    assert pv["argv"].count("--max-steps") == 1 and pv["argv"][pv["argv"].index("--max-steps") + 1] == "600"
    assert pv["argv"].index("--max-steps") < pv["argv"].index("--joint-states-topic")                    # replaced in place
    assert pv["options"]["max_steps"] == 600 and pv["options"]["max_steps_from"] == "page"
    r2 = make_new()
    pv = r2.preview(spec(NEW, "mock", "cont_half", max_steps=600))
    assert pv["argv"].count("--max-steps") == 1 and pv["argv"][-2:] == ["--max-steps", "600"] and pv["options"]["max_steps_from"] == "page"
    assert "--max-steps" not in r2.preview(spec(NEW, "mock", "cont_half"))["argv"]
    for ok in (1, 20000):
        assert r2.preview(spec(NEW, "mock", "cont_half", max_steps=ok))["ok"]
    for bad in (0, -1, 20001, 1.5, "600", True, [600]):
        with pytest.raises(S.ScriptRunError, match="max_steps must be"):
            r2.preview(spec(NEW, "mock", "cont_half", max_steps=bad))


def test_start_pose_is_one_equals_token_validated_and_only_for_the_script_that_has_it(make_new, make):
    r = make_new()
    q = [0.3, -0.5, 1.25, -1.5, 0.0, 1.6]
    pv = r.preview(spec(NEW, "mock", "cont_half", start_pose=q))
    assert pv["ok"] and "--start-pose=0.3,-0.5,1.25,-1.5,0,1.6" in pv["argv"] and "--start-pose" not in pv["argv"]
    assert pv["argv"].count("--start-pose=0.3,-0.5,1.25,-1.5,0,1.6") == 1
    assert pv["options"]["start_pose"] == q and pv["options"]["first_motion"] == "start_pose"
    shlex.split(pv["command_line"])                                                                  # one copyable line, still one token
    assert any(t == "--start-pose=0.3,-0.5,1.25,-1.5,0,1.6" for t in shlex.split(pv["command_line"].split("&& ", 1)[1]))
    # why the = form: a value that starts with "-0.5," is an unknown option for argparse in the two-token form
    import argparse
    ap = argparse.ArgumentParser(exit_on_error=False)
    ap.add_argument("--start-pose", default=None)
    ap.add_argument("--go-start", action="store_true")
    got = ap.parse_args([a for a in pv["argv"] if a.startswith("--start-pose") or a == "--go-start"])
    assert [float(x) for x in got.start_pose.split(",")] == q
    neg = [-0.5, -0.4, 0.1, -3.0, -1.0, -2.0]
    pv = r.preview(spec(NEW, "mock", "cont_half", start_pose=neg))
    with pytest.raises(argparse.ArgumentError):
        ap.parse_args(["--start-pose", ",".join(S._pose_value(v) for v in neg)])
    assert [float(x) for x in ap.parse_args([a for a in pv["argv"] if a.startswith("--start-pose")]).start_pose.split(",")] == neg
    assert S._pose_value(-0.0) == "0" and S._pose_value(1e-9) == "0" and S._pose_value(0.1234567) == "0.123457"
    # limits: each joint named, edges accepted
    lim = S.JOINT_LIMITS
    assert lim == ((-3.11, 3.11), (-1.38, 2.43), (-1.38, 2.43), (-3.11, 3.11), (-1.64, 1.64), (-3.11, 3.11))
    assert r.preview(spec(NEW, "mock", "cont_half", start_pose=[lo for lo, hi in lim]))["ok"]
    assert r.preview(spec(NEW, "mock", "cont_half", start_pose=[hi for lo, hi in lim]))["ok"]
    for j in range(6):
        for v in (lim[j][0] - 0.01, lim[j][1] + 0.01):
            qq = [0.0] * 6
            qq[j] = v
            with pytest.raises(S.ScriptRunError, match=rf"joint {j + 1} = .* is outside its limits") as e:
                r.preview(spec(NEW, "mock", "cont_half", start_pose=qq))
            assert e.value.status == 400
    for bad in ([0.0] * 5, [0.0] * 7, "0,0,0,0,0,0", [0.0] * 5 + [float("nan")], [0.0] * 5 + [float("inf")], [0.0] * 5 + [True], [0.0] * 5 + ["1"], {}):
        with pytest.raises(S.ScriptRunError, match="start_pose"):
            r.preview(spec(NEW, "mock", "cont_half", start_pose=bad))
    with pytest.raises(S.ScriptRunError, match="needs go_start"):
        r.preview(spec(NEW, "mock", "cont_half", start_pose=q, go_start=False))
    with pytest.raises(S.ScriptRunError, match="has no --go-start"):
        r.preview(spec(NEW, "mock", "test", start_pose=q))
    old = make(server=lambda: ready("mocap_right_flaps_segmented_eef"))                              # the 9 Nov script has no --start-pose
    with pytest.raises(S.ScriptRunError, match="has no --start-pose"):
        old.preview(spec("mocap_right_flaps_segmented_eef", "mock", "cont_half", start_pose=q))
    assert not any(a.startswith("--start-pose") for a in r.preview(spec(NEW, "mock", "cont_half"))["argv"])
    with pytest.raises(S.ScriptRunError, match="unexpected spec field"):
        r.preview(spec(NEW, "mock", "cont_half", start_posee=q))


# ---- last_end_pose
def _fake_run(runner, rid, model=NEW, target="real", moves=True, state="finished", logs=None, ended="2026-11-16T10:00:00"):
    d = runner.base_dir / rid
    (d / "real_infer_logs").mkdir(parents=True)
    (d / "command.json").write_text(json.dumps({"model_id": model, "target": target, "moves": moves, "state": state, "ended_iso": ended}))
    for name, text in (logs or {}).items():
        (d / "real_infer_logs" / name).write_text(text)
    return d


def test_last_end_pose_reads_the_last_q_of_the_newest_finished_moving_run_and_tolerates_a_truncated_line(make_new):
    r = make_new()
    assert r.preview(spec(NEW, "real", "cont_half"))["last_end_pose"] is None                        # no run at all
    line = lambda q: json.dumps({"stage": 0, "q": q, "chunk": [[0.0] * 6] * 8})                      # noqa: E731
    big = line([0.1] * 6) + "\n" + json.dumps({"args": {}}) + "\n" + line([0.2, 0.3, 0.4, 0.5, 0.6, 0.7]) + "\n" + line([0.9] * 6)[:40]      # last line cut off
    _fake_run(r, "20261116_100000", logs={"real_infer_20261116_100000.jsonl": line([9.0] * 6) + "\n"}, ended="old")
    _fake_run(r, "20261116_110000", logs={"real_infer_20261116_110000.jsonl": big}, ended="2026-11-16T11:30:00")
    _fake_run(r, "20261116_120000", model=WP, logs={"real_infer_20261116_120000.jsonl": line([8.0] * 6)})          # another model
    _fake_run(r, "20261116_121000", target="mock", logs={"real_infer_20261116_121000.jsonl": line([8.0] * 6)})     # another target
    _fake_run(r, "20261116_122000", moves=False, logs={"real_infer_20261116_122000.jsonl": line([8.0] * 6)})       # did not move the arm
    _fake_run(r, "20261116_123000", state="running", logs={"real_infer_20261116_123000.jsonl": line([8.0] * 6)})   # not finished
    pv = r.preview(spec(NEW, "real", "cont_half"))
    assert pv["last_end_pose"] == {"q": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "run_id": "20261116_110000", "ended_iso": "2026-11-16T11:30:00", "file": "real_infer_20261116_110000.jsonl"}
    assert r.preview(spec(NEW, "mock", "cont_half"))["last_end_pose"]["run_id"] == "20261116_121000"          # per target
    # the newest matching run without any q: None, not an older run
    _fake_run(r, "20261116_130000", logs={"real_infer_20261116_130000.jsonl": json.dumps({"args": {}}) + "\n"})
    assert r.last_end_pose(NEW, "real") is None
    # a log with a q of the wrong length / not finite is not a pose
    _fake_run(r, "20261116_140000", logs={"real_infer_20261116_140000.jsonl": json.dumps({"q": [1, 2, 3]}) + "\n" + '{"q": [1, 2, 3, 4, 5, NaN]}\n'})
    assert r.last_end_pose(NEW, "real") is None
    # a model on the old script has no start pose: the key is None
    assert make_new(server=lambda: ready(WP)).preview(spec(WP, "real", "cont_half"))["last_end_pose"] is None


def test_last_end_pose_never_follows_a_symlink_out_of_the_hubs_run_folder(make_new, tmp_path):
    r = make_new()
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"q": [0.5] * 6}) + "\n")
    d = _fake_run(r, "20261116_150000")
    (d / "real_infer_logs" / "real_infer_20261116_150000.jsonl").symlink_to(outside)
    assert r.last_end_pose(NEW, "real") is None


# ---- the server check with a server started outside the hub
def foreign_status(model=NEW, step=6000, answers=True, ckpt="/ck/new/checkpoint-6000", port=5555, ident_ckpt=None):
    return {"state": "foreign", "model": None, "port": None, "identity": {}, "stub": False, "can_unload": False, "reason": None,
            "foreign": [{"backend": "groot", "label": "GR00T", "unit": "groot-server", "pid": 77, "port": port, "stop_command": "systemctl --user stop groot-server",
                         "identity": {"checkpoint": ident_ckpt or ckpt, "step": step}, "model": model, "step": step, "answers": answers}]}


def test_a_matching_foreign_server_is_accepted_and_the_port_comes_from_the_backend_config(make_new):
    steps = [{"step": 3000, "path": "/ck/new/checkpoint-3000"}, {"step": 6000, "path": "/ck/new/checkpoint-6000"}]
    r = make_new(server=lambda: foreign_status(port=5599), steps=steps)
    pv = r.preview(spec(NEW, "mock", "cont_half"))
    chk = next(c for c in pv["checks"] if c["id"] == "server")
    assert chk["ok"] and "started outside the hub" in chk["text"] and "checkpoint-6000" in chk["text"] and "5599" in chk["text"]
    assert pv["ok"] and pv["argv"][pv["argv"].index("--port") + 1] == "5599" and pv["server"]["outside"] is True and pv["server"]["port"] == 5599


@pytest.mark.parametrize("st,frag,detail", [
    (lambda: foreign_status(model="mocap_right_flaps_segmented_eef", step=3200, ckpt="/ck/other/checkpoint-3200"), "runs another model (mocap_right_flaps_segmented_eef/checkpoint-3200): use Switch to this model above.",
     "runs model mocap_right_flaps_segmented_eef (checkpoint-3200) (checkpoint path: /ck/other/checkpoint-3200), not 'new_mocap_flaps_norm'"),
    (lambda: foreign_status(model=None, step=None, ckpt="/ck/unknown/checkpoint-5"), "runs another model (unknown/checkpoint-5): use Switch to this model above.",
     "an unknown checkpoint /ck/unknown/checkpoint-5 (checkpoint path: /ck/unknown/checkpoint-5), not 'new_mocap_flaps_norm'"),
    (lambda: foreign_status(answers=False), "does not answer yet", None),
    (lambda: foreign_status(model=NEW, ckpt="/ck/other/checkpoint-1"), "runs another model (new_mocap_flaps_norm/checkpoint-6000)",           # claims the model but the checkpoint is not one of its own
     "(checkpoint path: /ck/other/checkpoint-1), not 'new_mocap_flaps_norm'"),
    (lambda: dict(foreign_status(), foreign=[]), "state: foreign", None),
    (lambda: dict(foreign_status(), foreign=[dict(foreign_status()["foreign"][0], backend="turbovla")]), "of another kind", None),
])
def test_a_foreign_server_that_is_not_verified_to_be_this_models_is_refused_naming_what_runs(make_new, st, frag, detail):
    steps = [{"step": 6000, "path": "/ck/new/checkpoint-6000"}]
    r = make_new(server=st, steps=steps)
    pv = r.preview(spec(NEW, "mock", "cont_half"))
    assert not pv["ok"] and frag in pv["problems"][0], pv["problems"]
    assert frag in codes(r.start, spec(NEW, "mock", "cont_half"), confirmed=True, expect_digest=dg(r, spec(NEW, "mock", "cont_half"))).message and not r.active()
    chk = next(c for c in pv["checks"] if c["id"] == "server")
    if detail:                                                                       # the full path and the stop command are in `detail` (a tooltip), not in the sentence
        assert detail in chk["detail"] and "/ck/" not in pv["problems"][0] and "systemctl" in chk["detail"]
    else:
        assert "detail" not in chk


def test_the_hubs_own_ready_server_rule_is_unchanged(make_new):
    r = make_new(server=lambda: ready("mocap_right_flaps_segmented_eef", identity={"checkpoint": "/x/checkpoint-1"}))
    assert "the loaded server is for model 'mocap_right_flaps_segmented_eef'" in r.preview(spec(NEW, "mock", "test"))["problems"][0]
    r = make_new(server=lambda: {"state": "loading", "model": NEW, "port": 5555})
    assert "no inference server is ready" in r.preview(spec(NEW, "mock", "test"))["problems"][0]
    assert make_new(server=lambda: ready(NEW)).preview(spec(NEW, "mock", "test"))["server"]["outside"] is False


def test_history_and_status_carry_the_options_and_the_script_version(make_new):
    r = make_new()
    sp9 = spec(NEW, "mock", "cont_half", flaps=["LidBack"], max_steps=600, start_pose=[0.1] * 6, speed=0.25)
    out = r.start(sp9, confirmed=True, expect_digest=dg(r, sp9))
    wait_for(lambda: r.status(0)["out"]["to"] > 0, 8, "output")
    st = r.status(0)
    assert st["options"]["max_steps"] == 600 and st["options"]["start_pose"] == [0.1] * 6 and st["script"]["name"] == "nov15" and st["flaps"] == ["LidBack"]
    r.stop()
    wait_finished(r)
    h = r.history()[0]
    assert h["options"]["first_motion"] == "start_pose" and h["flaps"] == ["LidBack"] and h["speed"] == 0.25 and h["script"]["name"] == "nov15" and len(h["script"]["sha256"]) == 64
    assert out["command_line"].count("--start-pose=0.1,0.1,0.1,0.1,0.1,0.1") == 1


# ================================================================================================= 2026-11-16 (evening): bag, ROS domain hint
FAKE_BIN = HUB / "test" / "robot" / "fakes" / "bin"
REAL_TOPICS = ["/joint_states", "/camera/color/image_raw/compressed", "/arm_right/gripper_camera/image_raw/compressed", "/igus_rebel_right/hardware_state"]


def bag_env(tmp_path, **more):
    """The hub's base environment with the fake ros2 FIRST on PATH, and a mark folder the fake recorder writes into."""
    mark = tmp_path / "bagmark"
    env = {"PATH": f"{FAKE_BIN}:{os.environ.get('PATH', '')}", "FAKE_BAG_MARK": str(mark), "ROS_DISCOVERY_SERVER": "10.9.9.9:11811"}
    env.update(more)
    return env, mark


def bag_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_the_bag_preview_has_exactly_the_four_topics_of_a_real_arm_and_three_on_the_mock_target(make, tmp_path):
    env, _ = bag_env(tmp_path)
    r = make(env=env)
    pv = r.preview(spec(WP, "real", "test", record_bag=True))
    bag = pv["bag"]
    assert bag["on"] is True and bag["topics"] == REAL_TOPICS and bag["dir"] == f"{pv['run_dir']}/bag"
    assert bag["argv"] == [str(FAKE_BIN / "ros2"), "bag", "record", "-o", f"{pv['run_dir']}/bag", *REAL_TOPICS]
    assert bag["command_line"].startswith("ros2 bag record -o ") and bag["ros2"] == str(FAKE_BIN / "ros2") and isinstance(bag["free_bytes"], int)
    assert {c["id"]: c for c in pv["checks"]}["bag_ros2"]["ok"] is True and {c["id"]: c for c in pv["checks"]}["bag_space"]["ok"] is True
    mock = r.preview(spec(WP, "mock", "test", record_bag=True))["bag"]
    assert mock["topics"] == REAL_TOPICS[:3]                                     # a mock arm has no hardware-state topic
    names = {"joint_states_topic": "/js", "head_topic": "/h", "wrist_topic": "/w"}
    assert r.preview(spec(WP, "real", "test", record_bag=True, names=names))["bag"]["topics"] == ["/js", "/h", "/w", "/igus_rebel_right/hardware_state"]
    off = r.preview(spec(WP, "real", "test"))["bag"]                             # absent = off
    assert off["on"] is False and r.preview(spec(WP, "real", "test", record_bag=False))["bag"]["on"] is False
    assert codes(r.preview, spec(WP, "real", "test", record_bag="yes")).status == 400


def test_the_bag_checks_block_only_when_the_bag_is_on(make, tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    r = make(env={"PATH": str(empty)})
    on = r.preview(spec(WP, "mock", "test", record_bag=True))
    assert on["ok"] is False and any("ros2 was not found" in p and "untick" in p for p in on["problems"])
    off = r.preview(spec(WP, "mock", "test"))
    c_off = {c["id"]: c for c in off["checks"]}["bag_ros2"]
    assert off["ok"] is True and c_off["ok"] is False and c_off["blocking"] is False
    env, _ = bag_env(tmp_path)
    r2 = make(env=env)
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(S.shutil, "disk_usage", lambda p: usage(10 ** 12, 10 ** 12 - 10 ** 9, 10 ** 9))
    low = r2.preview(spec(WP, "mock", "test", record_bag=True))
    assert low["ok"] is False and any("only 1.0 GB are free" in p and "untick the bag box" in p for p in low["problems"])
    assert r2.preview(spec(WP, "mock", "test"))["ok"] is True                     # without a bag the same disk is fine
    assert codes(r2.start, spec(WP, "mock", "test", record_bag=True)).status == 409


def test_the_bag_is_started_just_before_the_script_with_the_scripts_environment_and_its_own_session(make, tmp_path, monkeypatch):
    env, mark = bag_env(tmp_path)
    order = []
    for cls, name in ((S.BagProcess, "bag"), (S.PtyProcess, "script")):
        orig = cls.start

        def spy(self, _o=orig, _n=name):
            order.append(_n)
            return _o(self)
        monkeypatch.setattr(cls, "start", spy)
    r = make(env=env)
    out = r.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: (mark / "bag_ready").exists(), 8, "the recorder to start")
    assert order == ["bag", "script"]
    assert json.loads((mark / "bag_env.json").read_text()) == {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "ROS_DISCOVERY_SERVER": None}
    argv = json.loads((mark / "bag_argv.json").read_text())
    assert argv[1:] == ["bag", "record", "-o", f"{out['run_dir']}/bag", *REAL_TOPICS[:3]]
    g = json.loads((mark / "bag_pgid.json").read_text())
    assert g["pgid"] == g["pid"] == g["sid"] and g["pgid"] != os.getpgrp()          # its own session and group, not the hub's, not the script's
    assert g["pgid"] != r.status(0)["pgid"]
    st = r.status(0)
    assert st["bag"]["state"] == "recording" and st["bag"]["dir"] == f"{out['run_dir']}/bag" and st["bag"]["topics"] == REAL_TOPICS[:3]
    assert (Path(out["run_dir"]) / "bag_record.log").is_file()
    cj = json.loads((Path(out["run_dir"]) / "command.json").read_text())
    assert cj["bag"]["on"] is True and cj["bag"]["state"] == "recording"
    r.stop()
    wait_finished(r)


def finished_bag(r, mark):
    st = wait_finished(r)
    return st["bag"], st


def test_the_bag_is_closed_after_the_script_ended_by_itself_and_the_record_reads_its_metadata(make, tmp_path):
    env, mark = bag_env(tmp_path)
    r = make(env=dict(env, FAKE_EXIT="0"))
    out = r.start(spec(WP, "mock", "test", record_bag=True))
    st = wait_finished(r)
    b = st["bag"]
    assert b["state"] == "saved" and b["problem"] is None and b["size_bytes"] >= 4096 and b["duration_s"] == 2.5
    assert [t["name"] for t in b["topic_counts"]] == REAL_TOPICS[:3] and [t["count"] for t in b["topic_counts"]] == [10, 11, 12]
    assert (mark / "bag_int").exists() and not (mark / "bag_term").exists()          # SIGINT first, nothing harder
    assert not bag_alive(json.loads((mark / "bag_pgid.json").read_text())["pid"])
    cj = json.loads((Path(out["run_dir"]) / "command.json").read_text())
    assert cj["bag"]["state"] == "saved" and cj["bag"]["topic_counts"][0]["count"] == 10
    h = r.history()[0]
    assert h["bag"]["state"] == "saved" and h["bag"]["size_bytes"] >= 4096 and h["catalog_id"] == "script_run_" + h["run_id"]           # this fake wrote no log: listed under its run id


def test_the_bag_is_closed_when_the_script_is_stopped_by_the_button(make, tmp_path):
    env, mark = bag_env(tmp_path)
    r = make(env=env)
    r.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: (mark / "bag_ready").exists() and "Press Enter" in r.status(0)["out"]["text"], 8, "both to run")
    pid = json.loads((mark / "bag_pgid.json").read_text())["pid"]
    r.stop()
    st = wait_finished(r)
    assert st["end_kind"] == "stopped" and st["bag"]["state"] == "saved" and (mark / "bag_int").exists() and not bag_alive(pid)


def test_the_bag_is_closed_when_the_controlling_page_stops_answering(make, tmp_path):
    env, mark = bag_env(tmp_path)
    r = make(env=env, probe=lambda: {"generation": 1, "silent_s": 99.0})
    r.start(spec(WP, "mock", "step_half", record_bag=True), confirmed=True, generation=1, expect_digest=dg(r, spec(WP, "mock", "step_half", record_bag=True)))
    st = wait_finished(r)
    assert st["stop_requested"]["why"] == "heartbeat" and st["bag"]["state"] == "saved" and (mark / "bag_int").exists()
    assert not bag_alive(json.loads((mark / "bag_pgid.json").read_text())["pid"])


def test_the_bag_is_closed_when_the_hub_shuts_down(make, tmp_path):
    env, mark = bag_env(tmp_path)
    r = make(env=env)
    r.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: (mark / "bag_ready").exists() and "Press Enter" in r.status(0)["out"]["text"], 8, "both to run")
    pid = json.loads((mark / "bag_pgid.json").read_text())["pid"]
    res = r.shutdown(timeout=8.0)
    assert res == {"left": False} and not bag_alive(pid) and (mark / "bag_int").exists()
    assert json.loads((Path(r.run["run_dir"]) / "command.json").read_text())["bag"]["state"] in ("saved", "recording")


def test_a_recorder_that_ignores_ctrl_c_is_terminated_and_one_that_ignores_that_too_is_killed(make, tmp_path):
    env, mark = bag_env(tmp_path, FAKE_BAG_IGNORE_INT="1")
    r = make(env=env, bag_int_grace_s=0.5, bag_term_grace_s=0.5)
    r.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: (mark / "bag_ready").exists() and "Press Enter" in r.status(0)["out"]["text"], 8, "both to run")
    pid = json.loads((mark / "bag_pgid.json").read_text())["pid"]
    r.stop()
    st = wait_finished(r, 15)
    assert (mark / "bag_term").exists() and not bag_alive(pid)
    assert st["bag"]["state"] == "failed" and "metadata.yaml" in st["bag"]["problem"] and st["end_kind"] == "stopped"      # the script's own end is not changed by the recorder
    env2, mark2 = bag_env(tmp_path / "two", FAKE_BAG_IGNORE_INT="1", FAKE_BAG_IGNORE_TERM="1")
    r2 = make(env=env2, bag_int_grace_s=0.4, bag_term_grace_s=0.4)
    r2.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: (mark2 / "bag_ready").exists() and "Press Enter" in r2.status(0)["out"]["text"], 8, "both to run")
    pid2 = json.loads((mark2 / "bag_pgid.json").read_text())["pid"]
    r2.stop()
    st2 = wait_finished(r2, 20)
    assert not bag_alive(pid2) and st2["bag"]["state"] == "failed"


def test_a_recorder_that_cannot_start_or_dies_never_blocks_or_stops_the_run(make, tmp_path):
    bad = tmp_path / "badbin"
    bad.mkdir()
    (bad / "ros2").write_text("#!/nonexistent/interpreter\n")
    (bad / "ros2").chmod(0o755)
    r = make(env={"PATH": f"{bad}:{os.environ.get('PATH', '')}"})
    r.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: "Press Enter" in r.status(0)["out"]["text"], 8, "the script to run although the recorder could not start")
    st = r.status(0)
    assert st["state"] == "running" and st["bag"]["state"] == "not started" and "could not be started" in st["bag"]["problem"]
    r.stop()
    st = wait_finished(r)
    assert st["end_kind"] == "stopped" and st["bag"]["state"] == "not started"
    env, mark = bag_env(tmp_path / "x", FAKE_BAG_FAIL="1")
    r2 = make(env=env)
    r2.start(spec(WP, "mock", "test", record_bag=True))
    wait_for(lambda: "Press Enter" in r2.status(0)["out"]["text"], 8, "the script to run")
    live = wait_for(lambda: (lambda s: s if s["bag"]["state"] == "failed" else None)(r2.status(0)), 8, "the dead recorder to be noticed")
    assert live["state"] == "running" and "stopped by itself" in live["bag"]["problem"] and "cannot record (test)" in live["bag"]["problem"]
    r2.stop()
    st2 = wait_finished(r2)
    assert st2["bag"]["state"] == "failed" and "exit code 3" in st2["bag"]["problem"] and "cannot record (test)" in st2["bag"]["problem"] and st2["end_kind"] == "stopped"


def test_without_the_bag_nothing_is_recorded_and_the_status_has_no_bag(make, tmp_path):
    env, mark = bag_env(tmp_path)
    r = make(env=dict(env, FAKE_EXIT="0"))
    out = r.start(spec(WP, "mock", "test"))
    st = wait_finished(r)
    assert st["bag"] is None and not mark.exists() and not (Path(out["run_dir"]) / "bag_record.log").exists()
    assert r.history()[0]["bag"] is None


# ---- E: the ROS domain hint
def stack_root(tmp_path, *stacks):
    root = tmp_path / "proc"
    for pid, dom, loc in stacks:
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"/x/ros2_control_node\0")
        env = (f"ROS_DOMAIN_ID={dom}\0" if dom is not None else "") + (f"ROS_LOCALHOST_ONLY={loc}\0" if loc is not None else "")
        (d / "environ").write_bytes(env.encode())
    root.mkdir(exist_ok=True)
    return str(root)


def ros_check(pv):
    return {c["id"]: c for c in pv["checks"]}.get("ros_stack")


def test_a_real_target_run_whose_ros_values_match_no_stack_gets_a_warning_that_names_what_was_found_and_never_blocks(make, tmp_path):
    r = make(proc_root=stack_root(tmp_path, (7, 15, 0)))
    pv = r.preview(spec(WP, "real", "test"))
    c = ros_check(pv)
    assert c["ok"] is False and c["blocking"] is False and pv["ok"] is True
    assert c["text"] == ("no ros2_control stack found on this computer with ROS_DOMAIN_ID=11 / ROS_LOCALHOST_ONLY=1 (found: 15 / 0): "
                         "with other values the script sees no joint states")
    assert ros_check(r.preview(spec(WP, "real", "test", ros={"domain_id": 15, "localhost_only": 0})))["ok"] is True      # now it matches: an ok line naming the pid
    assert "pid 7" in ros_check(r.preview(spec(WP, "real", "test", ros={"domain_id": 15, "localhost_only": 0})))["text"]


def test_an_unset_domain_counts_as_0_and_a_second_stack_is_listed(make, tmp_path):
    r = make(proc_root=stack_root(tmp_path, (7, None, None), (9, 15, 1)))
    c = ros_check(r.preview(spec(WP, "real", "test", ros={"domain_id": 0, "localhost_only": 0})))
    assert c["ok"] is True and "pid 7" in c["text"]
    c = ros_check(r.preview(spec(WP, "real", "test")))
    assert c["ok"] is False and "(found: 0 / 0, 15 / 1)" in c["text"]


def test_no_stack_at_all_is_a_neutral_note_and_the_mock_target_has_no_such_check(make, tmp_path):
    r = make(proc_root=stack_root(tmp_path))
    c = ros_check(r.preview(spec(WP, "real", "test")))
    assert c["ok"] is True and c["blocking"] is False and "no ros2_control stack was detected" in c["text"] and "may run on another computer" in c["text"]
    assert ros_check(r.preview(spec(WP, "mock", "test"))) is None


# ---- the empty arm prefix (single-arm launch: the joints are joint1..joint6)
def test_the_empty_prefix_is_passed_as_an_empty_argv_element(make):
    import shlex
    r = make()
    names = {"joint_states_topic": "/joint_states", "arm_prefix": ""}
    pv = r.preview(spec(WP, "real", "test", names=names))
    assert pv["problems"] == [] and pv["names"]["arm_prefix"] == ""
    i = pv["argv"].index("--arm-prefix")
    assert pv["argv"][i + 1] == "" and pv["argv"][i + 2] == "--head-topic"
    cl = shlex.split(pv["command_line"])
    assert cl[cl.index("--arm-prefix"):cl.index("--arm-prefix") + 3] == ["--arm-prefix", "", "--head-topic"] and "--arm-prefix ''" in pv["command_line"]
    assert r.preview(spec(WP, "real", "test", names={"arm_prefix": "arm_left_"}))["names"]["arm_prefix"] == "arm_left_"


@pytest.mark.parametrize("bad", ["arm right_", "/x_", "_", "Arm_", "arm_right", " ", "arm_\n", "a/b_"])
def test_other_prefixes_are_still_refused(make, bad):
    with pytest.raises(S.ScriptRunError) as e:
        make().preview(spec(WP, "real", "test", names={"arm_prefix": bad}))
    assert e.value.status == 400 and "names.arm_prefix" in str(e.value)


# ---------------------------------------------------------------------------------------------------------------- the confirmation is bound to what runs (round 5)
def test_the_spec_digest_is_the_same_for_two_previews_with_different_run_folders(make_new, monkeypatch):
    r = make_new()
    sp = spec(NEW, "mock", "step_half", flaps=["LidBack"], max_steps=600, speed=0.25, record_bag=True)
    a = r.preview(sp)
    time.sleep(1.1)                                                  # the run folder is named after the second
    b = r.preview(sp)
    assert a["run_dir"] != b["run_dir"] and a["command_line"] != b["command_line"]
    assert a["spec_digest"] == b["spec_digest"] and len(a["spec_digest"]) == 64
    assert str(a["run_dir"]) not in json.dumps(a["spec_digest"])


def test_the_spec_digest_changes_with_every_part_of_the_start(make_new):
    r = make_new(server=lambda: ready(NEW))
    names = {"joint_states_topic": "/x/joint_states", "arm_prefix": "arm_x_", "head_topic": "/x/head", "wrist_topic": "/x/wrist", "controller": "/x/follow_joint_trajectory"}
    base = spec(NEW, "real", "step_half", flaps=["LidBack"], max_steps=600, speed=0.25, start_pose=[0.1] * 6, record_bag=False,
                names=names, ros={"domain_id": 186, "localhost_only": 1})
    d0 = r.preview(base)["spec_digest"]
    variants = {
        "target": spec(NEW, "mock", "step_half", flaps=["LidBack"], max_steps=600, speed=0.25, start_pose=[0.1] * 6, record_bag=False),
        "mode": dict(base, mode="cont_half"),
        "moves": {k: v for k, v in dict(base, mode="test").items() if k not in ("speed", "start_pose")},
        "flaps": dict(base, flaps=["LidFront"]),
        "flaps order": dict(base, flaps=["LidBack", "LidFront"]),
        "speed": dict(base, speed=0.5),
        "max_steps": dict(base, max_steps=601),
        "start_pose": dict(base, start_pose=[0.1] * 5 + [0.2]),
        "no start pose": {k: v for k, v in base.items() if k != "start_pose"},
        "go_start": {k: v for k, v in dict(base, go_start=False).items() if k != "start_pose"},
        "bag": dict(base, record_bag=True),
        "domain": dict(base, ros={"domain_id": 187, "localhost_only": 1}),
        "localhost": dict(base, ros={"domain_id": 186, "localhost_only": 0}),
        "names controller": dict(base, names=dict(names, controller="/y/follow_joint_trajectory")),
        "names prefix": dict(base, names=dict(names, arm_prefix="")),
        "names head": dict(base, names=dict(names, head_topic="/y/head")),
    }
    got = {k: r.preview(v)["spec_digest"] for k, v in variants.items()}
    assert d0 not in got.values(), [k for k, v in got.items() if v == d0]
    assert len(set(got.values())) == len(got)                        # and no two different starts share a digest
    assert r.preview(base)["spec_digest"] == d0


def test_the_script_version_and_the_working_directory_are_part_of_the_digest(make, tmp_path):
    other = tmp_path / "elsewhere" / "gr00t_real_infer.py"
    other.parent.mkdir()
    other.write_text(FAKE.read_text())
    a = make().preview(spec())["spec_digest"]
    d = fake_data(other)
    b = make(profiles=S.parse_profiles(d)).preview(spec())
    assert b["cwd"] != str(FAKE.parent) and b["spec_digest"] != a


def test_a_start_with_another_digest_is_refused_and_starts_nothing(make):
    r = make()
    before = sorted(os.listdir(r.base_dir)) if r.base_dir.exists() else []
    e = codes(r.start, spec(mode="step_half"), True, expect_digest=dg(r, spec(mode="step_half", speed=0.25)))      # another speed than the one confirmed
    assert e.status == 409 and e.message == "The settings changed after the confirmation: review them again" and e.extra.get("digest_mismatch") is True
    assert codes(r.start, spec(mode="test"), expect_digest="0" * 64).status == 409                                  # a mock test start checks it too when it is given
    assert codes(r.start, spec(mode="test"), expect_digest="nonsense").status == 400
    assert not r.active() and (sorted(os.listdir(r.base_dir)) if r.base_dir.exists() else []) == before


def test_a_moving_a_confirmed_or_a_real_start_without_a_digest_is_refused(make):
    r = make()
    e = codes(r.start, spec(mode="step_half"), True)
    assert e.status == 400 and e.extra.get("needs_digest") is True
    assert codes(r.start, spec(mode="test"), True).status == 400                                                    # confirmed: true needs it in every mode
    assert codes(r.start, spec(WP, "real", "test")).status == 400                                                   # a real target, no movement: still needs it
    assert codes(r.start, spec(mode="step_half")).status == 409                                                     # the confirmation comes first
    assert not r.active()
    out = r.start(spec(mode="test"))                                                                                # a mock start that does not move: the digest is optional
    assert out["run_id"]
    r.stop()
    wait_finished(r)


def test_a_start_with_the_digest_of_its_preview_runs_and_the_run_folder_may_differ(make):
    r = make()
    sp = spec(mode="step_half")
    d = dg(r, sp)
    time.sleep(1.1)                                                  # the start makes its own run folder name
    out = r.start(sp, confirmed=True, expect_digest=d)
    assert out["run_id"] and r.active()
    r.stop()
    wait_finished(r)


# ---------------------------------------------------------------------------------------------------------------- the server identity is confirmed too (round 6)
def own_status(mid=NEW, **kw):
    d = ready(mid, backend="groot", unit="groot-server", pid=4100, started_epoch=1000.0, checkpoint="/ck/new/checkpoint-6000", step=6000, port=5555,
              elapsed_s=12.0, log_tail=["x"])
    d.update(kw)
    return d


def test_the_server_block_and_digest_are_stable_for_the_same_server_even_with_time_and_log_changing(make_new):
    box = [own_status()]
    r = make_new(server=lambda: box[0])
    a = r.preview(spec(NEW, "mock", "step_half", flaps=["LidBack"]))
    box[0] = own_status(elapsed_s=99.0, log_tail=["y", "z"])
    b = r.preview(spec(NEW, "mock", "step_half", flaps=["LidBack"]))
    assert a["spec_digest"] == b["spec_digest"]
    s = a["server"]
    assert (s["backend"], s["model"], s["checkpoint"], s["step"], s["stub"], s["outside"], s["port"]) == ("groot", NEW, "/ck/new/checkpoint-6000", 6000, False, False, 5555)
    assert s["instance"] == {"unit": "groot-server", "pid": 4100, "started_epoch": 1000.0}


@pytest.mark.parametrize("change", [dict(step=3000), dict(checkpoint="/ck/other/checkpoint-6000"), dict(stub=True), dict(pid=4101), dict(started_epoch=1001.0),
                                    dict(port=5556), dict(backend="turbovla"), dict(unit="other-unit")])
def test_the_digest_changes_with_every_part_of_the_server_identity(make_new, change):
    box = [own_status()]
    r = make_new(server=lambda: box[0])
    sp = spec(NEW, "mock", "step_half", flaps=["LidBack"])
    d0 = r.preview(sp)["spec_digest"]
    box[0] = own_status(**change)
    assert r.preview(sp)["spec_digest"] != d0


def test_the_digest_changes_between_an_own_and_an_outside_server(make_new):
    steps = [{"step": 6000, "path": "/ck/new/checkpoint-6000"}]
    box = [own_status(port=5555)]
    r = make_new(server=lambda: box[0], steps=steps)
    sp = spec(NEW, "mock", "step_half", flaps=["LidBack"])
    a = r.preview(sp)
    box[0] = foreign_status(port=5555)
    b = r.preview(sp)
    assert b["server"]["outside"] is True and b["server"]["instance"]["pid"] == 77 and a["spec_digest"] != b["spec_digest"]
    box[0] = foreign_status(port=5555)
    box[0]["foreign"][0]["pid"] = 78
    assert r.preview(sp)["spec_digest"] != b["spec_digest"]


def test_a_start_after_a_same_port_replacement_of_the_server_is_refused_and_starts_nothing(make_new):
    box = [own_status()]
    r = make_new(server=lambda: box[0])
    sp = spec(NEW, "mock", "step_half", flaps=["LidBack"])
    dgst = r.preview(sp)["spec_digest"]
    before = sorted(os.listdir(r.base_dir)) if r.base_dir.exists() else []
    box[0] = own_status(pid=4200, started_epoch=2000.0, step=3000)          # same port, a replaced process with another step
    e = codes(r.start, sp, True, expect_digest=dgst)
    assert e.status == 409 and e.message == "The settings changed after the confirmation: review them again" and e.extra.get("digest_mismatch") is True
    assert not r.active() and (sorted(os.listdir(r.base_dir)) if r.base_dir.exists() else []) == before
