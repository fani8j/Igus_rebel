"""Names on the robot (vla_hub/robot/name_detect.py + ScriptRunner.detect_names): the proposal logic from FAKE graphs, the child process (exact
ROS environment, hard timeout, no ROS -> error text), cache / one at a time, and the script card's preview (a missing name is a warning).
No ROS, no robot: graphs are dicts, children are tiny python programs."""
import json
import os
import sys
import threading
import time

import pytest

from vla_hub.robot import name_detect as ND
from vla_hub.robot import script_run as S
from vla_hub.robot import targets as T

from test_script_run import BASE_ENV, WP, fake_profiles, models_list, ready, spec  # noqa: E402

JS, IMG, CMP = "sensor_msgs/msg/JointState", "sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"
FJT = "control_msgs/action/FollowJointTrajectory"
RIGHT = [f"arm_right_joint{i}" for i in range(1, 7)]
LEFT = [f"arm_left_joint{i}" for i in range(1, 7)]
ASKED = {"joint_states_topic": "/joint_states", "arm_prefix": "arm_right_", "head_topic": "/camera/color/image_raw/compressed",
         "wrist_topic": "/arm_right/gripper_camera/image_raw/compressed", "controller": "/arm_right_trajectory_controller/follow_joint_trajectory"}


def graph(topics=None, joints=None, actions=()):
    t = {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in (topics or {}).items()}
    for a in actions:
        t[a + "/_action/feedback"] = [FJT + "_FeedbackMessage"]
        t[a + "/_action/status"] = ["action_msgs/msg/GoalStatusArray"]
    return {"topics": t, "joints": joints or {}, "actions": ND.actions_of(t)}


FULL = graph({"/joint_states": JS, "/camera/color/image_raw/compressed": CMP, "/arm_right/gripper_camera/image_raw/compressed": CMP},
             {"/joint_states": LEFT + RIGHT}, ["/arm_right_trajectory_controller/follow_joint_trajectory"])


def P(g, asked=None, side="right"):
    return ND.propose(g, dict(ASKED, **(asked or {})), side)


# ------------------------------------------------------------------------------------------------ proposal logic
def test_everything_at_the_defaults_is_found_unchanged():
    r = P(FULL)
    assert {k: (v["state"], v["value"], v["changed"]) for k, v in r.items()} == {k: ("found", v, False) for k, v in ASKED.items()}
    assert all(v["reason"] for v in r.values())


def test_a_default_that_is_missing_with_one_candidate_is_found_and_changed():
    g = graph({"/js": JS, "/cam/rgb": IMG}, {"/js": RIGHT}, ["/arm_right/jtc/follow_joint_trajectory"])
    r = P(g, {"head_topic": "/cam/rgb_old"})
    assert (r["joint_states_topic"]["state"], r["joint_states_topic"]["value"], r["joint_states_topic"]["changed"]) == ("found", "/js", True)
    assert r["head_topic"]["state"] == "found" and r["head_topic"]["value"] == "/cam/rgb" and r["head_topic"]["changed"]
    assert r["controller"]["value"] == "/arm_right/jtc/follow_joint_trajectory" and r["controller"]["state"] == "found"


def test_several_candidates_are_choose_and_nothing_is_picked():
    g = graph({"/a/joint_states": JS, "/b/joint_states": JS, "/cam1/image_raw": IMG, "/cam2/image_raw": IMG}, {"/a/joint_states": RIGHT, "/b/joint_states": RIGHT})
    r = P(g, {"head_topic": "/camera/color/image_raw"})
    assert r["joint_states_topic"]["state"] == "choose" and r["joint_states_topic"]["candidates"] == ["/a/joint_states", "/b/joint_states"]
    assert r["joint_states_topic"]["value"] == "/joint_states" and not r["joint_states_topic"]["changed"]
    assert r["head_topic"]["state"] == "choose" and r["head_topic"]["candidates"] == ["/cam1/image_raw", "/cam2/image_raw"] and r["head_topic"]["value"] == "/camera/color/image_raw"


def test_nothing_suitable_is_missing_and_keeps_the_default_text():
    r = P(graph({}))
    assert {v["state"] for v in r.values()} == {"missing"}
    assert all(r[k]["value"] == ASKED[k] and r[k]["candidates"] == [] and r[k]["reason"] for k in ASKED)


def test_a_compressed_default_stays_compressed_and_a_raw_one_stays_raw():
    g = graph({"/c/raw": IMG, "/c/other/compressed": CMP, "/arm_right/w/raw": IMG, "/arm_right/w/compressed": CMP})
    r = P(g)
    assert r["head_topic"]["value"] == "/c/other/compressed" and r["head_topic"]["state"] == "found"
    assert r["wrist_topic"]["value"] == "/arm_right/w/compressed"
    r2 = P(g, {"head_topic": "/camera/color/image_raw", "wrist_topic": "/arm_right/gripper_camera/image_raw"})
    assert r2["head_topic"]["value"] == "/c/raw" and r2["wrist_topic"]["value"] == "/arm_right/w/raw"
    r3 = P(graph({"/x": "std_msgs/msg/String"}), {"head_topic": "/x"})                       # right name, wrong type
    assert r3["head_topic"]["state"] == "missing"


def test_without_a_known_default_either_kind_is_a_candidate():
    r = P(graph({"/c/rgb": IMG, "/arm_right/w/compressed": CMP}), {"head_topic": "", "wrist_topic": ""})
    assert (r["head_topic"]["state"], r["head_topic"]["value"]) == ("found", "/c/rgb") and r["wrist_topic"]["value"] == "/arm_right/w/compressed"
    assert P(graph({}), {"head_topic": ""})["head_topic"]["reason"].startswith("no image topic outside")


def test_the_wrist_is_under_the_arms_namespace_and_the_head_is_not():
    g = graph({"/camera/rgb/compressed": CMP, "/arm_right/cam/compressed": CMP, "/arm_left/cam/compressed": CMP, "/camera/depth/compressed": CMP})
    r = P(g)
    assert r["wrist_topic"]["value"] == "/arm_right/cam/compressed" and r["wrist_topic"]["state"] == "found"          # not the left arm's
    assert r["head_topic"]["value"] == "/camera/rgb/compressed" and r["head_topic"]["state"] == "found"               # no arm topic, no depth stream
    left = P(g, side="left", asked={"wrist_topic": "/arm_left/gripper_camera/image_raw/compressed"})
    assert left["wrist_topic"]["value"] == "/arm_left/cam/compressed"


def test_the_prefix_comes_from_the_joint_names_and_matches_the_models_arm():
    g = graph({"/joint_states": JS}, {"/joint_states": LEFT + RIGHT})
    assert P(g)["arm_prefix"]["state"] == "found" and P(g)["arm_prefix"]["value"] == "arm_right_" and not P(g)["arm_prefix"]["changed"]
    g2 = graph({"/joint_states": JS}, {"/joint_states": ["rebel_right_joint%d" % i for i in range(1, 7)] + ["rebel_left_joint%d" % i for i in range(1, 7)]})
    r = P(g2)
    assert (r["arm_prefix"]["state"], r["arm_prefix"]["value"], r["arm_prefix"]["changed"]) == ("found", "rebel_right_", True)
    assert P(g2, side="left")["arm_prefix"]["value"] == "rebel_left_"
    g3 = graph({"/joint_states": JS}, {"/joint_states": ["a_right_joint%d" % i for i in range(1, 7)] + ["b_right_joint%d" % i for i in range(1, 7)]})
    assert P(g3)["arm_prefix"]["state"] == "choose" and P(g3)["arm_prefix"]["candidates"] == ["a_right_", "b_right_"]
    g4 = graph({"/joint_states": JS}, {"/joint_states": LEFT})                                         # only the other arm is there
    assert P(g4)["arm_prefix"]["state"] == "missing" and "right" in P(g4)["arm_prefix"]["reason"]
    g5 = graph({"/joint_states": JS}, {"/joint_states": RIGHT[:5]})                                     # joint6 missing: not a valid set
    assert P(g5)["arm_prefix"]["state"] == "missing"
    assert P(graph({"/joint_states": JS}, {}))["arm_prefix"]["state"] == "missing"                      # no message arrived


def test_the_controller_is_found_by_the_arm_and_the_default_controller_name():
    a = ["/left/jtc/follow_joint_trajectory", "/right/jtc/follow_joint_trajectory", "/right/other/follow_joint_trajectory"]
    g = graph({}, actions=a)
    r = P(g, {"controller": "/arm_right_jtc/follow_joint_trajectory"})
    assert (r["controller"]["state"], r["controller"]["value"]) == ("found", "/right/jtc/follow_joint_trajectory")          # arm AND "jtc"
    r = P(g, {"controller": "/arm_right_nothing/follow_joint_trajectory"})
    assert r["controller"]["state"] == "choose" and r["controller"]["candidates"] == ["/right/jtc/follow_joint_trajectory", "/right/other/follow_joint_trajectory"]
    assert P(g, side="left", asked={"controller": "/x/jtc/follow_joint_trajectory"})["controller"]["value"] == "/left/jtc/follow_joint_trajectory"
    assert P(g, {"controller": "/right/other/follow_joint_trajectory"})["controller"]["value"] == "/right/other/follow_joint_trajectory"   # the default when it exists
    wrong = graph({"/y/_action/feedback": ["other_pkg/action/Thing_FeedbackMessage"]})
    assert P(wrong)["controller"]["state"] == "missing"


def test_check_names_lists_only_what_is_not_there():
    assert ND.check_names(FULL, ASKED) == []
    bad = dict(ASKED, wrist_topic="/nope", controller="/nope/follow_joint_trajectory", arm_prefix="x_")
    assert [k for k, _ in ND.check_names(FULL, bad)] == ["arm_prefix", "wrist_topic", "controller"]
    assert [k for k, _ in ND.check_names(graph({}), ASKED)] == ["joint_states_topic", "head_topic", "wrist_topic", "controller"]   # a prefix is not judged without joint names

# ------------------------------------------------------------------------------------------------ the empty prefix (single-arm launch)
PLAIN = [f"joint{i}" for i in range(1, 7)]
ONE_FJT = ["/joint_trajectory_controller/follow_joint_trajectory"]


def test_prefixes_of_includes_the_empty_prefix_for_plain_joint_names():
    assert ND.prefixes_of(PLAIN) == [""] and sorted(ND.prefixes_of(PLAIN + RIGHT)) == ["", "arm_right_"]
    assert ND.prefixes_of(["Arm_joint1"] + ["Arm_joint%d" % i for i in range(2, 7)]) == []


def test_plain_joints_only_the_empty_prefix_is_found_with_the_single_arm_reason():
    g = graph({"/joint_states": JS}, {"/joint_states": PLAIN}, ONE_FJT)
    x = P(g)["arm_prefix"]
    assert (x["state"], x["value"], x["candidates"], x["changed"]) == ("found", "", [""], True)
    assert x["reason"] == "the joints on /joint_states have no prefix (single-arm launch)"
    x = P(g, {"arm_prefix": ""})["arm_prefix"]
    assert (x["state"], x["value"], x["changed"]) == ("found", "", False)


def test_a_side_match_wins_over_the_empty_prefix_which_stays_a_candidate():
    g = graph({"/joint_states": JS}, {"/joint_states": PLAIN + RIGHT})
    x = P(g, {"arm_prefix": "gone_"})["arm_prefix"]
    assert (x["state"], x["value"]) == ("found", "arm_right_") and "" in x["candidates"]
    assert P(g)["arm_prefix"]["value"] == "arm_right_"
    assert P(g, {"arm_prefix": ""})["arm_prefix"]["value"] == ""                    # the operator's valid value is kept
    assert P(g, {"arm_prefix": "gone_"}, side="left")["arm_prefix"]["state"] == "choose"   # no side match: plain and right are both offered


def test_the_only_trajectory_controller_is_proposed_for_the_empty_prefix_several_are_choose():
    g = graph({"/joint_states": JS}, {"/joint_states": PLAIN}, ONE_FJT)
    c = P(g)["controller"]
    assert (c["state"], c["value"], c["reason"]) == ("found", ONE_FJT[0], "the only trajectory controller on the robot")
    two = graph({"/joint_states": JS}, {"/joint_states": PLAIN}, ONE_FJT + ["/other/follow_joint_trajectory"])
    assert P(two)["controller"]["state"] == "missing"            # no left/right in either name: nothing to pick by itself
    named = P(graph({"/joint_states": JS}, {"/joint_states": PLAIN}, ["/a_right/follow_joint_trajectory", "/b_right/follow_joint_trajectory"]))["controller"]
    assert named["state"] == "choose"
    withprefix = graph({"/joint_states": JS}, {"/joint_states": RIGHT}, ONE_FJT)
    assert P(withprefix)["controller"]["state"] == "missing"     # a prefixed arm never takes a controller without its side


def test_names_on_robot_check_accepts_the_empty_prefix():
    g = graph({"/joint_states": JS}, {"/joint_states": PLAIN}, ONE_FJT)
    assert [k for k, _ in ND.check_names(g, {"joint_states_topic": "/joint_states", "arm_prefix": ""})] == []
    assert [k for k, _ in ND.check_names(g, {"joint_states_topic": "/joint_states", "arm_prefix": "arm_right_"})] == ["arm_prefix"]



# ------------------------------------------------------------------------------------------------ the child process
CHILD_ECHO = ("import json,os,sys; print(json.dumps({'topics': {'/joint_states': ['sensor_msgs/msg/JointState']}, 'joints': {}, "
              "'env': {k: os.environ.get(k) for k in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','ROS_DISCOVERY_SERVER')}}))")


def test_the_child_gets_exactly_the_chosen_ros_environment(tmp_path):
    out = tmp_path / "env.json"
    code = f"import json,os; open({str(out)!r},'w').write(json.dumps({{k: os.environ.get(k) for k in ('ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','ROS_DISCOVERY_SERVER')}})); print(json.dumps({{'topics':{{}},'joints':{{}}}}))"
    base = {"PATH": os.environ["PATH"], "ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "0", "ROS_DISCOVERY_SERVER": "10.0.0.1:11811"}
    g = ND.run_child(186, 1, base, 5.0, argv=[sys.executable, "-c", code])
    assert g == {"topics": {}, "joints": {}}
    assert json.loads(out.read_text()) == {"ROS_DOMAIN_ID": "186", "ROS_LOCALHOST_ONLY": "1", "ROS_DISCOVERY_SERVER": None}


def test_the_default_child_command_is_nice_and_the_read_only_script():
    src = open(ND.CHILD).read()
    assert "publish" not in src.replace("never publishes", "") and "create_client" not in src and "set_parameters" not in src and "ActionClient" not in src
    assert "enable_rosout=False" in src and "start_parameter_services=False" in src
    assert ND.TIMEOUT_S <= 8.0


def test_a_child_that_hangs_is_killed_at_the_timeout_and_gives_an_error_not_an_exception(tmp_path):
    pidf = tmp_path / "pid"
    code = f"import os,time; open({str(pidf)!r},'w').write(str(os.getpid())); time.sleep(60)"
    t0 = time.monotonic()
    with pytest.raises(ND.GraphError) as e:
        ND.run_child(186, 1, {"PATH": os.environ["PATH"]}, 0.6, argv=[sys.executable, "-c", code])
    assert time.monotonic() - t0 < 5 and "did not finish within 0.6 s" in str(e.value)
    pid = int(pidf.read_text())
    time.sleep(0.2)
    assert not os.path.exists(f"/proc/{pid}") or open(f"/proc/{pid}/stat").read().split()[2] == "Z"             # gone (or an unreaped zombie of the test)
    det = ND.NameDetector(graph_fn=lambda d, l: ND.run_child(d, l, {"PATH": os.environ["PATH"]}, 0.4, argv=[sys.executable, "-c", "import time; time.sleep(30)"]))
    g = det.graph(186, 1)
    assert g["error"] and "did not finish" in g["error"] and g["topics"] == {}


@pytest.mark.parametrize("code,word", [("import sys; sys.exit(3)", "exit 3"), ("print('not json')", "no answer"),
                                       ("import json; print(json.dumps({'error': 'rclpy cannot be imported (ROS is not sourced?)'}))", "rclpy cannot be imported"),
                                       ("import json; print(json.dumps({'joints': {}}))", "no topic list")])
def test_a_failing_child_is_an_error_text(code, word):
    det = ND.NameDetector(graph_fn=lambda d, l: ND.run_child(d, l, {"PATH": os.environ["PATH"]}, 3.0, argv=[sys.executable, "-c", code]))
    g = det.graph(186, 1)
    assert g["error"] and word in g["error"]


def test_a_missing_program_is_an_error_text():
    det = ND.NameDetector(graph_fn=lambda d, l: ND.run_child(d, l, {"PATH": ""}, 3.0, argv=["/nonexistent/prog"]))
    assert "could not be started" in det.graph(186, 1)["error"]


def test_the_real_child_without_ros_says_so_and_never_raises():
    env = {"PATH": os.environ["PATH"], "PYTHONNOUSERSITE": "1", "PYTHONPATH": ""}
    code = "import sys; sys.modules['rclpy'] = None; import runpy; sys.argv=['x']; runpy.run_path(%r, run_name='__main__')" % ND.CHILD
    g = ND.NameDetector(graph_fn=lambda d, l: ND.run_child(d, l, env, 8.0, argv=[sys.executable, "-c", code])).graph(186, 1)
    assert g["error"] and "rclpy cannot be imported" in g["error"]


# ------------------------------------------------------------------------------------------------ cache / one at a time
def test_a_graph_is_cached_per_domain_for_the_ttl_and_look_again_forces():
    now = [0.0]
    calls = []
    det = ND.NameDetector(graph_fn=lambda d, l: calls.append((d, l)) or {"topics": {"/a": [JS]}, "joints": {}}, clock=lambda: now[0], ttl_s=30)
    a = det.graph(186, 1)
    assert det.graph(186, 1) is a and calls == [(186, 1)]
    det.graph(186, 0)
    det.graph(187, 1)
    assert calls == [(186, 1), (186, 0), (187, 1)]
    now[0] = 29
    det.graph(186, 1)
    assert len(calls) == 3
    det.graph(186, 1, force=True)
    assert len(calls) == 4
    now[0] = 100
    det.graph(186, 1)
    assert len(calls) == 5


def test_an_error_is_not_cached():
    calls = []

    def fn(d, l):
        calls.append(1)
        raise ND.GraphError("no ROS")
    det = ND.NameDetector(graph_fn=fn)
    assert det.graph(186, 1)["error"] == "no ROS" and det.graph(186, 1)["error"] == "no ROS" and len(calls) == 2
    assert det.peek(186, 1) is None


def test_one_look_at_a_time_and_a_running_look_for_the_same_values_is_reused():
    gate, running, peak, calls = threading.Event(), [0], [0], []

    def fn(d, l):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        calls.append((d, l))
        gate.wait(5)
        running[0] -= 1
        return {"topics": {}, "joints": {}}
    det = ND.NameDetector(graph_fn=fn)
    res = []
    ts = [threading.Thread(target=lambda a=a: res.append(det.graph(*a, force=True))) for a in [(186, 1)] * 3 + [(187, 1)]]
    for t in ts:
        t.start()
        time.sleep(0.05)
    gate.set()
    for t in ts:
        t.join(5)
    assert sorted(calls) == [(186, 1), (187, 1)] and peak[0] == 1 and len(res) == 4 and det.looks == 2


# ------------------------------------------------------------------------------------------------ ScriptRunner: the action, the preview, the polls
@pytest.fixture
def runner(tmp_path):
    made = []

    def f(g=None, graph_fn=None, **kw):
        det = ND.NameDetector(graph_fn=graph_fn or (lambda d, l: {"topics": (g or FULL)["topics"], "joints": (g or FULL)["joints"]}))
        r = S.ScriptRunner(fake_profiles(), tmp_path / "store", T.load_targets(T.DEFAULT_CONFIG), models_list, lambda: ready(), lambda: None,
                           lambda: {"generation": 1, "silent_s": 0.0}, base_env=dict(BASE_ENV), detector=det, proc_root=str(tmp_path / "noproc"), **kw)
        made.append(r)
        r.det = det
        return r
    return f


def test_detect_names_proposes_for_the_models_arm_on_the_chosen_domain(runner):
    seen = []
    r = runner(graph_fn=lambda d, l: seen.append((d, l)) or {"topics": FULL["topics"], "joints": FULL["joints"]})
    out = r.detect_names("real", 186, 1, WP)
    assert seen == [(186, 1)] and out["domain_id"] == 186 and out["localhost_only"] == 1 and out["error"] is None and out["checked_iso"]
    assert {k: v["state"] for k, v in out["fields"].items()} == {k: "found" for k in ASKED}
    assert out["fields"]["wrist_topic"]["value"] == ASKED["wrist_topic"]
    out = r.detect_names("real", 186, 1, WP, names={"wrist_topic": "/arm_right/gripper_camera/gone/compressed"})      # judged: the form's value, not the default
    assert out["fields"]["wrist_topic"]["asked"].endswith("gone/compressed") and out["fields"]["wrist_topic"]["value"] == ASKED["wrist_topic"] and out["fields"]["wrist_topic"]["changed"]


def test_detect_names_default_domain_is_the_targets_and_validation(runner):
    seen = []
    r = runner(graph_fn=lambda d, l: seen.append((d, l)) or {"topics": {}, "joints": {}})
    assert r.detect_names("real", None, None, WP)["domain_id"] == 11 and seen == [(11, 1)]       # fake graph: nothing touches ROS
    for kw in ({"domain_id": 233}, {"domain_id": True}, {"domain_id": "15"}, {"localhost_only": 2}, {"force": "yes"}, {"names": {"zz": "/a"}}, {"names": {"head_topic": "no slash"}}, {"model_id": ""}):
        a = dict(target="real", domain_id=186, localhost_only=1, model_id=WP)
        a.update(kw)
        with pytest.raises(S.ScriptRunError) as e:
            r.detect_names(**a)
        assert e.value.status == 400
    with pytest.raises(S.ScriptRunError) as e:
        r.detect_names("nope", 186, 1, WP)
    assert e.value.status == 404
    with pytest.raises(S.ScriptRunError) as e:
        r.detect_names("mock", 186, 1, WP)                          # fixed on the mock target
    assert e.value.status == 400


def test_a_target_without_allow_script_runs_is_refused(runner):
    r = runner()
    tg = r.targets["real"]
    import dataclasses
    r.targets["real"] = dataclasses.replace(tg, allow_script_runs=False)
    with pytest.raises(S.ScriptRunError) as e:
        r.detect_names("real", 186, 1, WP)
    assert e.value.status == 409 and r.det.looks == 0


def test_no_ros_is_an_error_field_not_an_exception(runner):
    def boom(d, l):
        raise ND.GraphError("rclpy cannot be imported (ROS is not sourced?)")
    out = runner(graph_fn=boom).detect_names("real", 186, 1, WP)
    assert out["error"] and "rclpy" in out["error"] and out["fields"] == {}


def test_status_polls_and_previews_never_start_a_look(runner):
    r = runner()
    for _ in range(5):
        r.status(0)
        r.preview(spec(target="real", ros={"domain_id": 186, "localhost_only": 1}))
        r.preview(spec(target="mock"))
        r.history()
    assert r.det.looks == 0


def test_the_preview_adds_a_warning_for_a_missing_name_and_never_refuses(runner):
    bad = graph({"/joint_states": JS, "/camera/color/image_raw/compressed": CMP}, {"/joint_states": RIGHT})          # no wrist camera, no controller
    r = runner(g=bad)
    sp = spec(target="real", ros={"domain_id": 186, "localhost_only": 1})
    before = r.preview(sp)
    nb = next(c for c in before["checks"] if c["id"] == "names_on_robot")                                           # nothing cached yet: a note, never "ok", never blocking
    assert nb["ok"] is False and nb["blocking"] is False and "names not checked on the robot" in nb["text"]
    r.detect_names("real", 186, 1, WP)
    pv = r.preview(sp)
    chk = next(c for c in pv["checks"] if c["id"] == "names_on_robot")
    assert chk["ok"] is False and chk["blocking"] is False and "wrist camera topic" in chk["text"] and "controller" in chk["text"] and "domain 186" in chk["text"]
    assert pv["problems"] == before["problems"] and pv["ok"] == before["ok"]                                        # not a refusal
    r2 = runner(g=FULL)
    r2.detect_names("real", 186, 1, WP)
    c2 = next(c for c in r2.preview(sp)["checks"] if c["id"] == "names_on_robot")
    assert c2["ok"] is True and c2["blocking"] is False
    r3 = runner(g=bad)
    r3.detect_names("real", 186, 1, WP)
    other = next(c for c in r3.preview(spec(target="real", ros={"domain_id": 187, "localhost_only": 1}))["checks"] if c["id"] == "names_on_robot")
    assert other["ok"] is False and "not checked" in other["text"] and "domain 186" not in other["text"]                    # another domain: not this look
    assert not any(c["id"] == "names_on_robot" for c in r3.preview(spec(target="mock"))["checks"])


def test_the_spec_still_carries_the_five_names_whatever_the_look_found(runner):
    r = runner(g=graph({}))
    r.detect_names("real", 186, 1, WP)
    pv = r.preview(spec(target="real", ros={"domain_id": 186, "localhost_only": 1}))
    assert pv["names"] == ASKED and "--head-topic" in pv["argv"]


# ------------------------------------------------------------------------------------------------ HTTP: read-only, no control needed, one answer shape
import test_script_run_http as H  # noqa: E402


class TestHttp(H.Base):
    def setUp(self):
        super().setUp()
        self.det = ND.NameDetector(graph_fn=lambda d, l: {"topics": FULL["topics"], "joints": FULL["joints"]})
        self.sr.detector = self.det

    def test_the_action_answers_without_control_and_not_from_the_status_poll(self):
        self.status("A")
        for _ in range(3):
            self.status("A")
        assert self.det.looks == 0
        self.status("B")                                            # page B does not control the robot page: the look is still allowed
        d = self.j(self.act({"action": "script_names_detect", "target": "real", "domain_id": 186, "localhost_only": 1, "model_id": H.WP}, page="B"))
        assert d["ok"] is True and d["domain_id"] == 186 and d["error"] is None and set(d["fields"]) == set(ASKED)
        assert d["fields"]["controller"] == dict(asked=ASKED["controller"], value=ASKED["controller"], state="found", candidates=[ASKED["controller"]], reason=d["fields"]["controller"]["reason"], changed=False)
        assert self.det.looks == 1

    def test_the_action_refuses_bad_values_and_a_target_without_the_flag(self):
        r = self.act({"action": "script_names_detect", "target": "real", "domain_id": 999, "model_id": H.WP})
        assert r.code == 400
        r = self.act({"action": "script_names_detect", "target": "real", "model_id": H.WP, "surprise": 1})
        assert r.code == 400 and "unexpected field" in self.j(r)["message"]
        self.sr.targets["real"] = __import__("dataclasses").replace(self.sr.targets["real"], allow_script_runs=False)
        r = self.act({"action": "script_names_detect", "target": "real", "domain_id": 186, "model_id": H.WP})
        assert r.code == 409 and self.det.looks == 0


# ------------------------------------------------------------------------------------------------ the spec: the empty prefix is a valid value
def test_a_remembered_empty_prefix_is_kept_in_the_rebuilt_spec_and_accepted_by_detection(runner):
    rec = {"model_id": WP, "target": "real", "mode": "test", "real": True, "names": {"arm_prefix": "", "head_topic": "/h", "wrist_topic": ""}, "env": {}}
    sp = S.ScriptRunner.spec_of_record(rec)
    assert sp["names"] == {"arm_prefix": "", "head_topic": "/h"}
    out = runner(graph_fn=lambda d, l: {"topics": {"/joint_states": [JS]}, "joints": {"/joint_states": PLAIN}}).detect_names("real", 186, 1, WP, names={"arm_prefix": ""})
    f = out["fields"]["arm_prefix"]
    assert (f["asked"], f["value"], f["state"]) == ("", "", "found")


def test_the_preview_says_names_not_checked_after_a_failed_look_and_looking_while_one_runs(runner):
    def boom(d, l):
        raise ND.GraphError("rclpy cannot be imported")
    r = runner(graph_fn=boom)
    sp = spec(target="real", ros={"domain_id": 186, "localhost_only": 1})
    r.detect_names("real", 186, 1, WP)
    pv = r.preview(sp)
    c = next(c for c in pv["checks"] if c["id"] == "names_on_robot")
    assert c["ok"] is False and c["blocking"] is False and "names not checked on the robot (Could not look: rclpy cannot be imported)" in c["text"]
    assert pv["ok"] and r.det.looks == 1                                                                             # a note: no block, no new look
    r.det._inflight[(186, 1)] = object()                                                                             # a look is running now
    assert "looking" in next(c for c in r.preview(sp)["checks"] if c["id"] == "names_on_robot")["text"]
