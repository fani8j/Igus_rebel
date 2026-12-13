"""Names on the robot, page side (frontend_name_detect.js under node with a stub DOM): the tags, the select for `choose`, typed values win, remembered
values are replaced only when missing with a unique candidate, the checked line, the debounced look when the ROS fields change, no look on a status poll."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "vla_hub" / "static"
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


@pytest.fixture(scope="module")
def flow():
    r = subprocess.run([NODE, str(HERE / "frontend_name_detect.js"), str(STATIC)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_no_errors(flow):
    assert flow["errors"] == []


def test_the_mock_target_has_no_look_and_no_button(flow):
    assert flow["N1"] == {"detects": 0, "hasLine": False, "hasAgain": False}


def test_a_real_target_looks_once_and_tags_each_field(flow):
    n = flow["N2"]
    assert n["detects"] == 1 and n["req"]["target"] == "real" and n["req"]["domain_id"] == 11 and n["req"]["localhost_only"] == 1 and n["req"]["force"] is False
    assert n["req"]["names"]["wrist_topic"] == "/w"                                                      # the form's values are judged
    assert n["tags"]["joint_states_topic"] == {"text": "found on the robot", "state": "found", "title": "because"}
    assert n["tags"]["controller"]["text"] == "choose one" and n["tags"]["controller"]["title"] == "two could be it"
    assert n["line"] == "Names checked on domain 11 at 10:00:01."


def test_a_unique_candidate_replaces_an_untouched_field_and_the_line_says_so(flow):
    n = flow["N2"]
    assert n["names"]["wrist_topic"] == "/arm_right/w" and n["previewNames"] == {"wrist_topic": "/arm_right/w"}
    assert n["notes"] == ["wrist topic changed to /arm_right/w: the one in the field is not on the robot."]
    assert n["names"]["controller"] == "/c/follow_joint_trajectory"                                      # choose: nothing was picked for the operator


def test_choose_offers_a_select_and_the_pick_goes_into_the_field(flow):
    n = flow["N2"]
    assert n["pickOptions"] == ["", "/a_right/follow_joint_trajectory", "/b_right/follow_joint_trajectory"] and n["pickOnOthers"] is False
    assert n["chosen"]["value"] == "/b_right/follow_joint_trajectory" and n["chosen"]["tag"]["state"] == "found"
    assert n["chosen"]["spec"]["controller"] == "/b_right/follow_joint_trajectory"


def test_a_status_poll_never_starts_a_look(flow):
    assert flow["N2"]["afterPolls"] == 0


def test_a_value_typed_in_this_tab_wins(flow):
    n = flow["N3"]
    assert n["req"]["wrist_topic"] == "/mine" and n["wrist"] == "/mine" and n["notes"] == 0
    assert n["tag"]["state"] == "missing" and n["tag"]["text"] == "not on the robot"


def test_a_remembered_value_is_replaced_only_when_missing_with_a_unique_candidate(flow):
    n = flow["N4"]
    assert n["banner"] and n["req"]["head_topic"] == "/old_head" and n["req"]["wrist_topic"] == "/w"
    assert n["head"] == "/new_head" and n["wrist"] == "/w"
    assert n["notes"] == ["head topic changed to /new_head: the remembered one is not on the robot."]
    assert n["controllerTag"]["state"] == "missing" and n["controller"] == "/c/follow_joint_trajectory"     # missing without candidate: the text stays
    assert n["spec"] == {"head_topic": "/new_head", "wrist_topic": "/w"}


def test_errors_are_a_line_and_change_nothing(flow):
    n = flow["N5"]
    assert n["line"].startswith("Could not look: ") and "did not finish" in n["line"] and n["state"] == "error" and n["tags"] == [None, None]
    assert n["names"]["wrist_topic"] == "/w"
    assert flow["N5b"]["line"] == "Could not look: target real does not allow script runs"


def test_the_ros_fields_look_again_debounced_and_the_button_forces(flow):
    n = flow["N6"]
    assert n["first"] == {"domain_id": 11, "localhost_only": 1, "force": False}
    assert n["beforeDebounce"] == 0                                                                      # nothing before the 1 s timer
    assert n["afterChange"] == [{"domain_id": 15, "localhost_only": 1, "force": False}]
    assert n["sameValues"] == 0                                                                          # the same values: no new look
    assert n["again"]["force"] is True and n["again"]["domain_id"] == 15


def test_an_empty_arm_prefix_is_a_typed_value_with_a_hint(flow):
    n = flow["N7"]
    assert n["hint"] == "Empty = no prefix (joint1 .. joint6)"
    assert n["value"] == "" and n["hasKey"] and n["spec"] == {"arm_prefix": ""}                  # sent as "", never the default
    assert n["afterLook"] == {"looks": 1, "req": "", "value": "", "spec": ""}                    # detection proposing arm_right_ does not overwrite a cleared field
    assert n["remembered"] == {"value": "", "spec": {"arm_prefix": ""}}                          # a remembered "" survives the reload
    assert n["stored"] == {"value": "", "req": "", "notes": 0}


def test_round4_a_names_result_without_domain_or_time_says_so_and_never_prints_undefined(flow):
    n = flow["N8"]
    assert n["noFields"] == {"line": "Names checked (no time reported).", "state": "unknown"}      # neutral style: not the success state
    assert n["badTime"] == {"line": "Names checked (no time reported).", "state": "unknown"}
    assert n["withError"]["line"] == "Could not look: the graph is not readable" and n["withError"]["state"] == "error"
    assert "undefined" not in n["noFields"]["line"] and "undefined" not in n["badTime"]["line"]


def test_round4_the_real_target_cue_is_sticky_first_in_the_form_and_only_for_a_real_target(flow):
    n = flow["N8"]
    assert n["realTest"]["cue"] == "Real robot: ROS domain 11, localhost 1" and n["realTest"]["cueFirst"] == "sr-real-cue"
    assert n["mockTest"]["cue"] is None
    assert n["switchedToReal"]["cue"] == "Real robot: ROS domain 11, localhost 1" and n["backToMock"]["cue"] is None


def test_round4_the_form_tells_the_page_its_target_through_the_hook(flow):
    n = flow["N8"]
    assert n["realTest"]["hook"][-1] is True and n["mockTest"]["hook"][-1] is False            # the page never reads the form's DOM
    assert n["switchedToReal"]["hookLast"] is True and n["backToMock"]["hookLast"] is False


def test_round4_the_final_buttons_name_the_real_target(flow):
    n = flow["N8"]
    assert n["realTest"]["start"] == "Start (real robot, no movement)"                         # real target, the no-movement Test mode
    assert n["mockTest"]["start"] == "Start" and n["mockMove"]["start"] == "Start" and n["mockMove"]["confirm"] is False      # mock buttons are unchanged
    assert n["realMove"]["start"] == "Review real arm motion"                                                    # opens the confirmation
    c = n["realConfirm"]
    assert c["go"] == "Start real arm motion"                                                   # the final button of the real-motion confirmation
    assert c["realSentence"] == "This moves the REAL arm. Keep the E-stop within reach."  # round 6: this fixture preview has no arm, so the sentence does not guess one
    assert c["ack"].strip() == "I am at the robot with the E-stop within reach"
