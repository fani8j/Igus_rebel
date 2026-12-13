"""Plain-language reject causes (live/diagnosis.py) and how a rejected request carries them."""
import dataclasses

from box_seam_detection.live import diagnosis as D
from box_seam_detection.live import orchestrator as orch

SIZES = {"long": [330, 450], "short": [230, 380]}


def _record(long_mm=442.0, short_mm=309.0, bottom_px=200.0):
    l, s = long_mm / 1000.0, short_mm / 1000.0
    y1 = 1079.0 - bottom_px
    return {"image_size": [1920, 1080], "top_face": {
        "corners_xyz_camera_m": {"back_left": [0, 0, 1], "back_right": [l, 0, 1],
                                 "front_right": [l, s, 1], "front_left": [0, s, 1]},
        "corners_px": {"back_left": [700, 600], "back_right": [1150, 600],
                       "front_right": [1200, y1], "front_left": [650, y1]}}}


def _cause(record, stage, reasons, **kw):
    out = D.diagnose(record, stage, reasons, SIZES, **kw)
    assert out["message"]
    return out["cause"], out["message"]


def test_open_lid_of_12_11():
    cause, text = _cause(_record(437, 152), "top_size", ["top_size_out_of_range(long=437.4mm,...)"])
    assert cause == D.LID_OPEN and "437 x 152 mm" in text
    cause, text = _cause(_record(437, 151), "record", ["needs_review", "raised_flap(angle=16.8deg): press the flap flat"])
    assert cause == D.LID_OPEN and "17 deg" in text
    # a wall fitted instead of the flap: the impossible angle is not quoted
    cause, text = _cause(_record(437, 151), "record", ["raised_flap(step=11.3mm,angle=118.5deg): press the flap flat"])
    assert cause == D.LID_OPEN and "118" not in text and "11 mm" in text
    cause, text = _cause(_record(), "flap_check", ["flap_angle_too_large(7.4deg)"])
    assert cause == D.LID_OPEN and "7 deg" in text


def test_box_at_border_names_the_edge():
    cause, text = _cause(_record(bottom_px=0.4), "record", ["needs_review", "corner_front_left(near_border)"])
    assert cause == D.BOX_AT_BORDER and "bottom" in text
    # clipped half box: the border is the cause, not an open lid
    assert _cause(_record(442, 180, bottom_px=2.0), "top_size", ["top_size_out_of_range(x)"])[0] == D.BOX_AT_BORDER
    assert _cause(_record(bottom_px=60), "record", ["needs_review"])[0] != D.BOX_AT_BORDER


def test_other_causes():
    assert _cause(_record(600, 400), "top_size", ["top_size_out_of_range(x)"])[0] == D.WRONG_SIZE
    assert _cause(_record(452, 310), "rectangle", ["rectangle_inconsistent(A=22mm)"])[0] == D.OUTLINE_UNCLEAR
    cause, text = _cause(_record(), "record", ["needs_review", "corner_flags(front_right)", "corner_front_right(large_shift)"])
    assert cause == D.OUTLINE_UNCLEAR and "front_right" in text
    assert _cause(_record(), "cut_permission", ["cut_blocked(generic_seam_unconfirmed: x)"])[0] == D.SEAM_UNCLEAR
    assert _cause({}, "record", ["no_top_face"], operator_hint={"suggestion": "move it"})[0] == D.NO_BOX
    assert _cause(None, "brand_new", ["x"])[0] == D.OTHER


def test_summarize_majority_last_burst_and_disagreement():
    a = lambda c, b: {"burst": b, "outcome": "rejected", "diagnosis": {"cause": c, "message": c}}  # noqa: E731
    assert D.summarize([a("seam_unclear", 1), a("lid_open", 1), a("lid_open", 1)])["cause"] == "lid_open"
    assert D.summarize([a("lid_open", 1), a("lid_open", 1), a("seam_unclear", 2)])["cause"] == "seam_unclear"
    assert D.summarize([a("seam_unclear", 1), a("lid_open", 1)])["cause"] == "lid_open"       # tie: priority
    out = D.summarize([{"outcome": "accepted"}] * 3, ["consensus_disagree(max corner 8.1 mm, max seam 1.0 mm)"])
    assert out["cause"] == D.FRAMES_DISAGREE and "8.1 mm" in out["message"]
    assert D.summarize([{"outcome": "rejected"}]) is None and D.summarize([]) is None


def test_same_cause_counter():
    c = D.SameCauseCounter()
    assert [c.update(False, "lid_open") for _ in range(3)] == [1, 2, 3]
    assert c.update(False, "box_at_border") == 1 and c.update(True, None) == 0 and c.update(False, "lid_open") == 1


def test_result_carries_the_message_first_and_the_code_last():
    res = orch.DetectResult(success=False, status="rejected", reason="consensus_not_reached(0/3)",
                            reasons=["consensus_not_reached(0/3)"], attempts=[
                                {"burst": 1, "diagnosis": {"cause": "lid_open", "message": "Lid open."}}])
    before = dataclasses.replace(res, attempts=[])
    orch._add_diagnosis(before)
    assert before.reason == "consensus_not_reached(0/3)" and before.diagnosis is None      # nothing known: unchanged
    orch._add_diagnosis(res)
    assert res.reason == "Lid open. [consensus_not_reached(0/3)]"
    assert res.reasons == ["consensus_not_reached(0/3)", "diagnosis:lid_open"] and not res.success
