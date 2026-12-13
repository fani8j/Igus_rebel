"""Unit tests for the safety helpers of gr00t_real_infer.py (pure functions, no ROS needed).

    cd tools/groot_inference/james_client && ~/venvs/gr00t_client/bin/python -m pytest -p no:anyio test_gr00t_real_infer.py
"""
import argparse
import json
import queue
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gr00t_real_infer as g  # noqa: E402

LO, HI = g.load_train_range()
KW = dict(max_j2=1.55, train_lo=LO, train_hi=HI, margin=0.05, limits=None)


def chunk_at(q, n=4):
    return np.tile(np.asarray(q, float), (n, 1))


MID = [0.4, 0.5, 1.2, 0.0, 0.5, 0.0]


# ------------------------------------------------------------------ image fit
def img(w, h):
    return np.zeros((h, w, 3), np.uint8)


def test_aspect_matches():
    assert g.aspect_matches(640, 480, g.VIDEO_SIZE)
    assert g.aspect_matches(1280, 960, g.VIDEO_SIZE)
    assert not g.aspect_matches(1920, 1080, g.VIDEO_SIZE)
    assert not g.aspect_matches(1280, 720, g.VIDEO_SIZE)
    assert g.aspect_matches(644, 480, g.VIDEO_SIZE)       # 0.6 % off: ok
    assert not g.aspect_matches(660, 480, g.VIDEO_SIZE)   # 3 % off


@pytest.mark.parametrize("w,h", [(1920, 1080), (1280, 720)])
def test_fit_refuse_16_9(w, h):
    with pytest.raises(ValueError) as e:
        g.fit_image(img(w, h), g.VIDEO_SIZE, "refuse", "head")
    msg = str(e.value)
    assert "head" in msg and f"{w}x{h}" in msg and "crop" in msg and "stretch" in msg and "refuse" in msg


@pytest.mark.parametrize("w,h", [(1920, 1080), (1280, 720), (640, 480), (1280, 960), (800, 600)])
@pytest.mark.parametrize("fit", ["crop", "stretch"])
def test_fit_output_size(w, h, fit):
    assert g.fit_image(img(w, h), g.VIDEO_SIZE, fit).shape == (480, 640, 3)


def test_fit_equal_aspect_is_plain_resize_even_with_refuse():
    assert g.fit_image(img(1280, 960), g.VIDEO_SIZE, "refuse").shape == (480, 640, 3)
    a = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert g.fit_image(a, g.VIDEO_SIZE, "refuse") is a


def test_crop_is_centered_and_stretch_is_not():
    a = np.zeros((1080, 1920, 3), np.uint8)
    a[:, 960 - 100:960 + 100] = 255          # bright centre stripe, 200 px wide, in the middle of 1920
    a[:, :240] = 128                          # left edge band (cut away by the crop: 1920 -> 1440 keeps x 240..1680)
    c = g.fit_image(a, g.VIDEO_SIZE, "crop")
    assert c[240, 320 - 3:320 + 3].min() == 255          # centre stripe stays at the centre
    assert not (c == 128).any()                           # the left band is gone
    cropped = g.center_crop_to_aspect(a, g.VIDEO_SIZE)
    assert cropped.shape == (1080, 1440, 3)
    s = g.fit_image(a, g.VIDEO_SIZE, "stretch")
    assert (s == 128).any()                               # stretch keeps the whole width


def test_center_crop_tall_image():
    assert g.center_crop_to_aspect(img(480, 800), g.VIDEO_SIZE).shape == (360, 480, 3)


def test_prepare_image_compressed_and_sizes():
    import cv2
    ok, buf = cv2.imencode(".jpg", np.full((720, 1280, 3), 100, np.uint8))

    class Msg:
        format = "jpeg"
        data = buf.tobytes()
    rgb, src = g.prepare_image(Msg, g.VIDEO_SIZE, "crop", "wrist")
    assert src == (1280, 720) and rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    with pytest.raises(ValueError):
        g.prepare_image(Msg, g.VIDEO_SIZE, "refuse", "wrist")


def test_prepare_image_raw_rgb_channel_order():
    a = np.zeros((480, 640, 3), np.uint8)
    a[..., 0] = 200   # red channel in an rgb8 message

    class Msg:
        encoding, height, width, step = "rgb8", 480, 640, 640 * 3
        data = a.tobytes()
    rgb, _ = g.prepare_image(Msg, g.VIDEO_SIZE)
    assert rgb[0, 0].tolist() == [200, 0, 0]


# ------------------------------------------------------------------ training range / j2 / nan
def test_clean_chunk_passes_untouched():
    c, notes = g.sanitize_chunk(chunk_at(MID), chunk_at(MID, 16), **KW)
    assert np.array_equal(c, chunk_at(MID)) and notes == {}


def test_embedded_range_values():
    assert LO.tolist() == [-0.421, -0.656, 0.245, -3.028, -1.307, -2.461]
    assert HI.tolist() == [1.283, 1.681, 2.349, 2.911, 1.553, 3.021]


def test_train_stats_file(tmp_path):
    p = tmp_path / "statistics.json"
    p.write_text(json.dumps({"new_embodiment": {"action": {"single_arm": {"min": [0] * 6, "max": [1] * 6}}}}))
    lo, hi = g.load_train_range(str(p))
    assert lo.tolist() == [0] * 6 and hi.tolist() == [1] * 6
    p.write_text(json.dumps({"new_embodiment": {"action": {"single_arm": {"min": [0] * 5, "max": [1] * 5}}}}))
    with pytest.raises(ValueError):
        g.load_train_range(str(p))


def test_within_margin_is_clamped_and_logged():
    q = list(MID)
    q[0] = HI[0] + 0.03          # 0.03 beyond j1 max (margin 0.05)
    c, notes = g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    assert c[:, 0].max() == pytest.approx(HI[0])
    assert notes["train_clamp"]["joint1"] == pytest.approx(0.03, abs=1e-3)


def test_beyond_margin_stops():
    q = list(MID)
    q[0] = HI[0] + 0.06
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    assert e.value.reason == "outside_training_range"
    q = list(MID)
    q[3] = LO[3] - 0.2
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    assert e.value.reason == "outside_training_range" and "joint4" in str(e.value)


def test_j2_floor():
    q = list(MID)
    q[1] = 1.56
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    assert e.value.reason == "j2_floor"
    q[1] = 1.55   # exactly at the floor is allowed
    g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    # j2 above the floor AND above the training range: the j2 reason wins (checked first)
    q[1] = 1.9
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(chunk_at(q), chunk_at(q, 16), **KW)
    assert e.value.reason == "j2_floor"


def test_j2_floor_only_one_step_in_chunk():
    c = chunk_at(MID)
    c[2, 1] = 1.6
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(c, chunk_at(MID, 16), **KW)
    assert e.value.reason == "j2_floor"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_stops(bad):
    c = chunk_at(MID)
    c[1, 4] = bad
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(c, c, **KW)
    assert e.value.reason == "nonfinite"
    # NaN only in the part of the model output that would not be executed also stops
    full = chunk_at(MID, 16)
    full[12, 2] = bad
    with pytest.raises(g.StopRun) as e:
        g.sanitize_chunk(chunk_at(MID), full, **KW)
    assert e.value.reason == "nonfinite"


def test_bad_shape_stops():
    with pytest.raises(g.StopRun):
        g.sanitize_chunk(np.zeros((4, 5)), np.zeros((16, 5)), **KW)


def test_urdf_clip_after_range():
    limits = np.array([[-0.2, 0.2]] * 6)
    c, notes = g.sanitize_chunk(chunk_at([0.3, 0, 0.3, 0, 0, 0]), chunk_at([0.3, 0, 0.3, 0, 0, 0], 16),
                                **{**KW, "limits": limits})
    assert c.max() <= 0.2 and notes["urdf_clip"] is True


# ------------------------------------------------------------------ gate (existing guards)
def test_check_chunk_gates():
    q = np.array(MID)
    g.check_chunk(q, chunk_at(q), 0.3, 0.15)
    with pytest.raises(g.StopRun) as e:
        g.check_chunk(q, chunk_at(q + 0.35), 0.3, 0.15)
    assert e.value.reason == "gate"
    c = chunk_at(q)
    c[2:] += 0.2
    with pytest.raises(g.StopRun) as e:
        g.check_chunk(q, c, 0.3, 0.15)
    assert e.value.reason == "gate"


# ------------------------------------------------------------------ hardware state
def hw(**kw):
    d = dict(recv=100.0, connected=True, latched=False, latch_reason="", mask=0, kinstate=0, activated=True)
    d.update(kw)
    return d


def test_hw_ok():
    assert g.evaluate_hardware_state(hw(), 100.2) is None


@pytest.mark.parametrize("kw,needle", [
    (dict(latched=True, latch_reason="overcurrent"), "latched"),
    (dict(connected=False), "not connected"),
    (dict(activated=False), "not activated"),
    (dict(mask=2), "drives disabled"),
    (dict(kinstate=3), "kinematics"),
])
def test_hw_faults(kw, needle):
    assert needle in g.evaluate_hardware_state(hw(**kw), 100.1)


def test_hw_missing_and_stale():
    assert "no hardware_state" in g.evaluate_hardware_state(None, 1.0)
    assert g.evaluate_hardware_state(hw(), 100.5) is None          # exactly 0.5 s: still ok
    assert "0.6" in g.evaluate_hardware_state(hw(), 100.6)


def test_hw_summary():
    s = g.hw_summary(hw(mask=2), 100.25)
    assert s == {"latched": False, "mask": 2, "kinstate": 0, "connected": True, "activated": True, "age": 0.25}
    assert g.hw_summary(None, 1.0) is None


# ------------------------------------------------------------------ stall
def run_stall(det, secs, step, q_of_t):
    t = 0.0
    det.sample(0.0, q_of_t(0.0))
    while t < secs - 1e-9:
        t += step
        det.sample(step, q_of_t(t))
        if det.stalled():
            return t
    return None


def test_stall_detects_after_window():
    det = g.StallDetector(3.0, 0.02)
    t = run_stall(det, 6.0, 0.05, lambda t: np.array(MID))
    assert t == pytest.approx(3.0, abs=0.06)


def test_no_stall_while_moving():
    det = g.StallDetector(3.0, 0.02)
    assert run_stall(det, 10.0, 0.05, lambda t: np.array(MID) + 0.05 * t) is None


def test_no_stall_before_window():
    det = g.StallDetector(3.0, 0.02)
    det.sample(0.0, MID)
    det.sample(2.9, MID)
    assert not det.stalled()


def test_stall_after_motion_stops():
    det = g.StallDetector(3.0, 0.02)
    t = run_stall(det, 10.0, 0.05, lambda t: np.array(MID) + 0.1 * min(t, 2.0))
    assert t is not None and 4.8 < t < 5.2      # moved until t=2, then 3 s of nothing


def test_stall_reset_per_stage():
    det = g.StallDetector(3.0, 0.02)
    run_stall(det, 3.5, 0.05, lambda t: np.array(MID))
    det.reset()
    det.sample(0.0, MID)
    det.sample(1.0, MID)
    assert not det.stalled()


def test_stall_time_not_counted_while_waiting():
    # the detector only advances by the dt passed in (execution time); calling stalled() after a long wall wait is a no-op
    det = g.StallDetector(3.0, 0.02)
    det.sample(0.0, MID)
    det.sample(1.0, MID)
    assert not det.stalled()          # nothing advanced although (hypothetically) minutes passed at the Enter prompt


def test_stall_slow_motion_just_above_threshold_is_not_stall():
    det = g.StallDetector(3.0, 0.02)
    assert run_stall(det, 8.0, 0.05, lambda t: np.array(MID) + 0.01 * t) is None   # 0.03 rad per 3 s


# ------------------------------------------------------------------ step limits / go-start
def test_step_limits():
    assert g.step_limit_reason(0, 0, 1500, 3000) is None
    assert g.step_limit_reason(1499, 2000, 1500, 3000) is None
    assert g.step_limit_reason(1500, 1500, 1500, 3000) == "timeout_stage"
    assert g.step_limit_reason(100, 3000, 1500, 3000) == "timeout_total"
    assert g.step_limit_reason(1500, 3000, 1500, 3000) == "timeout_total"


def test_go_start_duration():
    q = np.zeros(6)
    tgt = np.array(g.TRAIN_START_Q)
    assert g.go_start_duration(q, tgt, 8.0) == pytest.approx(8.0)                     # 1.047 / 0.2 = 5.2 < 8
    assert g.go_start_duration(q, tgt + [0, 0, 0, 3.0, 0, 0], 8.0) == pytest.approx(15.0)   # 3.0 / 0.2


# ------------------------------------------------------------------ arg validation
def parse(*argv):
    # re-use main()'s parser by letting it fail before touching ROS: build_stages / validate_args are what we test
    ap_args = ["--model-type", "segmented", "--goal-sequence", "LidFront", *argv]
    return ap_args


def ns(**kw):
    d = dict(model_type="segmented", goal_sequence="LidFront", instruction=None, execution_horizon=8, speed_scale=0.25,
             fps=15.0, start_duration=8.0, max_steps=1500, max_total_steps=3000, stall_window=3.0, stall_rad=0.02,
             max_image_age=0.5, max_joint_age=0.5, max_hw_age=0.5, max_start_dev=0.1, max_step_rad=0.05,
             train_margin=0.05, max_j2=1.55, execute=False, i_understand_this_moves_the_real_robot=False,
             i_understand_no_drive_monitoring=False, no_hardware_state=False, allow_multi_flap_without_done=False)
    d.update(kw)
    return argparse.Namespace(**d)


def check(**kw):
    a = ns(**kw)
    g.validate_args(a, g.build_stages(a))


def test_dry_run_ok():
    check()


def test_execute_needs_confirmation():
    with pytest.raises(g.ArgError, match="i-understand-this-moves-the-real-robot"):
        check(execute=True)
    check(execute=True, i_understand_this_moves_the_real_robot=True)


def test_no_hardware_state_with_execute_needs_second_flag():
    with pytest.raises(g.ArgError, match="no-drive-monitoring"):
        check(execute=True, i_understand_this_moves_the_real_robot=True, no_hardware_state=True)
    check(execute=True, i_understand_this_moves_the_real_robot=True, no_hardware_state=True,
          i_understand_no_drive_monitoring=True)
    check(no_hardware_state=True)    # dry run without the topic is fine


def test_multi_flap_segmented_refused():
    with pytest.raises(g.ArgError, match="task_done"):
        check(goal_sequence="LidFront,LidBack")
    with pytest.raises(g.ArgError, match="task_done"):
        check(goal_sequence="LidFront,LidBack", execute=True, i_understand_this_moves_the_real_robot=True)
    check(goal_sequence="LidFront,LidBack", allow_multi_flap_without_done=True)
    check(model_type="clean")
    check(instruction="open the front flap of the cardboard box")


def test_unknown_flap_and_bad_numbers():
    with pytest.raises(g.ArgError):
        check(goal_sequence="LidTop")
    for bad in (dict(execution_horizon=17), dict(speed_scale=0.0), dict(stall_window=-1.0), dict(max_total_steps=0),
                dict(speed_scale=float("nan")), dict(train_margin=-0.1)):
        with pytest.raises(g.ArgError):
            check(**bad)


# ------------------------------------------------------------------ keyboard flush
def test_keys_flush_drops_queued_enter():
    k = g.Keys(start=False)
    k.q.put("")           # an Enter typed during the previous trajectory
    k.q.put("n")
    k.flush()
    with pytest.raises(queue.Empty):
        k.q.get_nowait()


def test_keys_wait_ignores_stale_and_returns_fresh(capsys):
    import threading
    import time
    k = g.Keys(start=False)
    k.q.put("")                                   # stale Enter: must not approve the prompt
    threading.Timer(0.3, lambda: k.q.put("q")).start()
    t0 = time.time()
    assert k.wait("go? ") == "q"
    assert time.time() - t0 >= 0.25               # it really waited for the fresh answer


def test_keys_eof_is_quit_for_prompts_but_not_for_poll():
    k = g.Keys(start=False)
    k.eof = True
    assert k.poll() is None
    assert k.wait("go? ") == "q"


# ------------------------------------------------------------------ end-reason / exit-code table
def test_exit_codes():
    assert g.EXIT_CODES["done"] == 0 and g.EXIT_CODES["manual_q"] == 0 and g.EXIT_CODES["ctrl_c"] == 130
    for r in ("drive_fault", "stall", "j2_floor", "gate", "nonfinite", "timeout_stage"):
        assert g.EXIT_CODES.get(r, 1) != 0
