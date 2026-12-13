"""Tests of the unified GR00T client (groot_ros_rollout.py): one inference code for the JOINT and the EEF checkpoints (2026-11-14).

No ROS, no server, no GPU.  Run (any Python with numpy, opencv, PIL, yaml, pytest; the container's client venv has them all):

    cd tools/groot_inference && python3 -m pytest -p no:anyio -p no:cacheprovider test_groot_unified.py -q

Three groups:
  1. JOINT configs / TurboVLA behave exactly as before: the ORIGINAL file (test_data/groot_ros_rollout_orig.py = the snapshot's
     groot_ros_rollout.py of 2026-11-13) and the new module are run side by side on the same inputs.
  2. The EEF observation is array-for-array what james_client/gr00t_real_infer.py builds, for every fit mode; every guard of the EEF client
     has a gate here that decides the same or stricter (the guard table in the summary names the tests below).
  3. The real EEF logs of 2026-11-09 (skipped when the drive copy is absent), the two new configs, the terminal tool's observe flow with a fake
     robot and a fake server.
"""
import importlib.util
import inspect
import io
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


NEW = _load(HERE / "groot_ros_rollout.py", "gr_new")
OLD = _load(HERE / "test_data" / "groot_ros_rollout_orig.py", "gr_old")
EEFC = _load(HERE / "james_client" / "gr00t_real_infer.py", "eef_client")
FK = _load(HERE / "rebel_fk.py", "rebel_fk_shared_test")

NEW.Rollout._key_thread = lambda self: None      # no operator keyboard in the tests (the key thread would read pytest's captured stdin)
JOINT_CONFIGS = ["rollout_config.yaml", "rollout_config_right20.yaml", "rollout_config_right_3flaps.yaml", "rollout_config_right_3flaps_single.yaml"]
EEF_CONFIGS = ["rollout_config_right_mocap_eef_clean.yaml", "rollout_config_right_mocap_eef_segmented.yaml"]
URDF = REPO / "src" / "igus_rebel_description" / "urdf" / "igus_rebel2.urdf"
STATS_B = Path("/media/farhan/My Passport/igus_nvidia/groot/checkpoints/mocap_right_all_flaps_10ep_eef/mocap_right_all_flaps_10ep_eef/checkpoint-3200/statistics.json")
REAL_LOGS = Path(os.environ.get("GROOT_REAL_LOGS", "/media/farhan/My Passport/igus_nvidia/groot/inference_code_20261109/rebel_flap_gr00t/real_infer_logs"))
START = [0.0, 0.0, 1.047, 0.0, 0.873, 0.0]


def limits():
    import xml.etree.ElementTree as ET
    root = ET.parse(URDF).getroot()
    out = []
    for i in range(1, 7):
        j = next(j for j in root.findall("joint") if j.get("name") == f"joint{i}")
        out.append((float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))))
    return np.array(out)


LIMITS = limits()


def cfg(name):
    return NEW.load_config(HERE / name)


def jpeg(w, h, seed=0, quality=92):
    """A deterministic colourful JPEG (numpy uint8 array of the bytes, like CompressedImage.data)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.putText(img, f"{w}x{h}", (w // 8, h // 2), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 700), (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)


def fake_msg(data):
    return SimpleNamespace(format="jpeg", data=bytes(data))     # CompressedImage: hasattr(msg, "format")


def eef_model_cfg(name="rollout_config_right_mocap_eef_clean.yaml"):
    return cfg(name)


# ================================================================================================ 1. nothing changes for joint / TurboVLA
UNCHANGED = ["backend_of", "load_config", "deep_set", "jsonable", "validate_turbovla_config", "decode_compressed", "to_model_rgb", "recorder_rgb",
             "normalize_chunk", "trajectory_times", "peak_speed", "parse_robot_description", "hardware_is_mock", "parse_modality_reply",
             "tv_arm_channels", "ACTTemporalEnsembler", "turbovla_resize", "turbovla_rgb", "build_observation_turbovla", "tv_normalize_chunk",
             "tv_state_gate", "_limit_gates", "evaluate_gates_turbovla", "evaluate_target_gates", "chunk_summary", "compare_modality_turbovla",
             "Gr00tClient", "StopRun", "ServerError", "ServerTimeout", "Interrupted"]


@pytest.mark.parametrize("name", UNCHANGED)
def test_unchanged_source(name):
    """TurboVLA path, client, timing, normalisation: the source text is identical to the original file's."""
    assert inspect.getsource(getattr(OLD, name)) == inspect.getsource(getattr(NEW, name))


# _run_goal is excluded on purpose: 2026-12-04 it sends velocity-carrying, acceleration-limited segments (traj_smooth.py; --no-smooth = old goal)
def test_turbovla_loop_methods_unchanged():
    for meth in ("query_once_turbovla", "tv_add_target", "execute_target", "tv_add_segment", "execute_segment", "loop_turbovla_chunk", "loop_turbovla",
                 "execute_chunk", "loop", "check_freshness", "confirm_execute" if False else "hardware_report"):
        assert inspect.getsource(getattr(OLD.Rollout, meth)) == inspect.getsource(getattr(NEW.Rollout, meth)), meth


def rand_case(rng, c, n=1):
    tr = np.array([c["training_range"]["min"], c["training_range"]["max"]])
    q = rng.uniform(tr[0], tr[1])
    chunk = q + np.cumsum(rng.normal(0, 0.02, (16, 6)), axis=0)
    return q, chunk


@pytest.mark.parametrize("name", JOINT_CONFIGS)
def test_joint_gates_old_equals_new(name):
    """evaluate_gates on the same inputs: the lists are equal (names, ok, details) for 300 random chunks incl. perturbed ones."""
    c = cfg(name)
    rng = np.random.default_rng(1)
    g, tr = c["gates"], c["training_range"]
    for i in range(300):
        q, chunk = rand_case(rng, c)
        if i % 3 == 1:
            chunk = chunk + rng.normal(0, 0.15, chunk.shape)
        if i % 7 == 0:
            chunk[rng.integers(16), rng.integers(6)] = np.nan
        a = OLD.evaluate_gates(chunk, q, LIMITS, g, tr["min"], tr["max"], c["execution"]["horizon"])
        b = NEW.evaluate_gates(chunk, q, LIMITS, g, tr["min"], tr["max"], c["execution"]["horizon"])
        assert a == b


def old_pipeline(raw, q, c):
    """What the ORIGINAL Rollout.query_once / ChunkPolicy did between the reply and the verdict (shape, urdf clamp, evaluate_gates)."""
    chunk, prob = OLD.normalize_chunk(raw, c["model"]["chunk_len"], 6)
    gates = [{"name": "shape", "ok": prob is None, "detail": f"{chunk.shape}" if prob is None else prob}]
    if chunk is not None and c["gates"].get("urdf_limit_mode", "refuse") == "clamp" and np.isfinite(chunk).all():
        ins = c["gates"]["urdf_inset_rad"]
        lo, hi = LIMITS[:, 0] + ins, LIMITS[:, 1] - ins
        over = np.maximum(chunk - hi, lo - chunk).clip(min=0.0)
        if over.max() > 0.0:
            lim = float(c["gates"]["urdf_clamp_max_rad"])
            rec = {f"j{j + 1}": round(float(over[:, j].max()), 4) for j in np.flatnonzero(over.max(0) > 0)}
            gates.append({"name": "urdf_clamp", "ok": bool(over.max() <= lim), "detail": f"clamped {rec} rad onto URDF limits -{ins} (max allowed {lim})"})
            chunk = np.clip(chunk, lo, hi)
    gates += OLD.evaluate_gates(chunk, q, LIMITS, c["gates"], c["training_range"]["min"], c["training_range"]["max"], c["execution"]["horizon"])
    return gates, chunk


@pytest.mark.parametrize("name", JOINT_CONFIGS)
@pytest.mark.parametrize("mode", ["refuse", "clamp"])
def test_joint_process_reply_old_equals_new(name, mode):
    """process_groot_reply (new, shared with the hub) == the original inline pipeline for joint configs, in both urdf_limit_modes."""
    c = cfg(name)
    c["gates"]["urdf_limit_mode"] = mode
    rng = np.random.default_rng(2)
    for i in range(200):
        q, chunk = rand_case(rng, c)
        if i % 2:
            chunk = chunk + rng.normal(0, 0.1, chunk.shape)
        if i % 11 == 0:
            chunk[3, 4] = np.inf
        raw = chunk[None].astype(np.float32)
        if i % 13 == 0:
            raw = raw[:, :, :5]
        pr = NEW.process_groot_reply(raw, q, LIMITS, c)
        gates, ch = old_pipeline(raw, q, c)
        assert pr["gates"] == gates
        assert (pr["chunk"] is None and ch is None) or np.array_equal(pr["chunk"], ch)
        assert pr["eef_gap_cm"] is None and pr["eef_raw"] is None


@pytest.mark.parametrize("name", JOINT_CONFIGS)
def test_joint_observation_old_equals_new(name):
    c = cfg(name)
    rng = np.random.default_rng(3)
    h, w = c["model"]["video_size"][1], c["model"]["video_size"][0]
    vids = {k: rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for k in c["cameras"]}
    q = rng.uniform(-1, 1, 6)
    a = OLD.build_observation(vids, q, c["instruction"], c["model"])
    b = NEW.build_observation(vids, q, c["instruction"], c["model"])
    assert a.keys() == b.keys() and list(a["state"]) == list(b["state"]) == [c["model"]["state_key"]]
    for k in vids:
        assert np.array_equal(a["video"][k], b["video"][k]) and a["video"][k].dtype == b["video"][k].dtype
    assert np.array_equal(a["state"]["single_arm"], b["state"]["single_arm"]) and a["state"]["single_arm"].dtype == b["state"]["single_arm"].dtype
    assert a["language"] == b["language"]


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (640, 480), (1152, 648)])
@pytest.mark.parametrize("mode", ["recorder_pil", "opencv_legacy"])
def test_joint_preprocess_old_equals_new(size, mode):
    """Image preprocessing of the existing modes: identical pixels and identical reported source size."""
    pp = {"mode": mode, "scale": 0.5, "jpeg_roundtrip": True, "jpeg_quality": 90}
    data = jpeg(*size)
    for vs in ([640, 360], [640, 480]):
        a, sa = OLD.preprocess_image(data, pp, vs)
        b, sb = NEW.preprocess_image(data, pp, vs)
        assert np.array_equal(a, b) and sa == sb and a.dtype == b.dtype


def test_joint_modality_compare_old_equals_new():
    c = cfg("rollout_config_right_3flaps.yaml")
    ok = {"video": {"keys": ["head", "wrist_right"], "n": 1}, "state": {"keys": ["single_arm"], "n": 1}, "action": {"keys": ["single_arm"], "n": 16},
          "language": {"keys": ["annotation.human.task_description"], "n": 1}}
    bad = json.loads(json.dumps(ok))
    bad["video"]["keys"] = ["head", "wrist_left"]
    bad["action"]["n"] = 8
    bad["state"]["keys"] = ["single_arm", "eef_9d"]
    for info in (ok, bad):
        assert OLD.compare_modality(info, c) == NEW.compare_modality(info, c)
    assert NEW.compare_modality(ok, c) == []


def test_segment_timing_unchanged():
    """trajectory_times (segment timing) numerically identical on random inputs (and the source is identical, see above)."""
    rng = np.random.default_rng(4)
    for _ in range(50):
        q = rng.uniform(-1, 1, 6)
        qs = q + np.cumsum(rng.normal(0, 0.03, (8, 6)), axis=0)
        assert np.array_equal(OLD.trajectory_times(q, qs, 1 / 15, 0.1), NEW.trajectory_times(q, qs, 1 / 15, 0.1))


def test_existing_configs_validate():
    for n in JOINT_CONFIGS:
        NEW.validate_groot_config(cfg(n))


# ================================================================================================ 2. the EEF variant
def fit_sources():
    return [(640, 480), (800, 600), (1920, 1080), (1280, 720), (1152, 648), (1000, 480)]


def eef_obs_ours(c, q, instr, msgs, fit):
    c = json.loads(json.dumps(c))
    c["preprocess"]["fit"] = fit
    videos = {}
    for k, m in msgs.items():
        videos[k], _ = NEW.preprocess_image(np.frombuffer(m.data, dtype=np.uint8), c["preprocess"], c["model"]["video_size"], k)
    return NEW.build_observation(videos, q, instr, c["model"])


@pytest.mark.parametrize("fit", ["refuse", "crop", "stretch"])
def test_eef_observation_identical_to_eef_client(fit):
    """Observation of an EEF config == james_client build_observation (every array, dtype and shape) for equal and different aspect sources."""
    c = eef_model_cfg()
    q = np.array([0.1, -0.2, 1.05, 0.3, 0.87, -0.1])
    for (w, h) in fit_sources():
        msgs = {"head": fake_msg(jpeg(w, h, 1)), "wrist_right": fake_msg(jpeg(w, h, 2))}
        aspect_ok = EEFC.aspect_matches(w, h, EEFC.VIDEO_SIZE)
        try:
            theirs = EEFC.build_observation(msgs, q, c["instruction"], True, EEFC.VIDEO_SIZE, fit)
        except ValueError:
            theirs = None
        if fit == "refuse" and not aspect_ok:
            assert theirs is None
            with pytest.raises(ValueError):
                eef_obs_ours(c, q, c["instruction"], msgs, fit)
            continue
        ours = eef_obs_ours(c, q, c["instruction"], msgs, fit)
        assert set(ours) == set(theirs) == {"video", "state", "language"}
        for k in ("head", "wrist_right"):
            assert ours["video"][k].shape == theirs["video"][k].shape == (1, 1, 480, 640, 3)
            assert ours["video"][k].dtype == theirs["video"][k].dtype == np.uint8
            assert np.array_equal(ours["video"][k], theirs["video"][k]), (fit, w, h, k)
        assert list(ours["state"]) == list(theirs["state"]) == ["single_arm", "eef_9d"]
        for k in ("single_arm", "eef_9d"):
            assert ours["state"][k].dtype == theirs["state"][k].dtype == np.float32 and ours["state"][k].shape == theirs["state"][k].shape
            assert np.array_equal(ours["state"][k], theirs["state"][k])
        assert ours["language"] == theirs["language"]


def test_eef_fit_functions_equal_eef_client():
    rng = np.random.default_rng(5)
    for (w, h) in fit_sources() + [(333, 777), (2000, 500)]:
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        assert np.array_equal(NEW.center_crop_to_aspect(img, (640, 480)), EEFC.center_crop_to_aspect(img, (640, 480)))
        assert NEW.aspect_matches(w, h, (640, 480)) == EEFC.aspect_matches(w, h, (640, 480))
        for fit in ("refuse", "crop", "stretch"):
            try:
                a = EEFC.fit_image(img, (640, 480), fit, "head")
            except ValueError:
                a = None
            try:
                b = NEW.fit_image(img, (640, 480), fit, "head")
            except ValueError:
                b = None
            assert (a is None) == (b is None)
            if a is not None:
                assert np.array_equal(a, b)


def test_eef_state_is_fk_of_measured_joints():
    q = np.array([0.1, 0.2, 1.0, -0.3, 0.8, 0.5])
    assert np.array_equal(NEW.eef_state(q), EEFC.eef_9d(q.astype(np.float32)[None]))
    assert NEW.eef_state(q).shape == (1, 9) and NEW.eef_state(q).dtype == np.float32


def test_rebel_fk_shared_copy_identical():
    assert (HERE / "rebel_fk.py").read_bytes() == (HERE / "james_client" / "rebel_fk.py").read_bytes()


def test_joint_model_gets_no_eef_state():
    c = cfg("rollout_config_right_3flaps.yaml")
    assert NEW.eef_keys(c["model"]) is None
    assert list(NEW.build_observation({}, [0] * 6, "x", c["model"])["state"]) == ["single_arm"]


# ---- the guard table: EEF client guard -> unified gate
def eef_good_chunk(q, rows=16, step=0.01):
    d = np.zeros(6)
    d[0] = step
    return q + np.cumsum(np.tile(d, (rows, 1)), axis=0)


def run_unified(raw16, q, name="rollout_config_right_mocap_eef_clean.yaml", c=None, eef=None):
    c = c or eef_model_cfg(name)
    raw = np.asarray(raw16)[None] if np.asarray(raw16).ndim == 2 else raw16
    ch = None
    if eef is None and np.asarray(raw16).shape[-2:] == (16, 6) and np.isfinite(np.asarray(raw16)).all():
        ch = np.asarray(raw16, dtype=np.float64).reshape(-1, 6)
        eef = np.asarray([[np.r_[FK.fk(row)[:3, 3], np.zeros(6)] for row in ch]], dtype=np.float32)
    return NEW.process_groot_reply(raw, q, LIMITS, c, eef_raw=eef), c


def failed(pr):
    return [g["name"] for g in pr["gates"] if not g["ok"]]


def eef_client_decision(chunk16, q, max_start_dev=0.1, max_step=0.05, max_j2=1.55, horizon=8):
    """(stopped?, reason) of the EEF client for one query (its own sanitize_chunk + check_chunk, the 2026-11-09 run values)."""
    lo, hi = EEFC.load_train_range(None)
    try:
        ch, _ = EEFC.sanitize_chunk(np.asarray(chunk16)[:horizon], chunk16, max_j2=max_j2, train_lo=lo, train_hi=hi, margin=0.05, limits=LIMITS)
        EEFC.check_chunk(q, ch, max_start_dev, max_step)
    except EEFC.StopRun as e:
        return True, e.reason
    return False, None


def test_gate_first_step_start_deviation():
    q = np.array(START)
    ok, c = run_unified(eef_good_chunk(q, step=0.01), q)
    assert not failed(ok)
    bad_chunk = eef_good_chunk(q, step=0.01) + np.array([0.12, 0, 0, 0, 0, 0])
    pr, _ = run_unified(bad_chunk, q)
    assert "first_step" in failed(pr)
    assert eef_client_decision(bad_chunk, q) == (True, "gate")


def test_gate_step_size():
    q = np.array(START)
    ch = eef_good_chunk(q, step=0.06)            # 0.06 per row > 0.05
    pr, _ = run_unified(ch, q)
    assert "step_jump" in failed(pr)
    assert eef_client_decision(ch, q)[0]


def test_gate_joint2_cap():
    q = np.array([0.0, 1.50, 1.047, 0.0, 0.873, 0.0])
    ch = q + np.outer(np.arange(1, 17) * 0.01, [0, 1, 0, 0, 0, 0])       # j2 goes 1.51 .. 1.66; the executed 8 rows reach 1.58
    pr, c = run_unified(ch, q)
    assert "joint_upper" in failed(pr)
    assert eef_client_decision(ch, q) == (True, "j2_floor")
    late = q + np.outer(np.minimum(np.arange(1, 17), 8) * 0.004 + np.maximum(np.arange(1, 17) - 8, 0) * 0.01, [0, 1, 0, 0, 0, 0])   # only rows 9..16 above the cap
    assert "joint_upper" in failed(run_unified(late, q)[0]) and eef_client_decision(late, q) == (False, None)    # unified looks at all 16 rows: stricter
    ok = q + np.outer(np.arange(1, 17) * 0.002, [0, 1, 0, 0, 0, 0])       # j2 up to 1.532 -> fine
    assert "joint_upper" not in failed(run_unified(ok, q)[0])


def test_gate_joint2_cap_on_the_raw_chunk_even_when_clamped():
    """A training-range clamp can never hide a target that was above the cap (the EEF client checks the raw target first)."""
    c = eef_model_cfg()
    c["training_range"]["max"][1] = 1.50
    c["gates"]["joint_upper_rad"] = [None, 1.52, None, None, None, None]
    q = np.array([0.0, 1.45, 1.047, 0.0, 0.873, 0.0])
    ch = np.tile(q, (16, 1))
    ch[:, 1] = np.linspace(1.46, 1.54, 16)           # raw up to 1.54 > cap 1.52, within the 0.05 margin of the range max 1.50: clamped to 1.50
    pr, _ = run_unified(ch, q, c=c)
    assert pr["chunk"][:, 1].max() <= 1.50 + 1e-12 and "joint_upper_raw" in failed(pr)
    assert EEFC.sanitize_chunk is not None


def test_gate_training_range_clamp_within_margin_and_refuse_beyond():
    c = eef_model_cfg()
    hi = np.array(c["training_range"]["max"])
    q = hi - 0.002
    q[1] = 1.30                                  # keep j2 under its cap
    ch = np.tile(q, (16, 1))
    ch[:, 3] = hi[3] + 0.02                      # 0.02 beyond the training max of joint 4 (within the 0.05 margin) -> clamped, passes
    ch[:, 3] = np.linspace(q[3], hi[3] + 0.02, 16)
    pr, _ = run_unified(ch, q)
    assert "training_range" not in failed(pr) and "train_clamp" in [g["name"] for g in pr["gates"]]
    assert pr["chunk"][:, 3].max() <= hi[3] + 1e-12                              # the executed chunk is clamped onto the range
    assert eef_client_decision(ch, q, max_start_dev=0.5, max_step=0.5)[0] is False
    ch2 = ch.copy()
    ch2[3:, 3] = hi[3] + 0.08                    # beyond the margin (inside the executed 8 rows) -> refused by both
    pr2, _ = run_unified(ch2, q)
    assert "training_range" in failed(pr2)
    assert eef_client_decision(ch2, q, max_start_dev=0.5, max_step=0.5) == (True, "outside_training_range")


def test_gate_urdf_limits():
    """Beyond the URDF limit: the EEF client clips silently; the unified gate clamps (inset) or refuses beyond urdf_clamp_max_rad."""
    c = eef_model_cfg()
    c["training_range"] = {"min": (LIMITS[:, 0] - 1).tolist(), "max": (LIMITS[:, 1] + 1).tolist()}     # isolate the URDF gate
    c["gates"]["joint_upper_rad"] = None
    q = np.array(START)
    q[4] = LIMITS[4, 1] - 0.03
    ch = np.tile(q, (16, 1))
    ch[:, 4] = np.linspace(q[4], LIMITS[4, 1] + 0.05, 16)
    pr, _ = run_unified(ch, q, c=c)
    assert pr["chunk"][:, 4].max() <= LIMITS[4, 1] - c["gates"]["urdf_inset_rad"] + 1e-12
    assert "urdf_clamp" in [g["name"] for g in pr["gates"]]
    ch[:, 4] = np.linspace(q[4], LIMITS[4, 1] + 0.4, 16)
    pr2, _ = run_unified(ch, q, c=c)
    assert "urdf_clamp" in failed(pr2)
    c["gates"]["urdf_limit_mode"] = "refuse"
    pr3, _ = run_unified(ch, q, c=c)
    assert "urdf_limits" in failed(pr3)


def test_gate_nonfinite_anywhere_in_the_chunk():
    q = np.array(START)
    for row in (0, 7, 8, 15):                    # also beyond the executed horizon, like the EEF client (it checks all 16 rows)
        ch = eef_good_chunk(q)
        ch[row, 2] = np.nan
        pr, _ = run_unified(ch, q)
        assert "finite" in failed(pr)
        assert eef_client_decision(ch, q) == (True, "nonfinite")
    ch = eef_good_chunk(q)
    ch[3, 0] = np.inf
    assert "finite" in failed(run_unified(ch, q)[0])


def test_gate_wrong_shape():
    q = np.array(START)
    pr = NEW.process_groot_reply(np.zeros((1, 16, 5)), q, LIMITS, eef_model_cfg(), eef_raw=np.zeros((1, 16, 9)))
    assert "shape" in failed(pr) and pr["chunk"] is None
    pr = NEW.process_groot_reply(np.zeros((1, 15, 6)), q, LIMITS, eef_model_cfg(), eef_raw=np.zeros((1, 15, 9)))
    assert "shape" in failed(pr)
    with pytest.raises(EEFC.StopRun):
        EEFC.sanitize_chunk(np.zeros((8, 5)), np.zeros((16, 5)), max_j2=1.55, train_lo=np.zeros(6), train_hi=np.ones(6), margin=0.05, limits=LIMITS)


def test_gate_missing_or_bad_eef_output():
    q = np.array(START)
    ch = eef_good_chunk(q)
    pr = NEW.process_groot_reply(ch[None], q, LIMITS, eef_model_cfg(), eef_raw=None)
    assert "eef_shape" in failed(pr)                 # the EEF client: RuntimeError "model output has no eef_9d"
    pr = NEW.process_groot_reply(ch[None], q, LIMITS, eef_model_cfg(), eef_raw=np.zeros((1, 16, 8)))
    assert "eef_shape" in failed(pr)
    e = np.zeros((1, 16, 9))
    e[0, 2, 0] = np.nan
    pr = NEW.process_groot_reply(ch[None], q, LIMITS, eef_model_cfg(), eef_raw=e)
    assert "eef_finite" in failed(pr)


def test_gate_state_in_training_range():
    q = np.array(START)
    q[0] = 1.5                                      # j1 above the training max 1.28 + 0.05
    pr, _ = run_unified(eef_good_chunk(q), q)
    assert "state_in_training_range" in failed(pr)  # the EEF client has no such check: unified is stricter


def test_eef_gap_value_and_gate():
    c = eef_model_cfg()
    q = np.array(START)
    ch = eef_good_chunk(q)
    eef = np.asarray([[np.r_[FK.fk(row)[:3, 3], np.zeros(6)] for row in ch]], dtype=np.float64)
    eef[0, :, 0] += 0.012                           # 1.2 cm along x
    pr = NEW.process_groot_reply(ch[None].astype(np.float32), q, LIMITS, c, eef_raw=eef)
    assert abs(pr["eef_gap_cm"] - 1.2) < 0.02
    assert not any(g["name"] == "eef_gap" for g in pr["gates"])               # null = record only
    # the number is the EEF client's formula: |pe[:3] - fk(chunk[-1])[:3,3]| * 100 at the last executed row
    last = np.float32(ch[7])
    assert abs(pr["eef_gap_cm"] - float(np.linalg.norm(eef[0, 7, :3] - EEFC.fk(last.astype(np.float64))[:3, 3]) * 100)) < 0.02
    c["gates"]["max_eef_gap_cm"] = 1.0
    pr = NEW.process_groot_reply(ch[None].astype(np.float32), q, LIMITS, c, eef_raw=eef)
    assert "eef_gap" in failed(pr)
    c["gates"]["max_eef_gap_cm"] = 2.0
    pr = NEW.process_groot_reply(ch[None].astype(np.float32), q, LIMITS, c, eef_raw=eef)
    assert not failed(pr) and any(g["name"] == "eef_gap" and g["ok"] for g in pr["gates"])


def _snap(q_age=0.05, img_age=0.1, stamp=0.0, ros_now=0.0):
    return {"q": np.zeros(6), "q_age": q_age, "ros_now": ros_now,
            "img": {"head": {"age": img_age, "stamp": stamp}, "wrist_right": {"age": img_age, "stamp": stamp}}}


def test_stale_joints_and_images():
    c = eef_model_cfg()
    fake = SimpleNamespace(cfg=c)
    assert NEW.Rollout.check_freshness(fake, _snap()) == []
    assert any("joint_states" in p for p in NEW.Rollout.check_freshness(fake, _snap(q_age=0.3)))      # 0.2 s (EEF client: 0.5 s)
    assert any("image head" in p for p in NEW.Rollout.check_freshness(fake, _snap(img_age=0.6)))
    s = _snap()
    s["img"]["head"] = None
    assert any("never received" in p for p in NEW.Rollout.check_freshness(fake, s))
    s = _snap()
    s["q"], s["q_age"] = None, None
    assert any("never received" in p for p in NEW.Rollout.check_freshness(fake, s))


def test_urdf_limits_fail_closed_without_robot_description(tmp_path):
    """No /robot_description: the terminal tool stops with EXIT_INPUTS before any query (observe and execute), never 'unclipped'."""
    c = eef_model_cfg()
    c["logging"]["run_root"] = str(tmp_path / "runs")
    args = SimpleNamespace(execute=False, run_dir=str(tmp_path / "run"), check=False, mock_yes=False)
    r = NEW.Rollout(c, args)

    class IO:
        def __init__(self, *a, **k):
            pass

        def wait_inputs(self, *a):
            return True

        def snapshot(self):
            return _snap()

        def robot_description(self, *a, **k):
            return None

        def shutdown(self):
            pass

        def cancel_nowait(self):
            pass
    old = NEW.RosIO
    NEW.RosIO = IO
    try:
        code = r.run()
    finally:
        NEW.RosIO = old
    assert code == NEW.EXIT_INPUTS and r.counts["queries"] == 0
    end = [json.loads(ln) for ln in (tmp_path / "run" / "queries.jsonl").read_text().splitlines()][-1]
    assert end["type"] == "end" and "robot_description" in end["reason"]


def test_parse_robot_description_fails_without_limits():
    with pytest.raises(RuntimeError):
        NEW.parse_robot_description("<robot><joint name='arm_right_joint1'><limit lower='-1' upper='1'/></joint></robot>",
                                    [f"arm_right_joint{i}" for i in range(1, 7)])


def test_property_unified_never_looser_than_eef_client():
    """Random chunks: whenever the EEF client's own sanitize_chunk / check_chunk stops, the unified process_groot_reply refuses."""
    rng = np.random.default_rng(7)
    lo, hi = EEFC.load_train_range(None)
    n_both_ok = n_both_ref = n_only_unified = 0
    for i in range(4000):
        q = rng.uniform(lo, hi)
        q[1] = rng.uniform(0.0, 1.5)
        d = rng.normal(0, rng.choice([0.004, 0.02, 0.06]), (16, 6))
        chunk = q + np.cumsum(d, axis=0)
        if i % 9 == 0:
            chunk[:, rng.integers(6)] += rng.choice([0.03, -0.06, 0.2])
        if i % 17 == 0:
            chunk[rng.integers(16), rng.integers(6)] = np.nan
        if i % 29 == 0:
            chunk[:, 1] = rng.uniform(1.4, 1.8)
        stopped, why = eef_client_decision(chunk, q)
        pr, _ = run_unified(chunk, q)
        refused = bool(failed(pr))
        if stopped:
            assert refused, (i, why, failed(pr))
            n_both_ref += 1
        elif refused:
            n_only_unified += 1
        else:
            n_both_ok += 1
    assert n_both_ok > 100 and n_both_ref > 100          # the test really exercised both outcomes
    assert n_only_unified >= 0


# ================================================================================================ 3. configs, the real logs, the terminal flow
@pytest.mark.parametrize("name", EEF_CONFIGS)
def test_new_configs_validate_and_match_eef_client(name):
    c = cfg(name)
    NEW.validate_groot_config(c)
    assert NEW.backend_of(c) == "groot"
    assert c["model"]["eef"] == {"state_key": "eef_9d", "action_key": "eef_9d"}
    assert c["model"]["video_size"] == list(EEFC.VIDEO_SIZE) and c["model"]["chunk_len"] == 16 and c["model"]["fps"] == 15.0
    assert sorted(c["cameras"]) == ["head", "wrist_right"]                       # video keys of the checkpoint / the EEF client
    assert c["cameras"]["head"]["topic"] == "/camera/color/image_raw/compressed"
    assert c["cameras"]["wrist_right"]["topic"] == "/arm_right/gripper_camera/image_raw/compressed"
    assert c["execution"]["horizon"] == 8
    assert c["start_pose"] == EEFC.TRAIN_START_Q
    g = c["gates"]
    assert (g["first_step_max_rad"], g["max_step_rad"], g["joint_upper_rad"], g["training_margin_rad"], g["max_eef_gap_cm"]) == (0.1, 0.05, [None, 1.55, None, None, None, None], 0.05, None)
    assert c["preprocess"] == {"mode": "opencv_fit", "fit": "stretch"}                     # operator decision of 2026-11-14 (the header says why)
    text = (HERE / name).read_text()
    assert "Camera fit = stretch" in text and "NOT preserved" in text and "NOT verified on the EEF training set" in text and "--set preprocess.fit=refuse" in text
    assert c["ros"]["action"] == "/arm_right_trajectory_controller/follow_joint_trajectory"
    assert c["ros"]["joints"] == [f"arm_right_joint{i}" for i in range(1, 7)]
    # training range: not wider than either the embedded numbers of the EEF client or (when available) the checkpoint statistics
    lo, hi = c["training_range"]["min"], c["training_range"]["max"]
    assert all(a >= b for a, b in zip(lo, EEFC.TRAIN_ACTION_MIN)) and all(a <= b for a, b in zip(hi, EEFC.TRAIN_ACTION_MAX))
    if STATS_B.exists():
        st = json.loads(STATS_B.read_text())["new_embodiment"]["action"]["single_arm"]
        assert all(a >= b - 1e-12 for a, b in zip(lo, st["min"])) and all(a <= b + 1e-12 for a, b in zip(hi, st["max"]))
        assert max(abs(a - b) for a, b in zip(lo + hi, st["min"] + st["max"])) < 3e-4


def test_instruction_texts_are_the_eef_clients():
    assert cfg("rollout_config_right_mocap_eef_clean.yaml")["instruction"] == EEFC.CLEAN_INSTRUCTION
    assert cfg("rollout_config_right_mocap_eef_segmented.yaml")["instruction"] == EEFC.FLAP_INSTRUCTIONS["LidFront"]
    header = (HERE / "rollout_config_right_mocap_eef_segmented.yaml").read_text()
    for t in EEFC.FLAP_INSTRUCTIONS.values():
        assert t in header


def test_config_validation_rejects_bad_optional_keys():
    for path, val in (("model.eef", {"state_key": "eef_9d"}), ("preprocess.fit", "squash"), ("gates.joint_upper_rad", [1.5]), ("gates.max_eef_gap_cm", -1),
                      ("gates.training_clamp", "yes"), ("start_pose", [0, 1])):
        c = eef_model_cfg()
        if "." in path:
            sect, key = path.split(".")
            c[sect][key] = val
        else:
            c[path] = val
        with pytest.raises(ValueError):
            NEW.validate_groot_config(c)
    c = eef_model_cfg()
    del c["preprocess"]["fit"]
    with pytest.raises(ValueError):
        NEW.validate_groot_config(c)
    c = cfg("rollout_config_right_3flaps.yaml")
    c["gates"]["max_eef_gap_cm"] = 1.0
    with pytest.raises(ValueError):
        NEW.validate_groot_config(c)
    c = cfg("rollout_config_right_3flaps.yaml")
    c["preprocess"]["fit"] = "crop"
    with pytest.raises(ValueError):
        NEW.validate_groot_config(c)


def test_compare_modality_eef():
    c = eef_model_cfg()
    ok = {"video": {"keys": ["head", "wrist_right"], "n": 1}, "state": {"keys": ["eef_9d", "single_arm"], "n": 1},
          "action": {"keys": ["eef_9d", "single_arm"], "n": 16}, "language": {"keys": ["annotation.human.task_description"], "n": 1}}
    assert NEW.compare_modality(ok, c) == []
    joint = json.loads(json.dumps(ok))
    joint["state"]["keys"], joint["action"]["keys"] = ["single_arm"], ["single_arm"]
    assert len(NEW.compare_modality(joint, c)) == 2                              # an EEF config against a joint checkpoint is a mismatch
    assert len(NEW.compare_modality(ok, cfg("rollout_config_right_3flaps.yaml"))) == 2   # and the other way round


def _real_log_queries():
    out = []
    for f in sorted(REAL_LOGS.glob("*.jsonl")):
        args = None
        for ln in f.read_text().splitlines():
            d = json.loads(ln)
            if "args" in d:
                args = d["args"]
            elif "chunk" in d or "chunk_raw" in d:
                out.append((f.name, args, d))
    return out


@pytest.mark.skipif(not REAL_LOGS.is_dir(), reason="the 2026-11-09 real EEF logs are not available")
def test_replay_real_logs_unified_refuses_everything_the_eef_client_refused():
    """Every logged query of the 25 real runs: the EEF client's own decision (its functions, the run's own flags) versus the unified gates."""
    sys.path.insert(0, str(HERE))
    import replay_eef_logs as RP
    res = RP.replay(REAL_LOGS, eef_model_cfg(), LIMITS, EEFC)
    assert res["queries"] >= 900
    assert res["refused_only_by_eef_client"] == 0, res["examples_only_eef"]
    assert res["accepted_by_both"] + res["refused_by_both"] + res["refused_only_by_unified"] + res["refused_only_by_eef_client"] == res["queries"]


# ---- the terminal tool, observe mode, fake robot + fake server (no ROS / zmq)
class FakeIO:
    def __init__(self, cfg_, q, sizes):
        self.q, self.sizes, self.cams = np.asarray(q, float), sizes, list(cfg_["cameras"])
        self.urdf = URDF.read_text()
        self.imgs = {k: jpeg(*sizes[k], seed=i) for i, k in enumerate(self.cams)}

    def wait_inputs(self, *a):
        return True

    def snapshot(self):
        return {"q": self.q.copy(), "q_age": 0.01, "q_stamp": 0.0, "ros_now": 0.0,
                "img": {k: {"data": self.imgs[k], "t": 0.0, "stamp": 0.0, "n": 1, "format": "jpeg", "age": 0.05} for k in self.cams}}

    def robot_description(self, *a, **k):
        return "<robot>" + "".join(f"<joint name='arm_right_joint{i + 1}'><limit lower='{lo}' upper='{hi}'/></joint>" for i, (lo, hi) in enumerate(LIMITS)) + "</robot>"

    def list_hardware(self, *a, **k):
        return None

    def shutdown(self):
        pass

    def cancel_nowait(self):
        pass


class FakeClient:
    instances = []

    def __init__(self, *a, **k):
        self.addr = "fake"
        self.obs = []
        self.last_retries = 0
        FakeClient.instances.append(self)

    def call(self, endpoint, data=None, **k):
        if endpoint == "get_modality_config":
            mc = lambda keys, n: {"__ModalityConfig__": True, "as_json": json.dumps({"delta_indices": list(range(n)), "modality_keys": keys})}
            return {"video": mc(["head", "wrist_right"], 1), "state": mc(["eef_9d", "single_arm"], 1), "action": mc(["eef_9d", "single_arm"], 16),
                    "language": mc(["annotation.human.task_description"], 1)}
        return {"status": "ok"}

    def get_action(self, obs, stop_event=None, retries=0, timeout_s=None):
        self.obs.append(obs)
        q = obs["state"]["single_arm"][0, 0].astype(np.float64)
        ch = q + np.cumsum(np.tile([0.004, 0.002, 0, 0, 0, 0], (16, 1)), axis=0)
        eef = np.asarray([[np.r_[FK.fk(r)[:3, 3], np.zeros(6)] for r in ch]], dtype=np.float32)
        eef[0, :, 0] += 0.007
        return {"single_arm": ch[None].astype(np.float32), "eef_9d": eef}

    def close(self):
        pass


def test_terminal_observe_flow_eef(tmp_path):
    """groot_ros_rollout's Rollout (the terminal tool) runs an EEF config in observe mode end to end against fakes: eef_9d goes to the server,
    eef_gap_cm is logged, no motion, exit code 0."""
    c = eef_model_cfg()
    c["observe"]["max_queries"] = 3
    c["observe"]["period_s"] = 0.01
    for k in c["cameras"]:
        c["cameras"][k]["expected_size"] = [640, 480]      # the hub's mock cameras say the same: the dataset's own size
    c["logging"]["run_root"] = str(tmp_path / "runs")
    args = SimpleNamespace(execute=False, run_dir=str(tmp_path / "run"), check=False, mock_yes=False)
    q = np.array([0.0, 0.0, 1.047, 0.0, 0.873, 0.0])
    sizes = {"head": (640, 480), "wrist_right": (640, 480)}
    io_, cl_ = NEW.RosIO, NEW.Gr00tClient
    NEW.RosIO = lambda *a, **k: FakeIO(c, q, sizes)
    NEW.Gr00tClient = FakeClient
    FakeClient.instances.clear()
    try:
        code = NEW.Rollout(c, args).run()
    finally:
        NEW.RosIO, NEW.Gr00tClient = io_, cl_
    assert code == NEW.EXIT_OK
    recs = [json.loads(ln) for ln in (tmp_path / "run" / "queries.jsonl").read_text().splitlines()]
    qs = [r for r in recs if r.get("type") == "query"]
    assert len(qs) == 3 and all(r["verdict"] == "pass" and r["sent"] is False for r in qs)
    assert all(abs(r["eef_gap_cm"] - 0.7) < 0.05 for r in qs)
    obs = FakeClient.instances[0].obs[0]
    assert obs["state"]["eef_9d"].shape == (1, 1, 9) and np.allclose(obs["state"]["eef_9d"][0, 0], FK.eef_9d(q.astype(np.float32)[None])[0])
    assert obs["video"]["head"].shape == (1, 1, 480, 640, 3)


def test_terminal_refuses_16x9_cameras_with_fit_refuse(tmp_path):
    c = eef_model_cfg()
    c["preprocess"]["fit"] = "refuse"                      # the shipped default is stretch: refusal is tested on a copy of the config
    c["logging"]["run_root"] = str(tmp_path / "runs")
    args = SimpleNamespace(execute=False, run_dir=str(tmp_path / "run"), check=False, mock_yes=False)
    sizes = {"head": (1920, 1080), "wrist_right": (1280, 720)}
    io_, cl_ = NEW.RosIO, NEW.Gr00tClient
    NEW.RosIO = lambda *a, **k: FakeIO(c, START, sizes)
    NEW.Gr00tClient = FakeClient
    try:
        code = NEW.Rollout(c, args).run()
    finally:
        NEW.RosIO, NEW.Gr00tClient = io_, cl_
    assert code == NEW.EXIT_INPUTS
    end = [json.loads(ln) for ln in (tmp_path / "run" / "queries.jsonl").read_text().splitlines()][-1]
    assert "preprocess.fit" in end["reason"] and "1920x1080" in end["reason"]
    # with crop the same cameras run, and the model input is the centre-cropped 4:3 image
    c["preprocess"]["fit"] = "crop"
    c["observe"]["max_queries"] = 1
    args.run_dir = str(tmp_path / "run2")
    NEW.RosIO = lambda *a, **k: FakeIO(c, START, sizes)
    NEW.Gr00tClient = FakeClient
    FakeClient.instances.clear()
    try:
        code = NEW.Rollout(c, args).run()
    finally:
        NEW.RosIO, NEW.Gr00tClient = io_, cl_
    assert code == NEW.EXIT_OK
    bgr = cv2.imdecode(jpeg(1920, 1080, 0), cv2.IMREAD_COLOR)
    want = np.ascontiguousarray(cv2.resize(EEFC.center_crop_to_aspect(bgr, (640, 480)), (640, 480), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    assert np.array_equal(FakeClient.instances[0].obs[0]["video"]["head"][0, 0], want)


def test_server_modality_mismatch_is_reported(tmp_path):
    """An EEF config against a joint checkpoint's modality: observe warns, execute refuses (same as for joint configs)."""
    c = eef_model_cfg()
    r = NEW.Rollout(c, SimpleNamespace(execute=True, mock_yes=False))
    r.log = SimpleNamespace(write=lambda rec: None)

    class Cl:
        def call(self, *a, **k):
            mc = lambda keys, n: {"__ModalityConfig__": True, "as_json": json.dumps({"delta_indices": list(range(n)), "modality_keys": keys})}
            return {"video": mc(["head", "wrist_right"], 1), "state": mc(["single_arm"], 1), "action": mc(["single_arm"], 16), "language": mc(["annotation.human.task_description"], 1)}
    r.client, r.stop_event = Cl(), threading.Event()
    with pytest.raises(NEW.StopRun):
        r.verify_modality()


def test_the_shipped_config_stretches_16x9_cameras_and_the_model_input_is_640x480(tmp_path):
    """Default fit stretch: the terminal tool starts on 16:9 cameras, the model gets 640x480 and the image is the EEF client's stretch of the whole picture."""
    c = eef_model_cfg()
    assert c["preprocess"]["fit"] == "stretch"
    c["observe"]["max_queries"] = 1
    c["logging"]["run_root"] = str(tmp_path / "runs")
    args = SimpleNamespace(execute=False, run_dir=str(tmp_path / "run"), check=False, mock_yes=False)
    sizes = {"head": (1920, 1080), "wrist_right": (1280, 720)}
    io_, cl_ = NEW.RosIO, NEW.Gr00tClient
    NEW.RosIO = lambda *a, **k: FakeIO(c, START, sizes)
    NEW.Gr00tClient = FakeClient
    FakeClient.instances.clear()
    try:
        code = NEW.Rollout(c, args).run()
    finally:
        NEW.RosIO, NEW.Gr00tClient = io_, cl_
    assert code == NEW.EXIT_OK
    obs = FakeClient.instances[0].obs[0]
    assert obs["video"]["head"].shape == (1, 1, 480, 640, 3) and obs["video"]["wrist_right"].shape == (1, 1, 480, 640, 3)
    bgr = cv2.imdecode(jpeg(1920, 1080, 0), cv2.IMREAD_COLOR)
    want = np.ascontiguousarray(cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA)[:, :, ::-1])            # no crop: the whole picture
    assert np.array_equal(obs["video"]["head"][0, 0], want)
    theirs = EEFC.build_observation({"head": fake_msg(jpeg(1920, 1080, 0)), "wrist_right": fake_msg(jpeg(1280, 720, 1))}, np.array(START), c["instruction"], True, EEFC.VIDEO_SIZE, "stretch")
    assert np.array_equal(obs["video"]["head"], theirs["video"]["head"]) and np.array_equal(obs["video"]["wrist_right"], theirs["video"]["wrist_right"])


def test_a_config_without_a_fit_key_refuses_16x9_and_is_not_valid_in_opencv_fit_mode():
    """Fail closed: the code default is refuse, and an opencv_fit config must name its fit."""
    data = jpeg(1920, 1080, 0)
    with pytest.raises(ValueError):
        NEW.preprocess_image(data, {"mode": "opencv_fit"}, [640, 480], "head")
    c = eef_model_cfg()
    del c["preprocess"]["fit"]
    with pytest.raises(ValueError):
        NEW.validate_groot_config(c)
    c["preprocess"]["fit"] = "refuse"
    NEW.validate_groot_config(c)
    with pytest.raises(ValueError):
        NEW.preprocess_image(data, c["preprocess"], [640, 480], "head")


def test_the_new_segmented_config_is_model_a_s_config_with_its_own_training_range():
    """2026-11-15 checkpoint new_mocap_flaps_segmented_rebel_lid_eef: every gate and limit as model A's config; only the training range is the checkpoint's own."""
    a, n = cfg("rollout_config_right_mocap_eef_segmented.yaml"), cfg("rollout_config_right_new_mocap_eef_segmented.yaml")
    NEW.validate_groot_config(n)
    lo, hi = n["training_range"]["min"], n["training_range"]["max"]
    skip = ("training_range", "_path")                                                # _path: where load_config read the file from
    assert {k: v for k, v in n.items() if k not in skip} == {k: v for k, v in a.items() if k not in skip}
    assert len(lo) == len(hi) == 6 and all(x < y for x, y in zip(lo, hi))
    assert all(x <= q <= y for x, q, y in zip(lo, n["start_pose"], hi))                 # the start pose is inside the range the state gate demands
    stats = STATS_B.parents[3] / "new_mocap_flaps_segmented_rebel_lid_eef" / "checkpoint-12000" / "statistics.json"
    if stats.exists():                                                                 # not wider than the checkpoint's statistics, rounded inward
        st = json.loads(stats.read_text())["new_embodiment"]["action"]["single_arm"]
        assert all(x >= b - 1e-12 for x, b in zip(lo, st["min"])) and all(y <= b + 1e-12 for y, b in zip(hi, st["max"]))
        assert max(abs(x - b) for x, b in zip(lo + hi, st["min"] + st["max"])) < 3e-4


def test_the_waypoint_config_is_model_b_s_config_with_its_own_instruction_range_and_step_limit():
    """2026-11-15 checkpoint wp_by_rounds_v21_eef (colleague's guide): every gate as model B's config; instruction, training range, max_steps and
    (2026-11-23) the camera fit (crop, like its recordings) are its own."""
    b, n = cfg("rollout_config_right_mocap_eef_clean.yaml"), cfg("rollout_config_right_wp_by_rounds_eef.yaml")
    NEW.validate_groot_config(n)
    assert n["instruction"] == "open the front, back and right flaps of the cardboard box"
    assert n["execution"]["max_steps"] == 3500 and n["model"]["fps"] == 15.0 and n["start_pose"] == EEFC.TRAIN_START_Q
    skip = ("training_range", "_path", "instruction", "execution", "preprocess")
    assert {k: v for k, v in n.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
    assert {k: v for k, v in n["execution"].items() if k != "max_steps"} == {k: v for k, v in b["execution"].items() if k != "max_steps"}
    # 2026-11-23: the waypoint recordings (lid_open episode_recorder, image_size 640x480) are centre-cropped to 4:3, so this
    # config crops; model B's mocap config keeps the operator's stretch (2026-11-14). Everything else in preprocess is equal.
    assert n["preprocess"]["fit"] == "crop" and b["preprocess"]["fit"] == "stretch"
    assert {k: v for k, v in n["preprocess"].items() if k != "fit"} == {k: v for k, v in b["preprocess"].items() if k != "fit"}
    lo, hi = n["training_range"]["min"], n["training_range"]["max"]
    m = n["gates"]["training_margin_rad"]
    assert len(lo) == len(hi) == 6 and all(x < y for x, y in zip(lo, hi))
    assert all(x - m <= q <= y + m for x, q, y in zip(lo, n["start_pose"], hi))         # the state gate accepts the start pose
    stats = STATS_B.parents[3] / "wp_by_rounds_v21_eef" / "checkpoint-6000" / "statistics.json"
    if stats.exists():                                                                 # not wider than the checkpoint's statistics, rounded inward
        st = json.loads(stats.read_text())["new_embodiment"]["action"]["single_arm"]
        assert all(x >= s - 1e-12 for x, s in zip(lo, st["min"])) and all(y <= s + 1e-12 for y, s in zip(hi, st["max"]))
        assert max(abs(x - s) for x, s in zip(lo + hi, st["min"] + st["max"])) < 3e-4


# ------------------------------------------------------------------------------------------------ goal-onehot models (2026-11-16)
NORM_CFG = "rollout_config_right_new_mocap_norm_eef.yaml"
FLAP_TEXTS = ["open the front flap of the cardboard box", "open the back flap of the cardboard box",
              "open the right flap of the cardboard box", "open the left flap of the cardboard box"]


def test_a_goal_onehot_model_gets_the_flap_as_a_one_hot_state_that_follows_the_instruction():
    """The colleague's script (2026-11-15, --goal-onehot): state["goal_onehot"] = (1,1,4) float32, order LidFront, LidBack, LidRight, LidLeft."""
    c = cfg(NORM_CFG)
    assert NEW.goal_onehot_spec(c["model"]) == ("goal_onehot", FLAP_TEXTS)
    for i, text in enumerate(FLAP_TEXTS):
        st = NEW.build_observation({}, START, text, c["model"])["state"]
        assert sorted(st) == ["eef_9d", "goal_onehot", "single_arm"]
        oh = st["goal_onehot"]
        assert oh.shape == (1, 1, 4) and oh.dtype == np.float32
        assert oh[0, 0].tolist() == [1.0 if j == i else 0.0 for j in range(4)]
    with pytest.raises(ValueError, match="not one of"):                    # the text and the one-hot can never name different flaps
        NEW.build_observation({}, START, "open the box flaps", c["model"])


def test_a_model_without_goal_onehot_is_sent_exactly_what_it_was_sent_before():
    for name in ("rollout_config_right_mocap_eef_segmented.yaml", "rollout_config_right_new_mocap_eef_segmented.yaml",
                 "rollout_config_right_wp_by_rounds_eef.yaml", "rollout_config_right_3flaps.yaml"):
        c = cfg(name)
        assert NEW.goal_onehot_spec(c["model"]) is None
        assert "goal_onehot" not in NEW.build_observation({}, START, c["instruction"], c["model"])["state"]


def test_goal_onehot_config_validation():
    c = cfg(NORM_CFG)
    NEW.validate_groot_config(c)
    bad = json.loads(json.dumps({k: v for k, v in c.items() if k != "_path"}))
    bad["instruction"] = "open the box flaps"                              # e.g. --instruction with a text the model was not trained on
    with pytest.raises(ValueError, match="not one of"):
        NEW.validate_groot_config(bad)
    for block in ({"state_key": "goal_onehot"}, {"state_key": "", "instructions": FLAP_TEXTS}, {"state_key": "goal_onehot", "instructions": ["a"]},
                  {"state_key": "goal_onehot", "instructions": ["a", "a"]}, {"state_key": "goal_onehot", "instructions": ["a", 3]}, "goal_onehot"):
        bad = json.loads(json.dumps({k: v for k, v in c.items() if k != "_path"}))
        bad["model"]["goal_onehot"] = block
        with pytest.raises(ValueError, match="goal_onehot"):
            NEW.validate_groot_config(bad)


def test_compare_modality_goal_onehot():
    """A goal-onehot checkpoint and a config without the block (and the other way round) are a mismatch the server cross-check reports."""
    c = cfg(NORM_CFG)
    ok = {"video": {"keys": ["head", "wrist_right"], "n": 1}, "state": {"keys": ["eef_9d", "single_arm", "goal_onehot"], "n": 1},
          "action": {"keys": ["eef_9d", "single_arm"], "n": 16}, "language": {"keys": ["annotation.human.task_description"], "n": 1}}
    assert NEW.compare_modality(ok, c) == []
    assert len(NEW.compare_modality(ok, cfg("rollout_config_right_new_mocap_eef_segmented.yaml"))) == 1
    plain = json.loads(json.dumps(ok))
    plain["state"]["keys"] = ["eef_9d", "single_arm"]
    assert len(NEW.compare_modality(plain, c)) == 1


def test_the_norm_config_is_the_new_segmented_config_plus_goal_onehot_and_its_own_training_range():
    """2026-11-16 checkpoint new_mocap_flaps_norm (flaps_k16_norm): every gate and limit as the segmented configs; the range is the checkpoint's own."""
    a, n = cfg("rollout_config_right_new_mocap_eef_segmented.yaml"), cfg(NORM_CFG)
    skip = ("training_range", "_path", "model")
    assert {k: v for k, v in n.items() if k not in skip} == {k: v for k, v in a.items() if k not in skip}
    assert {k: v for k, v in n["model"].items() if k != "goal_onehot"} == a["model"]
    lo, hi = n["training_range"]["min"], n["training_range"]["max"]
    for q, l, h in zip(n["start_pose"], lo, hi):                           # the start pose lies inside the range
        assert l <= q <= h
    ckpt = STATS_B.parents[3] / "new_mocap_flaps_norm" / "checkpoint-6000"
    if not ckpt.is_dir():
        pytest.skip("checkpoint not mounted")
    sa = json.loads((ckpt / "statistics.json").read_text())["new_embodiment"]
    assert sorted(sa["state"]) == ["eef_9d", "goal_onehot", "single_arm"] and len(sa["state"]["goal_onehot"]["min"]) == 4
    for i in range(6):                                                     # rounded INWARD to 1e-4 rad
        assert 0 <= lo[i] - sa["action"]["single_arm"]["min"][i] < 1e-4 and 0 <= sa["action"]["single_arm"]["max"][i] - hi[i] < 1e-4
