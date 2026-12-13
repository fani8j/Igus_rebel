"""Episode setups (config/episode_setups.yaml), `--setup` CLI default, summary record, and the real-vs-sim compare video.
Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_episode_setups.py"""
import csv
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import replay_episode as rp  # noqa: E402

COARSE = {"carton.target_spacing": 0.06}


def test_setup_file_loads_and_r5_values():
    default, setups = rp.load_setups()
    assert default == "r6_lehf20_443" and {"r5_lehf10", "r6_lehf20_443", "legacy"} <= set(setups)
    bp, ov = rp.resolve_setup("r5_lehf10")
    assert bp == [0.009, -0.6135, 90.0]
    assert ov == {"arm.lift": -0.11, "scene.carton_hold": "fixture", "arm.collision": "all", "carton.flap_gap": 0.012, "carton.flap_edge_lift": {"fmaj+": 0.003}}


def test_legacy_is_no_overrides_and_none_is_legacy():
    assert rp.resolve_setup("legacy") == (None, {})
    assert rp.resolve_setup(None) == (None, {})
    with pytest.raises(KeyError):
        rp.resolve_setup("nope")


def test_cli_default_is_r6_and_overrides_flag_parse():
    a = rp.build_parser().parse_args(["--episode", "e", "--outdir", "o"])
    assert a.setup == "r6_lehf20_443" and not a.compare_video
    assert rp.build_parser().parse_args(["--episode", "e", "--outdir", "o", "--setup", "legacy"]).setup == "legacy"


def test_carton_yaml_defaults_unchanged():
    import carton_model as cm
    c = cm.load_config()
    assert c["scene"]["carton_hold"] == "none" and c["carton"]["flap_gap"] == 0.006 and not c["carton"]["flap_edge_lift"]


def _ep():
    ep = os.path.join(HERE, "data", "mini_episode")
    if not os.path.isdir(ep):
        pytest.skip("no test episode slice")
    return ep


def test_run_replay_records_setup_and_explicit_beats_setup(tmp_path):
    ep = _ep()
    kw = dict(crush=False, t_end=1.0, quiet=True, settle_s=0.3, final_hold_s=0.0)
    s = rp.run_replay(ep, str(tmp_path / "a"), setup="r5_lehf10", overrides={**COARSE, "arm.lift": -0.2003}, **kw)
    assert s["setup"] == "r5_lehf10" and s["box_pose"] == [0.009, -0.6135, 90.0] and s["box_pose_source"] == "setup:r5_lehf10"
    assert s["setup_overrides_effective"]["arm.lift"] == -0.2003 and s["arm_lift_m"] == pytest.approx(-0.2003)     # explicit beats setup
    assert s["carton_hold"] == "fixture" and s["flap_gap_m"] == 0.012 and s["flap_edge_lift"] == {"fmaj+": 0.003} and s["collision_mode"] == "all"
    s2 = rp.run_replay(ep, str(tmp_path / "b"), setup="r5_lehf10", overrides=COARSE, box_pose=(0.1, -0.5, 10.0), **kw)
    assert s2["box_pose"] == [0.1, -0.5, 10.0] and s2["box_pose_source"] == "explicit" and s2["arm_lift_m"] == pytest.approx(-0.11)
    s3 = rp.run_replay(ep, str(tmp_path / "c"), overrides=COARSE, **kw)                                               # no setup = legacy
    assert s3["setup"] is None and s3["box_pose"] == s3["meta_box_pose"] and s3["box_pose_source"] == "meta.json" and s3["carton_hold"] == "none"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_make_compare_video_on_a_fake_episode(tmp_path):
    from PIL import Image
    import make_compare_video as mcv
    ep, sim = tmp_path / "ep", tmp_path / "sim"
    for cam in ("head", "wrist_right"):
        (ep / "images" / cam).mkdir(parents=True)
    sim.mkdir()
    with open(ep / "steps.jsonl", "w") as f:
        for i in range(3):
            f.write(json.dumps({"t": i / 15.0}) + "\n")
            for cam in ("head", "wrist_right"):
                Image.new("RGB", (320, 240), (40 * i, 80, 120)).save(ep / "images" / cam / f"{i:06d}.jpg")
            for k in ("head", "wrist"):
                Image.new("RGB", (640, 360), (200, 40 * i, 10)).save(sim / f"snap_{i:06d}_{k}.png")
    with open(sim / "replay.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "flap_LidFront"])
        for i in range(3):
            w.writerow([i / 15.0, 10.0 * i])
    out = tmp_path / "v.mp4"
    n = mcv.make_compare_video(str(ep), str(sim), str(out), "setup test")
    assert n == 3 and out.exists() and out.stat().st_size > 0
    assert not (tmp_path / "_compare_frames").exists()
