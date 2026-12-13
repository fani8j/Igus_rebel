"""Opt-in live frame collection (probe option --save-live-frames-s / --save-live-frames-max)."""
import os

import pytest

import synth
from side_cut_vision.probe_node import build_parser
from side_cut_vision.replay import replay_record
from test_probe_core import FakeEnv, make_probe, scene, simulate  # noqa: F401  (scene is a fixture)


def _live_dirs(out):
    found = []
    for root, dirs, _ in os.walk(out):
        if os.path.basename(root) == "live_frames":
            found += [os.path.join(root, d) for d in sorted(dirs)]
    return found


def test_flags_default_off_and_parse():
    p = build_parser()
    a = p.parse_args(["--camera-domain-id", "1"])
    assert a.save_live_frames_s == 0.0 and a.save_live_frames_max == 200
    a = p.parse_args(["--camera-domain-id", "1", "--save-live-frames-s", "2.0", "--save-live-frames-max", "50"])
    assert (a.save_live_frames_s, a.save_live_frames_max) == (2.0, 50)


def test_off_by_default_saves_nothing(scene, tmp_path):  # noqa: F811
    probe, out = make_probe(scene, tmp_path)
    env = FakeEnv(scene.T_wl6, scene.T_wt)
    simulate(probe, env, scene, env.t + 2.5, still_from=env.t + 5.0)       # live, arm moving: no LOOK either
    assert probe.counters["frames"] > 3
    assert _live_dirs(out) == [] and "live_frames_saved" not in probe.counters


def test_saves_every_n_seconds_up_to_the_cap_with_the_look_record_files(scene, tmp_path):  # noqa: F811
    probe, out = make_probe(scene, tmp_path, save_live_frames_s=0.5, save_live_frames_max=3)
    env = FakeEnv(scene.T_wl6, scene.T_wt)
    simulate(probe, env, scene, env.t + 4.0, still_from=env.t + 8.0)
    dirs = _live_dirs(out)
    assert len(dirs) == 3 and probe.counters["live_frames_saved"] == 3        # capped at 3 although ~7 would fit
    assert all(os.path.basename(d).startswith("left_0") for d in dirs)
    for d in dirs:
        names = set(os.listdir(d))
        assert {"color.png", "depth.png", "camera_info.json", "T_world_optical.json", "T_world_tip.json",
                "joint_state.json", "snapshot.json", "calib.yaml", "measurement.json", "overlay.png",
                "tool_mask.png"} <= names, names
    assert probe.last_error is None, probe.last_error
    # a live frame record replays like a LOOK record
    d = replay_record(dirs[0], out_dir=str(tmp_path / "replayed"))
    assert d["ok"]


def test_spacing_is_respected(scene, tmp_path):  # noqa: F811
    probe, out = make_probe(scene, tmp_path, save_live_frames_s=1.5, save_live_frames_max=50)
    env = FakeEnv(scene.T_wl6, scene.T_wt)
    simulate(probe, env, scene, env.t + 4.0, still_from=env.t + 8.0)
    assert 2 <= len(_live_dirs(out)) <= 3                                     # 4 s / 1.5 s
