"""Opt-in: the bag recorder of a script run against REAL ROS 2 (`ros2 bag record`), with a stand-in script and three tiny publishers.

  VLA_HUB_BAG_E2E=1 ROS_DOMAIN_ID=187 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_script_run_bag_e2e.py -q

Needs a sourced ROS 2 (`ros2` on PATH).  Everything runs on ROS_DOMAIN_ID 187 with ROS_LOCALHOST_ONLY=1, never on domain 11 or 15: the run spec sets the
domain explicitly and the publishers get it in their environment.  The "real" target is only used for its names (the script is the stand-in
fake script; nothing moves, the mode is the one that does not move the arm).  The publishers are `ros2 topic pub` processes started here, each in its own
session, stopped by their recorded process group only.  Skipped without VLA_HUB_BAG_E2E=1.
"""
import json
import os
import shutil
import signal
import subprocess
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
WP = "wp_by_rounds_v21_eef"
DOMAIN = 187
TOPICS = {"joint_states_topic": "/vla_bag_e2e/joint_states", "head_topic": "/vla_bag_e2e/head", "wrist_topic": "/vla_bag_e2e/wrist"}
HW = "/igus_rebel_right/hardware_state"                      # the topic the real target defines for the right arm (nothing else listens on domain 187)

pytestmark = [pytest.mark.skipif(os.environ.get("VLA_HUB_BAG_E2E") != "1", reason="set VLA_HUB_BAG_E2E=1 to record a real bag"),
              pytest.mark.skipif(shutil.which("ros2") is None, reason="ROS 2 is not sourced in this shell")]


def test_a_real_bag_is_recorded_on_domain_187_and_its_metadata_is_read(tmp_path):
    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN), ROS_LOCALHOST_ONLY="1")
    env.pop("ROS_DISCOVERY_SERVER", None)
    pubs = []
    try:
        for topic in list(TOPICS.values()) + [HW]:
            p = subprocess.Popen(["nice", "-n", "19", "ros2", "topic", "pub", "-r", "20", topic, "std_msgs/msg/String", "{data: x}"], env=env, start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            pubs.append(p)
        data = yaml.safe_load((HUB / "config" / "script_runs.yaml").read_text())
        for sc in data["scripts"].values():
            sc.update(path=str(FAKE), sha256=S.sha256_of(str(FAKE)), files={})
        data["python"] = sys.executable
        for m in data["models"].values():
            m.pop("guide_dir", None)
        models = [{"id": WP, "arm": "right", "inference_profiles": [{"kind": "rollout_config", "name": "wp", "file": str(GROOT / "rollout_config_right_wp_by_rounds_eef.yaml")}]}]
        r = S.ScriptRunner(S.parse_profiles(data), tmp_path / "store", T.load_targets(T.DEFAULT_CONFIG), lambda: models,
                           lambda: {"state": "ready", "model": WP, "port": 5599, "identity": {"checkpoint": "ck"}, "stub": False}, lambda: None,
                           lambda: {"generation": 1, "silent_s": 0.0}, base_env=env, monitor_s=0.05)
        names = {"joint_states_topic": TOPICS["joint_states_topic"], "head_topic": TOPICS["head_topic"], "wrist_topic": TOPICS["wrist_topic"]}
        spec = {"model_id": WP, "target": "real", "mode": "test", "names": names, "ros": {"domain_id": DOMAIN, "localhost_only": 1}, "record_bag": True}
        pv = r.preview(spec)
        assert pv["ok"], pv["problems"]
        assert pv["bag"]["topics"] == list(TOPICS.values()) + [HW] and pv["env"] == {"ROS_DOMAIN_ID": str(DOMAIN), "ROS_LOCALHOST_ONLY": "1"}
        out = r.start(spec)
        bag = Path(out["run_dir"]) / "bag"
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and not (r.status(0)["bag"] or {}).get("size_bytes"):
            time.sleep(0.5)
        time.sleep(3.0)                                              # a few seconds of messages
        r.stop()
        end = time.monotonic() + 30
        while time.monotonic() < end and r.status(0)["state"] != "finished":
            time.sleep(0.2)
        st = r.status(0)
        assert st["state"] == "finished" and st["bag"]["state"] == "saved", st["bag"]
        assert (bag / "metadata.yaml").is_file() and st["bag"]["size_bytes"] > 0
        counts = {t["name"]: t["count"] for t in st["bag"]["topic_counts"]}
        print("bag topics:", counts, "duration", st["bag"]["duration_s"], "size", st["bag"]["size_bytes"])
        for t in list(TOPICS.values()) + [HW]:
            assert counts.get(t, 0) > 10, (t, counts)
        assert json.loads((Path(out["run_dir"]) / "command.json").read_text())["bag"]["state"] == "saved"
    finally:
        for p in pubs:                                               # only the groups this test started
            try:
                os.killpg(p.pid, signal.SIGINT)
            except OSError:
                pass
        for p in pubs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
