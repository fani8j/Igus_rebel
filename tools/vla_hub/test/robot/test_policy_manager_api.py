"""Model runs: the manager and the API refuse what they must (non-mock target in BOTH, no ready / matching server, arm mismatch, no rollout config,
free-text instruction), the camera player's slot mapping, the job's own non-mock refusal (a subprocess, no ROS), the busy hook."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vla_hub.robot import dataset_camera_player as CP
from vla_hub.robot import manager as M
from vla_hub.robot import targets as T
from vla_hub.robot_api import ApiError, ControlLock, RobotApi

HUB = Path(__file__).resolve().parents[2]
GROOT = HUB.parent / "groot_inference"
RC = GROOT / "rollout_config_turbovla_right.yaml"
PAGE = "page-a-000000000000000000"


# ------------------------------------------------------------------------------------------------------------- manager
@pytest.fixture
def mgr(tmp_path):
    m = M.RobotManager(T.DEFAULT_CONFIG, tmp_path / "runs", policy_argv=["/nonexistent/python", "-m", "x"], player_argv=["/nonexistent/python", "-m", "y"])
    yield m
    m.shutdown(job_grace=0.5)


def mspec(tmp_path, **over):
    ds = Path(_make_dataset(tmp_path / "ds"))
    sp = {"target": "mock", "arm": "arm_right", "mode": "observe", "model": {"id": "m1", "backend": "turbovla", "stub": True},
          "rollout_config": {"name": RC.name, "path": str(RC)}, "server": {"host": "127.0.0.1", "port": 5612},
          "source": {"dataset_id": "d", "path": str(ds), "episode": 0}, "limits": {}}
    sp.update(over)
    return sp


def test_the_manager_refuses_a_policy_run_on_the_real_target_in_both_modes_before_anything_else(mgr, tmp_path):
    for mode in ("observe", "execute"):
        with pytest.raises(M.ManagerRefused) as e:
            mgr.start_policy(mspec(tmp_path, target="real", mode=mode))
        assert "model runs are mock-only in this version" in e.value.reason
    with pytest.raises(M.ManagerRefused) as e:                  # even with an otherwise broken spec: the mock-only rule comes first
        mgr.start_policy({"target": "real"})
    assert "mock-only" in e.value.reason
    assert mgr.job()["state"] == "idle" and not mgr.policy_active()


@pytest.mark.parametrize("patch,text", [
    ({"mode": "fly"}, "mode must be"),
    ({"arm": "arm_middle"}, "no arm"),
    ({"rollout_config": {"name": "x", "path": "/etc/passwd"}}, "not a rollout_config"),
    ({"rollout_config": {"name": "x", "path": str(HUB / "README.md")}}, "not a rollout_config"),
    ({"server": {"host": "10.0.0.5", "port": 5612}}, "local inference server"),
    ({"server": {"host": "127.0.0.1", "port": 80}}, "local inference server"),
    ({"limits": {"max_vel": 1.0}}, "unknown limit"),
    ({"instruction": "pick the red one"}, "unknown spec key"),
    ({"camera_end": "freeze"}, "camera_end"),
    ({"model": {"backend": "x"}}, "model.id"),
])
def test_the_manager_validates_the_spec(mgr, tmp_path, patch, text):
    with pytest.raises(M.ManagerRefused) as e:
        mgr.start_policy(mspec(tmp_path, **patch))
    assert text in e.value.reason


def test_a_missing_client_python_is_a_clear_refusal(mgr, tmp_path):
    with pytest.raises(M.ManagerRefused) as e:
        mgr.start_policy(mspec(tmp_path))
    assert "client venv python not found" in e.value.reason or "does not allow" in e.value.reason or "motion" in e.value.reason.lower()


# ------------------------------------------------------------------------------------------------------------- the job itself
def test_the_job_refuses_a_non_mock_target_before_importing_ros(tmp_path):
    out = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROS_")}
    env["PYTHONPATH"] = str(HUB)
    p = subprocess.run([sys.executable, "-m", "vla_hub.robot.policy_job", "--target", "real", "--arm", "arm_right", "--mode", "execute",
                        "--rollout-config", str(RC), "--server-port", "5612", "--model-id", "m", "--dataset", str(tmp_path), "--out", str(out)],
                       cwd=HUB, env=env, capture_output=True, text=True, timeout=60)
    ev = [json.loads(x) for x in p.stdout.splitlines()]
    assert p.returncode == 2 and ev[-1]["status"] == "refused" and "model runs are mock-only in this version" in ev[-1]["reason"], (p.stdout, p.stderr)
    assert not any(e["event"] in ("await", "progress", "policy_progress") for e in ev)
    rec = json.loads((out / "run.json").read_text())
    assert rec["kind"] == "policy" and rec["status"] == "refused" and rec["checks"][0]["name"] == "mock_only"
    assert not (out / "joints.csv").exists() and not (out / "queries.jsonl").exists()


def test_a_wrong_ros_domain_is_refused_for_the_mock_target(tmp_path):
    out = tmp_path / "run2"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROS_")}
    env.update(PYTHONPATH=str(HUB), ROS_DOMAIN_ID="199", ROS_LOCALHOST_ONLY="1")
    p = subprocess.run([sys.executable, "-m", "vla_hub.robot.policy_job", "--target", "mock", "--arm", "arm_right", "--mode", "observe",
                        "--rollout-config", str(RC), "--server-port", "5612", "--model-id", "m", "--dataset", str(tmp_path), "--out", str(out)],
                       cwd=HUB, env=env, capture_output=True, text=True, timeout=60)
    ev = [json.loads(x) for x in p.stdout.splitlines()]
    assert p.returncode == 2 and ev[-1]["status"] == "refused" and "ROS_DOMAIN_ID" in ev[-1]["reason"], (p.stdout, p.stderr)


# ------------------------------------------------------------------------------------------------------------- the API
def _make_dataset(root, videos=("head", "wrist_right"), arm="arm_right", size=(480, 640)):
    """A dataset folder that only has meta/info.json (what the API / manager check before a model run: the arm's joints and the camera keys)."""
    import json as _json
    (root / "meta").mkdir(parents=True, exist_ok=True)
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": [f"{arm}_joint{i}" for i in range(1, 7)]}}
    for v in videos:
        feats[f"observation.images.{v}"] = {"dtype": "video", "shape": [size[0], size[1], 3], "names": ["height", "width", "channels"]}
    (root / "meta" / "info.json").write_text(_json.dumps({"fps": 30, "features": feats}))
    return str(root)


DATASET_D1 = _make_dataset(Path(__import__("tempfile").mkdtemp(prefix="vla_hub_test_ds_")) / "d1")


class Cat:
    def __init__(self, arm="right", profiles=None):
        self.arm = arm
        self.profiles = [{"kind": "rollout_config", "name": RC.name, "file": str(RC), "arm": "right"}] if profiles is None else profiles

    def list_models(self):
        return [{"id": "m1", "backend": "turbovla", "arm": self.arm, "dataset_ids": ["d1"], "path": "/x", "inference_profiles": self.profiles}]

    def list_datasets(self):
        return [{"id": "d1", "path": DATASET_D1, "episodes": 5}]

    def list_runs(self):
        return []

    def refresh(self):
        pass


class Models:
    def __init__(self, **st):
        self.st = {"state": "ready", "model": "m1", "backend": "turbovla", "profile": "right19", "stub": True, "port": 5612, "identity": {"checkpoint_sha256": "ab" * 32}}
        self.st.update(st)

    def status(self):
        return dict(self.st)


class FakeMgr:
    supports_control_generation = False

    def __init__(self):
        self.started = []

    def targets(self):
        return [{"name": "mock", "kind": "mock", "arms": ["arm_left", "arm_right"]}, {"name": "real", "kind": "real", "arms": ["arm_left", "arm_right"]}]

    def job(self):
        return {"state": "idle"}

    def start_policy(self, spec, **kw):
        self.started.append(spec)
        return {"run_dir": "/x/run", "pid": 1}


def make_api(cat=None, models=None):
    m = FakeMgr()
    a = RobotApi(cat or Cat(), m, ros_check=lambda: (True, None), control=ControlLock(grace_s=60.0), models=models or Models())
    a.control.touch(PAGE)
    return a, m


BODY = {"model_id": "m1", "target": "mock", "arm": "arm_right", "mode": "observe"}


def post(api, spec, page=PAGE):
    return api.dispatch({"action": "start_policy", "spec": spec}, page)


def test_api_happy_path_builds_the_manager_spec_from_ids_and_the_loaded_server():
    api, m = make_api()
    code, r = post(api, dict(BODY, episode=2, time_limit_s=30))
    assert code == 200 and r["ok"], r
    sp = m.started[0]
    assert sp["server"] == {"host": "127.0.0.1", "port": 5612} and sp["model"]["stub"] is True and sp["model"]["sha256"] == "ab" * 32
    assert sp["source"] == {"dataset_id": "d1", "path": DATASET_D1, "episode": 2} and sp["limits"] == {"time_limit_s": 30.0}
    assert sp["rollout_config"] == {"name": RC.name, "path": str(RC)} and sp["mode"] == "observe" and sp["camera_end"] == "loop"


@pytest.mark.parametrize("spec,status,text", [
    (dict(BODY, target="real"), 409, "mock-only"),
    (dict(BODY, target="nope"), 404, "unknown target"),
    (dict(BODY, mode="dream"), 400, "mode"),
    (dict(BODY, arm="arm_left"), 409, "drives the right arm"),
    (dict(BODY, model_id="zz"), 404, "unknown model"),
    (dict(BODY, instruction="open the blue flap"), 400, "unexpected spec field"),
    (dict(BODY, time_limit_s=500), 400, "time_limit_s"),
    (dict(BODY, episode=9), 400, "episode must be 0..4"),
    (dict(BODY, dataset_id="zz"), 404, "unknown dataset"),
    (dict(BODY, rollout_config="rollout_config_other.yaml"), 400, "linked configs"),
    (dict(BODY, camera_end="freeze"), 400, "camera_end"),
])
def test_api_refusals(spec, status, text):
    api, m = make_api()
    code, r = post(api, spec)
    assert code == status and text in r["message"] and not m.started, r


@pytest.mark.parametrize("st,text", [
    ({"state": "idle", "model": None}, "no inference server is ready"),
    ({"state": "loading"}, "no inference server is ready"),
    ({"state": "foreign"}, "no inference server is ready"),
    ({"model": "other_model"}, "not 'm1'"),
    ({"port": None}, "no port"),
])
def test_api_refuses_without_a_ready_matching_server(st, text):
    api, m = make_api(models=Models(**st))
    code, r = post(api, BODY)
    assert code == 409 and text in r["message"] and not m.started, r


def test_api_refuses_a_model_without_a_linked_rollout_config_and_without_a_server_manager():
    api, m = make_api(cat=Cat(profiles=[]))
    code, r = post(api, BODY)
    assert code == 409 and "no linked rollout config" in r["message"] and not m.started
    a2 = RobotApi(Cat(), FakeMgr(), ros_check=lambda: (True, None), control=ControlLock(grace_s=60.0))
    a2.control.touch(PAGE)
    code, r = a2.dispatch({"action": "start_policy", "spec": BODY}, PAGE)
    assert code == 409 and "model server" in r["message"]


def test_api_needs_the_controlling_page():
    api, m = make_api()
    code, r = api.dispatch({"action": "start_policy", "spec": BODY}, "someone-else-000000000000000")
    assert code == 403 and not m.started


# ------------------------------------------------------------------------------------------------------------- the camera player
def test_the_player_picks_the_arms_own_wrist_video_for_the_wrist_slot():
    keys = ["observation.images.head", "observation.images.wrist_left", "observation.images.wrist_right"]
    assert CP.pick_video_key("head", keys, "arm_right") == "observation.images.head"
    assert CP.pick_video_key("wrist_left", keys, "arm_right") == "observation.images.wrist_right"     # right-arm checkpoints: wrist_left slot = right camera
    assert CP.pick_video_key("wrist_left", keys, "arm_left") == "observation.images.wrist_left"
    assert CP.pick_video_key("wrist_left", ["observation.images.head"], "arm_left") is None
    assert CP.parse_camera("head=/camera/color/image_raw/compressed=1920x1080") == ("head", "/camera/color/image_raw/compressed", (1920, 1080))
    with pytest.raises(Exception):
        CP.parse_camera("bad")


def test_the_player_decodes_and_loops_a_small_video(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np
    p = tmp_path / "v.mp4"
    c = av.open(str(p), "w")
    st = c.add_stream("mpeg4", rate=10)
    st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
    for i in range(20):
        fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, np.uint8), format="rgb24")
        for pk in st.encode(fr):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()
    frames = list(CP.decode_frames(p, 0.0, 2.0, 10.0))
    assert len(frames) >= 18 and frames[0].shape == (48, 64, 3)
    s = CP.CamStream("head", "/t", (64, 48), p, 0.0, 2.0, 10.0, "loop")
    s.start()
    got = [s.next_frame() for _ in range(45)]
    assert s.looped >= 1 and all(g.shape == (48, 64, 3) for g in got)
    pre = CP.CamStream("head", "/t", (64, 48), p, 0.0, 2.0, 10.0, "loop")                       # the prefetch thread: JPEG bytes a few frames ahead
    pre.start()
    pre.start_prefetch(80)
    import time as _t
    t0, jp = _t.time(), None
    while jp is None and _t.time() - t0 < 5:
        jp = pre.get_jpeg()
        _t.sleep(0.01)
    pre.stop()
    assert jp is not None and jp[:2] == b"\xff\xd8"
    h = CP.CamStream("head", "/t", (64, 48), p, 0.0, 2.0, 10.0, "hold")
    h.start()
    last = None
    for _ in range(40):
        last = h.next_frame()
    assert h.looped == 0 and np.array_equal(last, h.next_frame())                 # hold: the last frame, forever
    still = CP.CamStream("head", "/t", (64, 48), None, 0.0, 2.0, 10.0, "loop")
    still.start()
    assert still.mode.startswith("still") and still.next_frame().shape == (48, 64, 3)


def test_the_observe_runner_has_no_action_client_on_its_node_and_the_execute_runner_has_one(tmp_path):
    """Inspects the rclpy node itself (client venv python, its own ROS domain, nothing else on it): observe mode never creates an action client."""
    venv = Path.home() / "venvs" / "gr00t_client" / "bin" / "python"
    if not venv.exists():
        pytest.skip("client venv python not available")
    env = dict(os.environ, ROS_DOMAIN_ID="183", ROS_LOCALHOST_ONLY="1", PYTHONPATH=str(HUB))
    env.pop("ROS_DISCOVERY_SERVER", None)
    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "from vla_hub.robot import policy_job as PJ\n"
        "import replay_episode as R\n"
        "ra = R.build_parser().parse_args(['-', '--arm', 'arm_right', '--action', '/arm_right_trajectory_controller/follow_joint_trajectory', '--state-topic', '/joint_states', '--mock-hardware'])\n"
        "names = ['arm_right_joint%%d' %% i for i in range(1, 7)]\n"
        "o = PJ.ObserveRunner(ra, names, ra.action)\n"
        "obs = [type(w).__name__ for w in o.node.waitables]\n"
        "try:\n    o.run_goal('x', [0, 1], [[0] * 6] * 2, [[0] * 6] * 2)\n    refused = False\n"
        "except RuntimeError:\n    refused = True\n"
        "o.shutdown()\n"
        "e = R.Runner(ra, names, ra.action)\n"
        "exe = [type(w).__name__ for w in e.node.waitables]\n"
        "e.shutdown()\n"
        "print(json.dumps({'observe': obs, 'client': o.client is None, 'refused': refused, 'execute': exe}))\n" % str(HUB.parent / "mocap_dataset"))
    r = subprocess.run([str(venv), "-c", code], capture_output=True, text=True, env=env, timeout=60)
    if r.returncode != 0 and "No module named 'rclpy'" in r.stderr:
        pytest.skip("rclpy is not available (ROS not sourced)")
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert "ActionClient" not in out["observe"] and out["client"] is True and out["refused"] is True
    assert "ActionClient" in out["execute"]
