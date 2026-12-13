"""--fixed-joints mode: pose files -> goals (joint mapping), the single-arm-layout writer, argument refusals and the _run_fixed flow
(stub IO, no ROS services)."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import cin_fixed as F
from conftest import REPO, SNAPSHOTS

LEFT_POSE = os.path.join(REPO, "tools/left_arm_single_frozen_20261125f/inspect_poses/cut_view.json")
RIGHT_POSE = os.path.join(REPO, "tools/right_arm_single_20261130/inspect_poses/cut_view.json")


def write_pose(tmp_path, name, joints):
    p = tmp_path / name
    p.write_text(json.dumps({"schema": "x", "joints": joints}))
    return str(p)


J = {"joint6": 0.6, "joint2": 0.2, "joint1": 0.1, "joint3": 0.3, "joint5": 0.5, "joint4": 0.4}     # deliberately unordered


# ------------------------------------------------------------------------------------------------ joint mapping / goals
def test_joint_names_are_the_dual_names():
    assert F.joint_names("left") == [f"arm_left_joint{i}" for i in range(1, 7)]
    assert F.joint_names("right")[5] == "arm_right_joint6"


def test_joints_dict_any_order_maps_to_joint1_to_6():
    q = F.joints_from_doc({"joints": J})
    assert q.tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def test_goal_dict_prefixes_both_arms(tmp_path):
    g = F.load_goals(f"left={write_pose(tmp_path, 'l.json', J)},right={write_pose(tmp_path, 'r.json', {k: -v for k, v in J.items()})}")
    d = F.goal_dict(g)
    assert d["arm_left_joint1"] == 0.1 and d["arm_left_joint6"] == 0.6
    assert d["arm_right_joint2"] == -0.2 and len(d) == 12


@pytest.mark.parametrize("doc", [{}, {"joints": {"joint1": 0}}, {"joints": {**J, "joint7": 0.0}}, {"joints": {**J, "joint3": float("nan")}},
                                 {"joints": {**J, "joint3": 9.0}}, {"joints": {**J, "joint3": "x"}}, {"joints": [1, 2, 3]}])
def test_bad_joint_docs_refused(doc):
    with pytest.raises(F.FixedJointsError):
        F.joints_from_doc(doc)


@pytest.mark.parametrize("spec", ["", "left=a", "right=a", "left=a,left=b", "up=a,right=b", "left,right=b", "left=,right=b", "left=a;right=b"])
def test_bad_spec_refused(spec):
    with pytest.raises(F.FixedJointsError):
        F.parse_spec(spec)


def test_spec_missing_file_refused(tmp_path):
    with pytest.raises(F.FixedJointsError) as e:
        F.load_goals(f"left={tmp_path}/nope.json,right={tmp_path}/nope2.json")
    assert "cannot read" in str(e.value)


def test_real_taught_poses_load_and_match_the_files():
    g = F.load_goals(f"left={LEFT_POSE},right={RIGHT_POSE}")
    for arm, path in (("left", LEFT_POSE), ("right", RIGHT_POSE)):
        j = json.load(open(path))["joints"]
        assert g[arm].tolist() == [j[f"joint{i}"] for i in range(1, 7)]
    assert g["left"][0] == pytest.approx(0.3743731378685891) and g["right"][5] == pytest.approx(-2.4329888707536518)


def test_run_id_check():
    F.check_run_id("d01")
    for bad in ("", "a b", "../x", "a/b"):
        with pytest.raises(F.FixedJointsError):
            F.check_run_id(bad)


# ------------------------------------------------------------------------------------------------ layout writer
def fake_frame(h=8, w=10, seed=0):
    rng = np.random.default_rng(seed)
    info = SimpleNamespace(width=w, height=h, k=[1.0, 0, 5, 0, 1.0, 4, 0, 0, 1], d=[0.1, 0.0, 0, 0, 0], p=[1.0] * 12,
                           header=SimpleNamespace(frame_id="wrist_color_optical"))
    return {"color": rng.integers(0, 255, (h, w, 3), dtype=np.uint8), "depth": rng.integers(0, 2000, (h, w), dtype=np.uint16), "info": info,
            "frame_id": "wrist_color_optical", "color_stamp_ns": 111, "depth_stamp_ns": 112, "t_stand_ns": 100,
            "color_encoding": "bgr8", "depth_encoding": "16UC1"}


def joints_of_arm(arm, base=0.0):
    return {n: base + i * 0.1 for i, n in enumerate(F.joint_names(arm))}


def test_writer_single_arm_layout_and_names(tmp_path):
    snap = tmp_path / "snap.json"
    snap.write_text('{"snapshot_id": "s1"}')
    fr = fake_frame()
    out = F.write_wrist(str(tmp_path), "left", "d01", "123456", fr, joints_of_arm("left"), np.arange(6) * 0.1, {"x": 1}, str(snap))
    assert out == str(tmp_path / "inspect_left" / "d01" / "123456")
    names = sorted(os.listdir(out))
    assert names == ["capture.json", "snapshot.json", "wrist_color.png", "wrist_depth.npy", "wrist_depth.png", "wrist_info.json"]
    import cv2
    assert np.array_equal(cv2.imread(os.path.join(out, "wrist_color.png")), fr["color"])
    assert np.array_equal(cv2.imread(os.path.join(out, "wrist_depth.png"), cv2.IMREAD_UNCHANGED), fr["depth"])
    assert np.array_equal(np.load(os.path.join(out, "wrist_depth.npy")), fr["depth"])
    assert json.load(open(os.path.join(out, "wrist_info.json"))) == {"width": 10, "height": 8, "k": fr["info"].k, "d": fr["info"].d,
                                                                      "p": fr["info"].p, "frame_id": "wrist_color_optical"}
    cj = json.load(open(os.path.join(out, "capture.json")))
    assert cj["run_id"] == "d01" and cj["source"] == F.SOURCE_TAG and cj["x"] == 1
    assert sorted(cj["joints"]) == [f"joint{i}" for i in range(1, 7)] and cj["joints"]["joint2"] == pytest.approx(0.1)
    assert cj["joints_dual_names"]["arm_left_joint2"] == pytest.approx(0.1)
    assert cj["snapshot"]["path"] == str(snap) and len(cj["snapshot"]["sha256"]) == 64
    assert cj["images"]["scene_color"]["status"] == "not captured yet"
    assert open(os.path.join(out, "snapshot.json")).read() == snap.read_text()


def test_add_scene_with_and_without_frame(tmp_path):
    out = F.write_wrist(str(tmp_path), "right", "d02", "000001", fake_frame(), joints_of_arm("right"), np.zeros(6))
    assert "snapshot.json" not in os.listdir(out)
    F.add_scene(out, fake_frame(seed=3))
    assert {"scene_color.png", "scene_depth.png", "scene_depth.npy"} <= set(os.listdir(out))
    cj = json.load(open(os.path.join(out, "capture.json")))
    assert cj["images"]["scene_color"]["status"] == "saved" and cj["images"]["scene_depth"]["files"] == ["scene_depth.png", "scene_depth.npy"]
    out2 = F.write_wrist(str(tmp_path), "left", "d02", "000001", fake_frame(), joints_of_arm("left"), np.zeros(6))
    F.add_scene(out2, None, "no scene camera")
    assert "scene_color.png" not in os.listdir(out2)
    cj2 = json.load(open(os.path.join(out2, "capture.json")))
    assert cj2["images"]["scene_color"] == {"topic": "/camera/color/image_raw", "status": "no image", "reason": "no scene camera"}


def test_writer_refuses_bad_run_id(tmp_path):
    with pytest.raises(F.FixedJointsError):
        F.write_wrist(str(tmp_path), "left", "../evil", "1", fake_frame(), joints_of_arm("left"), np.zeros(6))
    assert os.listdir(tmp_path) == []


# ------------------------------------------------------------------------------------------------ capture.py wiring
pytest.importorskip("rclpy")
import capture as C  # noqa: E402
import cin_geometry as geo  # noqa: E402
from test_parallel import ParIO, QL, QR  # noqa: E402


def parse(*extra):
    return C.build_parser().parse_args(["--stage", "after", "--box-id", "b", "--run-id", "d01", *extra])


def test_parser_default_off():
    assert parse().fixed_joints == "" and parse().inspect_root == ""


@pytest.mark.parametrize("extra,needle", [(["--fixed-joints", "left=a"], "BOTH arms"), (["--fixed-joints", "left=/nope,right=/nope"], "cannot read"),
                                          (["--fixed-joints", "LP,RP", ], "expected left=")])
def test_main_refuses_bad_spec_before_ros(monkeypatch, extra, needle):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    with pytest.raises(SystemExit) as e:
        C._main(parse("--allow-unmounted", "--out", "/tmp/x_fixed", *extra))
    assert "REFUSED" in str(e.value) and needle in str(e.value)


@pytest.mark.parametrize("extra,needle", [(["--stage", "before"], "--stage after"), (["--views", "left_face"], "does not take --views"),
                                          (["--arms", "left"], "--arms left,right"), (["--parallel"], "--parallel")])
def test_main_refuses_incompatible_options(monkeypatch, extra, needle):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    spec = f"left={LEFT_POSE},right={RIGHT_POSE}"
    argv = ["--stage", "after", "--box-id", "b", "--run-id", "d01", "--allow-unmounted", "--out", "/tmp/x_fixed", "--fixed-joints", spec]
    for i in range(0, len(extra), 2):
        k = extra[i]
        if k in argv:
            argv[argv.index(k) + 1] = extra[i + 1]
        else:
            argv += extra[i:i + 2] if k != "--parallel" else [k]
    with pytest.raises(SystemExit) as e:
        C._main(C.build_parser().parse_args(argv))
    msg = str(e.value)
    assert "REFUSED" in msg and needle in msg


def test_main_requires_run_id(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    args = C.build_parser().parse_args(["--stage", "after", "--box-id", "b", "--allow-unmounted", "--out", "/tmp/x_fixed",
                                        "--fixed-joints", f"left={LEFT_POSE},right={RIGHT_POSE}"])
    with pytest.raises(SystemExit) as e:
        C._main(args)
    assert "--run-id is required" in str(e.value)


# ------------------------------------------------------------------------------------------------ the flow with a stub IO
class FixIO(ParIO):
    def __init__(self):
        super().__init__()
        self.pair_state_ok = True
        self.boxes, self.single_exec = [], []
        self.prefix = "cin_t_"

    def foreign_cin_objects(self):
        return []

    def add_box(self, name, prim):
        self.boxes.append(name)

    def state_valid_pair(self, ql, qr, base=None):
        return (True, []) if self.pair_state_ok else (False, [("arm_left_link5", "arm_right_link4")])

    def state_valid(self, arm, q, base=None):
        return True, []

    def hw_start(self):
        pass


def fixed_run(tmp_path, execute, pair_ok=True, scene=True, approve_all=True):
    box = geo.load_snapshot(SNAPSHOTS[0])
    snap = tmp_path / "snap.json"
    snap.write_text(open(SNAPSHOTS[0]).read())
    args = SimpleNamespace(box_id="b", stage="after", out=str(tmp_path / "out"), execute=execute, home_tol=0.05, scale=0.1, real=False,
                           allow_coordinator_stopped=False, parallel=False, fixed_joints=f"left={LEFT_POSE},right={RIGHT_POSE}",
                           fixed_goals={"left": QL, "right": QR}, run_id="d01", inspect_root=str(tmp_path / "root"), snapshot=str(snap),
                           box_padding=0.01, confirm_each=False, approve_all=approve_all, no_scene=not scene,
                           check_hardware_state=False)
    r = C.Run(args)
    r.io = FixIO()
    r.io.pair_state_ok = pair_ok
    r.owners = {"left": ["arm_left_hw"], "right": ["arm_right_hw"]}
    r.preflight = lambda arms: setattr(r, "kind", "mock")
    r.scene_gate_before = lambda b: {"status": "passed"}
    r.io.grab = lambda *a_, **k: fake_frame()
    r.acquire = lambda arm, pre, **k: fake_frame(seed=1 if arm == "left" else 2)
    r.scene_frame = lambda: (fake_frame(seed=9), None, None, None, None)
    return r, box


def test_plan_only_moves_nothing_and_writes_no_photos(tmp_path):
    r, box = fixed_run(tmp_path, execute=False)
    assert C._run(r, r.io, box, ["left", "right"], {}) == 0
    assert r.io.exec_log == {} and r.io.prompts == [] and r.moved_arms == set()
    assert not (tmp_path / "root").exists()
    plan = json.load(open(os.path.join(r.sdir, "plan", "plan.json")))
    assert plan["together"] is True and plan["fixed_joints"]["arm_right_joint1"] == pytest.approx(QR[0])


def test_execute_together_photos_then_home_and_layout(tmp_path, monkeypatch):
    r, box = fixed_run(tmp_path, execute=True)
    monkeypatch.setattr(C, "confirm_move", lambda *a, **k: None)
    taken = []
    orig = r.acquire
    r.acquire = lambda arm, pre, **k: (taken.append((arm, tuple(np.round(r.io.q[arm], 3)))), orig(arm, pre))[1]
    assert C._run(r, r.io, box, ["left", "right"], {}) == 0
    assert [t[0] for t in taken] == ["left", "right"]
    assert np.allclose(taken[0][1], QL, atol=1e-3) and np.allclose(taken[1][1], QR, atol=1e-3)         # photographed AT the fixed poses
    assert np.allclose(r.io.q["left"], 0) and np.allclose(r.io.q["right"], 0)                               # and then both home
    assert r.io.boxes == ["cin_t_carton"]
    for arm in ("left", "right"):
        stamps = os.listdir(tmp_path / "root" / f"inspect_{arm}" / "d01")
        assert len(stamps) == 1
        d = tmp_path / "root" / f"inspect_{arm}" / "d01" / stamps[0]
        assert {"wrist_color.png", "wrist_depth.png", "wrist_depth.npy", "wrist_info.json", "scene_color.png", "scene_depth.png",
                "scene_depth.npy", "capture.json", "snapshot.json"} == set(os.listdir(d))
        cj = json.load(open(d / "capture.json"))
        assert cj["run_id"] == "d01" and cj["together"] is True and cj["snapshot_id"] == box.snapshot_id
        assert cj["goal_joints"]["joint1"] == pytest.approx((QL if arm == "left" else QR)[0])
    assert len(r.io.pair_calls) >= 4                                                                       # combined check ran for view + home steps


def test_combined_refusal_falls_back_to_one_arm_at_a_time(tmp_path, monkeypatch):
    r, box = fixed_run(tmp_path, execute=True, pair_ok=False)
    monkeypatch.setattr(C, "confirm_move", lambda *a, **k: None)
    moves = []
    r.run_move = lambda arm, label, q, confirm: (moves.append((arm, label)), r.io.q.__setitem__(arm, np.asarray(q, float).copy()), True)[2]
    assert C._run(r, r.io, box, ["left", "right"], {}) == 0
    assert moves == [("left", "fixed_view_left"), ("left", "home"), ("right", "fixed_view_right"), ("right", "home")]
    assert r.io.exec_log == {}                                                                             # no combined step was sent
    assert len(os.listdir(tmp_path / "root" / "inspect_left" / "d01")) == 1


def test_arm_not_home_refuses_execute_before_anything(tmp_path, monkeypatch):
    r, box = fixed_run(tmp_path, execute=True)
    monkeypatch.setattr(C, "confirm_move", lambda *a, **k: pytest.fail("must not be reached"))
    r.io.q["right"] = np.full(6, 0.3)
    with pytest.raises(SystemExit) as e:
        C._run(r, r.io, box, ["left", "right"], {})
    assert "right arm is not at home" in str(e.value) and r.io.exec_log == {}


def test_missing_scene_is_recorded_not_fatal(tmp_path, monkeypatch):
    r, box = fixed_run(tmp_path, execute=True, scene=False)
    monkeypatch.setattr(C, "confirm_move", lambda *a, **k: None)
    assert C._run(r, r.io, box, ["left", "right"], {}) == 0
    d = next((tmp_path / "root" / "inspect_left" / "d01").iterdir())
    assert "scene_color.png" not in os.listdir(d)
    assert json.load(open(d / "capture.json"))["images"]["scene_color"]["reason"] == "--no-scene"
