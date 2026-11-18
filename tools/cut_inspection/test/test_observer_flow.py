"""observer.py park / home / plan through capture.Run with a stub IO (no ROS services): the safety pipeline is capture.py's, these tests
check that observer.py goes through it (gates, refusals before any motion, nothing sent when a check fails)."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rclpy")
import capture as C
import cin_geometry as g
import cin_io_stub as S
import observer as O
from conftest import LEFT_CALIB, SNAPSHOTS

GOAL = np.array([0.2, 0.4, -0.3, 0.3, 0.2, 0.3])


def raw_plan(q0, q1, n=40):
    s = np.linspace(0, 1, n)[:, None]
    p = q0 + (q1 - q0) * s
    z = np.zeros_like(p)
    return np.linspace(0, 20.0, n), p, z + 0.01, z + 0.001


class ObsIO(S.StubIO):
    def __init__(self):
        super().__init__()
        self.valid = True
        self.hit_samples = set()
        self.boxes = []
        self.removed = 0

    def foreign_cin_objects(self):
        return []

    def add_box(self, name, prim):
        self.boxes.append(name)

    def state_valid(self, arm, q6, base=None):
        return self.valid, ([] if self.valid else [("arm_left_link5", "cin_x_carton")])

    def state_valid_pair(self, ql, qr, base=None):
        i = int(round(float(qr[0]) * 20))
        if np.allclose(ql, 0) or i not in self.hit_samples:
            return True, []
        return False, [("arm_left_link4", "arm_right_link5")]

    def plan(self, arm, q0, qg, scale, acc_scale=0.0763, **kw):
        t, p, v, a = raw_plan(np.asarray(q0, float), np.asarray(qg, float))
        return t, p, v, a, None


def pose_file(tmp_path, q=GOAL):
    box = g.load_snapshot(SNAPSHOTS[0])
    views = g.flap_observer_views(box)
    meta = {"T_world_camera": np.eye(4).tolist(), "T_world_link6": np.eye(4).tolist(),
            "camera_info": {"K": g.DEFAULT_K.tolist(), "D": [0.0] * 5, "size_wh": [1280, 800]}}
    cand = {"tilt_deg": 40.0, "dist_m": 0.5, "roll_deg": 0.0, "flip": 1, "knife_free": True, "knife_overlap": 0.0, "zone": "knife_free"}
    doc = O.build_pose_doc(joints=q, meta=meta, view=views[7], cand=cand, box=box, snapshot_path=SNAPSHOTS[0], snapshot_sha="x",
                           mount=g.load_mount(LEFT_CALIB), clearance={}, images=[], session_id="s", rank=1, score=None)
    p = tmp_path / "observer_pose.json"
    C.atomic_json(str(p), doc)
    return str(p)


def samples_file(tmp_path, n=5):
    p = tmp_path / "real_infer_t.jsonl"
    rows = [{"q": [i * 0.05, 0, 0, 0, 0, 0]} for i in range(1, n + 1)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def make_run(tmp_path, execute=True, **kw):
    args = SimpleNamespace(cmd=kw.pop("cmd", "park"), execute=execute, real=False, scale=0.1, home_tol=0.05, check_hardware_state=False, allow_coordinator_stopped=False,
                           confirm_each=False, approve_all=False, box_padding=0.01, box_id="s", stage="observer", out=str(tmp_path),
                           pose=pose_file(tmp_path), right_samples=[samples_file(tmp_path)], max_right_samples=300, no_carton=False)
    for k, v in kw.items():
        setattr(args, k, v)
    run = C.Run(args)
    run.io = ObsIO()
    run.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    return run, args


def box_mount():
    return g.load_snapshot(SNAPSHOTS[0]), g.load_mount(LEFT_CALIB)


def test_park_moves_through_the_pipeline_and_leaves_the_arm_there(tmp_path, capsys):
    run, args = make_run(tmp_path)
    run.io.on_execute = lambda: run.io.q.__setitem__("left", GOAL.copy())
    assert O._run_park(run, run.io, args, *box_mount()) == 0
    assert run.io.executed == 1 and run.io.boxes == ["cin_test_carton"]
    assert np.allclose(run.io.q["left"], GOAL)
    assert run.io.order.count("wait_standstill") >= 1 and "current_all" in run.io.order        # the gates ran
    assert "parked" in capsys.readouterr().out
    assert run.moved_arms == {"left"}                                                          # no second (home) move: executed == 1


def test_park_refuses_when_the_saved_joints_hit_a_right_arm_sample(tmp_path):
    run, args = make_run(tmp_path)
    run.io.hit_samples = {3}
    with pytest.raises(SystemExit, match="REFUSED.*collide with 1 of"):
        O._run_park(run, run.io, args, *box_mount())
    assert run.io.executed == 0


def test_park_refuses_when_the_saved_joints_are_invalid_with_the_current_carton(tmp_path):
    run, args = make_run(tmp_path)
    run.io.valid = False
    with pytest.raises(SystemExit, match="REFUSED.*not collision-free"):
        O._run_park(run, run.io, args, *box_mount())
    assert run.io.executed == 0


def test_park_refuses_when_the_right_arm_is_not_home(tmp_path):
    run, args = make_run(tmp_path)
    run.io.q["right"] = np.array([0.3, 0, 0, 0, 0, 0.0])
    with pytest.raises(SystemExit, match="right arm is not at home"):
        O._run_park(run, run.io, args, *box_mount())
    assert run.io.executed == 0


def test_park_plan_only_does_not_send(tmp_path, capsys):
    run, args = make_run(tmp_path, execute=False)
    assert O._run_park(run, run.io, args, *box_mount()) == 0
    assert run.io.executed == 0 and "PLAN ONLY" in capsys.readouterr().out


def test_park_refuses_a_bad_pose_file_and_missing_samples(tmp_path):
    run, args = make_run(tmp_path)
    (tmp_path / "bad.json").write_text("{}")
    args.pose = str(tmp_path / "bad.json")
    with pytest.raises(SystemExit, match="REFUSED"):
        O._run_park(run, run.io, args, *box_mount())
    run, args = make_run(tmp_path)
    args.right_samples = [str(tmp_path / "nothing*.jsonl")]
    with pytest.raises(SystemExit, match="REFUSED.*no run-log file"):
        O._run_park(run, run.io, args, *box_mount())
    assert run.io.executed == 0


def test_real_flag_is_refused_on_mock_hardware(tmp_path):
    run, args = make_run(tmp_path, real=True)
    with pytest.raises(SystemExit, match="--real on mock"):
        O._run_park(run, run.io, args, *box_mount())
    assert run.io.executed == 0


def test_home_moves_the_left_arm_home_through_the_pipeline(tmp_path):
    run, args = make_run(tmp_path, cmd="home")
    run.io.q["left"] = GOAL.copy()
    run.io.on_execute = lambda: run.io.q.__setitem__("left", np.zeros(6))
    assert O._run_home(run, run.io, args, *box_mount()) == 0
    assert run.io.executed == 1 and np.allclose(run.io.q["left"], 0) and run.io.boxes == ["cin_test_carton"]


def test_home_without_carton_says_so_and_plan_only_never_sends(tmp_path, capsys):
    run, args = make_run(tmp_path, cmd="home", execute=False, no_carton=True)
    run.io.q["left"] = GOAL.copy()
    assert O._run_home(run, run.io, args, *box_mount()) == 0
    out = capsys.readouterr().out
    assert run.io.boxes == [] and "--no-carton" in out and "PLAN ONLY" in out and run.io.executed == 0


def test_home_is_refused_while_the_right_arm_is_away(tmp_path):
    run, args = make_run(tmp_path, cmd="home")
    run.io.q["left"] = GOAL.copy()
    run.io.q["right"] = np.array([0.5, 0, 0, 0, 0, 0.0])
    with pytest.raises(SystemExit, match="right arm is not at home"):
        O._run_home(run, run.io, args, *box_mount())
    assert run.io.executed == 0


# ----------------------------------------------------------------------------------------------------------- ranking walk
class RankIO:
    def __init__(self, ik):
        self.ik, self.calls = ik, []

    def compute_ik(self, arm, T6, seed):
        self.calls.append(np.array(seed))
        return self.ik(T6)

    def state_valid(self, arm, q):
        return True, []


class FakeRC:
    active = [0, 1]

    def __init__(self, reject=()):
        self.reject, self.n = set(reject), 0

    def check(self, q):
        self.n += 1
        return [{"index": 0, "src": "s0", "reason": "left/right arm contact x / y"}] if self.n in self.reject else []


class FakeRun:
    def __init__(self, fail_first=0):
        self.fail, self.n = fail_first, 0

    def plan_move(self, arm, q0, qg, label):
        self.n += 1
        if self.fail > 0:
            self.fail -= 1
            raise C.PlanError_("detour")
        return {"max_change_deg": 10.0, "duration_s": 5.0, "checked_samples": 3, "times": 0, "pos": 0, "vel": 0, "acc": 0, "jt": 0, "waypoints": 0}


def rows_for(n):
    box = g.load_snapshot(SNAPSHOTS[0])
    v = g.flap_observer_views(box)[7]
    rows = []
    for i in range(n):
        T = np.eye(4)
        T[0, 3] = i
        rows.append({"id": f"c{i}", "view": v.name, "v": v, "cand": SimpleNamespace(T_world_cam=T, roll_deg=0.0, dist_m=0.5),
                     "score": {"total": float(i), "eligible": True, "knife_overlap": 0.0}, "status": "pending", "reason": ""})
    return rows


def test_ranking_walk_statuses_clearance_and_plan_retry():
    mount = g.load_mount(LEFT_CALIB)
    n_ik = {"n": 0}

    def ik(T6):
        n_ik["n"] += 1
        return None if n_ik["n"] == 1 else np.full(6, 0.1 * (n_ik["n"]))
    io, run, rc = RankIO(ik), FakeRun(fail_first=2), FakeRC(reject={1})
    rows = rows_for(5)
    ranked = O.rank_candidates(run, io, rows, mount, rc, need=2, max_eval=10, q_ref=np.zeros(6))
    by = {r["id"]: r for r in rows}
    assert by["c0"]["status"] == "rejected" and "no IK" in by["c0"]["reason"]
    assert by["c1"]["status"] == "rejected" and "right-arm clearance" in by["c1"]["reason"]
    assert by["c2"]["status"] == "ok" and by["c2"]["rank"] == 1                       # plan failed twice, the third attempt passed
    assert by["c3"]["status"] == "ok" and by["c3"]["rank"] == 2
    assert by["c4"]["status"] == "not_evaluated" and [r["id"] for r in ranked] == ["c2", "c3"]
    assert run.n == 4
    assert np.allclose(io.calls[0], 0) and len(io.calls) >= 4                          # first seed = the current state


def test_ranking_walk_max_eval_and_knife_rejections():
    mount = g.load_mount(LEFT_CALIB)
    rows = rows_for(4)
    rows[0]["score"]["eligible"], rows[0]["score"]["knife_overlap"] = False, 0.05
    ranked = O.rank_candidates(FakeRun(), RankIO(lambda T6: None), rows, mount, FakeRC(), need=3, max_eval=2, q_ref=np.zeros(6))
    assert ranked == [] and rows[0]["status"] == "rejected" and "knife overlap" in rows[0]["reason"]
    assert [r["status"] for r in rows[1:]] == ["rejected", "rejected", "not_evaluated"] and "--max-eval 2" in rows[3]["reason"]


def test_park_adds_the_flap_swing_boxes_session_scoped_and_checks_against_them(tmp_path):
    run, args = make_run(tmp_path, flap_swing_margin=0.05)
    run.io.on_execute = lambda: run.io.q.__setitem__("left", GOAL.copy())
    O._run_park(run, run.io, args, *box_mount())
    assert run.io.boxes == ["cin_test_carton"] + [f"cin_test_flapswing_{e}" for e in ("back", "right", "front", "left")]
    assert run.flap_swing["margin_m"] == 0.05 and len(run.flap_swing["boxes"]) == 4
    run, args = make_run(tmp_path, flap_swing_margin=0.0)
    run.io.on_execute = lambda: run.io.q.__setitem__("left", GOAL.copy())
    O._run_park(run, run.io, args, *box_mount())
    assert run.io.boxes == ["cin_test_carton"] and run.flap_swing is None
