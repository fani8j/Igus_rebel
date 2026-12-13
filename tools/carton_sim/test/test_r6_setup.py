"""Round-6 tests: the newer real setup (LEHF20K2-48 tool, box 443 x 306 x 343, fitted cameras, boards, per-episode meta pose, round-history flap state).
Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_r6_setup.py"""
import json
import math
import os
import sys

import mujoco
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import arm_model as am  # noqa: E402
import cam_utils as cu  # noqa: E402
import replay_episode as rp  # noqa: E402

COARSE = {"carton.target_spacing": 0.06}
NOMINAL = dict(length=0.443, width=0.306, height=0.343)
OLD = dict(length=0.390, width=0.278, height=0.2966)


def r6_scene(extra=None, **kw):
    spec = rp.resolve_setup_spec("r6_lehf20_443")
    return am.build_arm_scene((0.0002, -0.5944, 87.08), NOMINAL, overrides={**spec["overrides"], **COARSE, **(extra or {})}, crush=False, **kw)


# ---------------------------------------------------------------- tool
def test_tool_json_and_fingertip():
    tj = am.load_tool_c("tool_c_lehf20_r6")
    assert {"holder_flange", "finger_0", "finger_1", "jaw1", "jaw2", "lehf20_body", "yahboom_camera", "yahboom_mount"} <= set(tj["parts"])
    assert not tj["optional"] and "paddle" not in tj["parts"]                       # the paddle was dropped
    t0 = tj["tip_mm"]["0"]
    assert t0["gap_mm"] == pytest.approx(-4.83, abs=0.01)                           # CAD closed: pads overlap by 4.83 mm (same as the LEHF10 v2)
    assert t0["x_tip_mm"] == pytest.approx(-115.15, abs=0.05)                       # finger end 15 mm beyond the planner's fingertip point (-100.2 mm)
    assert t0["tip_center_mm"][1:] == pytest.approx([0.8, 81.85], abs=0.05)
    assert max(abs(np.array(v)).max() for v in tj["v2_check"].values()) < 0.01       # finger v2 STL placement == asm20 finger meshes
    assert "tool_c_lehf20_r6" in am.TOOLC_GRIPPERS and am.TOOLC_VARIANTS["tool_c_lehf20_r6"]["stroke"] == 0.024


def test_tool_builds_closed_and_fingers_touch():
    sc = r6_scene()
    assert sc.gripper == "tool_c_lehf20_r6" and sc.jaw_mode() == "closed"
    assert len(sc.gripper_geoms) > 20 and len(sc.arm_geoms) > len(sc.gripper_geoms)
    assert sc.tcp_in_link6 == pytest.approx([-0.11515, 0.0008, 0.08185], abs=1e-4)
    assert am.jaw_grip_force_n(sc.ac, sc.gripper) == 20.0
    sc.set_arm_q(np.array([0.0, 0.3, 0.6, 0.0, 0.8, 0.0]))
    sc.set_jaws()
    mujoco.mj_forward(sc.model, sc.data)
    for _ in range(100):
        sc.data.ctrl[sc.act_arm] = sc.data.qpos[sc.qadr]
        mujoco.mj_step(sc.model, sc.data)
    assert abs(sc.jaw_gap_mm()) < 0.5                                                # closed prong: the pads touch


def test_finger_collision_is_close_to_the_cad_and_leaves_the_cradle_hole_open():
    """CoACD pieces (extract_tool_c_lehf20.py --coacd-only), not the 1.6x fat k-means hulls: volume ratio, piece counts, tip face, closed q, open round hole."""
    tj = am.load_tool_c("tool_c_lehf20_r6")
    adir = os.path.join(HERE, "..", "arm_assets")
    for n, mx in (("finger_0", 16), ("finger_1", 16), ("jaw1", 12), ("jaw2", 12)):
        p = tj["parts"][n]
        assert len(p["col"]) <= mx and p["pieces_volume_over_part_volume"] < 1.15, n
        v = np.vstack([np.array([[float(x) for x in l.split()[1:]] for l in open(os.path.join(adir, f)) if l.strip().startswith("vertex")]) if open(os.path.join(adir, f), "rb").read(5) == b"solid"
                       else _bin_stl_vertices(os.path.join(adir, f)) for f in p["col"]])
        assert np.abs(np.array([v.min(0), v.max(0)]) - np.array(p["bbox_m"])).max() < 0.5e-3, n        # tip face and outer faces stay at the CAD (clamped to the part bounds)
    sc = r6_scene()
    sc.set_arm_q(np.array([0.0, 0.3, 0.6, 0.0, 0.8, 0.0]))
    sc.set_jaws()
    mujoco.mj_forward(sc.model, sc.data)
    for _ in range(200):
        sc.data.ctrl[sc.act_arm] = sc.data.qpos[sc.qadr]
        mujoco.mj_step(sc.model, sc.data)
    m = sc.model
    q = [sc.data.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] * 1e3 for j in am.TOOLC_JAW_JOINTS]
    assert q == pytest.approx([2.415, 2.415], abs=0.02)                              # fingers still stop each other where the CAD fingers touch (q = 4.83 / 2 mm)
    assert abs(sc.jaw_gap_mm()) < 0.05
    # the visual (CAD) finger meshes at this q: gap ~0, no interpenetration > 0.5 mm
    tip = tj["tip_mm"]["0"]["gap_mm"] + 2 * np.mean(q)
    assert abs(tip) < 0.5
    # round cradle hole between the closed fingers: a ray along the finger axis (link6 +x) through the hole centre (y 0.8, z 81.85 mm) hits no finger geom
    p6, R6 = sc.link6_world()
    org, dirn = p6 + R6 @ np.array([-0.13, 0.0008, 0.0818]), R6 @ np.array([1.0, 0.0, 0.0])
    gid = np.zeros(1, np.int32)
    for dy in (-0.0008, 0.0, 0.0008):
        o = org + R6 @ np.array([0.0, dy, 0.0])
        d = mujoco.mj_ray(m, sc.data, o, dirn, np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, gid)
        assert d < 0 or "finger" not in m.geom(gid[0]).name and "jaw" not in m.geom(gid[0]).name


def _bin_stl_vertices(path):
    import struct
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].reshape(-1, 3).astype(float)


def test_older_tools_unchanged():
    assert am.TOOLC_VARIANTS["tool_c_lehf10"]["prefix"] == "t10_" and am.TOOLC_VARIANTS["tool_c_lehf20"]["prefix"] == "tc_"
    assert am.load_tool_c("tool_c_lehf10")["tip_mm"]["0"]["x_tip_mm"] == pytest.approx(-99.66, abs=0.01)


# ---------------------------------------------------------------- setup resolution
def test_setup_spec_r6_r5_legacy():
    s6 = rp.resolve_setup_spec("r6_lehf20_443")
    assert s6["box_pose"] is None and s6["box_size"] == NOMINAL and s6["start_open"] == "round_history" and s6["target_flap"] == "meta"
    assert s6["overrides"]["arm.gripper"] == "tool_c_lehf20_r6" and s6["overrides"]["arm.lift"] == -0.103 and s6["overrides"]["carton.flap_gap"] == 0.012
    assert "carton.flap_edge_lift" not in s6["overrides"]                            # decided in round 6: not needed
    assert rp.resolve_setup("r6_lehf20_443")[0] is None                              # 2-tuple API: meta pose = None
    s5 = rp.resolve_setup_spec("r5_lehf10")
    assert s5["box_pose"] == [0.009, -0.6135, 90.0] and s5["box_size"] is None and s5["start_open"] is None and s5["target_flap"] == "LidFront" and s5["wrist_camera"] is None
    sl = rp.resolve_setup_spec(None)
    assert sl["box_pose"] is None and sl["overrides"] == {} and sl["box_size"] is None


def test_carton_yaml_gripper_default_still_lehf10():
    import carton_model as cm
    c = cm.load_config()
    assert c["arm"]["gripper"] == "tool_c_lehf10" and c["arm"]["toolc20"]["jaw_mode"] == "closed" and not c["scene"].get("boards")


# ---------------------------------------------------------------- box size per setup
def test_box_size_per_setup(tmp_path):
    ep = os.path.join(HERE, "data", "mini_episode")
    kw = dict(crush=False, t_end=0.3, quiet=True, settle_s=0.1, final_hold_s=0.0, overrides=COARSE)
    s6 = rp.run_replay(ep, str(tmp_path / "a"), setup="r6_lehf20_443", **kw)
    assert s6["box_size"] == NOMINAL and s6["box_size_source"] == "setup" and s6["box_pose_source"] == "meta.json"
    assert s6["box_pose"] == s6["meta_box_pose"] and s6["gripper"] == "tool_c_lehf20_r6" and s6["arm_lift_m"] == pytest.approx(-0.103)
    assert s6["flap_target"] == json.load(open(os.path.join(ep, "meta.json")))["flap"] and s6["start_open_source"] == "round_history"
    # lid top: 1.078 = table 0.73 + 0.343 + 0.005
    assert s6["lid_top_world_z"] == pytest.approx(1.078)
    s5 = rp.run_replay(ep, str(tmp_path / "b"), setup="r5_lehf10", **kw)
    assert s5["box_size"]["height"] < 0.31 and s5["box_size_source"] == "meta.json" and s5["gripper"] == "tool_c_lehf10"


# ---------------------------------------------------------------- cameras
def test_wrist_camera_pose_is_a_proper_frame_at_the_lens():
    pos, right, down, fwd = cu.wrist_cam_link6(20.0, 22.0)
    R = np.stack([right, down, fwd], 1)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)
    # tilt 20, z0 = 22 (the lens tip): the lens tip of the CAD note (115, -50.67, -10.32) mm in F -> link6 x6 = y - 1.5, y6 = 115.3 - x, z6 = z + 131.5
    assert pos * 1e3 == pytest.approx([-50.67 - 1.5, 115.3 - 115.0, -10.32 + 131.5], abs=0.05)
    # tilt 0: lens axis along F -y = link6 -x; larger tilt pitches the axis down (F -z = link6 -z)
    assert cu.wrist_cam_link6(0.0, 0.0)[3] == pytest.approx([-1, 0, 0], abs=1e-9)
    assert cu.wrist_cam_link6(35.0, 0.0)[3][2] < cu.wrist_cam_link6(5.0, 0.0)[3][2] < 0


def test_camera_groups_by_recording_day_and_valid_transforms():
    spec = rp.resolve_setup_spec("r6_lehf20_443")
    a = rp.pick_camera(spec["head_camera"]["groups"], {"created_at": "2026-11-16T19:14:00"})
    b = rp.pick_camera(spec["head_camera"]["groups"], {"created_at": "2026-11-18T15:16:50"})
    assert a["name"] != b["name"]
    for g in (a, b):
        T = np.array(g["T_world_optical"])
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-3) and 60 < g["hfov_deg"] < 110 and 1.5 < T[2, 3] < 1.9
    w = rp.pick_camera(spec["wrist_camera"]["groups"], {"created_at": "2026-11-16T19:14:00"})
    w2 = rp.pick_camera(spec["wrist_camera"]["groups"], {"created_at": "2026-11-18T15:16:50"})
    assert w["name"].startswith("wrist_A") and w2["name"].startswith("wrist_B") and 5 <= w["tilt_deg"] <= 35 and 5 <= w2["tilt_deg"] <= 35
    assert rp.resolve_setup_spec("r5_lehf10")["head_camera"] is None                  # r5 / legacy keep the old renders


def test_wrist_and_head_views_render():
    os.environ.setdefault("MUJOCO_GL", "egl")
    sc = r6_scene()
    sc.set_arm_q(np.array([0.0, 0.3, 0.6, 0.0, 0.8, 0.0]))
    mujoco.mj_forward(sc.model, sc.data)
    spec = rp.resolve_setup_spec("r6_lehf20_443")
    hc, wc = rp.pick_camera(spec["head_camera"]["groups"], {"created_at": "2026-11-18"}), rp.pick_camera(spec["wrist_camera"]["groups"], {"created_at": "2026-11-18"})
    try:
        h = cu.head_view(sc.model, sc.data, T=np.array(hc["T_world_optical"]), W=640, H=480, hfov_deg=hc["hfov_deg"])
        p6, R6 = sc.link6_world()
        w = cu.wrist_view_tool(sc.model, sc.data, p6, R6, cu.wrist_cam_link6(wc["tilt_deg"], wc["z0_mm"], wc.get("roll_deg", 0.0)), 640, 480, wc["hfov_deg"])
    except Exception as e:      # no EGL on this machine
        pytest.skip(f"offscreen rendering unavailable: {e}")
    assert h.shape == (480, 640, 3) and w.shape == (480, 640, 3) and h.std() > 5 and w.std() > 5


# ---------------------------------------------------------------- boards, round-history flap state
def test_boards_are_static_geoms_colliding_with_the_arm_only():
    sc = r6_scene()
    m = sc.model
    ids = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("board")]
    assert len(ids) == 3
    for g in ids:
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 8 and m.geom_bodyid[g] == 0
        assert m.geom_pos[g][2] > 0.73 and m.geom_size[g][2] == pytest.approx(0.5)
    sc0 = r6_scene({"scene.boards": []})
    assert sc0.model.ngeom == m.ngeom - 3


def _fake_round(tmp_path, spec):
    for i, (flap, pose, extra) in enumerate(spec):
        d = tmp_path / f"real_{i:04d}"
        d.mkdir()
        json.dump({"flap": flap, "box_pose": pose, **extra}, open(d / "meta.json", "w"))
    return tmp_path


def test_physical_start_open_round_history(tmp_path):
    P1, P2 = [0.0, -0.59, 85.0], [0.01, -0.6, 86.0]
    root = _fake_round(tmp_path, [("LidBack", P1, {}), ("LidFront", P1, {}), ("LidLeft", P1, {}), ("LidRight", P1, {}), ("LidFront", P2, {})])
    f = lambda i: rp.physical_start_open(str(root / f"real_{i:04d}"))
    assert f(0) == {} and f(1) == {"LidBack": 180.0} and f(2) == {"LidBack": 180.0, "LidFront": 180.0}
    assert f(3) == {"LidBack": 180.0, "LidFront": 180.0, "LidLeft": 180.0}
    assert f(4) == {}                                                                 # new box pose = new round, box closed again


def test_physical_start_open_single_episode_rounds_assume_back_open(tmp_path):
    root = _fake_round(tmp_path, [("LidFront", [0.0, -0.59, 87.0], {"start_pose": "transition"})])
    assert rp.physical_start_open(str(root / "real_0000")) == {"LidBack": 180.0}
