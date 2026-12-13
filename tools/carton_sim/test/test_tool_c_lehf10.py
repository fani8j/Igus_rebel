"""Tests of the round-3 tool option `tool_c_lehf10` (tool C + SMC LEHF10K2-32 + finger v2). Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_tool_c_lehf10.py"""
import json
import os
import sys

import mujoco
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import arm_model as am  # noqa: E402

DATA = os.path.join(HERE, "data")
REF = json.load(open(os.path.join(DATA, "tool_c_lehf10_ref.json")))
COARSE = {"carton.target_spacing": 0.06, "arm.toolc10.jaw_mode": "hold_opening"}      # the round-3/4 tests are about the rigid-opening jaws (round-5 default is `closed`, see test_r5_closed_jaw.py)


def scene(gripper="tool_c_lehf10", overrides=None, box_pose=(0.0155, -0.6032, 89.83)):
    bs = dict(length=0.39, width=0.278, height=0.2966)
    return am.build_arm_scene(box_pose, bs, overrides={**COARSE, **(overrides or {})}, crush=False, gripper=gripper)


def F_to_link6(P):
    """CAD frame F (mm) -> link6 (m) in the two explicit steps of round 2: F -> igus_tool0 (x = -y + 1.5, y = x - 115.3, z = z + 78.8), then igus_tool0 = link6 + 52.7 mm
    along z and rotated pi about z. Written out here, NOT taken from arm_assets."""
    P = np.atleast_2d(np.asarray(P, float))
    t0 = np.c_[-P[:, 1] + 1.5, P[:, 0] - 115.3, P[:, 2] + 78.8]
    return (t0 @ np.diag([-1.0, -1.0, 1.0]).T + np.array([0.0, 0.0, 52.7])) * 1e-3


def finger_corners_F(jaw, s_mm):
    """8 corners of the finger v2 bbox (finger frame) -> SMC (brief mapping, jaw 1; jaw 2 = rotated 180 deg about (0, -13.5) vertical) -> F (g32_build mapping)."""
    lo, hi = REF["finger_v2_bbox_finger_frame_mm"]
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    xs, ys, zs = C[:, 1] - 16.185 - s_mm, C[:, 0] - 13.5, 25.51 - C[:, 2]
    if jaw == 2:
        xs, ys = -C[:, 1] + 16.185 + s_mm, -27.0 - ys
    return np.c_[xs + 114.5, -zs - 6.5, ys - 36.2]


def test_tool_c_lehf10_is_default_and_all_other_tools_build():
    assert am.episode_cfg(dict(length=0.39, width=0.278, height=0.2966))["arm"]["gripper"] == "tool_c_lehf10"
    assert "tool_c_lehf10" in am.GRIPPERS
    for g in ("tool_c_lehf10", "tool_c_lehf20", "xeg32", "lehf20"):
        sc = scene(g)
        assert sc.gripper == g
        mujoco.mj_forward(sc.model, sc.data)
    sc = scene()
    assert sc.model.nu == 8 and len(sc.jaw_j) == 2


def test_lehf10_joint_range_stroke_16mm_per_side_and_clamping():
    sc = scene()
    for j in sc.jaw_j:
        lo, hi = sc.model.jnt_range[j]
        assert lo == 0.0 and hi == pytest.approx(0.016)
    assert sc.jaw_hold() == pytest.approx(0.5e-3 * sc.ac["toolc10"]["opening_mm"]) and sc.ac["toolc10"]["opening_mm"] == 20
    for req, want in ((20.0, 20.0), (40.0, 32.0), (-3.0, 0.0)):
        c = am.episode_cfg(dict(length=0.39, width=0.278, height=0.2966), overrides={"arm.toolc10.opening_mm": req})
        assert am.toolc_opening_mm(c["arm"], "tool_c_lehf10") == want
    # the lehf20 variant keeps its own range (24 mm per side) and is not affected by toolc10
    s20 = scene("tool_c_lehf20")
    assert s20.model.jnt_range[s20.jaw_j[0]][1] == pytest.approx(0.024)


def test_lehf10_jaws_slide_and_gap():
    sc = scene()
    sc.set_arm_q(np.zeros(6))
    for opening in (0.0, 20.0, 32.0):
        sc.set_jaws(0.5e-3 * opening)
        mujoco.mj_forward(sc.model, sc.data)
        assert sc.jaw_gap_mm() == pytest.approx(opening - 4.83, abs=0.1)        # fingers v2 overlap 4.83 mm at the closed CAD pose (same finger as the lehf20 variant)
    sc.set_jaws(0.5e-3 * 20)
    for _ in range(150):
        mujoco.mj_step(sc.model, sc.data)
    for j in sc.jaw_j:
        assert sc.data.qpos[sc.model.jnt_qposadr[j]] == pytest.approx(0.01, abs=1e-4)
    g0 = sc.jaw_gap_mm()
    sc.data.ctrl[sc.act_jaw] = 0.0
    for _ in range(250):
        mujoco.mj_step(sc.model, sc.data)
    assert sc.jaw_gap_mm() < g0 - 10.0


def test_lehf10_fingertip_matches_mapped_cad_and_v5_and_lehf20():
    """Tip from the MuJoCo model through the arm FK (random pose) = the v2 finger bbox mapped finger -> SMC -> F -> link6 (< 0.5 mm) at three openings;
    the fingertip face is within 1.0 mm of the V5 fingers of the npz (-99.1 in F y), and 15.5 mm closer to the wrist than the round-2 LEHF20 tip."""
    sc = scene()
    m, d = sc.model, sc.data
    rng = np.random.default_rng(5)
    for opening in (0.0, 20.0, 32.0):
        q = rng.uniform(sc.jr[:, 0] * 0.7, sc.jr[:, 1] * 0.7)
        sc.set_arm_q(q)
        sc.set_jaws(0.5e-3 * opening)
        mujoco.mj_forward(m, d)
        p6, R6 = sc.link6_world()
        fingers = [(sc._geom_world_verts(g) - p6) @ R6 for g in sc._jaw_geoms()]
        V = np.vstack(fingers)
        xmin = V[:, 0].min()
        T = V[V[:, 0] < xmin + 1e-3]
        tip_model = np.array([xmin, 0.5 * (V[:, 1].min() + V[:, 1].max()), 0.5 * (T[:, 2].min() + T[:, 2].max())])
        C = [F_to_link6(finger_corners_F(j + 1, opening / 2)) for j in (0, 1)]
        Ca = np.vstack(C)
        tip_cad = np.array([Ca[:, 0].min(), 0.5 * (Ca[:, 1].min() + Ca[:, 1].max()), 0.5 * (Ca[:, 2].min() + Ca[:, 2].max())])
        assert np.linalg.norm(tip_model - tip_cad) < 0.5e-3, (opening, tip_model, tip_cad)
        for k in (0, 1):
            assert np.abs(fingers[k].min(0) - C[k].min(0)).max() < 0.5e-3 and np.abs(fingers[k].max(0) - C[k].max(0)).max() < 0.5e-3, (opening, k)
    tcp = sc.tcp_in_link6 * 1e3
    assert tcp == pytest.approx([-99.66, 0.80, 81.80], abs=0.05)
    v5_tip_F_y = REF["bbox_F_mm"]["finger_0"][0][1]                              # -99.1
    tip_v5_x6 = v5_tip_F_y - 1.5
    assert abs(tcp[0] - tip_v5_x6) < 1.0                                         # v2 is 0.94 mm shorter than the V5 finger of the npz
    r2 = np.array(REF["round2_lehf20_tip_link6_mm"])
    assert (tcp - r2) == pytest.approx([15.49, 0.0, -0.05], abs=0.05)
    assert np.linalg.norm(tcp - am.tool_c_tip_in_link6(0, "tool_c_lehf10") * 1e3) < 1e-6


def test_lehf10_static_parts_flange_and_frame_vs_round2():
    """Frame F of the npz = frame F of round 2 for the parts both assemblies share (knife, cover plate, Gemini bracket / cradle / 305: identical bbox in F), the flange face is at
    link6 z = 52.7 mm, the SMC body / jaws sit where the g32 mapping puts them (body: z_F -36.2 face, jaws at y_F -27..-37)."""
    bb = REF["bbox_F_mm"]
    for k in ("knife", "cover_plate", "gemini_305", "gemini_cradle", "gemini_bracket", "holder_knife"):
        assert np.allclose(bb[k], REF["round2_bbox_F_mm"][k], atol=0.06), k             # same frame F: bbox of the round-2 part == bbox in the npz
    assert bb["holder_flange"][0][2] == pytest.approx(-78.8)                       # flange mating face z_F = -78.8  <=>  link6 z = 52.7 mm
    assert F_to_link6([[0, 0, -78.8]])[0, 2] == pytest.approx(0.0527, abs=1e-9)
    sc = scene()
    m, d = sc.model, sc.data
    sc.set_arm_q(np.zeros(6))
    mujoco.mj_forward(m, d)
    p6, R6 = sc.link6_world()
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "arm_right_t10_holder_flange")
    a, n = m.mesh_vertadr[gid], m.mesh_vertnum[gid]
    geom = [g for g in range(m.ngeom) if m.geom_dataid[g] == gid and m.geom_contype[g] == 0][0]
    Vw = d.geom_xpos[geom] + np.array(m.mesh_vert[a:a + n]) @ d.geom_xmat[geom].reshape(3, 3).T
    assert ((Vw - p6) @ R6)[:, 2].min() == pytest.approx(0.0527, abs=1e-4)
    # SMC body bbox (F) of the npz -> link6 vs the model's body hull
    lo, hi = bb["smc_gripper_0"]
    C = F_to_link6([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_t10_lehf10_body_c0_col")
    mid = m.geom_dataid[gid]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    Vb = (d.geom_xpos[gid] + np.array(m.mesh_vert[a:a + n]) @ d.geom_xmat[gid].reshape(3, 3).T - p6) @ R6
    assert np.abs(Vb.min(0) - C.min(0)).max() < 1e-3 and np.abs(Vb.max(0) - C.max(0)).max() < 1e-3


def test_flap_paddle_is_optional_and_off_by_default():
    sc = scene()
    names = [mujoco.mj_id2name(sc.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(sc.model.ngeom)]
    assert not any("t10_paddle" in n for n in names)
    sp = scene(overrides={"arm.toolc10.paddle": True})
    names = [mujoco.mj_id2name(sp.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(sp.model.ngeom)]
    assert sum("t10_paddle" in n for n in names) == 3
    assert sp.model.nu == 8
    # the paddle tip stays 10 mm short of the finger tips (tool frame: finger tip face x6 = -99.66 mm, paddle tip x6 ~ -89.7 mm)
    tj = am.load_tool_c("tool_c_lehf10")
    assert tj["parts"]["paddle"]["bbox_m"][0][0] * 1e3 == pytest.approx(-99.66 + 10.0, abs=0.5)
