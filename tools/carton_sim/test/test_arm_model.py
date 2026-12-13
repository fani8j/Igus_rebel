"""Arm / scene tests (fast: coarse carton mesh). Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_arm_model.py"""
import json
import os
import sys

import mujoco
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import arm_model as am  # noqa: E402
import carton_model as cm  # noqa: E402
import replay_episode as rp  # noqa: E402

DATA = os.path.join(HERE, "data")
COARSE = {"carton.target_spacing": 0.06}
LID_OPEN = os.path.join(HERE, "..", "..", "lid_open_friend", "scripts", "lid_open")


def scene(box_pose=(0.0155, -0.6032, 89.83), size=(0.39, 0.278, 0.2966), overrides=None, **kw):
    """default tool = the XEG-32 of the dataset rig (the pre-iteration-8 tests were written for it); the new default tool_c_lehf20 has its own tests below"""
    bs = dict(length=size[0], width=size[1], height=size[2])
    kw.setdefault("gripper", "xeg32")
    return am.build_arm_scene(box_pose, bs, overrides={**COARSE, **(overrides or {})}, crush=False, **kw)


def rot_axis(ax, q):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def numpy_fk_link6(cfg, q):
    """Independent forward kinematics straight from rig_v3_right_arm.json (no MuJoCo): world <- link6 (4x4)."""
    rig = am.load_rig_arm()
    T = am.arm_base_pose(cfg, rig)
    tree = {b["name"]: b for b in rig["bodies"]}
    chain, n = [], "link6"
    while n is not None:
        chain.append(n)
        n = tree[n]["parent"]
    qi = 0
    for n in reversed(chain[:-1]):
        b = tree[n]
        Tl = np.eye(4)
        Tl[:3, :3] = am.quat_to_mat(b["quat"])
        Tl[:3, 3] = b["pos"]
        j = b["joint"]
        if j["type"] == "PhysicsRevoluteJoint":
            assert np.allclose(j["pos_in_child"], 0)
            Rj = np.eye(4)
            Rj[:3, :3] = rot_axis(j["axis"], q[qi])
            Tl = Tl @ Rj
            qi += 1
        T = T @ Tl
    return T


def test_fk_matches_dataset_keyframes():
    """link6 pose in the Body frame for 8 taught keyframes, computed by the dataset planner from the rig v3 model (its demo yaml), must be
    reproduced by the MuJoCo arm to < 1 mm / < 0.05 deg: checks the mount (calibration), lift, joint axes, signs and the Body frame."""
    from scipy.spatial.transform import Rotation as Rot
    ref = json.load(open(os.path.join(DATA, "fk_reference.json")))
    sc = scene(box_pose=ref["box_pose"])
    assert sc.cfg["arm"]["lift"] == pytest.approx(ref["lift_joint"])
    m, d = sc.model, sc.data
    for kf in ref["keyframes"]:
        d.qpos[sc.qadr] = kf["joints"]
        mujoco.mj_kinematics(m, d)
        p, R = sc.link6_world()
        pb, Rb = sc.world_to_body(p), sc.R_body.T @ R
        assert np.linalg.norm(pb - kf["link6_in_box"]["pos"]) < 1e-3, kf["name"]
        dr = (Rot.from_matrix(Rb) * Rot.from_quat(kf["link6_in_box"]["quat_xyzw"]).inv()).magnitude()
        assert np.degrees(dr) < 0.05, kf["name"]


def test_fk_tcp_matches_independent_numpy_chain():
    """MuJoCo FK of link6 and of the TCP (jaw-tip midpoint) vs a plain numpy product of the USD joint transforms, 12 random joint sets."""
    sc = scene()
    m, d = sc.model, sc.data
    rng = np.random.default_rng(0)
    for _ in range(12):
        q = rng.uniform(sc.jr[:, 0] * 0.8, sc.jr[:, 1] * 0.8)
        d.qpos[sc.qadr] = q
        mujoco.mj_kinematics(m, d)
        T = numpy_fk_link6(sc.cfg, q)
        p, R = sc.link6_world()
        assert np.linalg.norm(p - T[:3, 3]) < 1e-6
        tcp = sc.tcp_world()
        tcp_np = T[:3, 3] + T[:3, :3] @ sc.tcp_in_link6
        assert np.linalg.norm(tcp - tcp_np) < 1e-6
    # the TCP is where the jaw tips are: 101 mm from the link6 origin along -X, centred between the jaws (USD XEG-32 geometry)
    assert sc.tcp_in_link6[0] == pytest.approx(-0.1012, abs=1e-3) and abs(sc.tcp_in_link6[1]) < 1e-4


def test_joint_limits_and_mount_from_usd():
    sc = scene()
    deg = np.degrees(sc.jr)
    assert np.allclose(deg, [[-179, 179], [-80, 140], [-80, 140], [-179, 179], [-95, 95], [-179, 179]], atol=1e-3)
    T = am.arm_base_pose(sc.cfg)
    # USD rest pose of arm_right/base_link (dual_arm_rig_v3.usda, calibrated mount) + lift -0.2003 in z
    assert np.allclose(T[:3, 3], [-0.2265075, -0.1792134, 1.1109762 - 0.2003], atol=1e-6)
    jaw = sc.model.jnt_range[sc.jaw_j[0]]
    assert np.allclose(jaw, [-0.0116631, 0.00483688], atol=1e-6)


def test_jaw_held_at_dataset_opening():
    sc = scene()
    sc.set_arm_q(np.zeros(6))
    sc.set_jaws(sc.ac["gripper_hold"])
    mujoco.mj_forward(sc.model, sc.data)
    assert sc.jaw_gap_mm() == pytest.approx(32.7, abs=0.5)      # hold 4.8 mm = upper limit = fully open (jaw gap ~ 32.7 mm)
    for _ in range(100):
        mujoco.mj_step(sc.model, sc.data)
    for j in sc.jaw_j:
        assert sc.data.qpos[sc.model.jnt_qposadr[j]] == pytest.approx(sc.ac["gripper_hold"], abs=1e-4)


def test_box_size_override_and_placement():
    cfg = cm.load_config(overrides=COARSE)
    cm.apply_box_size(cfg, 0.3927, 0.2764, 0.2944)
    assert cfg["carton"]["size"] == [0.3927, 0.2764, 0.2944]
    with pytest.raises(ValueError):
        cm.apply_box_size(cfg, 4.0)
    sc = scene(box_pose=(-0.0656, -0.6422, 38.21), size=(0.3927, 0.2764, 0.2944), overrides={"scene.lid_top_z": None})   # legacy: wall height = meta height
    mujoco.mj_forward(sc.model, sc.data)
    V = sc.verts("carton")
    Vb = sc.world_to_body(V)
    # walls + bottom: extent in the Body frame = (width across X, length along Y, height) of the box, centred on the Body origin in x / y
    ext = Vb.max(0) - Vb.min(0)
    assert ext[1] == pytest.approx(0.3927, abs=1e-3) and ext[0] == pytest.approx(0.2764, abs=1e-3) and ext[2] == pytest.approx(0.2944, abs=1e-3)
    assert np.allclose(0.5 * (Vb.max(0) + Vb.min(0))[:2], 0.0, atol=1e-3)
    # Body origin at table top + height / 2 (the mesh sits radius + gap higher, see placement_for)
    assert sc.p_body[2] == pytest.approx(0.73 + 0.2944 / 2)
    assert Vb[:, 2].min() == pytest.approx(-0.2944 / 2 + 0.003 + 0.0005, abs=1e-3)


def test_flap_name_mapping():
    """lid_common flap names -> carton_sim flap groups: each flap's free edge lies on the side of the Body frame lid_common puts it on
    (LidFront -X, LidBack +X, LidRight +Y, LidLeft -Y), hinges along Body Y (long flaps) / X (short flaps), all closed at rest."""
    sc = scene(box_pose=(-0.0309, -0.6185, 35.46), size=(0.3946, 0.2756, 0.2947))
    mujoco.mj_forward(sc.model, sc.data)
    assert am.FLAP_GROUP == {"LidFront": ("fmaj", "+"), "LidBack": ("fmaj", "-"), "LidRight": ("fmin", "+"), "LidLeft": ("fmin", "-")}
    angles = sc.flap_angles()
    for lid, (free, roots) in sc.flap_sets.items():
        grp = am.FLAP_GROUP[lid][0]
        V = sc.world_to_body(sc.verts(grp))
        a = int(sc.model.flex_vertadr[sc.flex[grp]])
        free_c, root_c = V[free - a].mean(0), V[roots - a].mean(0)
        out = np.array(am.FLAP_OUT_BODY[lid])
        assert root_c @ out > 0.5 * (sc.box_size["width"] if lid in ("LidFront", "LidBack") else sc.box_size["length"]) - 0.02, lid   # hinge on the outer side
        assert free_c @ out < root_c @ out, lid                                  # closed: free edge towards the box centre
        hinge_dir = np.cross(out, [0, 0, 1.0])
        assert np.ptp(V[roots - a] @ hinge_dir) > 0.25, lid                      # the root row runs along the hinge axis
        assert abs(angles[lid]) < 2.0, lid
    # synthetic flaps: free edge at 0 / 90 / 180 deg from the hinge in the outward direction convention
    for lid, out in am.FLAP_OUT_BODY.items():
        out = np.array(out)
        assert am.opening_angle_deg(-0.1 * out, lid) == pytest.approx(0.0)
        assert am.opening_angle_deg([0, 0, 0.1], lid) == pytest.approx(90.0)
        assert am.opening_angle_deg(0.1 * out, lid) == pytest.approx(180.0)
        assert am.opening_angle_deg([0, 0, -0.1], lid) == pytest.approx(270.0)


def test_flap_mapping_agrees_with_lid_common():
    """When the dataset tooling is next to this folder, compare with lid_common.FLAPS / scene_config (hinge sides and rotation signs)."""
    if not os.path.isdir(LID_OPEN):
        pytest.skip("tools/lid_open_friend not present")
    sys.path.insert(0, LID_OPEN)
    try:
        import lid_common as lc
    except Exception as e:  # pragma: no cover
        pytest.skip(f"lid_common not importable: {e}")
    for lid in am.FLAP_GROUP:
        hinge = lc.FLAPS[lid]["hinge"]                        # Body frame, outer edge of the box top
        out = np.array(am.FLAP_OUT_BODY[lid])
        assert np.sign(hinge @ out) > 0 or abs(hinge @ out) < 1e-9
        axis = lc.AXIS_VEC[lc.FLAPS[lid]["axis"]]
        assert abs(axis @ out) < 1e-9                         # hinge axis is perpendicular to the outward direction
        # opening rotation sign: a flap of lid_common opened by +deg about axis*sign must move the free edge up and outward
        R = lc.R.from_rotvec(axis * lc.FLAPS[lid]["sign"] * np.radians(90.0)).as_matrix()
        free_dir = -out                                       # closed: from the hinge towards the box centre
        assert (R @ free_dir)[2] > 0.99
        for deg in (0, 30, 90, 150, 200):                     # lid_common's own flap pose at `deg` -> the angle our formula reads back
            T = lc.part_T_body(lid, deg)
            mid = T[:3, 3] - T[:3, :3] @ [0, 0, lc.BOX_SIZE["lid"] / 2]     # centre of the flap's mid-plane (the hinge is on the lid's lower face)
            assert am.opening_angle_deg(mid - lc.FLAPS[lid]["hinge"], lid) == pytest.approx(deg, abs=1e-6)
    assert lc.FLAP == "LidFront"
    # dataset box frame: the carton frame is Body rotated by 90 deg about z (long side -> Body Y, carton +y -> Body -X)
    R = am.rz(am.BODY_FROM_CARTON_YAW_DEG)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0]) and np.allclose(R @ [0, 1, 0], [-1, 0, 0])


def test_replay_smoke_2s():
    """~2 s of the first recorded episode on a coarse mesh: arm tracks the joints, nothing explodes, logs and summary are written."""
    import tempfile
    with tempfile.TemporaryDirectory() as out:
        s = rp.run_replay(os.path.join(DATA, "mini_episode"), out, crush=False, t_end=2.0, overrides=COARSE, settle_s=0.4, quiet=True)
        assert os.path.exists(os.path.join(out, "replay.csv")) and os.path.exists(os.path.join(out, "summary.json"))
    assert not s["nan"] and s["n_log_rows"] >= 25
    assert s["tracking_err_rad_max"] < 1e-3                       # ~1 mrad when moving freely at 0.1 rad/s
    assert abs(s["final_front_deg"]) < 5.0                        # the arm is still far from the flap
    assert s["peak_contact_force_arm_max_N"] == 0.0 and not s["tunnelled"]
    assert s["torque_limit_peak_fraction"] < 0.5


def test_lehf20_switch_places_tool_tip_at_config_tcp():
    sc = scene(gripper="lehf20")
    mujoco.mj_forward(sc.model, sc.data)
    assert sc.gripper == "lehf20" and sc.model.nu == 6 and not sc.jaw_j
    sc.set_arm_q(np.zeros(6))
    mujoco.mj_kinematics(sc.model, sc.data)
    p6, R6 = sc.link6_world()
    V = np.vstack([(sc._geom_world_verts(g) - p6) @ R6 for g in sc._jaw_geoms()])
    tip = np.array(sc.ac["lehf20"]["tip_in_link6"])
    assert V[:, 2].max() == pytest.approx(tip[2], abs=2e-3)      # fingers end at the TCP along the approach axis (+Z)
    assert abs(0.5 * (V[:, 0].min() + V[:, 0].max()) - tip[0]) < 2e-3


def test_start_open_flap_stays_open():
    sc = am.build_arm_scene((0.0, -0.6, 90.0), dict(length=0.39, width=0.278, height=0.2966), overrides=COARSE, crush=False,
                            start_open={"LidBack": 180.0})
    sc.settle(0.6)
    a = sc.flap_angles()
    assert a["LidBack"] == pytest.approx(180.0, abs=5.0) and abs(a["LidFront"]) < 3.0
    assert np.isfinite(sc.data.qpos).all()


# ------------------------------------------------------------------------------------------------ iteration 8: tool C and the lid height
def cad_to_link6(P_F_mm):
    """F (mm, tool C STEP frame) -> link6 (m), done in two explicit steps exactly as the bundle states it: F -> igus_tool0 (refs/mirror_holder_v1_common.py:
    x = -y + 1.5, y = x - 115.3, z = z + 78.8), then igus_tool0 = link6 translated +52.7 mm along z and rotated pi about z (refs/knife_c_tool.macro.xacro)."""
    P = np.atleast_2d(np.asarray(P_F_mm, float))
    t0 = np.stack([-P[:, 1] + 1.5, P[:, 0] - 115.3, P[:, 2] + 78.8], 1)
    Rpi = np.diag([-1.0, -1.0, 1.0])
    return (t0 @ Rpi.T + np.array([0.0, 0.0, 52.7])) * 1e-3


def test_tool_c_fingertip_and_flange_match_mapped_cad():
    """The fingertip in link6 (from the MuJoCo model, through the arm FK, at a random arm pose) must equal the CAD fingertip point mapped F -> igus_tool0 -> link6
    to < 0.5 mm, at the jaw opening that was set; the holder's flange face is at link6 z = 52.7 mm (igus_tool0 z = 0); sliding the jaws by q moves each finger by q."""
    bb = json.load(open(os.path.join(DATA, "tool_c_cad_bbox.json")))["bbox_mm"]
    sc = scene(gripper="tool_c_lehf20")
    assert sc.gripper == "tool_c_lehf20" and len(sc.jaw_j) == 2 and sc.model.nu == 8
    m, d = sc.model, sc.data
    rng = np.random.default_rng(3)
    for opening in (0.0, 24.0, 48.0):
        q = rng.uniform(sc.jr[:, 0] * 0.7, sc.jr[:, 1] * 0.7)
        sc.set_arm_q(q)
        sc.set_jaws(0.5e-3 * opening)
        mujoco.mj_forward(m, d)
        p6, R6 = sc.link6_world()
        fingers = [(sc._geom_world_verts(g) - p6) @ R6 for g in sc._jaw_geoms()]
        V = np.vstack(fingers)
        xmin = V[:, 0].min()
        tip_model = np.array([xmin, 0.5 * (V[:, 1].min() + V[:, 1].max()), V[V[:, 0] < xmin + 1e-3][:, 2].mean() * 0 + 0.5 * (V[V[:, 0] < xmin + 1e-3][:, 2].min() + V[V[:, 0] < xmin + 1e-3][:, 2].max())])
        b0, b1 = bb[f"finger_0_open{int(opening)}"], bb[f"finger_1_open{int(opening)}"]
        tip_cad_F = [0.5 * (b0[1][0] + b1[0][0]), b0[0][1], 0.5 * (b0[0][2] + b0[1][2])]   # mid-gap x, tip face y, mid height of the tip face
        tip_cad = cad_to_link6(tip_cad_F)[0]
        assert np.linalg.norm(tip_model - tip_cad) < 0.5e-3, (opening, tip_model, tip_cad)
        # every finger's own bbox in link6 vs the CAD bbox (corners mapped): within 0.5 mm (the collision pieces are clamped to the part's bbox)
        for k, b in enumerate((b0, b1)):
            lo, hi = np.array(b[0]), np.array(b[1])
            C = cad_to_link6([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            assert np.abs(fingers[k].min(0) - C.min(0)).max() < 0.5e-3 and np.abs(fingers[k].max(0) - C.max(0)).max() < 0.5e-3, (opening, k)
        assert sc.jaw_gap_mm() == pytest.approx(opening - 4.83, abs=0.1)
    assert np.linalg.norm(sc.tcp_in_link6 - cad_to_link6([[114.5, -113.65, -49.65]])[0]) < 0.5e-3
    # the holder's flange face: igus_tool0 z = 0  <=>  link6 z = 52.7 mm; check with the CAD bbox and with the model's visual mesh
    lo, hi = np.array(bb["holder_flange_fix_fable_c2"][0]), np.array(bb["holder_flange_fix_fable_c2"][1])
    zs = cad_to_link6([[lo[0], lo[1], z] for z in (lo[2], hi[2])])[:, 2]
    assert zs.min() == pytest.approx(0.0527, abs=1e-6)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "arm_right_tc_holder_flange")
    a, n = m.mesh_vertadr[gid], m.mesh_vertnum[gid]
    # (mesh vertices are stored recentred on the mesh's own frame: use the geom that references it)
    geom = [g for g in range(m.ngeom) if m.geom_dataid[g] == gid and m.geom_contype[g] == 0][0]
    Vw = d.geom_xpos[geom] + np.array(m.mesh_vert[a:a + n]) @ d.geom_xmat[geom].reshape(3, 3).T
    zmin6 = ((Vw - p6) @ R6)[:, 2].min()
    assert zmin6 == pytest.approx(0.0527, abs=1e-4)


def test_tool_c_jaws_slide_and_hold_position():
    sc = scene(gripper="tool_c_lehf20")
    sc.set_arm_q(np.zeros(6))
    sc.set_jaws(sc.jaw_hold())
    assert sc.jaw_hold() == pytest.approx(0.5e-3 * sc.ac["toolc"]["opening_mm"])
    mujoco.mj_forward(sc.model, sc.data)
    g0 = sc.jaw_gap_mm()
    for _ in range(150):
        mujoco.mj_step(sc.model, sc.data)
    for j in sc.jaw_j:
        assert sc.data.qpos[sc.model.jnt_qposadr[j]] == pytest.approx(sc.jaw_hold(), abs=1e-4)
    assert sc.jaw_gap_mm() == pytest.approx(g0, abs=0.2)
    # the jaws can be driven: command 0 -> the gap closes to the CAD closed value (-4.83 = the finger bodies' offset overlap)
    sc.data.ctrl[sc.act_jaw] = 0.0
    for _ in range(250):
        mujoco.mj_step(sc.model, sc.data)
    assert sc.jaw_gap_mm() < g0 - 15.0


def test_tool_c_lehf10_is_default_and_other_tools_still_build():
    assert am.episode_cfg(dict(length=0.39, width=0.278, height=0.2966))["arm"]["gripper"] == "tool_c_lehf10"      # default since round 3 (the episodes' tool)
    for g in ("xeg32", "lehf20", "tool_c_lehf20"):
        sc = scene(gripper=g)
        assert sc.gripper == g
        mujoco.mj_forward(sc.model, sc.data)


def test_closed_lid_top_matches_real_box():
    """Closed, settled carton on the table: the top surface of the major flaps is within 2 mm of the real touched top (1.0316 m), the minor flaps lie
    one board below, the flaps are flat and stacked (no interpenetration), the wall top is 2 boards + clearances under the lid top."""
    sc = scene(box_pose=(-0.0656, -0.6422, 38.21), size=(0.3927, 0.2764, 0.2944), overrides={"carton.target_spacing": 0.05})
    sc.set_arm_q(np.array([-0.081, 0.395, 1.12, 0.207, -0.926, 0.302]))
    sc.settle(1.5)
    r = sc.cfg["carton"]["flap_thickness"] / 2
    top_major = sc.verts("fmaj")[:, 2].max() + r
    top_minor = sc.verts("fmin")[:, 2].max() + r
    wall_top = sc.verts("carton")[:, 2].max() + sc.cfg["carton"]["radius"]
    assert abs(top_major - 1.0316) < 2e-3, top_major
    assert abs(top_minor - (1.0316 - 2 * r)) < 2.5e-3, top_minor
    assert wall_top == pytest.approx(1.0316 - 4 * r, abs=1.5e-3)                           # wall top (outer skin) = lid top - two 6 mm boards (sim: 13.1 mm incl. clearances)
    assert max(abs(v) for v in sc.flap_angles().values()) < 2.0
    # bottom skin on the table (z = 0.73), nominal gap 0.5 mm
    assert sc.verts("carton")[:, 2].min() - sc.cfg["carton"]["radius"] == pytest.approx(0.73, abs=1.5e-3)
    # flap stack: mid-surface gap between a major and the minor flap beneath = about one board thickness
    c = sc.cfg["carton"]
    assert 0.9 * c["flap_thickness"] < (top_major - r) - (top_minor - r) < 1.5 * c["flap_thickness"]


def test_base_calibration_offset_from_the_two_calibration_files():
    """post-v3 right-base calibration: +15 mm y / +3 mm z in the left-base frame (10-20: +10 y +3 z, 10-22: +5 y) = (+15 mm x, 0, +3 mm z) in the rig world."""
    off = am.calib_base_offset_world()
    assert np.allclose(off, [0.015, 0.0, 0.003], atol=1e-9)
    cfg = am.episode_cfg(dict(length=0.39, width=0.278, height=0.2966), overrides={"arm.base_offset_world": list(off)})
    T0 = am.arm_base_pose(am.episode_cfg(dict(length=0.39, width=0.278, height=0.2966)))
    T1 = am.arm_base_pose(cfg)
    assert np.allclose(T1[:3, 3] - T0[:3, 3], off) and np.allclose(T1[:3, :3], T0[:3, :3])
