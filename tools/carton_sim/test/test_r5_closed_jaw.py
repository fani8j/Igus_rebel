"""Round-5 tests: closed gripper (`arm.toolc10.jaw_mode`), prong geometry, forearm ghosts (`arm.collision: forearm_ghost`), warped flap edge (`carton.flap_edge_lift`), replay summary keys.
Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_r5_closed_jaw.py"""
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

BS = dict(length=0.39, width=0.278, height=0.2966)
COARSE = {"carton.target_spacing": 0.06}
Q0 = np.array([0.0, 0.3, 0.6, 0.0, 0.8, 0.0])


def scene(overrides=None, **kw):
    return am.build_arm_scene((0.009, -0.6135, 90.0), BS, overrides={**COARSE, "arm.lift": -0.11, **(overrides or {})}, crush=False, **kw)


def settle(sc, T=1.0, q=Q0):
    sc.set_arm_q(q)
    sc.set_jaws()
    mujoco.mj_forward(sc.model, sc.data)
    for _ in range(int(T / sc.dt)):
        sc.data.ctrl[sc.act_arm] = q
        mujoco.mj_step(sc.model, sc.data)


def finger_force(sc):
    m, d = sc.model, sc.data
    f0, f1 = (set(g) for g in sc._jaw_geoms())
    cf, tot, n = np.zeros(6), 0.0, 0
    for i in range(d.ncon):
        a, b = int(d.contact[i].geom[0]), int(d.contact[i].geom[1])
        if (a in f0 and b in f1) or (a in f1 and b in f0):
            mujoco.mj_contactForce(m, d, i, cf)
            tot += cf[0]
            n += 1
    return tot, n


def test_default_is_closed_and_hold_opening_is_unchanged():
    c = am.episode_cfg(BS)["arm"]
    assert c["toolc10"]["jaw_mode"] == "closed" and c["toolc10"]["grip_force_n"] == 10.0
    assert am.jaw_mode(c, "tool_c_lehf10") == "closed"
    assert am.jaw_mode(c, "xeg32") == "hold_opening" and am.jaw_mode(c, "tool_c_lehf20") == "hold_opening"
    sc = scene({"arm.toolc10.jaw_mode": "hold_opening"})
    assert sc.jaw_mode() == "hold_opening" and sc.jaw_hold() == pytest.approx(0.01) and sc.jaw_ctrl() == pytest.approx(0.01)
    # hold_opening: fingers do not collide with each other (as in rounds 1-4): contype 8 / conaffinity 0 for every finger piece
    m = sc.model
    for gl in sc._jaw_geoms():
        for g in gl:
            assert m.geom_contype[g] == 8 and m.geom_conaffinity[g] == 0
    assert len(m.eq_type) == len([t for t in m.eq_type if t != mujoco.mjtEq.mjEQ_JOINT])            # no jaw coupling in hold_opening
    with pytest.raises(AssertionError):
        am.jaw_mode({"toolc10": {"jaw_mode": "bogus"}}, "tool_c_lehf10")


def test_closed_jaws_press_together_with_the_grip_force_and_gap_zero():
    sc = scene()
    assert sc.jaw_mode() == "closed" and sc.jaw_ctrl() == 0.0 and sc.jaw_hold() == pytest.approx(0.0024145, abs=2e-6)
    settle(sc, 1.0)
    assert abs(sc.jaw_gap_mm()) < 0.05                                                    # pads in contact, no overlap, no gap
    F, n = finger_force(sc)
    assert n > 0 and F == pytest.approx(10.0, rel=0.05)                                    # = the force limit of each jaw drive
    for a in sc.act_jaw:
        assert sc.data.actuator_force[a] == pytest.approx(-10.0, abs=0.1)                  # saturated at -grip_force (closing)
    for j in sc.jaw_j:
        assert sc.data.qpos[sc.model.jnt_qposadr[j]] == pytest.approx(0.0024145, abs=3e-5)


@pytest.mark.parametrize("force", [4.0, 14.0])
def test_grip_force_is_configurable(force):
    sc = scene({"arm.toolc10.grip_force_n": force})
    settle(sc, 0.8)
    F, _ = finger_force(sc)
    assert F == pytest.approx(force, rel=0.06)


def test_closed_prong_stays_closed_under_a_side_load():
    sc = scene()
    settle(sc, 0.8)
    m, d = sc.model, sc.data
    p6, R6 = sc.link6_world()
    bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_right_toolc_jaw{k}") for k in (1, 2)]
    worst = 0.0
    for sign in (1.0, -1.0):
        for T in range(200):                                                                # 0.8 s, 30 N across the jaws (along link6 y) on the prong
            d.xfrc_applied[bid[0], :3] = R6[:, 1] * sign * 15.0
            d.xfrc_applied[bid[1], :3] = R6[:, 1] * sign * 15.0
            d.ctrl[sc.act_arm] = Q0
            mujoco.mj_step(m, d)
            worst = max(worst, abs(sc.jaw_gap_mm()))
        d.xfrc_applied[:] = 0
    assert worst < 0.1 and finger_force(sc)[0] > 5.0                                       # gap stays ~0 and the pads still press


def test_prong_geometry_closed_vs_open():
    sc = scene()
    settle(sc, 0.6)
    g = am.prong_geometry(sc)
    s1 = [s for s in g["sections"] if s["depth_mm"] == 1.0][0]
    s15 = [s for s in g["sections"] if s["depth_mm"] == 15.0][0]
    assert abs(g["gap_mm"]) < 0.05 and g["tip_x6_mm"] == pytest.approx(-99.66, abs=0.01)
    assert s1["width_y_mm"] == pytest.approx(27.8, abs=0.6) and s1["thickness_z_mm"] == pytest.approx(37.0, abs=0.2)     # two pads side by side, 1 mm behind the tip face
    assert s15["width_y_mm"] > s1["width_y_mm"] + 20                                      # the fingers widen to ~62 mm
    sc.set_jaws(0.5e-3 * 20)
    mujoco.mj_forward(sc.model, sc.data)
    g2 = am.prong_geometry(sc)
    assert g2["gap_mm"] == pytest.approx(15.17, abs=0.1)
    assert [s for s in g2["sections"] if s["depth_mm"] == 1.0][0]["width_y_mm"] == pytest.approx(43.0, abs=0.6)


def test_forearm_ghost_removes_only_link4_link5_motor5_collision():
    full, gh = scene(), scene({"arm.collision": "forearm_ghost"})
    names = lambda sc: {mujoco.mj_id2name(sc.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(sc.model.ngeom) if sc.model.geom_contype[g] != 0}
    a, b = names(full), names(gh)
    removed = {n.replace("arm_right_", "") for n in a - b}
    assert removed == {"link4_col0", "link5_col0", "motor5_col0"} and not (b - a)
    assert any(n.startswith("arm_right_link6_col") for n in b) and any("finger" in n for n in b)


def test_flap_edge_lift_warps_only_the_chosen_free_edge():
    cfg = cm.load_config(overrides={"carton.flap_edge_lift": {"fmaj+": 0.003}, "carton.flap_gap": 0.012})
    M, info = cm.panel_mesh(cfg)
    base_cfg = cm.load_config(overrides={"carton.flap_gap": 0.012})
    M0, _ = cm.panel_mesh(base_cfg)
    P, P0 = np.array(M["fmaj"].pts), np.array(M0["fmaj"].pts)
    d = P - P0
    fe, fe_m = info["flap_free_edge"], info["flap_free_edge_m"]
    roots = info["roots"]["fmaj"]
    assert np.allclose(d[fe, 2], 0.003) and np.allclose(d[fe_m, 2], 0.0) and np.allclose(d[roots, 2], 0.0)       # LidFront (fmaj+) edge +3 mm, the other flap and the roots unchanged
    assert np.allclose(d[:, :2], 0.0)
    assert d[:, 2].max() == pytest.approx(0.003) and d[:, 2].min() == 0.0
    M1, _ = cm.panel_mesh(cm.load_config(overrides={"carton.flap_gap": 0.012, "carton.flap_edge_lift": {}}))
    assert np.allclose(np.array(M1["fmaj"].pts), P0)                                       # {} = flat flaps = old geometry


def test_seam_clear_gap_is_flap_gap_minus_two_radii():
    for gap in (0.006, 0.012):
        cfg = cm.load_config(overrides={"carton.flap_gap": gap})
        M, info = cm.panel_mesh(cfg)
        P = np.array(M["fmaj"].pts)
        mid = np.abs(P[info["flap_free_edge"][0], 1] - P[info["flap_free_edge_m"][0], 1])
        assert mid == pytest.approx(gap, abs=1e-9)
        assert mid - 2 * cfg["carton"]["radius"] == pytest.approx(gap - 0.006, abs=1e-9)   # the collision skins (radius 3 mm each) touch at gap = 6 mm


def test_replay_summary_has_the_round5_fields(tmp_path):
    import replay_episode as rp
    ep = os.path.join(HERE, "data", "mini_episode")
    if not os.path.isdir(ep):
        pytest.skip("no test episode slice")
    s = rp.run_replay(ep, str(tmp_path), crush=False, overrides={**COARSE, "arm.lift": -0.11}, box_pose=(0.009, -0.6135, 90.0), t_end=1.0, quiet=True, settle_s=0.3, final_hold_s=0.0)
    assert s["jaw_mode"] == "closed" and s["grip_force_n"] == 10.0
    lo, hi = s["jaw_gap_mm_range_during_run"]
    assert abs(lo) < 0.1 and abs(hi) < 0.1
    assert s["finger_clamp_force_N_range"][0] == pytest.approx(10.0, rel=0.1)
    assert s["prong_geometry"]["sections"] and "prong_under_front" in s and "peak_prong_force_N" in s and (tmp_path / "contacts.jsonl").exists()
