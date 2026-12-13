"""Round-4 tests of `scene.carton_hold: none | fixture | weld_bottom` (carton_model.carton_hold / fixture_xml / the weld connects in build_spec).
Run: python -m pytest -p no:anyio -p no:cacheprovider test/test_carton_hold.py"""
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
BOX = (0.009, -0.6135, 90.0)


def build(mode=None, extra=None):
    ov = {"carton.target_spacing": 0.06, **(extra or {})}
    if mode is not None:
        ov["scene.carton_hold"] = mode
    cfg = am.episode_cfg(BS, taped=False, crush=False, overrides=ov)
    pl = am.placement_for(cfg, BOX, (BS["length"], BS["width"], BS["height"]))
    spec = cm.build_spec(cfg, "flap", pl)
    m = spec.compile()
    return cfg, pl, m, mujoco.MjData(m)


def vertex_bodies(m):
    return [i for i in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("carton_")]


def push(mode, force, where, T):
    """Settle 0.4 s, then apply `force` (N, world, total) spread over the vertices of the lowest / highest 10 cm of the walls for T s; returns (centroid shift mm (3,), top-vertex rise mm)."""
    cfg, pl, m, d = build(mode)
    vb = vertex_bodies(m)
    for _ in range(int(0.4 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    x0 = np.array([d.xpos[i] for i in vb])
    zs = x0[:, 2]
    sel = [b for b, z in zip(vb, zs) if (z < zs.min() + 0.1 if where == "low" else z > zs.max() - 0.1)]
    for _ in range(int(T / m.opt.timestep)):
        d.xfrc_applied[:] = 0
        for b in sel:
            d.xfrc_applied[b, :3] = np.asarray(force, float) / len(sel)
        mujoco.mj_step(m, d)
    x1 = np.array([d.xpos[i] for i in vb])
    return (x1.mean(0) - x0.mean(0)) * 1e3, (x1[:, 2].max() - x0[:, 2].max()) * 1e3


def test_default_is_none_and_changes_nothing():
    cfg = cm.load_config()
    assert cfg["scene"]["carton_hold"] == "none"
    assert cm.carton_hold(cfg) == "none"
    cfg = am.episode_cfg(BS, taped=False, crush=False, overrides={"carton.target_spacing": 0.06})
    pl = am.placement_for(cfg, BOX, (BS["length"], BS["width"], BS["height"]))
    x_none = cm.build_xml(cfg, "flap", pl)
    c2 = am.episode_cfg(BS, taped=False, crush=False, overrides={"carton.target_spacing": 0.06})
    del c2["scene"]["carton_hold"]                       # key absent == none
    assert cm.build_xml(c2, "flap", pl) == x_none and "fixture" not in x_none
    m_none = cm.build_spec(cfg, "flap", pl).compile()
    m_missing = cm.build_spec(c2, "flap", pl).compile()
    assert m_none.neq == m_missing.neq and m_none.ngeom == m_missing.ngeom


def test_invalid_mode_raises():
    cfg = cm.load_config(overrides={"scene.carton_hold": "glue"})
    with pytest.raises(ValueError):
        cm.carton_hold(cfg)


def test_fixture_adds_four_rails_with_clearance_and_no_arm_collision():
    cfg0, _, m0, _ = build("none")
    cfg, pl, m, d = build("fixture")
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    rails = [g for g, n in enumerate(names) if n and n.startswith("fixture_")]
    assert len(rails) == 4 and m.ngeom == m0.ngeom + 4 and m.neq == m0.neq
    arm_c = 8                                           # the arm geoms are contype 8 / conaffinity 0
    for g in rails:
        assert m.geom_contype[g] == 8 and m.geom_conaffinity[g] == 0          # collides with the flexes (their conaffinity has bit 8), not with the arm (conaffinity 0)
        assert not (m.geom_contype[g] & 0) and not (arm_c & m.geom_conaffinity[g])
    mujoco.mj_forward(m, d)
    # rails stand on the table, `fixture_height` high, and the inner face is `fixture_clearance` outside the outer skin of the walls
    h = cfg["scene"]["hold"]["fixture_height"]
    R = np.array(pl["quat"])
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, R)
    Rm = Rm.reshape(3, 3)
    vb = vertex_bodies(m)
    X = (np.array([d.xpos[i] for i in vb]) - np.array(pl["pos"])) @ Rm            # wall vertices in the carton frame
    for g in rails:
        assert d.geom_xpos[g][2] - m.geom_size[g][2] == pytest.approx(cfg["scene"]["table_top_z"], abs=1e-9) and 2 * m.geom_size[g][2] == pytest.approx(h)
    yp = names.index("fixture_yp")
    inner = ((d.geom_xpos[yp] - np.array(pl["pos"])) @ Rm)[1] - m.geom_size[yp][1]
    assert inner - (X[:, 1].max() + cfg["carton"]["radius"]) == pytest.approx(cfg["scene"]["hold"]["fixture_clearance"], abs=2e-4)


def test_hold_blocks_sliding_none_slides():
    F, T = [0.0, -12.0, 0.0], 0.4            # 12 N (the friction limit of the 0.5 kg box is 2.5 N), 0.4 s, at the bottom of the walls
    s_none, _ = push("none", F, "low", T)
    s_fix, _ = push("fixture", F, "low", T)
    s_weld, _ = push("weld_bottom", F, "low", T)
    assert np.abs(s_none[:2]).max() > 100.0                      # slides tens of cm
    assert np.abs(s_fix[:2]).max() < 3.0                         # held by the rails (the box can only compress the 0.5 mm clearance + skin)
    assert np.abs(s_weld).max() < 0.5                            # pinned


def test_fixture_allows_lifting_weld_does_not():
    F, T = [0.0, 0.0, 10.0], 0.25                                # 10 N up > the 4.9 N weight
    _, r_fix = push("fixture", F, "low", T)
    s_w, r_weld = push("weld_bottom", F, "low", T)
    assert r_fix > 10.0                                          # the box lifts out of the rails
    assert abs(s_w[2]) < 0.5 and abs(r_weld) < 1.0               # the pinned bottom does not


def test_arm_scene_builds_in_every_mode_and_weld_count():
    for mode in ("none", "fixture", "weld_bottom"):
        sc = am.build_arm_scene(BOX, BS, crush=False, overrides={"carton.target_spacing": 0.06, "scene.carton_hold": mode})
        mujoco.mj_forward(sc.model, sc.data)
        assert sc.cfg["scene"]["carton_hold"] == mode
    cfg = am.episode_cfg(BS, overrides={"carton.target_spacing": 0.06})
    _, info = cm.carton_groups(cfg)
    ring = info["bottom_ring"]
    nx, ny, _ = info["dims"]
    assert len(ring) == len(set(ring)) and len(ring) >= 2 * (nx + ny)


def test_kin_diagnosis_smoke_and_lift_geometry(tmp_path):
    """kin_diagnosis on the 2.5 s mini episode: files written, the frame helpers consistent (lid top / free edge of LidFront at Body X = -gap/2), and the lift matters:
    at lift -0.2003 the fingertip is ~9 cm lower relative to the box than at -0.11 for the same joints (the relift note of the demo yaml)."""
    import kin_diagnosis as kd
    ep = os.path.join(HERE, "data", "mini_episode")
    s11, rows11, pr = kd.run(ep, kd.D_POSE, -0.11, str(tmp_path), "t11", overrides={"carton.target_spacing": 0.06})
    s20, rows20, _ = kd.run(ep, kd.D_POSE, -0.2003, str(tmp_path), "t20", overrides={"carton.target_spacing": 0.06})
    assert (tmp_path / "t11.csv").exists() and (tmp_path / "t11.json").exists()
    assert pr.fe_X * 1e3 == pytest.approx(-3.0, abs=0.5)                        # free edge of the far flap: half of the 6 mm flap gap
    assert pr.lid_top == pytest.approx(1.0316, abs=1e-3)
    dz = np.array([r["dz"] for r in rows11]) - np.array([r["dz"] for r in rows20])
    assert np.allclose(dz, 0.0903, atol=2e-3)                                   # lift -0.11 vs -0.2003 = 90.3 mm
    assert set(s11["pen_max_mm"]) == set(kd.GROUPS)
