"""Fast tests (a few seconds of CPU each). Run: python -m pytest -p no:anyio -p no:cacheprovider"""
import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import carton_model as cm  # noqa: E402
import push_test as pt  # noqa: E402

QUICK = {"carton.target_spacing": 0.05, "push.speed": 0.05, "push.indentation": 0.008, "push.hold": 0.1,
         "push.settle_initial": 1.0, "push.settle_final": 0.5}
MODELS = ["shell", "panels"]


def cfg_for(model, **extra):
    return cm.load_config(overrides=dict(QUICK, model=model, **extra))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("scenario", ["side", "top", "weight", "flap"])
def test_model_compiles_from_yaml(model, scenario):
    cfg = cm.load_config(overrides={"model": model})
    mdl, _ = cm.load_model(cfg, scenario)
    crush = model == "panels" and cfg["crush"]["enabled"]
    # panels: walls+bottom, major flaps, minor flaps (+ the coincident plastic wall layer of the crush mechanism)
    assert mdl.nflex == ((4 if crush else 3) if model == "panels" else 1)
    assert all(mdl.flex_dim[f] == 2 for f in range(mdl.nflex))
    assert all(mdl.flex_plasticmode[f] == (0 if (crush and f == 0) else 3) for f in range(mdl.nflex))   # elastic wall layer A has no yield
    if model == "panels":
        assert mdl.neq > 100 and mdl.ntendon > 100        # fold connects + crease spring tendons
    else:
        assert mdl.neq == 0
    mass = sum(mdl.body_mass[1:]) - (cfg["probe"]["mass"] if scenario in ("side", "top") else 0)
    mass -= cfg["weight"]["cap_mass"] if scenario == "weight" else 0
    assert mass == pytest.approx(cfg["carton"]["mass"], rel=1e-6)


@pytest.mark.parametrize("model", MODELS)
def test_settle_stays_box_shaped(model):
    cfg = cfg_for(model)
    rig = pt.Rig(cfg, "side")
    allv = lambda: np.vstack([rig.verts(f) for f in range(rig.model.nflex)])
    x0 = allv().copy()
    for _ in range(int(2.0 / rig.dt)):
        rig.step(0.0)
    x = allv()
    assert np.isfinite(x).all()
    assert np.linalg.norm(x - x0, axis=1).max() < 6e-3          # includes the few-mm droop of the free flap edges
    xw = rig.verts(0)                                           # box walls: nominal size
    ext = xw.max(axis=0) - xw.min(axis=0)
    assert np.allclose(ext, cfg["carton"]["size"], atol=6e-3)
    # no creep: the shape is steady over a further second
    x1 = allv().copy()
    for _ in range(int(1.0 / rig.dt)):
        rig.step(0.0)
    assert np.abs(allv() - x1).max() < 0.3e-3


@pytest.fixture(scope="module", params=MODELS)
def side_result(request):
    return pt.run_scenario(cfg_for(request.param), "side", None, quiet=True)


def test_side_push_force_rises_and_no_slide(side_result):
    r = side_result
    assert not r["nan"]
    assert r["peak_contact_force"] > 1.0
    assert r["force_nondecreasing_loading"]
    assert r["wall_deflection_at_end_of_load"] > 0
    assert abs(r["carton_com_shift_mm"][1]) < 3.0         # held by the stop block


def test_residual_dent_between_zero_and_max(side_result):
    r = side_result
    assert r["residual_dent"] >= -1e-4
    assert r["residual_dent"] < r["wall_deflection_peak"]


FLAP_QUICK = {"model": "panels", "carton.target_spacing": 0.05, "crush.enabled": False}   # the wall crush layer is irrelevant for the flap tests


def test_taped_box_settles_with_major_flaps_on_minor_flaps():
    cfg = cm.load_config(overrides=FLAP_QUICK)
    rig = pt.Rig(cfg, "flap")
    for _ in range(int(2.0 / rig.dt)):
        rig.step(0.0)
        rig.contact_force()
    gap = pt.flap_stack_gap(rig)
    thick = cfg["carton"]["flap_thickness"]
    assert 0.9 * thick < gap < 1.5 * thick                 # about one board thickness, resting (not floating, not through)
    assert rig.min_flap_dist > -1e-3                       # flap-flap penetration
    clr = pt.flap_clearances(rig)                          # flaps vs walls/bottom (geometric, contacts are disabled there)
    assert min(clr.values()) > -1e-3
    assert rig.model.flex_margin.max() == 0.0              # contact margin: contacts exist only when skins overlap


def test_taped_flap_stays_shut_where_untaped_one_opens():
    rises = {}
    for taped in (False, True):
        cfg = cm.load_config(overrides=dict(FLAP_QUICK, taped=taped))
        rises[taped] = pt.flap_test(cfg, force=8.0)
    # 8 N at the free edge is above the box weight (4.9 N), so compare the edge rise relative to the box
    assert rises[False]["rise_rel"] > 0.05 and rises[True]["rise_rel"] < 0.02
    for r in rises.values():
        assert r["min_flap_contact_dist"] > -1e-3 and min(r["flap_wall_clearance"].values()) > -1e-3


def test_minor_flap_cannot_open_through_the_major_flap():
    cfg = cm.load_config(overrides=dict(FLAP_QUICK, taped=False))
    r = pt.flap_test(cfg, force=3.0, which="fmin")
    assert r["rise"] < 0.004                              # blocked by the major flaps lying on it
    assert r["stack_gap"] > 0.9 * cfg["carton"]["flap_thickness"]   # minor stays under the major flaps
    assert r["min_flap_contact_dist"] > -1e-3


def test_rest_contacts_at_the_fold_are_quiet():
    cfg = cm.load_config(overrides=FLAP_QUICK)
    rig = pt.Rig(cfg, "flap")
    for _ in range(int(2.0 / rig.dt)):
        rig.step(0.0)
    rep = pt.rest_report(rig)
    assert rep["flap_wall_force_max"] < 0.5                # N: no fake force between a flap and its wall at the fold
    assert rep["flap_flap_force_sum"] < 2.0                # about the flap weight
    assert rep["drift_mm_over_T"] < 0.01 and rep["max_vertex_speed_mm_s"] < 0.1


def test_taped_flaps_do_not_fall_into_the_box_under_a_hard_push():
    cfg = cm.load_config(overrides=dict(QUICK, model="panels", **{"push.speed": 0.1, "push.indentation": 0.05}))
    rig = pt.Rig(cfg, "top")
    for _ in range(int(1.0 / rig.dt)):
        rig.step(0.0)
    rig.select_vertices()
    zt = rig.verts(0)[:, 2].max()
    for i in range(int(0.9 / rig.dt)):
        rig.step(min(0.1 * i * rig.dt, 0.055))
        rig.contact_force()
    H = cfg["carton"]["size"][2]
    for f in (1, 2):
        assert rig.verts(f)[:, 2].min() > zt - 0.06      # flaps sag a few cm but stay in the top zone of the box
    assert min(pt.flap_clearances(rig).values()) > -1e-3  # and never through the walls
    assert rig.min_flap_dist > -1.5e-3                  # several hundred N on a 20 mm tip: stack overlap up to ~1.3 mm


def test_top_push_stiffer_than_iteration2():
    quick = dict(QUICK, model="panels")
    r = pt.run_scenario(cm.load_config(overrides=quick), "top", None, quiet=True)
    assert r["stiffness_N_per_mm"] > 2.5                   # iteration 2 (flaps not stacked): 1.2 N/mm
    assert r["min_flap_flap_contact_dist_m"] > -1e-3
    assert min(r["flap_wall_clearance_min_m"].values()) > -1e-3


def test_weight_scenario_loads_and_residual():
    cfg = cm.load_config(overrides={"model": "panels", "carton.target_spacing": 0.05, "push.settle_initial": 1.0, "crush.enabled": False,
                                    "weight.loads_kg": [0.5, 2.0], "weight.settle": 0.6, "weight.ramp": 0.3})
    rows, _ = pt.run_weight(cfg)
    assert rows[1]["centre_drop_loaded_mm"] > rows[0]["centre_drop_loaded_mm"] > 0
    for r in rows:
        assert r["residual_centre_mm"] >= -0.2
        assert r["residual_centre_mm"] < r["centre_drop_loaded_mm"] + 0.2


def test_flap_open_force_band_and_flap_reaches_open():
    # untaped major flap pulled at the free-edge centre: closed-start force ~ 1.5 N*m/m * 0.39 m / 0.139 m ~ 4 N plus the flap weight;
    # the plastic crease keeps the angle it is left at, and the flap never goes through the walls or the other flaps
    cfg = cm.load_config(overrides=dict(FLAP_QUICK, taped=False))
    res = pt.flap_open(cfg, stages=("fmaj",), angle_stop=200.0)
    r = res["fmaj"]
    assert 2.5 < r["peak_force_N"] < 7.5, r
    assert r["final_angle_deg"] > 180, r
    assert min(res["clearance"].values()) > -1e-3
    assert res["min_flap_contact_dist_m"] > -1e-3          # the existing -1 mm flap-flap limit (up to 200 deg; at 255+ deg the pull presses the hanging flap onto the minor flap edge, -1.8 mm)


def test_dent_onset_force_in_band():
    # lasting dent (residual > 0.5 mm) first appears at ~20 N (advisor estimate 15-30 N), not at 120 N as with plain shell plasticity
    cfg = cm.load_config(overrides={"carton.target_spacing": 0.05, "push.settle_initial": 1.0})
    assert cfg["crush"]["enabled"]
    rows, onset = pt.dent_sweep(cfg, [0.0015, 0.0025])     # brackets the 0.5 mm residual (no lasting dent at 1.5 mm, > 0.5 mm at 2.5 mm)
    assert 15.0 < onset < 30.0, (onset, rows)
    assert rows[0][3] < 0.5e-3 < rows[1][3]


def test_lid_top_formula_matches_settled_closed_box():
    """carton_model.lid_top_above_table (top surface of the closed major flaps) vs a settled taped box on the z = 0 table, and its inverse."""
    cfg = cm.load_config(overrides=FLAP_QUICK)
    rig = pt.Rig(cfg, "flap")
    for _ in range(int(2.0 / rig.dt)):
        rig.step(0.0)
        rig.contact_force()
    r_fl = cfg["carton"]["flap_thickness"] / 2
    top = rig.verts(1)[:, 2].max() + r_fl
    assert top == pytest.approx(cm.lid_top_above_table(cfg), abs=1.2e-3)
    H = cm.mid_height_for_lid_top(cfg, 0.3016)
    assert cm.lid_top_above_table(cfg, H) == pytest.approx(0.3016, abs=1e-9)
