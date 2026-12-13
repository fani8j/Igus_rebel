"""Crease edge for the side-cut approach view (camera looks along the face normal, no depth drop)."""
import numpy as np
import pytest

import synth
from side_cut_vision.crease import find_line_px
from side_cut_vision.detect import DetectParams
from side_cut_vision.geom import make_T
from side_cut_vision.measure import measure

CASES = [
    # (along, across, normal) mm, yaw deg
    ((0.0, -6.0, 4.0), 2.0),
    ((0.0, 6.0, -4.0), -2.0),
    ((8.0, 6.0, 4.0), -2.0),
    ((-8.0, -6.0, -4.0), 2.0),
    ((0.0, 0.0, 0.0), 0.0),
]


@pytest.fixture(scope="module")
def stop():
    return synth.load_approach_stop()


def _meas(stop, spec, params=None, stride=1, depth_fn=None, color_fn=None):
    cam, model, T, tip = stop
    color, depth, truth = synth.render(cam, T, model, spec, stride=stride)
    if depth_fn:
        depth = depth_fn(depth)
    if color_fn:
        color = color_fn(color)
    # the crease edge belongs to the top chain; at this ~90 deg view auto would run the side chain first
    return measure(color, depth, cam, T, model, params or DetectParams(view_mode="top"), tip_world=tip), truth


@pytest.mark.parametrize("delta,yaw", CASES)
def test_recovers_hidden_offset_at_the_approach_view(stop, delta, yaw):
    spec = synth.SceneSpec(d_along_mm=delta[0], d_across_mm=delta[1], d_normal_mm=delta[2], yaw_deg=yaw)
    # the floor-drop detector cannot see this edge (the recorded mock failure) ...
    m0, _ = _meas(stop, spec, DetectParams(edge_method="floor"), stride=2)
    assert not m0.ok and "edge_insufficient_points" in m0.reasons
    # ... the crease edge recovers it (default edge_method = auto)
    m, _ = _meas(stop, spec)
    assert m.ok and m.seam_ok, (m.reasons, m.to_dict()["quality"])
    q = m.edge.to_dict()
    assert q["method"] == "crease_depth" and q["detail"]["agree"] is True, q
    da, dc, dn = m.delta_mm
    print(f"hidden {delta} yaw {yaw} -> ({da:.2f}, {dc:.2f}, {dn:.2f}) yaw {m.delta_yaw_deg:.3f} "
          f"colour dc {q['detail']['dc_mm']} mm")
    assert abs(dc - delta[1]) <= 1.0
    assert abs(dn - delta[2]) <= 1.0
    assert abs(m.delta_yaw_deg - yaw) <= 0.5
    assert abs(da - delta[0]) <= 2.0
    # tip_vs_seam keeps its conventions (+ inward, + below the top): compare with the hidden truth
    cam, model, T, tip = stop
    a_t, c_t, h_t = model.to_local(tip) * 1000.0
    th = np.radians(yaw)
    c_edge = delta[1] + np.tan(th) * (a_t - delta[0])
    assert abs(m.tip_vs_seam.inward_from_edge_mm + (c_t - c_edge) * np.cos(th)) <= 1.0
    assert abs(m.tip_vs_seam.below_top_mm - (delta[2] - h_t)) <= 1.0


def test_look_down_default_is_unchanged():
    cam = synth.load_camera()
    model = synth.load_arm("left")
    T, tip, _ = synth.approach_pose(model)
    color, depth, _ = synth.render(cam, T, model, synth.SceneSpec(), stride=2)
    m = measure(color, depth, cam, T, model, DetectParams(view_mode="top"), tip_world=tip)
    assert m.ok and m.edge.method == "floor_drop" and m.edge.detail is None and not m.reasons
    # forcing the crease method on the look-down view must not raise (it may or may not accept)
    m2 = measure(color, depth, cam, T, model, DetectParams(edge_method="crease", view_mode="top"), tip_world=tip)
    assert m2.edge is not None and m2.edge.method == "crease_depth"


def test_noise_and_missing_depth(stop):
    spec = synth.SceneSpec(d_along_mm=0.0, d_across_mm=-6.0, d_normal_mm=4.0, yaw_deg=2.0,
                           depth_noise_mm_at_14cm=1.2, color_noise=9.0, light_gradient=0.3, seed=99)
    rng = np.random.default_rng(5)

    def holes(depth):                                  # 25 % of all depth pixels missing at random
        d = depth.copy()
        d[rng.random(d.shape) < 0.25] = 0
        return d
    m, _ = _meas(stop, spec, depth_fn=holes)
    assert m.ok, (m.reasons, m.to_dict()["quality"]["edge"])
    assert abs(m.delta_mm[1] + 6.0) <= 1.0 and abs(m.delta_mm[2] - 4.0) <= 1.0
    assert abs(m.delta_yaw_deg - 2.0) <= 0.5


def test_depth_gone_on_the_side_face_is_a_clean_refusal(stop):
    cam, model, T, tip = stop
    spec = synth.SceneSpec(d_across_mm=-6.0, d_normal_mm=4.0, yaw_deg=2.0)
    color, depth, _ = synth.render(cam, T, model, spec, stride=2)
    m, _ = _meas(stop, spec, stride=2)                 # reference: ok
    assert m.ok
    # no depth for pixels below the top plane: derive the mask from the reference depth
    from side_cut_vision.detect import Frame, fit_top_plane
    fr = Frame(color, depth, cam, T, DetectParams())
    pl = fit_top_plane(fr, model, DetectParams())
    uvg = np.stack(np.meshgrid(np.arange(cam.width), np.arange(cam.height)), -1).reshape(-1, 2).astype(float)
    z = depth.reshape(-1) * cam.depth_scale_m
    ok = z > 0
    pc = cam.points_from_pixels(uvg[ok], z[ok])
    Pw = pc @ T[:3, :3].T + T[:3, 3]
    below = np.zeros(len(z), bool)
    below[np.nonzero(ok)[0]] = (Pw @ pl.n - pl.d) < -0.003
    d2 = depth.copy().reshape(-1)
    d2[below] = 0
    d2 = d2.reshape(depth.shape)
    m2 = measure(color, d2, cam, T, model, DetectParams(view_mode="top"), tip_world=tip)
    assert not m2.ok and m2.delta_mm == [None, None, None] and m2.delta_yaw_deg is None
    assert "edge_side_face_not_visible" in m2.reasons, m2.reasons
    assert m2.edge.detail["colour"]["ok"] is True      # the colour line alone is logged, not used
    assert "edge_colour_line_found_but_not_used" in m2.edge.notes


def test_no_side_face_visible_from_the_inside(stop):
    """Camera inside the carton footprint looking at the top face and the edge: the side face faces
    away. The crease method must refuse (depth); it never invents an edge."""
    cam, model, T, tip = stop
    # move the camera 140 mm inward (-across) and 120 mm up, keep the orientation turned to the edge
    org = model.S + 0.02 * model.along - 0.10 * model.across + 0.13 * model.normal
    z = (model.S + 0.0 * model.along + 0.0 * model.across - org)
    z = z / np.linalg.norm(z)
    x = model.along - (model.along @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T2 = make_T(np.column_stack([x, y, z]), org)
    spec = synth.SceneSpec(d_across_mm=-4.0, d_normal_mm=2.0, yaw_deg=1.0, tool=False)
    color, depth, _ = synth.render(cam, T2, model, spec, stride=2)
    m = measure(color, depth, cam, T2, model, DetectParams(edge_method="crease", view_mode="top"), tip_world=tip)
    assert not m.ok and m.delta_mm == [None, None, None]
    print(m.reasons)
    assert m.edge is not None and m.edge.method == "crease_depth"
    assert "edge_side_face_not_visible" in m.reasons, m.reasons


def test_colour_missing_keeps_the_depth_edge_with_a_note(stop):
    spec = synth.SceneSpec(d_across_mm=-6.0, d_normal_mm=4.0, yaw_deg=2.0)
    flat = lambda c: np.full_like(c, 120)
    m, _ = _meas(stop, spec, stride=2, color_fn=flat)
    assert m.ok, (m.reasons, m.to_dict()["quality"]["edge"])
    assert "edge_colour_not_confirmed" in m.reasons and m.edge.notes == ["edge_colour_not_confirmed"]
    assert abs(m.delta_mm[1] + 6.0) <= 1.0


def test_depth_and_colour_disagree_is_flagged_not_picked(stop):
    cam, model, T, tip = stop
    sa = synth.SceneSpec(d_across_mm=-6.0, d_normal_mm=4.0, yaw_deg=2.0)
    sb = synth.SceneSpec(d_across_mm=3.0, d_normal_mm=4.0, yaw_deg=2.0)     # a different carton position
    color_a, _, _ = synth.render(cam, T, model, sa, stride=2)
    _, depth_b, _ = synth.render(cam, T, model, sb, stride=2)
    # the top chain's colour/depth cross-check (the side chain is depth only and would take the depth edge)
    m = measure(color_a, depth_b, cam, T, model, DetectParams(view_mode="top"), tip_world=tip)
    assert not m.ok and "edge_methods_disagree" in m.reasons, (m.reasons, m.to_dict()["quality"]["edge"])
    assert m.delta_mm == [None, None, None]
    dd = m.edge.detail
    assert dd["agree"] is False and abs(dd["dc_mm"]) > 5.0
    assert dd["depth"]["ok"] and dd["colour"]["ok"]                          # both lines are reported


def test_garbage_input_never_raises(stop):
    cam, model, T, tip = stop
    rng = np.random.default_rng(1)
    color = rng.integers(0, 255, size=(cam.height, cam.width, 3)).astype(np.uint8)
    depth = rng.integers(0, 600, size=(cam.height, cam.width)).astype(np.uint16)
    for p in (DetectParams(edge_method="crease", view_mode="top"), DetectParams()):
        m = measure(color, depth, cam, T, model, p, tip_world=tip)
        assert not m.ok and m.reasons


def test_find_line_px_on_a_plain_image():
    g = np.full((400, 600), 170, np.uint8)
    g[:, 300:] = 110
    M = np.float32([[1, 0.05, -10], [0, 1, 0]])               # slight tilt of the step edge
    g = __import__("cv2").warpAffine(g, M, (600, 400), borderValue=110)
    ln = find_line_px(g, None, None, None, DetectParams())
    assert "reason" not in ln and ln["support_px"] > 300 and ln["contrast"] > 40
    flat = np.full((400, 600), 150, np.uint8)
    assert find_line_px(flat, None, None, None, DetectParams())["reason"] == "edge_colour_no_line"
