"""live.consensus reject classification: explicit measurement allowlist (unknown -> veto)."""

import pytest

from box_seam_detection.live import consensus as cons

M, V = cons.MEASUREMENT, cons.VETO


@pytest.mark.parametrize("reasons, expected", [
    # live 2026-12-01 frames (dual_arm_v1, taped and opened boxes)
    (["needs_review", "r2_trim_unusable_original_used", "outer_edge_used(right)", "visible_edge_depth(front)",
      "plane_trimmed_used(primary,gross_rect)", "corner_flags(back_right)", "corner_back_right(large_shift)"], M),
    (["needs_review", "r2_trim_unusable_original_used",
      "sam3_live:depth_cross_rejected(low_rgb_depth_iou(0.35); wrong_face_suspect)",
      "sam3_live:refine_rejected(right: only 5/6 valid profiles (< 8 inliers required))"], M),
    (["needs_review", "visible_edge_depth(front)", "raised_flap(step=9.6mm,angle=7.1deg): press the flap flat"], V),
    (["needs_review", "visible_edge_depth(front)", "no_independent_depth_check",
      "depth_fixed_floor_mismatch(inliers 431 < 1000)"], M),
    (["no_top_face", "no_coarse_quad"], M),
    (["mask_source_geometry(not sam3_live)"], M),
    # physical or unknown companions -> veto
    (["needs_review", "wrong_face_suspect"], V),
    (["wrong_face_suspect"], V),
    (["needs_review", "top_not_flat(12mm)"], V),
    (["needs_review", "depth_top_elsewhere"], V),
    (["needs_review", "multiple_strips_same_axis"], V),
    (["needs_review", "strips_on_both_axes"], V),
    (["needs_review", "some_new_reason(x)"], V),
    ([], V),
])
def test_record_stage(reasons, expected):
    assert cons.classify_reject("record", reasons) == expected


def _cp(*codes, retryable=False):
    return {"status": "blocked", "reasons": [{"code": c, "retryable": retryable, "detail": "d"} for c in codes]}


@pytest.mark.parametrize("cut, expected", [
    (_cp("generic_seam_unconfirmed"), M),        # live 2026-12-01: one frame of three
    (_cp("seam_coverage_low"), M),
    (_cp("seam_status_ambiguous"), M),
    (_cp("seam_axis_from_geometry_direction_unknown"), M),
    (_cp("top_face_touches_image_border", retryable=True), M),
    (_cp("generic_seam_unconfirmed", "height_mismatch"), V),
    (_cp("height_unavailable"), V),
    (_cp("multiple_tape_candidates"), V),
    (_cp("seam_axis_from_geometry_outside_soft_range"), V),
    (_cp("seam_curvature_over_limit"), V),
    (_cp("geometry_axis_generic_profile"), V),
    ({"status": "blocked", "reasons": []}, V),
    (None, V),
])
def test_cut_permission_stage(cut, expected):
    assert cons.classify_reject("cut_permission", ["cut_blocked(x)"], False, cut) == expected
