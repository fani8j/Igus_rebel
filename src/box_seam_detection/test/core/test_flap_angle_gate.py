"""Flap angle gate ``truncation_recovery.flap_check_max_angle_deg`` (operator 2026-12-12)."""
import math

import numpy as np
import pytest

from box_seam_detection.core import config as _cfg
from box_seam_detection.core import pipeline as P
from box_seam_detection.core import scene as _scene

from test_speed_robustness import PUB, _seam
from test_top_depth_diag import CAM, HALF_X, HALF_Y, H, W, _cloud, _proj, _px, _quad


def _ctx_tilted(angle_deg):
    """Back half flat at 1.2 m, front half falling away from the seam (y > 0) by ``angle_deg``."""
    xyz = np.array(_cloud([(-HALF_X, HALF_X, -HALF_Y, 0.0, 1.2), (-HALF_X, HALF_X, 0.0, HALF_Y, 1.2)], noise=0.0005))
    front = xyz[:, 1] > 0
    xyz[front, 2] += np.tan(math.radians(angle_deg)) * xyz[front, 1]
    return {"xyz": xyz, "cam": CAM, "_proj": _proj(xyz)}


def _estimated():
    return {"status": "estimated", "endpoints_px": None, "estimate": {"prior_endpoints_px": {
        "seam_left": list(_px(-HALF_X, 0.0)), "seam_right": list(_px(HALF_X, 0.0))}}}


CFG = {"flap_check": "shadow", "flap_check_max_angle_deg": 6.0}


@pytest.mark.parametrize("angle,ok", [(0.0, True), (4.5, True), (8.0, False), (17.0, False)])
@pytest.mark.parametrize("seam", [_seam(), _estimated()], ids=["observed", "estimated"])
def test_angle_gate(angle, ok, seam):
    out = P.main_flap_check(_quad(), seam, PUB, 1.0, _ctx_tilted(angle), W, H, CFG)
    assert out["angle_ok"] is ok and out["angle_deg"] == pytest.approx(angle, abs=0.8)
    assert out["limits"]["angle_deg"] == 6.0
    if not ok:
        assert out["angle_reasons"][0].startswith("flap_angle_too_large(")
        assert out["angle_hint"].startswith("raised_flap(angle=")


def test_angle_gate_leaves_the_step_mode_alone():
    ctx = _ctx_tilted(8.0)
    out = P.main_flap_check(_quad(), _seam(), PUB, 1.0, ctx, W, H, {"flap_check": "shadow"})
    assert "angle_ok" not in out and out["measured"]            # default None: recorded only, as before
    gated = P.main_flap_check(_quad(), _seam(), PUB, 1.0, ctx, W, H, CFG)
    assert {k: gated[k] for k in ("ok", "measured", "step_mm", "angle_deg", "dev_mm")} == {
        k: out[k] for k in ("ok", "measured", "step_mm", "angle_deg", "dev_mm")}


def test_unmeasurable_is_not_rejected():
    for seam, ctx in ((_seam(), None), ({"status": "ambiguous", "endpoints_px": None, "estimate": {}}, _ctx_tilted(17.0))):
        out = P.main_flap_check(_quad(), seam, PUB, 1.0, ctx, W, H, CFG)
        assert out["ok"] and "angle_ok" not in out and out["skipped"]


def test_default_off_scene_six_degrees():
    assert _cfg.default_config()["truncation_recovery"]["flap_check_max_angle_deg"] is None
    cfg = _cfg.default_config(_scene.load_scene("dual_arm_v1"))
    assert cfg["truncation_recovery"]["flap_check_max_angle_deg"] == 6.0
