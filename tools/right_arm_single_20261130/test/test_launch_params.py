"""The executor parameters of right_arm.launch.py = the dual cell's right-arm parameters (no ROS node needed)."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("launch_ros")
pytest.importorskip("ament_index_python")
import right_snapshot as rs  # noqa: E402

LAUNCH = Path(__file__).resolve().parents[1] / "right_arm.launch.py"
BASE = Path(__file__).resolve().parents[3] / "src/igus_rebel_moveit_config/config/box_h_cut_executor.yaml"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("right_arm_launch", LAUNCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def per_arm(mod):
    return mod._load(mod.PER_ARM, "per_arm_for_test")


def test_right_overrides_merged_without_the_snapshot_frame_parameters(mod, per_arm):
    params = mod.right_single_executor_parameters(per_arm, BASE, mod.RIGHT_OVERRIDES, rs.DEFAULT_CALIBRATION, True)
    over = per_arm.node_parameters(per_arm.load_yaml(mod.RIGHT_OVERRIDES), str(mod.RIGHT_OVERRIDES))
    for key, value in over.items():
        if key in mod.DROPPED_DUAL_PARAMETERS:
            assert key not in params
        else:
            assert params[key] == value, key
    assert params["left_cut_inward_m"] == 0.0 and params["cut_clearance_m"] == -0.0075
    assert params["left_cut_corner_margin_m"] == 0.04
    assert params["execution_enabled"] is False and params["debug_motion_execution_enabled"] is False
    assert "plan_export_only" not in params and "snapshot_frame_mode" not in params
    assert params["carton_contact_links"] == [params["tool_link"], "knife_c_blade"]


def test_right_params_equal_the_dual_planners_apart_from_the_dropped(mod, per_arm):
    dual = per_arm.load_executor_parameters(str(BASE), str(mod.RIGHT_OVERRIDES), "right",
                                            str(rs.DEFAULT_CALIBRATION), True)
    single = mod.right_single_executor_parameters(per_arm, BASE, mod.RIGHT_OVERRIDES, rs.DEFAULT_CALIBRATION, True)
    assert {k: v for k, v in dual.items() if k not in mod.DROPPED_DUAL_PARAMETERS} == single


def test_old_executor_binary_is_refused(mod, tmp_path):
    old = tmp_path / "old_executor"
    old.write_bytes(b"left_debug_stop_at_approach carton_contact_links")
    with pytest.raises(RuntimeError, match="too old"):
        mod.check_executor_binary(old)
    new = tmp_path / "new_executor"
    new.write_bytes(b" ".join(mod.REQUIRED_EXECUTOR_STRINGS))
    mod.check_executor_binary(new)
