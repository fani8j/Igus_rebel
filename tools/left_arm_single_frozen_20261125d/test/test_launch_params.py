"""The executor parameters of left_arm.launch.py are the dual cell's left-arm parameters (no ROS node needed)."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("launch_ros")
pytest.importorskip("ament_index_python")
import left_geometry as lg  # noqa: E402

LAUNCH = Path(__file__).resolve().parents[1] / "left_arm.launch.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("left_arm_launch", LAUNCH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_overrides_are_merged_over_the_package_yaml(mod):
    per_arm = mod.load_per_arm_module()
    from ament_index_python.packages import get_package_share_directory
    base = Path(get_package_share_directory("igus_rebel_moveit_config")) / "config" / "box_h_cut_executor.yaml"
    params = per_arm.load_executor_parameters(str(base), str(mod.LEFT_OVERRIDES), "left", str(lg.DEFAULT_CALIBRATION), True)
    over = per_arm.node_parameters(per_arm.load_yaml(mod.LEFT_OVERRIDES), str(mod.LEFT_OVERRIDES))
    for key, value in over.items():
        assert params[key] == value, key
    assert params["execution_enabled"] is False and params["debug_motion_execution_enabled"] is False
    assert "plan_export_only" not in params
    assert params["carton_contact_links"] == [params["tool_link"], "knife_c_blade"]
    assert "snapshot_planning_base_xyz" not in params            # left arm: snapshot is already in its frame
    assert params["left_lateral_standoff_m"] >= 0.0165


def test_overrides_file_with_armed_flags_is_refused(mod, tmp_path):
    per_arm = mod.load_per_arm_module()
    bad = tmp_path / "o.yaml"
    bad.write_text("box_h_cut_executor:\n  ros__parameters:\n    execution_enabled: true\n")
    from ament_index_python.packages import get_package_share_directory
    base = Path(get_package_share_directory("igus_rebel_moveit_config")) / "config" / "box_h_cut_executor.yaml"
    with pytest.raises(RuntimeError, match="must stay false"):
        per_arm.load_executor_parameters(str(base), str(bad), "left", str(lg.DEFAULT_CALIBRATION), True)
