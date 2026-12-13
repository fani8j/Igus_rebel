"""Pure parse/compare of scripts/check_tcp_match.py (the TCP guard of move_group.launch.py). No ROS graph.

Run: python3 -m pytest -p no:anyio src/igus_rebel_moveit_config/test/test_tcp_match.py
"""
import importlib.util
import os
import subprocess

HERE = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location("check_tcp_match", os.path.join(HERE, "..", "scripts", "check_tcp_match.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

LEFT = (-0.042069, -0.089590, 0.104551)
RIGHT = (-0.046600, -0.092300, 0.103500)


def urdf(xyz, name="igus_tool0_to_xeg32_tool_tip"):
    return (f'<robot name="r"><joint name="{name}" type="fixed"><parent link="a"/><child link="b"/>'
            f'<origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="0 0 0"/></joint></robot>')


def test_parse_finds_exact_joint_only():
    assert m.parse_tcp_xyz(urdf(RIGHT)) == RIGHT
    assert m.parse_tcp_xyz(urdf(RIGHT, "arm_right_igus_tool0_to_xeg32_tool_tip")) is None


def test_match_and_mismatch_with_tolerance():
    assert m.check(urdf(RIGHT), RIGHT)[:2] == (0, "info")
    assert m.check(urdf(RIGHT), (RIGHT[0] + 5e-5, RIGHT[1], RIGHT[2]))[0] == 0      # inside 1e-4
    code, level, msg = m.check(urdf(RIGHT), LEFT)
    assert (code, level) == (1, "error")
    assert "driver URDF TCP" in msg and "!= MoveIt TCP" in msg and "knife_tcp_arm:=right|left" in msg


def test_prefixed_or_broken_urdf_warns_and_skips():
    assert m.check(urdf(RIGHT, "arm_left_igus_tool0_to_xeg32_tool_tip"), LEFT)[:2] == (0, "warn")
    assert m.check("<robot", LEFT)[:2] == (0, "warn")


def test_real_wrapper_urdf_for_both_arms_matches_itself_and_not_the_other():
    try:
        from ament_index_python.packages import get_package_share_directory
        out = {s: subprocess.run(["xacro", os.path.join(
            get_package_share_directory("igus_rebel_description"), "urdf",
            "igus_rebel_xeg32_wrapper.urdf.xacro"), "hardware_protocol:=mock_hardware", f"knife_tcp_arm:={s}"],
            capture_output=True, text=True, check=True).stdout for s in ("left", "right")}
    except (subprocess.CalledProcessError, FileNotFoundError, ImportError, LookupError):
        import pytest
        pytest.skip("xacro / igus_rebel_description not available")
    assert m.check(out["left"], LEFT)[0] == 0 and m.check(out["right"], RIGHT)[0] == 0
    assert m.check(out["left"], RIGHT)[0] == 1 and m.check(out["right"], LEFT)[0] == 1
