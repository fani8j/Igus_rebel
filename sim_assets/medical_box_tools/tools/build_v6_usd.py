#!/usr/bin/env python3
"""Build the suction-tool-v6 variants of the robot USDs WITHOUT touching the committed ones (all outputs get the suffix _v6):
  usd/left_suction_tool_arm_left_v6.usda, usd/d200_dual_arm_medical_v6.usda, usd/cabinet_robot_test_scene_v6.usda
Uses tools/build_tool_usd.py with SUCTION_TOOL=suction_tool_v6 and USD_SUFFIX=_v6 (both read at import time).
  "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/build_v6_usd.py"""
import os
import sys
os.environ['SUCTION_TOOL'] = 'suction_tool_v6'
os.environ['USD_SUFFIX'] = '_v6'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tool_usd as b  # noqa: E402

assert b.SUCTION_NAME == 'suction_tool_v6' and b.USD_SUFFIX == '_v6'
print('tool usd:', b.build_suction('arm_left_', 'left_suction_tool_arm_left_v6.usda'))
print('d200 medical rig:', b.build_d200_medical())
print('cabinet robot scene:', b.build_cabinet_robot_scene())
