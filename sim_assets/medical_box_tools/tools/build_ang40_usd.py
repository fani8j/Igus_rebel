#!/usr/bin/env python3
"""Concept check (simulation only): the v5 suction tool on a 40 deg ANGLED ADAPTER, modelled as a pure rotation about the tool y axis at the link6 flange centre (L = 0),
exactly like the scratch URDF of tools/angled_suction_study.py (arm_left_suction_tool_joint origin rpy="0 theta 0", theta > 0 = wrist above the pads).
Builds WITHOUT touching the committed USDs (outputs get the suffix _ang40):
  usd/left_suction_tool_arm_left_ang40.usda   (the unchanged v5 tool, own frame = tool frame)
  usd/d200_dual_arm_medical_ang40.usda        (tool prim xform = T_link6 * Ry(theta); fixed joint localRot0 = Ry(theta), so the tool frame sits at Ry(theta) in the link6 frame)
  usd/cabinet_robot_test_scene_ang40.usda
  "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/build_ang40_usd.py [--theta 40]"""
import argparse
import os
import sys
from pathlib import Path
THETA = 40.0
if '--theta' in sys.argv:
    THETA = float(sys.argv[sys.argv.index('--theta') + 1])
os.environ['USD_SUFFIX'] = '_ang40'
os.environ.pop('SUCTION_TOOL', None)                     # v5 (default)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tool_usd as b  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Sdf  # noqa: E402

assert b.SUCTION_NAME == 'suction_tool_v5' and b.USD_SUFFIX == '_ang40'
print('tool usd:', b.build_suction('arm_left_', 'left_suction_tool_arm_left_ang40.usda'))
p = b.build_d200_medical()
print('d200 medical rig:', p)

# ---- rotate the left tool about its y axis (post-process the freshly built rig layer)
path = b.OUT / 'usd' / 'd200_dual_arm_medical_ang40.usda'
stage = Usd.Stage.Open(str(path))
U = '/D200/UpperAssembly/dual_arm_rig'
tp = stage.GetPrimAtPath(f'{U}/arm_left/left_suction_tool')
xf = UsdGeom.Xformable(tp)
ops = xf.GetOrderedXformOps()
assert len(ops) == 1
m = Gf.Matrix4d(ops[0].Get())
rot = Gf.Rotation(Gf.Vec3d(0, 1, 0), THETA)
Rm = Gf.Matrix4d(rot, Gf.Vec3d(0, 0, 0))
ops[0].Set(Rm * m)                                       # row-vector convention: local rotation first, then the link6-local transform
fj = UsdPhysics.FixedJoint(stage.GetPrimAtPath(f'{U}/Joints/arm_left_medical_tool_mount'))
q = rot.GetQuat()
fj.GetLocalRot0Attr().Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary())))
fj.GetLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
stage.GetRootLayer().documentation = ''
stage.GetDefaultPrim().SetDocumentation(stage.GetDefaultPrim().GetDocumentation() + f' CONCEPT CHECK ang40: the left suction tool is rotated {THETA:g} deg about its y axis at the link6 flange centre (adapter, L = 0), as in tools/angled_suction_study.py.')
stage.GetRootLayer().Save()
print('rotated left tool by', THETA, 'deg about y; localRot0 =', fj.GetLocalRot0Attr().Get())
print('cabinet robot scene:', b.build_cabinet_robot_scene())
