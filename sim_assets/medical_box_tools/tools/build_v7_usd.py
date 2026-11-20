#!/usr/bin/env python3
"""Build the suction-tool-v7 variants of the robot USDs WITHOUT touching the committed ones (all outputs get the suffix _v7):
  usd/left_suction_tool_arm_left_v7.usda, usd/d200_dual_arm_medical_v7.usda, usd/cabinet_robot_test_scene_v7.usda
v7 = the v6 tool with the 40 deg bend inside the printed body: meshes / frames are exported in the link6 frame (identity mount), but the PAD AXIS is tilted (pad frame rpy = (0, 40 deg, 0)).
tools/build_tool_usd.py assumes pad axis = tool z (pad split plane z = 0.1443, buffer joints / Surface Gripper attachment points with identity rotation), so this wrapper
  * monkeypatches pad_split_props() to cut the pad meshes at the plane 14.7 mm behind the pad frame along the pad axis (same cut as v6: PAD_SPLIT_Z = 0.1443 vs lip 0.159),
  * after build_suction() rotates the 3 prismatic buffer joints and the 3 Surface Gripper attachment points (localRot0/1) into the pad frames (the joint axis / forwardAxis 'Z' is then the pad axis).
build_tool_usd.py itself is not modified (env SUCTION_TOOL, USD_SUFFIX are read at import time).
  "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/build_v7_usd.py"""
import os
import sys
os.environ['SUCTION_TOOL'] = 'suction_tool_v7'
os.environ['USD_SUFFIX'] = '_v7'
from pathlib import Path
import json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tool_usd as b  # noqa: E402
import trimesh  # noqa: E402
from pxr import Gf, Usd, UsdPhysics  # noqa: E402

assert b.SUCTION_NAME == 'suction_tool_v7' and b.USD_SUFFIX == '_v7'
_, JOINTS = b.parse_xacro(b.SUCTION / 'urdf' / 'left_suction_tool.urdf.xacro')
LIP_TO_SPLIT = 0.159 - b.PAD_SPLIT_Z


def frame_of(i):
    j = JOINTS[f'pad_{i}_suction_frame_joint']
    return np.asarray(b.rpy_matrix(j['rpy'])), np.asarray(j['xyz'], float)


def pad_split_props_v7():
    pad_mass = json.load(open(b.SUCTION / 'data' / 'mass.json'))['bodies']
    out = {}
    for i, L in b.PAD_LETTER.items():
        m = trimesh.load(str(b.SUCTION / 'meshes' / 'visual' / f'pad_{L}.stl'), force='mesh')
        Rm, p = frame_of(i)
        ax = Rm[:, 2]
        org = p - LIP_TO_SPLIT * ax
        head = trimesh.intersections.slice_mesh_plane(m, ax, org, cap=True)
        rear = trimesh.intersections.slice_mesh_plane(m, -ax, org, cap=True)
        assert head.is_watertight and rear.is_watertight, (i, head.is_watertight, rear.is_watertight)
        mass = pad_mass[f'pad_{L}'][0] * head.volume / m.volume
        out[i] = dict(head=head, rear=rear, mass=mass, com=np.asarray(head.center_mass, float),
                      I=np.asarray(head.moment_inertia, float) * (mass / head.volume), pad_mass=pad_mass[f'pad_{L}'][0], share=head.volume / m.volume)
    return out


b.pad_split_props = pad_split_props_v7
tool_path = b.OUT / 'usd' / 'left_suction_tool_arm_left_v7.usda'
print('tool usd:', b.build_suction('arm_left_', 'left_suction_tool_arm_left_v7.usda'))

stage = Usd.Stage.Open(str(tool_path))
R = '/left_suction_tool'
for i in (1, 2, 3):
    Rm, p = frame_of(i)
    q = Gf.Matrix3d(*[float(x) for x in Rm.T.reshape(9)]).ExtractRotation().GetQuat()           # USD row-vector convention as in b.mat4
    qf = Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary()))
    for path in (f'{R}/joints/arm_left_pad_{i}_buffer_joint', f'{R}/surface_gripper_joints/pad_{i}_attachment'):
        j = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        j.GetLocalRot0Attr().Set(qf)
        j.GetLocalRot1Attr().Set(qf)
    print('pad', i, 'frame xyz', p, 'axis', Rm[:, 2].round(5), 'joint rot', qf)
stage.GetDefaultPrim().SetDocumentation(stage.GetDefaultPrim().GetDocumentation() + ' v7: pad axis tilted 40 deg about y; buffer joints and attachment points carry the pad-frame rotation (localRot0/1).')
stage.GetRootLayer().Save()
print('d200 medical rig:', b.build_d200_medical())
print('cabinet robot scene:', b.build_cabinet_robot_scene())
