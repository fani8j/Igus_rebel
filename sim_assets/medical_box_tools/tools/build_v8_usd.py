#!/usr/bin/env python3
"""Build the suction-tool-v8 variants of the robot USDs (outputs with suffix _v8, nothing else is written).  Same method as tools/build_v7_usd.py (50 deg bend, meshes in the link6 frame);
extra: collision pieces of a pad that lie behind the split plane belong to the fixed buffer body (v8 pad_M_03 = rear end of the middle buffer), so they are moved from the sliding head to the base.
  "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/build_v8_usd.py"""
import os
import sys
os.environ['SUCTION_TOOL'] = 'suction_tool_v8'
os.environ['USD_SUFFIX'] = '_v8'
from pathlib import Path
import json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tool_usd as b  # noqa: E402
import trimesh  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdPhysics, UsdShade  # noqa: E402

assert b.SUCTION_NAME == 'suction_tool_v8' and b.USD_SUFFIX == '_v8'
_, JOINTS = b.parse_xacro(b.SUCTION / 'urdf' / 'left_suction_tool.urdf.xacro')
LIP_TO_SPLIT = 0.159 - b.PAD_SPLIT_Z


def frame_of(i):
    j = JOINTS[f'pad_{i}_suction_frame_joint']
    return np.asarray(b.rpy_matrix(j['rpy'])), np.asarray(j['xyz'], float)


def pad_split_props_v8():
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


b.pad_split_props = pad_split_props_v8
tool_path = b.OUT / 'usd' / 'left_suction_tool_arm_left_v8.usda'
print('tool usd:', b.build_suction('arm_left_', 'left_suction_tool_arm_left_v8.usda'))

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
# fixed rear pieces of the buffers: from the sliding head to the base
moved = []
for i, L in b.PAD_LETTER.items():
    Rm, p = frame_of(i)
    for prim in list(stage.GetPrimAtPath(f'{R}/pad_{i}/collisions').GetChildren()):
        m = trimesh.load(str(b.SUCTION / 'meshes' / 'collision' / f'{prim.GetName()}.stl'), force='mesh')
        if ((m.vertices - p) @ Rm[:, 2]).max() < -0.030:                    # the head reaches back to about 24 mm behind the lip
            src, dst = prim.GetPath(), Sdf.Path(f'{R}/base/collisions/{prim.GetName()}')
            assert Sdf.CopySpec(stage.GetRootLayer(), src, stage.GetRootLayer(), dst)
            stage.RemovePrim(src)
            hard = stage.GetPrimAtPath(f'{R}/Looks/hard_physics')
            UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(dst)).Bind(UsdShade.Material(hard), UsdShade.Tokens.weakerThanDescendants, 'physics')
            moved.append(prim.GetName() if prim else str(dst))
print('moved to the fixed base:', moved)
stage.GetDefaultPrim().SetDocumentation(stage.GetDefaultPrim().GetDocumentation() + ' v8: pad axis tilted 50 deg about y; buffer joints and attachment points carry the pad-frame rotation (localRot0/1).')
stage.GetRootLayer().Save()
print('d200 medical rig:', b.build_d200_medical())
print('cabinet robot scene:', b.build_cabinet_robot_scene())
