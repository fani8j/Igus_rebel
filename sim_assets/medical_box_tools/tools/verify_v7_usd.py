#!/usr/bin/env python3
"""Verify the v7 USD against medicine_v7.urdf FK (link6 -> TCP / pad frames / camera frames) and the Surface Gripper attachment points (=pad frames).
  step 'usd' (USD venv):    dump link6-relative frame poses of usd/d200_dual_arm_medical_v7.usda to JSON
  step 'cmp' (system python): compare with robot_kin FK of the v7 scratch URDF -> tests/results/verify_v7_usd.json"""
import json, sys, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
OUTJ = HERE.parent / 'tests' / 'results' / 'verify_v7_usd.json'
TMP = Path('/home/farhan/.cache_medicine_scratch/v7_usd_frames.json')
T = '/D200/UpperAssembly/dual_arm_rig/arm_left/left_suction_tool'
L6 = '/D200/UpperAssembly/dual_arm_rig/arm_left/link6'
FR = ['suction_tcp', 'suction_tcp_compressed', 'wrist_camera_mount', 'wrist_camera_color_optical_frame', 'scanner_optical_frame', 'pad_1_suction_frame', 'pad_2_suction_frame', 'pad_3_suction_frame']
if sys.argv[1] == 'usd':
    from pxr import Usd, UsdGeom, Gf
    s = Usd.Stage.Open(str(HERE.parent / 'usd' / 'd200_dual_arm_medical_v7.usda'))
    xc = UsdGeom.XformCache()
    M = lambda p: np.array(xc.GetLocalToWorldTransform(s.GetPrimAtPath(p))).T            # column-vector 4x4
    W6 = M(L6)
    out = {'tool_prim_in_link6': (np.linalg.inv(W6) @ M(T)).tolist()}
    for f in FR:
        out[f] = (np.linalg.inv(W6) @ M(f'{T}/{f}')).tolist()
    # attachment points: pad body world * (localPos0, localRot0)
    for i in (1, 2, 3):
        from pxr import UsdPhysics
        j = UsdPhysics.Joint(s.GetPrimAtPath(f'{T}/surface_gripper_joints/pad_{i}_attachment'))
        q = j.GetLocalRot0Attr().Get(); p = j.GetLocalPos0Attr().Get()
        Mj = np.eye(4); Mj[:3, :3] = np.array(Gf.Matrix3d(Gf.Quatd(q.GetReal(), Gf.Vec3d(*q.GetImaginary())))).T
        Mj[:3, 3] = [p[0], p[1], p[2]]
        body = j.GetBody0Rel().GetTargets()[0]
        out[f'attach_{i}'] = (np.linalg.inv(W6) @ M(str(body)) @ Mj).tolist()
        jb = UsdPhysics.PrismaticJoint(s.GetPrimAtPath(f'{T}/joints/arm_left_pad_{i}_buffer_joint'))
        q = jb.GetLocalRot0Attr().Get(); p = jb.GetLocalPos0Attr().Get()
        Mj = np.eye(4); Mj[:3, :3] = np.array(Gf.Matrix3d(Gf.Quatd(q.GetReal(), Gf.Vec3d(*q.GetImaginary())))).T; Mj[:3, 3] = [p[0], p[1], p[2]]
        out[f'buffer_{i}'] = (np.linalg.inv(W6) @ M(f'{T}/base') @ Mj).tolist()
        out[f'buffer_axis_{i}'] = (np.linalg.inv(W6) @ M(f'{T}/base') @ Mj)[:3, 2].tolist()
    TMP.write_text(json.dumps(out))
    print('dumped', TMP)
else:
    sys.path.insert(0, str(HERE))
    import robot_kin as rk
    R = rk.Robot(urdf_path=Path('/home/farhan/.cache_medicine_scratch/medicine_v7.urdf'))
    U = json.load(open(TMP))
    T6 = R.T_world('arm_left_link6', {})
    res, worst_p, worst_a = {}, 0, 0
    names = {f: f'arm_left_{f}' for f in FR}
    for f in FR:
        Tu = np.array(U[f]); Tr = np.linalg.inv(T6) @ R.T_world(names[f], {})
        dp = float(np.linalg.norm(Tu[:3, 3] - Tr[:3, 3]) * 1000)
        Rr = Tu[:3, :3].T @ Tr[:3, :3]
        da = math.degrees(math.acos(max(-1, min(1, (np.trace(Rr) - 1) / 2))))
        res[f] = dict(pos_err_mm=round(dp, 4), ang_err_deg=round(da, 4)); worst_p = max(worst_p, dp); worst_a = max(worst_a, da)
    for i in (1, 2, 3):
        Tr = np.linalg.inv(T6) @ R.T_world(f'arm_left_pad_{i}_suction_frame', {})
        for k in (f'attach_{i}', f'buffer_{i}'):
            Tu = np.array(U[k])
            dp = float(np.linalg.norm(Tu[:3, 3] - Tr[:3, 3]) * 1000)
            Rr = Tu[:3, :3].T @ Tr[:3, :3]
            da = math.degrees(math.acos(max(-1, min(1, (np.trace(Rr) - 1) / 2))))
            res[k + '_vs_urdf_pad_frame'] = dict(pos_err_mm=round(dp, 4), ang_err_deg=round(da, 4)); worst_p = max(worst_p, dp); worst_a = max(worst_a, da)
    res['tool_prim_in_link6_identity'] = np.abs(np.array(U['tool_prim_in_link6']) - np.eye(4)).max().item()
    res['worst'] = dict(pos_mm=worst_p, ang_deg=worst_a, ok=bool(worst_p < 0.5 and worst_a < 0.1))
    OUTJ.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
