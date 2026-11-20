"""Camera capture session (simulation only): renders the Gemini 305 on the left suction tool (frame wrist_camera_color_optical_frame of the tool USD, README.md:74) at the CAPTURE POSE (end of the left L0
transit, TCP 100 mm in front of the cabinet face, camera ~0.21 m from the spines) for a list of open-loop pose errors, and stores RGB + depth (+ ground-truth transforms) as npz for tools/spine_estimator.py.
NEW file.  The camera prim is added to the session only (nothing is written to the USD files).
Camera model (ASSUMED, the repo has no datasheet numbers): 1280 x 800 (repo config wrist_camera.yaml), pinhole fx = fy = 640 px (90 deg across the image x axis, 64 deg across y), clip 0.07 .. 2 m (repo comment: ideal range 7-50 cm).
  nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_camera_capture.py --plan topdown_T2_v7_single130_parallel_tol_straddle_m0.014.json --cases "0,0,0,0;6,0,1,0" --out-dir <dir>
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from isaac_common import *            # noqa: E402,F401
import numpy as np                    # noqa: E402
from test_cabinet_grasp import TARGETS, Cabinet, mat_from, set_matrix, quat_wxyz   # noqa: E402

DT = 1 / 240.0
PLANS = Path(__file__).resolve().parent.parent / 'data' / 'plans'
U = '/World/D200/UpperAssembly/dual_arm_rig'
ARM_J = [f'arm_left_joint{k}' for k in range(1, 7)]
SX_ROOT = f'{U}/arm_left/left_suction_tool'
W_PX, H_PX = 1280, 800
FOCAL, HAPER = 10.0, 20.0          # mm -> 90 deg across x, 64 deg across y


def perturb_plan(plan, lat, dep, yaw, dz, about):
    Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Rp = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    d_ = Rcw @ np.array([lat / 1000.0, dep / 1000.0, 0.0])
    if about == 's':
        Pw = Rcw @ np.array(plan['spine_c']) + tcw
        return Rp @ Rcw, Rp @ (tcw + d_ - Pw) + Pw, plan['lift'][0]
    return Rp @ Rcw, Rp @ (tcw + d_), plan['lift'][0]


def cab_dz_ops(stage):
    """translate ops on the cabinet and the cartons (session only) for the height error: robot higher by dz == cabinet lower by dz"""
    from pxr import UsdGeom
    ops = []
    for p in ('/World/Cabinet', '/World/Cartons'):
        x = UsdGeom.Xformable(stage.GetPrimAtPath(p))
        ops.append(x.AddTranslateOp(opSuffix='heightErr'))
    return ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default='topdown_T2_v7_single130_parallel_tol_straddle_m0.014.json')
    ap.add_argument('--cases', default='0,0,0,0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--scene', default='cabinet_robot_test_scene_v7.usda')
    ap.add_argument('--seg', default='L0 home->stage')
    args = ap.parse_args()
    app = start_app(headless=True, extra_exts=('isaacsim.robot.surface_gripper', 'omni.kit.viewport.utility', 'omni.replicator.core'))
    apply_d200_physics_settings()
    from pxr import Gf, UsdGeom
    from isaacsim.core.prims import Articulation
    import omni.replicator.core as rep
    stage, sim = open_scene(app, args.scene, DT)
    cab = Cabinet(stage)
    wf = stage.GetPrimAtPath('/World/D200/joints/world_fix')
    wf_pos0 = np.array(wf.GetAttribute('physics:localPos0').Get(), float)
    plan0 = json.load(open(PLANS / args.plan))
    seg = [s for s in plan0['arms']['left'] if s['name'].startswith(args.seg.split()[0])][0]
    q_cap = np.array(seg['q'][-1])
    cam_path = f'{SX_ROOT}/base/render_cam'                    # under the rigid body `base` (the frame prims of the tool root do not follow the simulated body)
    Mframe = Gf.Matrix4d(stage.GetPrimAtPath(f'{SX_ROOT}/wrist_camera_color_optical_frame').GetAttribute('xformOp:transform').Get())
    Rx180 = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180.0))
    dz_ops = cab_dz_ops(stage)
    cm = UsdGeom.Camera.Define(stage, cam_path)
    UsdGeom.Xformable(cm).AddTransformOp().Set(Rx180 * Mframe)     # USD camera looks along -Z with +Y up; the optical frame is OpenCV (z forward, y down)
    cm.CreateFocalLengthAttr(FOCAL)
    cm.CreateHorizontalApertureAttr(HAPER)
    cm.CreateVerticalApertureAttr(HAPER * H_PX / W_PX)
    cm.CreateClippingRangeAttr(Gf.Vec2f(0.07, 2.0))
    rp = rep.create.render_product(cam_path, (W_PX, H_PX))
    ann_rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    ann_d = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
    ann_rgb.attach([rp])
    ann_d.attach([rp])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shelf, box, which = TARGETS['T2']
    name, tpath, Mc = cab.pick(shelf, box, which)
    for k, cs in enumerate(args.cases.split(';')):
        f = cs.split(',')
        lat, dep, yaw, dz = [float(x) for x in f[:4]]
        about = f[4] if len(f) > 4 else 'o'
        Rcw, tcw, lift0 = perturb_plan(plan0, lat, dep, yaw, dz, about)
        sim.stop()
        Rrc, trc = Rcw.T, -Rcw.T @ tcw
        for o in dz_ops:
            o.Set(Gf.Vec3d(0.0, 0.0, -dz / 1000.0))                    # height error: robot higher by dz == cabinet lower by dz (neither the lift joint nor the AMR can go lower)
        set_matrix(stage.GetPrimAtPath('/World/D200'), mat_from(Rrc, trc))
        wf.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*[float(x) for x in (Rrc @ wf_pos0 + trc)]))
        w, x, y, z = quat_wxyz(Rrc)
        wf.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        for jn, v in (('lift_joint', lift0), ('slider_left_joint', plan0['slider_left']), ('slider_right_joint', plan0['slider_right'])):
            jp = stage.GetPrimAtPath(f'{U}/Joints/{jn}')
            jp.GetAttribute('state:linear:physics:position').Set(float(v))
            jp.GetAttribute('drive:linear:physics:targetPosition').Set(float(v))
        sim.initialize_physics()
        sim.play()
        art = Articulation('/World/D200/base_link')
        art.initialize()
        dofs = {n: i for i, n in enumerate(art.dof_names)}
        idx = np.array([dofs[n] for n in ARM_J])
        pos = np.array(art.get_joint_positions()[0], float)
        pos[idx] = q_cap
        art.set_joint_positions(pos.reshape(1, -1))
        art.set_joint_position_targets(pos.reshape(1, -1))
        for _ in range(240):
            art.set_joint_position_targets(pos.reshape(1, -1))
            sim.step(render=False)
        for _ in range(6):
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
        rgb = np.array(ann_rgb.get_data())[..., :3].astype(np.uint8)
        dep_img = np.array(ann_d.get_data()).astype(np.float32)
        qm = np.array(art.get_joint_positions()[0], float)[idx]
        m = omni.usd.get_world_transform_matrix(stage.GetPrimAtPath(f'{SX_ROOT}/wrist_camera_color_optical_frame')) if False else None
        from pxr import Usd
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(cam_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        Tcam = np.array(xf).T @ np.diag([1.0, -1.0, -1.0, 1.0])        # optical frame (OpenCV) in the world
        np.savez_compressed(out / f'case_{k:02d}.npz', rgb=rgb, depth=dep_img, case=np.array([lat, dep, yaw, dz, 1.0 if about == 's' else 0.0]), Rcw=Rcw, tcw=tcw, lift=lift0, q_cmd=q_cap, q_meas=qm, T_cam_world=Tcam)
        print('case', k, cs, 'tracking err', float(np.abs(qm - q_cap).max()), 'depth centre', float(dep_img[H_PX // 2, W_PX // 2]), flush=True)
        sim.stop()
    print('### DONE')
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
