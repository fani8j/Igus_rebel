"""Study A (simulation only): PARALLEL single-stop top-down pick of T2 (shelf 2, accuforce, P = 130 mm pull) with the REAL D200 dual-arm model in Isaac Sim 5.1 (suction tool v7 left, LEHF20 gripper right).
NEW file: a copy of tests/study_topdown_t2_robot.py (same scene, metrics, pass criteria) whose sequence block is replaced by a TIMELINE executor: both arms (and finger / suction / lift events) run on one clock from
plan['arms'][arm][i]['start'], plan['fingers'], plan['lift_events'], plan['events'] (tools/export_plan_topdown_t2_parallel.py -> data/plans/topdown_T2_v7_single130_parallel_<variant>.json).
Gates: vacuum gate = fixed time (plan), clamp gate = the plan clock stops until the measured finger force >= 20 N (the wait is reported), then the plan's clamp-confirm dwell, then vent.
Optional --perturb lat_mm,depth_mm,yaw_deg,height_mm: open-loop positioning error (the plan is NOT re-planned): the cabinet is moved relative to the robot by (lat along cabinet X, depth along cabinet Y), rotated about the robot z axis by yaw, and the lift joint offset by height.
Run (headless, one Isaac instance; videos to the external drive):
  nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_fast.json --record
Results: tests/results/sim_parallel_<variant>[<tag>].json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from isaac_common import *            # noqa: E402,F401
import numpy as np                    # noqa: E402
import tool_api                       # noqa: E402
from test_cabinet_grasp import (BOX, TARGETS, Cabinet, tool_vertices, aabb_dist, obb_dist, mat_from, set_matrix, quat_wxyz, angle_between,   # noqa: E402
                                SUCTION_TCP_COMP, GRIP_TCP, GRIP_STOP, G_NOM, VACUUM_DELAY_S)

DT = 1 / 240.0
PLANS = Path(__file__).resolve().parent.parent / 'data' / 'plans'
VIDEO_DEFAULT = Path('/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113')
U = '/World/D200/UpperAssembly/dual_arm_rig'
ARM_J = {s: [f'arm_{s}_joint{k}' for k in range(1, 7)] for s in ('left', 'right')}
SX_ROOT, GR_ROOT = f'{U}/arm_left/left_suction_tool', f'{U}/arm_right/right_gripper_tool'
SG = SX_ROOT + '/surface_gripper'


def load_plan():
    p = Path(ARGS.plan)
    plan = json.load(open(p if p.is_absolute() else PLANS / ARGS.plan))
    if ARGS.perturb:
        lat, dep, yaw, dz = [float(x) for x in ARGS.perturb.split(',')]
        Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Rp = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        d_ = Rcw @ np.array([lat / 1000.0, dep / 1000.0, 0.0])
        if ARGS.perturb_about == 'spine':
            Pw = Rcw @ np.array(plan['spine_c']) + tcw
            plan['cabinet_to_world'] = dict(R=(Rp @ Rcw).tolist(), t=(Rp @ (tcw + d_ - Pw) + Pw).tolist())
        else:
            plan['cabinet_to_world'] = dict(R=(Rp @ Rcw).tolist(), t=(Rp @ (tcw + d_)).tolist())
        if ARGS.height_mode == 'lift':
            plan['lift'] = [float(x) + dz / 1000.0 for x in (plan['lift'] if isinstance(plan['lift'], list) else [plan['lift'], plan['lift']])]
            for le in plan.get('lift_events', []):
                le['lift_from'] += dz / 1000.0
                le['lift_to'] += dz / 1000.0
        else:
            plan['robot_dz'] = dz / 1000.0
        plan['perturb'] = dict(lat_mm=lat, depth_mm=dep, yaw_deg=yaw, height_mm=dz, yaw_about=ARGS.perturb_about)
    return plan


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default='topdown_T2_v7_single130_parallel_fast.json', help='plan file in data/plans/ (or an absolute path)')
    ap.add_argument('--perturb', default='', help='lat_mm,depth_mm,yaw_deg,height_mm open-loop positioning error')
    ap.add_argument('--perturb-about', default='origin', choices=['origin', 'spine'], help='centre of the yaw error: the AMR origin (default) or the target spine (separates local rotation from lateral shift)')
    ap.add_argument('--height-mode', default='lift', choices=['lift', 'base'], help="height error: 'lift' = lift joint offset (default, used by the earlier studies), 'base' = the cabinet + cartons are shifted by -dz in the session (works for negative values, the lift joint is at its lower limit)")
    ap.add_argument('--tag', default='', help='suffix of the result / video names')
    ap.add_argument('--side-force', type=float, default=0.0, help='constant lateral force (N) on each immediate neighbour toward the target')
    ap.add_argument('--mu-cc', type=float, default=0.0, help='carton-carton friction override (0 = scene)')
    ap.add_argument('--mode', default='topdown', choices=['topdown', 'front'])
    ap.add_argument('--targets', default='T2')
    ap.add_argument('--yaw180', action='store_true')
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--header', action='store_true', help='also draw the top info bar (mode/shelf/time/parking/lift) on the videos; default: footer caption only')
    ap.add_argument('--video-dir', default=str(VIDEO_DEFAULT))
    ap.add_argument('--out', default='')
    ap.add_argument('--scene', default='cabinet_robot_test_scene_v7.usda', help='scene USD in usd/ (default: the suction-tool-v7 scene)')
    ap.add_argument('--plans-suffix', default='', help='unused (kept for symmetry)')
    ap.add_argument('--left-only', action='store_true', help='press, vacuum, pull, release + suction arm home only; skip the gripper steps 4a..7 (the right arm stays at home). Default off = unchanged')
    ap.add_argument('--views', default='3q,side,head', help="comma list of recorded views (opt-in; default 3q,side,head = unchanged output): 3q, side, head, wrist (left wrist Gemini 305 render camera as in tests/vision_sim_isaac.py: 1280x800, fx=fy=640)")
    ap.add_argument('--head-real-k', action='store_true', help="head view: set the real Gemini 336 colour intrinsics (fx=fy=1037.817 at 1920x1080 -> 85 deg HFOV, clip 0.1..6 m, as vision_sim_isaac.py) on the camera prim for this session (default: the model's 94 deg HFOV camera)")
    ap.add_argument('--clean', action='store_true', help='recorded views without the caption bar (for composed videos)')
    ap.add_argument('--no-tiled', action='store_true', help='do not write the tiled video')
    ap.add_argument('--save-frames-dir', default='', help="save a PNG of the wrist + head view at every plan event of kind 'scan_capture' (needs --record and the wrist / head views) into this directory")
    ap.add_argument('--clamp-diag', action='store_true', help="opt-in diagnostics (default off = output unchanged): log in the result JSON ('clamp_diag') both finger efforts + positions, pad buffer efforts, the carton centre in the gripper frame (lateral offset along the finger axis) at gripper-in-place / clamped, the finger contact impulses, the first finger to touch the carton and the right-arm joint tracking error during the clamp window")
    ap.add_argument('--vent-at-clamp', action='store_true', help='DIAGNOSTIC ONLY (default off): open the suction at the start of the gripper push instead of after the clamp is confirmed (tests whether the held suction pads steal clamp force)')
    ap.add_argument('--gui', action='store_true', help='show the run live in the Isaac Sim window (physics unchanged; not with --record)')
    ap.add_argument('--gui-speed', type=float, default=1.0, help='--gui playback speed vs real time (it cannot run faster than the physics)')
    ap.add_argument('--gui-hold', type=float, default=3.0, help='--gui: seconds to show the final pose of each target before the next one')
    ap.add_argument('--gui-close', action='store_true', help='--gui: exit after the last target instead of waiting for the window to be closed')
    ap.add_argument('--realism', default='', help="opt-in (random-shelf benchmark): json with 'mass_factor' {carton name: factor} applied to mass + inertia and optional 'mu_cc' (carton dynamic friction, static + 0.05, combine mode unchanged) of the target-shelf cartons before physics starts; stored in the result")
    args = ap.parse_args()
    ARGS = args
    if args.gui and args.record:
        ap.error('--gui and --record cannot be combined')
    app = start_app(headless=not args.gui, extra_exts=('isaacsim.robot.surface_gripper', 'omni.kit.viewport.utility', 'omni.replicator.core'))
    print('### STAGE_OPEN')
    apply_d200_physics_settings()
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
    from isaacsim.core.prims import Articulation
    from scipy.spatial.transform import Rotation as Rot
    from scipy.spatial import cKDTree
    from pxr import Usd
    stage, sim = open_scene(app, args.scene, DT)
    gui = GuiViewer(app, sim, args.gui_speed, dt=DT) if args.gui else None
    cab = Cabinet(stage)
    from pxr import UsdGeom as _UG
    dz_ops = [_UG.Xformable(stage.GetPrimAtPath(p_)).AddTranslateOp(opSuffix='heightErr') for p_ in ('/World/Cabinet', '/World/Cartons')]
    iface = tool_api.suction_interface()
    wf = stage.GetPrimAtPath('/World/D200/joints/world_fix')
    wf_pos0 = np.array(wf.GetAttribute('physics:localPos0').Get(), float)
    # ---- tool collision vertices (for clearances) and contact reporting on every robot body
    verts = {'SX': tool_vertices(stage, SX_ROOT), 'GR': tool_vertices(stage, GR_ROOT)}
    arm_verts = {}
    xc = UsdGeom.XformCache()
    for side in ('left', 'right'):
        for p_ in Usd.PrimRange(stage.GetPrimAtPath(f'{U}/arm_{side}')):
            if not (p_.HasAPI(UsdPhysics.CollisionAPI) and (p_.IsA(UsdGeom.Cube) or p_.IsA(UsdGeom.Cylinder))):
                continue
            if '/left_suction_tool' in str(p_.GetPath()) or '/right_gripper_tool' in str(p_.GetPath()):
                continue
            body = p_.GetParent()
            while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            Mrel = np.array(xc.ComputeRelativeTransform(p_, body)[0]).T
            if p_.IsA(UsdGeom.Cube):
                hs = float(UsdGeom.Cube(p_).GetSizeAttr().Get()) / 2
                g = np.array([[a, b, c_] for a in (-hs, 0, hs) for b in (-hs, 0, hs) for c_ in (-hs, 0, hs)])
            else:
                cy = UsdGeom.Cylinder(p_)
                r, hh = float(cy.GetRadiusAttr().Get()), float(cy.GetHeightAttr().Get()) / 2
                ax = {'X': 0, 'Y': 1, 'Z': 2}[str(cy.GetAxisAttr().Get())]
                g = []
                for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                    for hz in (-hh, 0, hh):
                        v = np.zeros(3)
                        o = [i for i in range(3) if i != ax]
                        v[o[0]], v[o[1]], v[ax] = r * np.cos(ang), r * np.sin(ang), hz
                        g.append(v)
                g = np.array(g + [[0, 0, 0]])
            sc = np.array(Mrel[:3, :3])
            arm_verts.setdefault(str(body.GetPath()), []).append(g @ Mrel[:3, :3].T + Mrel[:3, 3])
    arm_verts = {k: np.vstack(v) for k, v in arm_verts.items()}
    robot_bodies = []
    from pxr import Usd
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/D200')):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            robot_bodies.append(str(p.GetPath()))
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
    print('robot rigid bodies', len(robot_bodies), 'arm collision bodies', len(arm_verts), flush=True)
    contacts = {}
    DIAG = dict(step=0, imp={'left': np.zeros(3), 'right': np.zeros(3)}, impabs={'left': 0.0, 'right': 0.0}, first={}, tpath='')       # --clamp-diag only

    def on_contact(headers, data):
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            contacts[(a0, a1)] = contacts.get((a0, a1), 0) + 1
            if ARGS.clamp_diag and DIAG['tpath']:
                for fa, ot in ((a0, a1), (a1, a0)):
                    for side in ('left', 'right'):
                        if fa.startswith(f'{GR_ROOT}/finger_{side}') and ot.startswith(DIAG['tpath']):
                            DIAG['first'].setdefault(side, DIAG['step'])
                            try:
                                v = np.zeros(3)
                                for j_ in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                                    im = data[j_].impulse
                                    v += np.array([im[0], im[1], im[2]], float)
                                    DIAG['impabs'][side] += float(np.linalg.norm([im[0], im[1], im[2]]))
                                DIAG['imp'][side] += v
                            except Exception:
                                pass
    from omni.physx import get_physx_simulation_interface
    csub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    vdir = Path(args.video_dir)
    rec_tools = {}
    VIEWS = tuple(v.strip() for v in args.views.split(',') if v.strip())
    VSIZE = {v: (1280, 720) for v in VIEWS}
    VSIZE['wrist'] = (1280, 800)
    if args.record:
        import subprocess
        import omni.replicator.core as rep
        from PIL import Image, ImageDraw, ImageFont
        for nm, fl in (('RecCam3Q', 20.0), ('RecCamSide', 28.0)):
            cm = UsdGeom.Camera.Define(stage, f'/World/{nm}')
            cm.CreateFocalLengthAttr(fl)
            cm.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        HEADCAM = f'{U}/stand/gemini336L_camera_link/gemini336L_rgb'                  # real model camera: 94 deg HFOV (focal 16.785 mm / aperture 36 mm), 0.17 .. 20 m
        WRISTCAM = f'{SX_ROOT}/base/render_cam'
        if args.head_real_k:                                                          # as tests/vision_sim_isaac.py (session only, nothing saved)
            import charuco_calib_sim as cs_
            hc_ = stage.GetPrimAtPath(HEADCAM)
            Wh_, Hh_ = cs_.HEAD_CAM.size
            hc_.GetAttribute('focalLength').Set(float(cs_.HEAD_CAM.K[0, 0] / Wh_ * 36.0))
            hc_.GetAttribute('horizontalAperture').Set(36.0)
            hc_.GetAttribute('verticalAperture').Set(float(36.0 * Hh_ / Wh_))
            hc_.GetAttribute('clippingRange').Set(Gf.Vec2f(0.1, 6.0))
        if 'wrist' in VIEWS:                                                          # exactly as tests/vision_sim_isaac.py: Gemini 305 colour optical frame of the tool, 1280x800, fx = fy = 640
            import charuco_calib_sim as cs_
            Mframe_ = Gf.Matrix4d(stage.GetPrimAtPath(f'{SX_ROOT}/wrist_camera_color_optical_frame').GetAttribute('xformOp:transform').Get())
            Rx180_ = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180.0))
            cm_ = UsdGeom.Camera.Define(stage, WRISTCAM)
            UsdGeom.Xformable(cm_).AddTransformOp().Set(Rx180_ * Mframe_)
            Ww_, Hw_ = cs_.WRIST_CAM.size
            cm_.CreateFocalLengthAttr(10.0)
            cm_.CreateHorizontalApertureAttr(10.0 * Ww_ / cs_.WRIST_CAM.K[0, 0])
            cm_.CreateVerticalApertureAttr(10.0 * Hw_ / cs_.WRIST_CAM.K[0, 0])
            cm_.CreateClippingRangeAttr(Gf.Vec2f(0.07, 2.0))
        cam_paths = {'3q': '/World/RecCam3Q', 'side': '/World/RecCamSide', 'head': HEADCAM, 'wrist': WRISTCAM}
        rec_tools['rp'] = {v: rep.create.render_product(cam_paths[v], VSIZE[v]) for v in VIEWS}
        rec_tools['ann'] = {}
        for v, rpd in rec_tools['rp'].items():
            a = rep.AnnotatorRegistry.get_annotator('rgb')
            a.attach([rpd])
            rec_tools['ann'][v] = a
        rec_tools['rep'] = rep
        rec_tools['font'] = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
        rec_tools['font_s'] = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
        vdir.mkdir(parents=True, exist_ok=True)
    results = {'mode': args.mode, 'runs': [], 'cabinet_clear_mm': {k: cab.clear[k] * 1000 for k in cab.clear}}

    def run_target(tname):
        shelf, box, which = TARGETS[tname]
        t_wall0 = time.time()
        plan = load_plan()
        if plan.get('shelf_sections'):                                   # opt-in (shelf sections study): the plan names its own target carton (any shelf level)
            shelf, box, which = plan['shelf'], plan['box'], plan['carton']
        h, l, t = BOX[box]
        SEQ = plan['sequence']
        name, tpath, Mc = cab.pick(shelf, box, which)
        assert name == plan['carton'], (name, plan['carton'])
        c = Mc[:3, 3]
        spine_y = c[1] - l / 2
        PULL = plan['pull_m']
        lifts = plan['lift'] if isinstance(plan['lift'], list) else [plan['lift'], plan['lift']]
        sim.stop()
        # ---------- place the robot: world -> cabinet frame (plan['cabinet_to_world'] = cabinet pose in the robot world frame)
        Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
        Rrc, trc = Rcw.T, -Rcw.T @ tcw                                   # robot (D200 footprint) pose in the cabinet frame
        for o_ in dz_ops:
            o_.Set(Gf.Vec3d(0.0, 0.0, -plan.get('robot_dz', 0.0)))
        Trc = np.eye(4)
        Trc[:3, :3], Trc[:3, 3] = Rrc, trc
        set_matrix(stage.GetPrimAtPath('/World/D200'), mat_from(Rrc, trc))
        wf.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*[float(x) for x in (Rrc @ wf_pos0 + trc)]))
        w, x, y, z = quat_wxyz(Rrc)
        wf.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        for jn, v in (('lift_joint', lifts[0]), ('slider_left_joint', plan['slider_left']), ('slider_right_joint', plan['slider_right'])):
            jp = stage.GetPrimAtPath(f'{U}/Joints/{jn}')
            jp.GetAttribute('state:linear:physics:position').Set(float(v))
            jp.GetAttribute('drive:linear:physics:targetPosition').Set(float(v))
        realism = None
        if args.realism:
            realism = json.load(open(args.realism))
            for nm_, pth_, _M in cab.cartons[shelf]:
                fac_ = float(realism['mass_factor'].get(nm_, 1.0))
                pr_ = stage.GetPrimAtPath(pth_)
                for an_ in ('physics:mass', 'physics:diagonalInertia'):
                    at_ = pr_.GetAttribute(an_)
                    at_.Set(at_.Get() * fac_)
                if realism.get('mu_cc'):                                    # combine mode stays 'average': carton-carton = mu, the shelf ('min') rule is kept
                    mp_ = stage.GetPrimAtPath(pth_ + '/Physics/cardboard')
                    mp_.GetAttribute('physics:dynamicFriction').Set(float(realism['mu_cc']))
                    mp_.GetAttribute('physics:staticFriction').Set(float(realism['mu_cc']) + 0.05)
                if nm_ == name:
                    realism['target_mass_kg'] = float(pr_.GetAttribute('physics:mass').Get())
        tool_api.set_vacuum_level(stage, SG, 50.0)
        co_phys, _ = tool_api.physical_limits(stage, SG)
        contacts.clear()
        sim.initialize_physics()
        sim.play()
        art = Articulation('/World/D200/base_link')
        art.initialize()
        dofs = {n: i for i, n in enumerate(art.dof_names)}
        arm_idx = {s: np.array([dofs[n] for n in ARM_J[s]]) for s in ARM_J}
        il, ir = dofs['arm_right_finger_left_joint'], dofs['arm_right_finger_right_joint']
        pad_dofs = [dofs[f'arm_left_pad_{i}_buffer_joint'] for i in (1, 2, 3)]
        lift_i = dofs['lift_joint']
        sl_i, sr_i = dofs['slider_left_joint'], dofs['slider_right_joint']          # used only by plans with a 'two_stop' base move
        tgt = np.array(art.get_joint_positions()[0], float)
        tgt[il] = tgt[ir] = 0.024
        art.set_joint_position_targets(tgt.reshape(1, -1))
        efforts_lim = {}
        for s in ARM_J:
            for n in ARM_J[s]:
                efforts_lim[n] = float(stage.GetPrimAtPath(f'{U}/Joints/{n}').GetAttribute('drive:angular:physics:maxForce').Get())
        import omni.physics.tensors as pt
        sview = pt.create_simulation_view('numpy')
        rbv = sview.create_rigid_body_view(f'/World/Cartons/Shelf_0{shelf}/*')

        class _SV:
            prim_paths = rbv.prim_paths

            @staticmethod
            def get_world_poses():
                tr = np.array(rbv.get_transforms())
                return tr[:, :3], np.column_stack([tr[:, 6], tr[:, 3], tr[:, 4], tr[:, 5]])
        shelf_view = _SV()
        paths = [str(p) for p in shelf_view.prim_paths]
        ti = paths.index(tpath)
        pos0, q0 = [np.array(a, float) for a in shelf_view.get_world_poses()]
        order = np.argsort(pos0[:, 0])
        rank = list(order).index(ti)
        near = [int(order[r]) for r in range(max(0, rank - 6), min(len(order), rank + 7)) if r != rank]
        adj = [int(order[r]) for r in (rank - 2, rank - 1, rank + 1, rank + 2) if 0 <= r < len(order)]
        if args.mu_cc > 0:
            for _nm, _pth, _M in cab.cartons[shelf]:
                _p = stage.GetPrimAtPath(_pth + '/Physics/cardboard')
                _p.GetAttribute('physics:dynamicFriction').Set(float(args.mu_cc))
                _p.GetAttribute('physics:staticFriction').Set(float(args.mu_cc) + 0.05)
                _p.GetAttribute('physxMaterial:frictionCombineMode').Set('min' if args.mu_cc > 0.25 else 'max')
        side_F = np.zeros((len(paths), 3), np.float32)
        if args.side_force:
            side_F[int(order[rank - 1])] = (args.side_force, 0, 0)
            side_F[int(order[rank + 1])] = (-args.side_force, 0, 0)
        mon = tool_api.SuctionLimitMonitor(art, iface, SG, co_phys, pad_dofs=pad_dofs).attach()
        links = [str(x) for x in art._physics_view.link_paths[0]]
        M = dict(pull_out_mm=PULL * 1000, target=tname, shelf=shelf, box=box, which=which, variant=SEQ, mode=args.mode, thickness_mm=t * 1000,
                 clear_height_mm=cab.clear[shelf] * 1000, carton_path=tpath, vacuum_kpa=50.0, steps={}, notes=[],
                 parking=dict(d_mm=plan['d'] * 1000, lateral_mm=plan['lat'] * 1000, lift_m=plan['lift'], slider_left_m=plan['slider_left'], slider_right_m=plan['slider_right']))
        trk = dict(nb_disp=0.0, nb_tilt=0.0, shelf_disp=0.0, tgt_tilt=0.0, tgt_dz=0.0, tilt_x_max=0.0, tilt_x_min=0.0, clr={}, phase='start', clr_phase={}, jerr=0.0, jerr_phase={}, jerr_seg={}, eff={}, eff_phase={}, eff_seg={}, xarm=9.9)

        def link_pose(path):
            i = links.index(path)
            tr = np.array(art._physics_view.get_link_transforms()[0][i])
            return tr[:3].copy(), np.array([tr[6], tr[3], tr[4], tr[5]])

        def sample(do_clear=True):
            pos, qq = [np.array(a, float) for a in shelf_view.get_world_poses()]
            d = np.linalg.norm(pos - pos0, axis=1)
            trk['nb_disp'] = max(trk['nb_disp'], max([d[i] for i in adj] + [0.0]))
            others = [i for i in range(len(paths)) if i != ti]
            trk['shelf_disp'] = max(trk['shelf_disp'], float(d[others].max()))
            trk['nb_tilt'] = max(trk['nb_tilt'], max([angle_between(q0[i], qq[i]) for i in adj] + [0.0]))
            trk['tgt_tilt'] = max(trk['tgt_tilt'], angle_between(q0[ti], qq[ti]))
            trk['tgt_dz'] = max(trk['tgt_dz'], float(pos[ti][2] - pos0[ti][2]))
            rv_ = (Rot.from_quat([qq[ti][1], qq[ti][2], qq[ti][3], qq[ti][0]]) * Rot.from_quat([q0[ti][1], q0[ti][2], q0[ti][3], q0[ti][0]]).inv()).as_rotvec()
            trk['tilt_x_max'] = max(trk['tilt_x_max'], float(np.degrees(rv_[0])))          # rotation about the shelf-edge axis (+ = nose down)
            trk['tilt_x_min'] = min(trk['tilt_x_min'], float(np.degrees(rv_[0])))
            if not do_clear:
                return
            ptsd = {}
            groups = dict(verts)
            for tl, vs in list(groups.items()) + [('ARM', arm_verts)]:
                pts_all = []
                for b, pv in vs.items():
                    pw, qw = link_pose(b)
                    Rb = Rot.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()
                    pts_all.append(pv @ Rb.T + pw)
                P = np.vstack(pts_all)
                ptsd[tl] = P
                above, below = f'Shelf_0{shelf + 1}', f'Shelf_0{shelf}'
                cats = {'shelf_above': aabb_dist(P, *cab.boxes[above]).min(), 'shelf_below': aabb_dist(P, *cab.boxes[below]).min(),
                        'walls_trim_back': min(aabb_dist(P, *cab.boxes[k]).min() for k in ('Body_Left', 'Body_Right', 'Body_Back', 'FrontTrim_Left', 'FrontTrim_Right'))}
                nbd = []
                for i in near:
                    Ri = Rot.from_quat([qq[i][1], qq[i][2], qq[i][3], qq[i][0]]).as_matrix()
                    hh, ll, tt = BOX[paths[i].split('/')[-1].rsplit('_', 1)[0]]
                    nbd.append(obb_dist(P, pos[i], Ri, np.array([hh / 2, ll / 2, tt / 2])).min())
                cats['neighbours'] = min(nbd) if nbd else 9.9
                if tl == 'GR':
                    cats['to_other_tool'] = float(cKDTree(ptsd['SX'][::2]).query(P[::2])[0].min())
                for k, v in cats.items():
                    key = f'{tl}.{k}'
                    trk['clr'][key] = min(trk['clr'].get(key, 9.9), float(v))
                    ph = trk['clr_phase'].setdefault(trk['phase'], {})
                    ph[key] = min(ph.get(key, 9.9), float(v))
        step_i = [0]
        cap = ['']
        rec = {'on': False, 'procs': {}, 'n': 0}

        def say(txt):
            cap[0] = txt
            if gui:
                gui.caption(f'{tname}: {txt}')

        def look_at_M(eye, tgp):
            f = tgp - eye
            f = f / np.linalg.norm(f)
            sx_ = np.cross(f, [0, 0, 1.0])
            sx_ /= np.linalg.norm(sx_)
            u = np.cross(sx_, f)
            return mat_from(np.column_stack([sx_, u, -f]), eye)

        def rec_frame(extra=None):
            rep_ = rec_tools['rep']
            rep_.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
            imgs = {}
            for v, ann in rec_tools['ann'].items():
                d = ann.get_data()
                img = Image.fromarray(np.ascontiguousarray(d[..., :3]))
                if args.save_frames_dir and extra is None and rec.get('save_tag') and v in ('wrist', 'head'):
                    Path(args.save_frames_dir).mkdir(parents=True, exist_ok=True)
                    img.save(Path(args.save_frames_dir) / f"{rec['save_tag']}_{v}.png")
                if not args.clean:
                    Wv, Hv = VSIZE[v]
                    dr = ImageDraw.Draw(img, 'RGBA')
                    dr.rectangle([0, Hv - 52, Wv, Hv], fill=(0, 0, 0, 150))
                    if args.header:
                        dr.rectangle([0, 0, 1280, 64], fill=(0, 0, 0, 150))
                        lf = lift_now()
                        head = f"{args.mode.upper()}  |  shelf {shelf} (clear {cab.clear[shelf] * 1000:.0f} mm)  |  {box} {t * 1000:.0f} mm  |  vacuum -{M['vacuum_kpa']:.0f} kPa  |  {M['variant']}  |  {tname}"
                        dr.text((12, 8), head, font=rec_tools['font_s'], fill=(255, 255, 255, 255))
                        dr.text((12, 34), f"t = {step_i[0] / 240.0:5.1f} s  |  parking d = {plan['d'] * 1000:.0f} mm  |  lift = {lf:+.3f} m  |  view: {dict(zip(('3q', 'side', 'head', 'wrist'), ('3/4 front-left', 'side close-up', 'head camera gemini336L_rgb', 'left wrist camera')))[v]}",
                                font=rec_tools['font_s'], fill=(200, 200, 200, 255))
                    dr.text((12, Hv - 44), extra[0] if extra else cap[0], font=rec_tools['font'], fill=(255, 220, 80, 255) if not extra else extra[1])
                imgs[v] = img
                rec['procs'][v].stdin.write(img.tobytes())
            rec['save_tag'] = None
            if 'tiled' in rec['procs']:
                tile = Image.new('RGB', (1920, 720))
                tile.paste(imgs['3q'], (0, 0))
                tile.paste(imgs['side'].resize((640, 360)), (1280, 0))
                tile.paste(imgs['head'].resize((640, 360)), (1280, 360))
                rec['procs']['tiled'].stdin.write(tile.tobytes())
            rec['n'] += 1
            if rec['n'] in (1, 400):
                pass

        def lift_now():
            return float(art.get_joint_positions()[0][lift_i])

        def step(n=1):
            for _ in range(n):
                art.set_joint_position_targets(tgt.reshape(1, -1))
                DIAG['step'] = step_i[0] + 1
                for sd_ in ('left', 'right'):
                    DIAG['imp'][sd_] = np.zeros(3)
                    DIAG['impabs'][sd_] = 0.0
                sim.step(render=False)
                step_i[0] += 1
                if ARGS.clamp_diag and dg['on'] and step_i[0] % 2 == 0:
                    diag_sample()
                if step_i[0] % 3 == 0:                             # tracking error / effort bookkeeping (80 Hz)
                    qm = np.array(art.get_joint_positions()[0], float)
                    ef = np.array(art.get_measured_joint_efforts()[0], float)
                    for s in ARM_J:
                        e = float(np.max(np.abs(qm[arm_idx[s]] - tgt[arm_idx[s]])))
                        trk['jerr'] = max(trk['jerr'], e)
                        trk['jerr_phase'][trk['phase']] = max(trk['jerr_phase'].get(trk['phase'], 0.0), e)
                        kk_ = s + ':' + cur_seg[s]
                        trk['jerr_seg'][kk_] = max(trk['jerr_seg'].get(kk_, 0.0), e)
                        for k, n_ in enumerate(ARM_J[s]):
                            fr = abs(ef[arm_idx[s][k]]) / efforts_lim[n_]
                            trk['eff'][n_] = max(trk['eff'].get(n_, 0.0), float(abs(ef[arm_idx[s][k]])))
                            trk['eff_seg'][kk_] = max(trk['eff_seg'].get(kk_, 0.0), float(fr))
                    trk['lift_err'] = max(trk.get('lift_err', 0.0), float(abs(qm[lift_i] - tgt[lift_i])))
                if step_i[0] % 6 == 0:
                    sample()
                if rec['on'] and step_i[0] % 8 == 0:
                    rec_frame()
                if gui:
                    gui.tick(step_i[0])
        trk['seg'] = 'start'
        cur_seg = {'left': 'idle', 'right': 'idle'}

        def run_traj(arm, seg):
            """drive the 6 joints of `arm` along the time-parametrised segment (q0 -> q(t)), then hold the final value"""
            trk['seg'] = seg['name']
            ts = np.array(seg['t'])
            qs = np.vstack([seg['q0'], np.array(seg['q'])])
            tt = np.concatenate([[0.0], ts])
            T = float(tt[-1])
            n = int(np.ceil(T / DT))
            lf0, lf1 = seg.get('lift_from'), seg.get('lift_to')                # optional: the segment is made by the robot LIFT joint (cosine ease over T); absent in all older plans
            for k in range(1, n + 1):
                tc = k * DT
                tgt[arm_idx[arm]] = [np.interp(min(tc, T), tt, qs[:, j]) for j in range(6)]
                if lf1 is not None:
                    tgt[lift_i] = lf0 + (lf1 - lf0) * 0.5 * (1 - np.cos(np.pi * min(tc, T) / T))
                step(1)
            tgt[arm_idx[arm]] = qs[-1]
            if lf1 is not None:
                tgt[lift_i] = lf1

        def ramp_lift(v, speed=0.1):
            a = float(tgt[lift_i])
            n = max(1, int(abs(v - a) / speed / DT))
            for k in range(n):
                tgt[lift_i] = a + (v - a) * (k + 1) / n
                step(1)
            trk['lift_err_end'] = float(abs(lift_now() - v))

        def fingers(q):
            tgt[il] = tgt[ir] = q

        def close_profile(q_from, q_to, push):
            for q in tool_api.finger_target_profile(q_from, q_to, DT, push=push):
                fingers(q)
                step(1)

        def carton_pose():
            pos, qq = [np.array(a, float) for a in shelf_view.get_world_poses()]
            return pos[ti].copy(), qq[ti].copy()

        def gripper_frame():
            pw, qw = link_pose(GR_ROOT + '/base')
            return pw, Rot.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()

        def rel_to_gripper():
            pw, Rg_ = gripper_frame()
            return Rg_.T @ (carton_pose()[0] - pw)
        dg = dict(on=False, t0=None, rows=[], snaps={}, base0=None)

        def finger_frame_x():
            """x (finger closing axis, gripper base frame) of the two finger bodies and of the carton centre, metres"""
            pw, Rg_ = gripper_frame()
            out = {}
            for sd_ in ('left', 'right'):
                try:
                    fp_ = link_pose(GR_ROOT + f'/finger_{sd_}')[0]
                    out[sd_] = float((Rg_.T @ (fp_ - pw))[0])
                except Exception:
                    out[sd_] = None
            rel = Rg_.T @ (carton_pose()[0] - pw)
            return out, rel

        def diag_snapshot(label):
            if not args.clamp_diag:
                return
            fx, rel = finger_frame_x()
            qq_ = art.get_joint_positions()[0]
            mid = None if None in fx.values() else 0.5 * (fx['left'] + fx['right'])
            dg['snaps'][label] = dict(t_sim=step_i[0] / 240.0 - 1.5, carton_in_gripper_frame_mm=(rel * 1000).tolist(), finger_body_x_mm={k_: (None if v is None else v * 1000) for k_, v in fx.items()},
                                      pad_midpoint_x_mm=None if mid is None else mid * 1000, lateral_offset_nominal_centre_mm=float(rel[0] * 1000),
                                      lateral_offset_vs_pad_midpoint_mm=None if mid is None else float((rel[0] - mid) * 1000),
                                      finger_q_mm=dict(left=float(qq_[il] * 1000), right=float(qq_[ir] * 1000)), finger_tgt_mm=dict(left=float(tgt[il] * 1000), right=float(tgt[ir] * 1000)),
                                      suction=tool_api.suction_status(iface, SG), carton_pos_m=carton_pose()[0].tolist())

        def diag_sample():
            tcl = step_i[0] / 240.0 - 1.5 - dg['t0']
            if tcl > 3.6:
                dg['on'] = False
                return
            ef = np.array(art.get_measured_joint_efforts()[0], float)
            qm = np.array(art.get_joint_positions()[0], float)
            fx, rel = finger_frame_x()
            pw, Rg_ = gripper_frame()
            if dg['base0'] is None:
                dg['base0'] = pw.copy()
            fl = (Rg_.T @ (DIAG['imp']['left'] / DT))[0]
            fr = (Rg_.T @ (DIAG['imp']['right'] / DT))[0]
            dg['rows'].append(dict(t=round(tcl, 4), q_l_mm=round(float(qm[il] * 1000), 4), q_r_mm=round(float(qm[ir] * 1000), 4), eff_l_N=round(float(ef[il]), 3), eff_r_N=round(float(ef[ir]), 3),
                                   pad_eff_N=[round(float(ef[d_]), 3) for d_ in pad_dofs], carton_rel_mm=[round(float(x * 1000), 3) for x in rel],
                                   finger_x_mm=[None if fx[k_] is None else round(fx[k_] * 1000, 3) for k_ in ('left', 'right')],
                                   contact_Fx_N=dict(left=round(float(fl), 3), right=round(float(fr), 3)), contact_Fabs_N=dict(left=round(DIAG['impabs']['left'] / DT, 3), right=round(DIAG['impabs']['right'] / DT, 3)),
                                   right_arm_jerr_rad=[round(float(qm[j_] - tgt[j_]), 6) for j_ in arm_idx['right']], gripper_base_shift_mm=[round(float(x * 1000), 3) for x in (pw - dg['base0'])],
                                   suction=tool_api.suction_status(iface, SG)))
        S = M['steps']
        if args.record:
            import subprocess
            ctr = c.copy()
            Mcam = {'RecCam3Q': look_at_M(np.array([c[0] - 1.45, -1.95, c[2] + 0.75]), np.array([c[0] + 0.05, -0.30, c[2] - 0.15])),
                    'RecCamSide': look_at_M(np.array([c[0] - 0.45, spine_y - 0.35, c[2] + 0.15]), np.array([c[0], spine_y - 0.04, c[2] + 0.02]))}
            for nm, Mm in Mcam.items():
                set_matrix(stage.GetPrimAtPath(f'/World/{nm}'), Mm)
            for _ in range(8):
                rec_tools['rep'].orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
            base_name = f"parallel_{tname}_{plan['variant']}{args.tag}"
            vids = {}
            tiled_ok = all(v in VIEWS for v in ('3q', 'side', 'head')) and not args.no_tiled
            for v, size, suffix in [(v_, '%dx%d' % VSIZE[v_], v_) for v_ in VIEWS] + ([('tiled', '1920x720', 'tiled')] if tiled_ok else []):
                out_mp4 = vdir / f'{base_name}_{suffix}.mp4'
                vids[v] = str(out_mp4)
                rec['procs'][v] = subprocess.Popen(['/usr/bin/ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', '30', '-i', '-',
                                                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', str(out_mp4)], stdin=subprocess.PIPE)
            rec['on'] = True
            M['videos'] = vids
        if gui:
            gui.look(np.array([c[0] - 1.45, -1.95, c[2] + 0.75]), np.array([c[0] + 0.05, -0.30, c[2] - 0.15]))      # same as the 3/4 video view
            gui.reset()        # ======================================================================= PARALLEL TIMELINE (both arms on one clock)
        say('settle (cartons drop 1 mm onto the shelf, arms hold home)')
        trk['phase'] = '0_settle'
        step(int(1.5 / DT))
        sample()
        pos0, q0 = [np.array(a, float) for a in shelf_view.get_world_poses()]
        trk.update(nb_disp=0.0, nb_tilt=0.0, shelf_disp=0.0, tgt_tilt=0.0, tgt_dz=0.0, tilt_x_max=0.0, tilt_x_min=0.0)
        c0, cq0 = carton_pose()
        edge_y = cab.front_edge_y
        R0_ = Rot.from_quat([cq0[1], cq0[2], cq0[3], cq0[0]])

        def carton_tilt_x():
            q_ = carton_pose()[1]
            return float(np.degrees((Rot.from_quat([q_[1], q_[2], q_[3], q_[0]]) * R0_.inv()).as_rotvec()[0]))

        def carton_state(label):
            p_, q_ = carton_pose()
            return dict(label=label, t_sim=step_i[0] / 240.0 - 1.5, y_mm=float(p_[1] * 1000), z_mm=float(p_[2] * 1000), com_margin_to_shelf_edge_mm=float((p_[1] - edge_y) * 1000), tilt_x_deg=carton_tilt_x(), tilt_total_deg=angle_between(cq0, q_))
        tl_states = [carton_state('start (after settle)')]
        SEGS = {a: plan['arms'][a] for a in ('left', 'right')}
        for a_ in SEGS:
            for sg in SEGS[a_]:
                sg['_tt'] = np.concatenate([[0.0], sg['t']])
                sg['_qq'] = np.vstack([sg['q0'], np.array(sg['q'])])
        EV = sorted(plan['events'] + [dict(t=plan['times']['t_extract0'] - 0.01, kind='snap_extract'), dict(t=plan['times']['t_clamp_end'], kind='gate_clamp')], key=lambda e: (e['t'], e['kind'] != 'gate_clamp'))
        T_ = plan['times']
        fq0 = plan['q_f0']
        tgt[il] = tgt[ir] = fq0
        fin = dict(started=[False] * len(plan['fingers']), prof=[], k=0)
        meas = {}
        gate = dict(active=False, since=None, waited=0.0, ok=None)
        clamp_series = []
        evi = 0
        k = 0
        tshift = 0.0
        sim_ev_t = {}
        say('both arms leave home: left to the cabinet, right to the waiting pose above the grasp')
        trk['phase'] = '1_transits_approach'
        S = M['steps']

        def tgt_err_rows(prefix):
            return {k_: v for k_, v in trk['jerr_seg'].items() if k_.startswith(prefix)}

        def contacts_gr_target():
            n_ = 0
            for (a0, a1), cnt in contacts.items():
                if a0 and a1 and ((a0.startswith(GR_ROOT) and a1.startswith(tpath)) or (a1.startswith(GR_ROOT) and a0.startswith(tpath))):
                    n_ += cnt
            return n_

        def finger_forces():
            ef_ = art.get_measured_joint_efforts()[0]
            return float(abs(ef_[il])), float(abs(ef_[ir]))

        def finger_force():
            # clamp force = MEAN of both fingers (operator 2026-12-15). One drive + mimic: left + right = 2 x 24.3 N; while the suction still
            # holds the carton it takes a side load, which splits the force unevenly (L4 left: 19.1 / 29.5 N), so one finger alone is not the grip force.
            # The real LEHF20 also reports one pushing force for the gripper, not per finger.
            fl_, fr_ = finger_forces()
            return 0.5 * (fl_ + fr_)

        def handle(e):
            kd = e['kind']
            sim_ev_t[f"{kd}@{e['t']:.2f}"] = step_i[0] / 240.0 - 1.5
            if kd == 'scan_capture':                                    # scan plans only: save the wrist + head frame of the next recorded frame
                if rec['on'] and args.save_frames_dir:
                    rec['save_tag'] = e['tag']
                    from pxr import Usd as _Usd
                    xf_ = lambda pth: np.array(UsdGeom.Xformable(stage.GetPrimAtPath(pth)).ComputeLocalToWorldTransform(_Usd.TimeCode.Default())).T
                    T_iw_robot = xf_('/World/D200')
                    Dflip = np.diag([1.0, -1.0, -1.0, 1.0])
                    qm_ = np.array(art.get_joint_positions()[0], float)
                    rec.setdefault('scan_log', []).append(dict(tag=e['tag'], t_plan=e['t'], t_sim=step_i[0] / 240.0 - 1.5, lift_m=lift_now(), q_left_meas=qm_[arm_idx['left']].tolist(), q_left_cmd=tgt[arm_idx['left']].tolist(),
                                                               T_robot_cam_wrist=(np.linalg.inv(T_iw_robot) @ xf_(f'{SX_ROOT}/base/render_cam') @ Dflip).tolist(),
                                                               T_robot_cam_head=(np.linalg.inv(T_iw_robot) @ xf_(f'{U}/stand/gemini336L_camera_link/gemini336L_rgb') @ Dflip).tolist(), T_iw_robot=T_iw_robot.tolist()))
                    meas.setdefault('scan', []).append(rec['scan_log'][-1])
            elif kd == 'label':
                say(e['text'])
                trk['phase'] = f"{len(trk['clr_phase']) + 2}_{e['text'][:22]}"
            elif kd == 'check_press':
                comp = [-float(art.get_joint_positions()[0][d_]) * 1000 for d_ in pad_dofs]
                pushed = float((carton_pose()[0] - c0)[1] * 1000)
                S['1_press'] = dict(compression_mm=comp, carton_pushed_back_mm=pushed, travel_past_contact_mm=float(np.mean(comp) + pushed),
                                    ok=(0.0 <= pushed <= 6.0 and abs(np.mean(comp) + pushed - 5.0) <= 1.5 and all(x >= -0.5 for x in comp)))
                meas['y_press'] = float(carton_pose()[0][1])
            elif kd == 'suction_close':
                say(e.get('text', 'vacuum on'))
                tool_api.suction_close(iface, SG)
            elif kd == 'check_vacuum':
                stt, objs = tool_api.suction_status(iface, SG), list(iface.get_gripped_objects(SG))
                S['2_vacuum'] = dict(status=stt, gripped=objs, ok=(stt == 'Closed' and len(objs) == 1 and objs[0].startswith(tpath)), gate_s=float(e['t'] - T_['t_press']))
                say('vacuum gate passed: suction pulls the carton out 130 mm')
                trk['phase'] = '3_pull'
                meas['y_start'] = float(carton_pose()[0][1])
            elif kd == 'check_pull':
                net_disp = (c0[1] - float(carton_pose()[0][1])) * 1000
                disp = (meas['y_start'] - float(carton_pose()[0][1])) * 1000
                S['3_pull'] = dict(carton_disp_mm=disp, carton_net_disp_from_rest_mm=net_disp, status=tool_api.suction_status(iface, SG), monitor_tripped=mon.tripped_at, monitor_max_pad_tension_N=mon.max_tension,
                                   coaxial_limit_per_pad_N=co_phys, neighbour_disp_mm=trk['nb_disp'] * 1000, neighbour_tilt_deg=trk['nb_tilt'], carton_yaw_tilt_deg=angle_between(cq0, carton_pose()[1]),
                                   arm_joint_err_max_rad_during_pull=trk['jerr_seg'].get('left:L3 pull', 0.0), pull_speed_mm_s=plan['params']['v_pull'] * 1000,
                                   ok=abs(net_disp - PULL * 1000) <= 3.0 and tool_api.suction_status(iface, SG) == 'Closed' and trk['nb_disp'] < 0.003 and mon.tripped_at is None)
                tl_states.append(carton_state('pulled, suction on'))
                meas['c_pull'] = carton_pose()[0]
                trk['phase'] = '4_gripper_descent_clamp'
            elif kd == 'check_approach':
                c_app = carton_pose()[0]
                S['4a_approach'] = dict(carton_shift_mm=float(np.linalg.norm(c_app - meas['c_pull']) * 1000), neighbour_disp_mm=trk['nb_disp'] * 1000, gripper_carton_contacts_before_clamp=contacts_gr_target(),
                                        ok=np.linalg.norm(c_app - meas['c_pull']) < 0.002 and contacts_gr_target() == 0)
                tl_states.append(carton_state('gripper in place (before clamp)'))
                diag_snapshot('gripper_in_place')
                meas['c_before_clamp'] = c_app
            elif kd == 'gate_clamp':
                gate.update(active=True, since=step_i[0] / 240.0)
            elif kd == 'check_clamp':
                qq_ = art.get_joint_positions()[0]
                gap = 0.008 + qq_[il] + qq_[ir]
                c_clamped = carton_pose()[0]
                S['4b_clamp'] = dict(gap_mm=float(gap * 1000), gap_error_mm=float((gap - t) * 1000), carton_shift_during_close_mm=float(np.linalg.norm(c_clamped - meas['c_before_clamp']) * 1000),
                                     finger_effort_N=finger_force(), finger_effort_mean_of_both=True,
                                     finger_effort_left_N=finger_forces()[0], finger_effort_right_N=finger_forces()[1], force_gate_wait_s=gate['waited'], ok=abs(gap - t) <= 0.001 and gap > 0.0085 and gate['ok'] is True)
                tl_states.append(carton_state('clamped'))
                diag_snapshot('clamped')
                trk['phase'] = '5_vent'
            elif kd == 'suction_open':
                say('vent: suction off after the clamp is confirmed')
                meas['c_vent'] = carton_pose()[0]
                tool_api.suction_open(iface, SG)
            elif kd == 'check_release':
                sh = float(np.linalg.norm(carton_pose()[0] - meas['c_vent']) * 1000)
                S['5_release_after_clamp'] = dict(status=tool_api.suction_status(iface, SG), carton_shift_mm=sh, max_tilt_x_so_far_deg=trk['tilt_x_max'], ok=(tool_api.suction_status(iface, SG) == 'Open' and sh < 2.0))
                tl_states.append(carton_state('suction off (gripper clamped)'))
                trk['phase'] = '6_retract_extract_lift'
            elif kd == 'snap_extract':
                meas['rel_ref'] = rel_to_gripper()
                meas['cz0'], meas['cy0'] = float(carton_pose()[0][2]), float(carton_pose()[0][1])
                meas['gy0'] = float(gripper_frame()[0][1])
            elif kd == 'check_extract':
                cy1, gy1 = float(carton_pose()[0][1]), float(gripper_frame()[0][1])
                rel1 = rel_to_gripper()
                ext = next(s for s in SEGS['right'] if s['name'].startswith('R4'))
                S['6_extract'] = dict(carton_travel_mm=float((meas['cy0'] - cy1) * 1000), gripper_travel_mm=float((meas['gy0'] - gy1) * 1000), slip_mm=float(np.linalg.norm(rel1 - meas['rel_ref']) * 1000),
                                      carton_lift_max_mm=float(trk['tgt_dz'] * 1000), neighbour_disp_mm=trk['nb_disp'] * 1000, neighbour_tilt_deg=trk['nb_tilt'], carton_rotation_deg=trk['tgt_tilt'],
                                      carton_rear_end_y_mm=float((carton_pose()[0][1] + l / 2) * 1000), shelf_front_edge_y_mm=float(edge_y * 1000), arm_joint_err_max_rad=trk['jerr_seg'].get('right:' + ext['name'], 0.0),
                                      extract_speed_mm_s=plan['params']['v_ext'] * 1000,
                                      ok=abs((meas['cy0'] - cy1) - (meas['gy0'] - gy1)) < 0.002 and np.linalg.norm(rel1 - meas['rel_ref']) < 0.002 and trk['tgt_dz'] < 0.002 and trk['nb_disp'] < 0.003 and trk['nb_tilt'] < 5.0)
                tl_states.append(carton_state('extracted'))
            elif kd == 'check_lift':
                cz2 = float(carton_pose()[0][2])
                rel2 = rel_to_gripper()
                lift_mm = (plan['lift_events'][-1]['lift_to'] - plan['lift_events'][-1]['lift_from']) * 1000          # 50, or the plan's own lift (MEDBOX_LIFT_MM); same +-2 mm
                S['7_lift50'] = dict(lift_planned_mm=float(lift_mm), carton_rise_mm=float((cz2 - meas['cz0']) * 1000), slip_mm_total=float(np.linalg.norm(rel2 - meas['rel_ref']) * 1000), carton_rotation_deg=trk['tgt_tilt'],
                                     carton_rotation_final_deg=angle_between(cq0, carton_pose()[1]),
                                     ok=abs((cz2 - meas['cz0']) * 1000 - lift_mm) <= 2.0 and np.linalg.norm(rel2 - meas['rel_ref']) < 0.002 and trk['tgt_tilt'] < 5.0 and angle_between(cq0, carton_pose()[1]) < 5.0)
                tl_states.append(carton_state('lifted 50 mm'))
                meas['t_lift_sim'] = step_i[0] / 240.0 - 1.5
            elif kd == 'check_left_home':
                ql = np.array(art.get_joint_positions()[0], float)[arm_idx['left']]
                S['8_left_home'] = dict(max_joint_dev_from_home_rad=float(np.max(np.abs(ql))), carton_shift_since_lift_mm=float(np.linalg.norm(carton_pose()[0] - tl_states[-1].get('_p', carton_pose()[0])) * 1000), ok=float(np.max(np.abs(ql))) < 0.05)
                meas['t_left_home_sim'] = step_i[0] / 240.0 - 1.5

        t_end = plan['t_end']
        while True:
            tp = k * DT - tshift
            if tp > t_end:
                break
            while evi < len(EV) and EV[evi]['t'] <= tp:
                handle(EV[evi])
                evi += 1
            # ---- arm targets from the timeline
            for arm in ('left', 'right'):
                for sg in SEGS[arm]:
                    if tp < sg['start']:
                        break
                    tc = min(tp - sg['start'], sg['duration'])
                    tgt[arm_idx[arm]] = [np.interp(tc, sg['_tt'], sg['_qq'][:, j]) for j in range(6)]
                    cur_seg[arm] = sg['name'].split()[0] + ' ' + ' '.join(sg['name'].split()[1:2]) if False else sg['name']
                    trk['seg'] = sg['name']
                    if tp > sg['start'] + sg['duration']:
                        cur_seg[arm] = 'hold after ' + sg['name'].split()[0]
            for fi, (t0f, qa, qb, push) in enumerate(plan['fingers']):
                if tp >= t0f and not fin['started'][fi]:
                    fin['started'][fi] = True
                    fin['prof'] = tool_api.finger_target_profile(qa, qb, DT, push=push)
                    fin['k'] = 0
                    if push:
                        meas['t_clamp_start_sim'] = step_i[0] / 240.0 - 1.5
                        if args.clamp_diag:
                            dg.update(on=True, t0=meas['t_clamp_start_sim'])
                            DIAG['tpath'] = tpath
                            diag_snapshot('clamp_start')
                        if args.vent_at_clamp:
                            tool_api.suction_open(iface, SG)
                            meas['vent_early_sim'] = step_i[0] / 240.0 - 1.5
            if fin['k'] < len(fin['prof']):
                tgt[il] = tgt[ir] = fin['prof'][fin['k']]
                fin['k'] += 1
            for ss_ in plan.get('slider_segments', []):                 # opt-in (frontal scan plans): left slider trajectory, piecewise linear (t relative to the segment start)
                if tp >= ss_['start']:
                    tgt[sl_i] = float(np.interp(tp - ss_['start'], ss_['t'], ss_['s']))
            for le in plan['lift_events']:
                if tp >= le['t0']:
                    x_ = min((tp - le['t0']) / le['T'], 1.0)
                    tgt[lift_i] = le['lift_from'] + (le['lift_to'] - le['lift_from']) * 0.5 * (1 - np.cos(np.pi * x_))
            if args.side_force:
                rbv.apply_forces(side_F, np.arange(len(paths), dtype=np.uint32), True)
            step(1)
            k += 1
            if meas.get('t_clamp_start_sim') is not None and step_i[0] % 6 == 0 and (step_i[0] / 240.0 - 1.5 - meas['t_clamp_start_sim']) < 2.5:
                qq2 = art.get_joint_positions()[0]
                clamp_series.append([round(step_i[0] / 240.0 - 1.5 - meas['t_clamp_start_sim'], 3), round(float(0.008 + qq2[il] + qq2[ir]) * 1000, 3), round(finger_force(), 2)])
            if gate['active']:
                f_ = finger_force()
                if f_ >= 20.0 and (step_i[0] / 240.0 - gate['since']) >= 0.0:
                    gate.update(active=False, ok=True)
                    meas['t_force_ok_sim'] = step_i[0] / 240.0 - 1.5
                elif step_i[0] / 240.0 - gate['since'] > 3.0:
                    gate.update(active=False, ok=False)
                else:
                    tshift += DT
                    gate['waited'] += DT
        # end of timeline
        step(int(0.5 / DT))
        sample()
        M['clamp_series_t_gap_mm_force_N'] = clamp_series
        M['timeline_meas'] = dict(meas={k_: v for k_, v in meas.items() if k_.startswith('t_')}, gate_clamp_wait_s=gate['waited'], plan_times=plan['times'], plan_t_end=t_end, sim_event_times=sim_ev_t,
                                  cycle_plan_s=plan['times']['t_lift_end'], cycle_sim_s=(plan['times']['t_lift_end'] + gate['waited']), left_home_sim_s=meas.get('t_left_home_sim'))
        M['plan_variant'] = plan['variant']
        if plan.get('scan'):
            M['lift_tracking_error_max_m'] = trk.get('lift_err')
        if rec.get('scan_log'):
            M['scan_captures'] = rec['scan_log']
        M['plan_params'] = plan['params']
        if plan.get('perturb'):
            M['perturb'] = plan['perturb']
        if args.clamp_diag:
            rows = dg['rows']
            tail = [r_ for r_ in rows if r_['t'] >= 1.2 and r_['t'] <= 2.4]
            mean = lambda xs: float(np.mean(xs)) if xs else None
            M['clamp_diag'] = dict(snapshots=dg['snaps'], first_finger_to_touch_step={k_: (v / 240.0 - 1.5) for k_, v in DIAG['first'].items()},
                                   first_finger_to_touch=(min(DIAG['first'], key=DIAG['first'].get) if DIAG['first'] else None),
                                   plateau_1p2_2p4s=dict(eff_l_N=mean([r_['eff_l_N'] for r_ in tail]), eff_r_N=mean([r_['eff_r_N'] for r_ in tail]), pad_eff_N=[mean([r_['pad_eff_N'][i_] for r_ in tail]) for i_ in range(3)] if tail else None,
                                                         contact_Fx_left_N=mean([r_['contact_Fx_N']['left'] for r_ in tail]), contact_Fx_right_N=mean([r_['contact_Fx_N']['right'] for r_ in tail]),
                                                         carton_rel_x_mm=mean([r_['carton_rel_mm'][0] for r_ in tail])),
                                   vent_at_clamp=bool(args.vent_at_clamp), rows=rows)
        M['side_force_N'] = args.side_force
        if args.vent_at_clamp:
            M['vent_at_clamp'] = True
        M['mu_cc'] = args.mu_cc or None
        M['carton_states'] = tl_states

        def classify(a):
            if a.startswith(tpath):
                return 'target'
            if a.startswith('/World/Cartons'):
                return 'neighbour'
            if a.startswith('/World/Cabinet'):
                return 'cabinet'
            if a.startswith(SX_ROOT):
                return 'SX'
            if a.startswith(GR_ROOT):
                return 'GR'
            if a.startswith(f'{U}/arm_left'):
                return 'ARM_L'
            if a.startswith(f'{U}/arm_right'):
                return 'ARM_R'
            if a.startswith('/World/D200'):
                return 'ROBOT_OTHER'
            return 'other'
        unexpected, robot_cab = {}, {}
        for (a0, a1), n in contacts.items():
            if not a0 or not a1:
                continue
            ca_, cb_ = classify(a0), classify(a1)
            for rb, kind in ((ca_, cb_), (cb_, ca_)):
                if rb in ('SX', 'GR', 'ARM_L', 'ARM_R', 'ROBOT_OTHER'):
                    if kind in ('cabinet', 'neighbour'):
                        unexpected[f'{rb}->{kind}'] = unexpected.get(f'{rb}->{kind}', 0) + n
                        robot_cab[f'{rb}->{kind}'] = robot_cab.get(f'{rb}->{kind}', 0) + n
                    elif kind == 'target' and rb not in ('SX', 'GR'):
                        unexpected[f'{rb}->target'] = unexpected.get(f'{rb}->target', 0) + n
                    elif (rb, kind) in (('SX', 'GR'), ('SX', 'ARM_R'), ('GR', 'ARM_L'), ('ARM_L', 'ARM_R'), ('SX', 'ROBOT_OTHER')) and rb < kind or (rb, kind) == ('GR', 'SX') and False:
                        pass
        # arm-arm / tool-other-arm contacts (each unordered pair once)
        for (a0, a1), n in contacts.items():
            if not a0 or not a1:
                continue
            p = tuple(sorted((classify(a0), classify(a1))))
            if p in (('GR', 'SX'), ('ARM_L', 'ARM_R'), ('ARM_R', 'SX'), ('ARM_L', 'GR'), ('ARM_L', 'ARM_L') if False else ('ARM_R', 'SX')):
                unexpected[f'{p[0]}<->{p[1]}'] = unexpected.get(f'{p[0]}<->{p[1]}', 0) + n
        M['unexpected_contacts'] = unexpected
        M['robot_cabinet_contacts'] = robot_cab
        M['contact_pairs_debug'] = {f'{a0} | {a1}': n for (a0, a1), n in list(contacts.items())[:40]}
        M['min_clearance_mm'] = {k: (v * 1000 if v < 9 else None) for k, v in trk['clr'].items()}
        M['min_clearance_by_phase_mm'] = {ph: {k: (v * 1000 if v < 9 else None) for k, v in d.items()} for ph, d in trk['clr_phase'].items()}
        M['neighbour_max_disp_mm'] = trk['nb_disp'] * 1000
        M['neighbour_max_tilt_deg'] = trk['nb_tilt']
        M['shelf_max_disp_mm'] = trk['shelf_disp'] * 1000
        M['carton_max_rotation_deg'] = trk['tgt_tilt']
        M['arm_joint_tracking_error_max_rad'] = trk['jerr']
        M['arm_joint_tracking_error_by_phase_rad'] = trk['jerr_phase']
        M['arm_joint_tracking_error_by_segment_rad'] = trk['jerr_seg']
        M['arm_joint_effort_max'] = trk['eff']
        M['arm_joint_effort_limit'] = efforts_lim
        M['arm_effort_ratio_max'] = float(max(trk['eff'].get(n, 0.0) / efforts_lim[n] for n in efforts_lim))
        M['arm_effort_ratio_by_segment'] = trk['eff_seg']
        M['plan_stage_variant'] = plan['stage_variant']
        M['planned_min_clearance_m'] = plan.get('clearance_planned_m')
        M['carton_tilt_x_max_deg'] = trk['tilt_x_max']
        M['carton_tilt_x_min_deg'] = trk['tilt_x_min']
        M['plan_recheck'] = plan.get('recheck', {}).get('n_violations')
        M['success'] = all(v.get('ok', True) for v in S.values()) and not unexpected
        if os.environ.get('MEDBOX_GEOM'):                                    # opt-in (random-shelf benchmark): older results keep their keys
            M['wall_s'] = round(time.time() - t_wall0, 1)
        if realism:
            M['realism'] = {k_: v_ for k_, v_ in realism.items()}
        if rec['on']:
            failed = [k for k, v in S.items() if not v.get('ok', True)] + (['contacts'] if unexpected else [])
            card = (('RESULT: SUCCESS  (' + ('suction steps only, ' if args.left_only else 'all steps OK, ') + 'no unexpected contact)'), (120, 255, 120, 255)) if M['success'] else ('RESULT: FAIL  ' + ', '.join(failed), (255, 110, 110, 255))
            for _ in range(60):
                rec_frame(card)
            for nm, pr in rec['procs'].items():
                pr.stdin.close()
                pr.wait()
            rec['on'] = False
            M['video_frames'] = rec['n']
        mon.detach()
        if gui:
            gui.caption(f"{tname}: RESULT {'SUCCESS' if M['success'] else 'FAIL'}")
            gui.hold(args.gui_hold)
        if not (gui and tname == names[-1]):                 # --gui keeps the last target's final pose on screen
            sim.stop()
        print('RESULT', json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in M.items() if k in ('target', 'mode', 'variant', 'success', 'arm_joint_tracking_error_max_rad', 'arm_effort_ratio_max', 'unexpected_contacts')}), flush=True)
        for k, v in S.items():
            print('   ', k, 'OK' if v.get('ok', True) else 'FAIL', json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != 'ok'}), flush=True)
        print('    clearance mm', json.dumps({k: (round(v, 1) if v is not None else None) for k, v in M['min_clearance_mm'].items()}), flush=True)
        return M

    names = list(TARGETS) if args.targets == 'all' else args.targets.split(',')
    for tn in names:
        if not (PLANS / args.plan).exists():
            results['runs'].append(dict(target=tn, skipped='no feasible parking pose / plan'))
            continue
        try:
            results['runs'].append(run_target(tn))
        except Exception as ex:
            import traceback
            traceback.print_exc()
            results['runs'].append(dict(target=tn, error=str(ex)))
        json.dump(results, open(RESULTS / (args.out or f"sim_parallel_{Path(args.plan).stem.replace('topdown_T2_v7_single130_parallel_', '')}{args.tag}.json"), 'w'), indent=1, default=float)
    if gui and not args.gui_close:
        print('### DONE: close the Isaac Sim window to exit', flush=True)
        gui.hold(None)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
