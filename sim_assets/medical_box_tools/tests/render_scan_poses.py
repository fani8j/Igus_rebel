"""Isaac Sim 5.1 (headless, simulation only): kinematic replay of the planned HOME -> SCAN (capture image) pose move of ONE shelf section; NEW file.
The robot already stands at the section's AMR position (the plan's cabinet_to_world = the AMR shift as a rigid shift of the robot along the cabinet X axis, no driving).
Timeline of the clip (real time, 30 fps): 1.0 s at HOME, the planned move (left arm S0 home -> station, lift move, left slider, exactly the plan's joints / timing), then the scan pose is held 2.0 s after arrival
(the capture moment = the plan's `scan_capture` event, 0.3 s after arrival).  Nothing after the capture is played (no refinement stop, no slider-to-pick move, no pick, no return).
Kinematic: every frame the joint positions are SET (art.set_joint_positions + drive targets + zero velocities), so the cartons stay where they settled; robot / carton contacts are counted and reported.
Views (one 1920x1080 frame): outside 3/4 view (per-level camera height, aimed at the robot and the target row), left wrist camera (the capture image, 1280x800 as in tests/vision_sim_isaac.py),
head camera (real Gemini 336 colour intrinsics, --head-real-k behaviour).  Caption bar: level, section, AMR shift, lift, slider, "home -> capture pose".
Run (headless, ONE Isaac instance; use tests/render_scan_poses_batch.py for all sections):
  ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 /home/farhan/isaac-sim/python.sh tests/render_scan_poses.py --plan topdown_T2_v7_single130_parallel_shelfsec_L3_left.json --tag L3_left
Output: <out-dir>/<tag>.mp4, <out-dir>/stills/<tag>.png (3 views tiled at the capture moment), <out-dir>/json/<tag>.json (timing, contacts, joint values)
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from isaac_common import *            # noqa: E402,F401
import numpy as np                    # noqa: E402
from test_cabinet_grasp import Cabinet, mat_from, set_matrix, quat_wxyz   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PLANS = ROOT / 'data' / 'plans'
OUT_DEFAULT = ROOT / 'tests' / 'results' / 'shelf_sections' / 'videos' / 'scan_pose'
FPS = 30
W, H = 1920, 1080
CAP_H = 84                                                   # caption bar height
P3Q = (1280, H - CAP_H)                                      # 3/4 view panel (rendered at this size, no scaling)
PW, PH = 640, 400                                            # wrist panel (1280x800 scaled by 0.5)
PHD = (640, 360)                                             # head panel (1280x720 scaled by 0.5)
U = '/World/D200/UpperAssembly/dual_arm_rig'
ARM_J = {s: [f'arm_{s}_joint{k}' for k in range(1, 7)] for s in ('left', 'right')}
SX_ROOT = f'{U}/arm_left/left_suction_tool'
HOME_HOLD_S, SCAN_HOLD_S = 1.0, 2.0


def lift_at(plan, t, lift0):
    v = lift0
    for le in plan['lift_events']:
        if t >= le['t0']:
            x = min((t - le['t0']) / le['T'], 1.0)
            v = le['lift_from'] + (le['lift_to'] - le['lift_from']) * 0.5 * (1 - math.cos(math.pi * x))
    return v


def slider_at(plan, t):
    v = plan['slider_left']
    for s in plan.get('slider_segments', []):
        if t >= s['start']:
            v = float(np.interp(t - s['start'], s['t'], s['s']))
    return v


def arm_at(plan, arm, t):
    q = np.zeros(6)
    for sg in plan['arms'][arm]:
        if t < sg['start']:
            break
        tc = min(t - sg['start'], sg['duration'])
        tt = np.concatenate([[0.0], sg['t']])
        qq = np.vstack([sg['q0'], np.array(sg['q'])])
        q = np.array([np.interp(tc, tt, qq[:, j]) for j in range(6)])
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True, help='combined plan in data/plans/ (or an absolute path); first part = home -> scan station')
    ap.add_argument('--tag', required=True, help='L<level>_<section>')
    ap.add_argument('--out-dir', default=str(OUT_DEFAULT))
    ap.add_argument('--scene', default='cabinet_robot_test_scene_v7.usda')
    ap.add_argument('--max-frames', type=int, default=0, help='debug: stop after N frames')
    ap.add_argument('--still-only', action='store_true', help='debug: render only the capture frame (no video)')
    ap.add_argument('--cam-height', type=float, default=0.85, help='3/4 camera height above the aim point (m); the aim point height = 0.5 * row height + 0.1 (whole robot + row in view; per-level camera height)')
    ap.add_argument('--cam-back', type=float, default=2.6, help='3/4 camera distance in front of the cabinet face at row height 0.6 m (grows by 0.4 m per m of row height)')
    ap.add_argument('--cam-side', type=float, default=-2.3, help='3/4 camera x offset from the view centre (m)')
    args = ap.parse_args()
    pp = Path(args.plan)
    plan = json.load(open(pp if pp.is_absolute() else PLANS / args.plan))
    tag = args.tag
    level = int(plan['shelf'])
    section = plan['shelf_sections']['section']
    shift = float(plan['shelf_sections']['shift'])
    out = Path(args.out_dir)
    (out / 'stills').mkdir(parents=True, exist_ok=True)
    (out / 'json').mkdir(parents=True, exist_ok=True)
    cap_ev = next(e for e in plan['events'] if e['kind'] == 'scan_capture')
    t_cap = float(cap_ev['t'])
    # arrival = the last pre-capture move end (arm S0, lift, slider); the capture is 0.3 s later (assemble_combined)
    s0 = next(s for s in plan['arms']['left'] if s['name'].startswith('S0'))
    t_arr = max([s0['start'] + s0['duration']] + [le['t0'] + le['T'] for le in plan['lift_events'] if le['t0'] < t_cap] + [ss['start'] + ss['t'][-1] for ss in plan.get('slider_segments', []) if ss['start'] < t_cap])
    right_before_cap = [sg['name'] for sg in plan['arms']['right'] if sg['start'] < t_cap]
    lifts = plan['lift'] if isinstance(plan['lift'], list) else [plan['lift'], plan['lift']]
    t_clip = HOME_HOLD_S + t_arr + SCAN_HOLD_S
    n_frames = int(round(t_clip * FPS))
    cap_frame = int(round((HOME_HOLD_S + t_cap) * FPS))
    print(f'### {tag}: level {level} {section} shift {shift:+.3f} arrival {t_arr:.2f} s capture {t_cap:.2f} s clip {t_clip:.2f} s ({n_frames} frames), right segs before capture: {right_before_cap}', flush=True)

    app = start_app(headless=True, extra_exts=('isaacsim.robot.surface_gripper', 'omni.kit.viewport.utility', 'omni.replicator.core'))
    apply_d200_physics_settings()
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools, Usd
    from isaacsim.core.prims import Articulation
    from PIL import Image, ImageDraw, ImageFont
    import omni.replicator.core as rep
    import charuco_calib_sim as cs_
    stage, sim = open_scene(app, args.scene, 1 / 240.0)
    cab = Cabinet(stage)
    # ---- contacts of every robot body (robot vs cartons / cabinet during the replay)
    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/D200')):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
    contacts = {}
    state = dict(recording=False)

    def on_contact(headers, data):
        if not state['recording']:
            return
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            r0, r1 = a0.startswith('/World/D200'), a1.startswith('/World/D200')
            if r0 != r1:                                                       # robot vs something that is not the robot (self contacts of the robot are not reported)
                contacts[(a0, a1)] = contacts.get((a0, a1), 0) + 1
    from omni.physx import get_physx_simulation_interface
    csub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    # ---- place the robot: the plan's cabinet_to_world (= the AMR shift), lift / sliders at the home values
    wf = stage.GetPrimAtPath('/World/D200/joints/world_fix')
    wf_pos0 = np.array(wf.GetAttribute('physics:localPos0').Get(), float)
    Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
    Rrc, trc = Rcw.T, -Rcw.T @ tcw
    sim.stop()
    set_matrix(stage.GetPrimAtPath('/World/D200'), mat_from(Rrc, trc))
    wf.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*[float(x) for x in (Rrc @ wf_pos0 + trc)]))
    w, x, y, z = quat_wxyz(Rrc)
    wf.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
    for jn, v in (('lift_joint', lifts[0]), ('slider_left_joint', plan['slider_left']), ('slider_right_joint', plan['slider_right'])):
        jp = stage.GetPrimAtPath(f'{U}/Joints/{jn}')
        jp.GetAttribute('state:linear:physics:position').Set(float(v))
        jp.GetAttribute('drive:linear:physics:targetPosition').Set(float(v))
    sim.initialize_physics()
    sim.play()
    art = Articulation('/World/D200/base_link')
    art.initialize()
    dofs = {n: i for i, n in enumerate(art.dof_names)}
    arm_idx = {s: np.array([dofs[n] for n in ARM_J[s]]) for s in ARM_J}
    il, ir = dofs['arm_right_finger_left_joint'], dofs['arm_right_finger_right_joint']
    lift_i, sl_i, sr_i = dofs['lift_joint'], dofs['slider_left_joint'], dofs['slider_right_joint']
    q_full = np.array(art.get_joint_positions()[0], float)
    q_full[il] = q_full[ir] = float(plan.get('q_f0', 0.024))
    # ---- recording cameras (as tests/study_parallel_preseat.py): 3/4 view, head (real K), wrist (Gemini 305 colour optical frame, 1280x800, fx = fy = 640)
    cm = UsdGeom.Camera.Define(stage, '/World/RecCam3Q')
    cm.CreateFocalLengthAttr(20.0)
    cm.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    HEADCAM = f'{U}/stand/gemini336L_camera_link/gemini336L_rgb'
    WRISTCAM = f'{SX_ROOT}/base/render_cam'
    hc = stage.GetPrimAtPath(HEADCAM)
    Wh, Hh = cs_.HEAD_CAM.size
    hc.GetAttribute('focalLength').Set(float(cs_.HEAD_CAM.K[0, 0] / Wh * 36.0))
    hc.GetAttribute('horizontalAperture').Set(36.0)
    hc.GetAttribute('verticalAperture').Set(float(36.0 * Hh / Wh))
    hc.GetAttribute('clippingRange').Set(Gf.Vec2f(0.1, 6.0))
    Mframe = Gf.Matrix4d(stage.GetPrimAtPath(f'{SX_ROOT}/wrist_camera_color_optical_frame').GetAttribute('xformOp:transform').Get())
    Rx180 = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180.0))
    cw = UsdGeom.Camera.Define(stage, WRISTCAM)
    UsdGeom.Xformable(cw).AddTransformOp().Set(Rx180 * Mframe)
    Ww, Hw = cs_.WRIST_CAM.size
    cw.CreateFocalLengthAttr(10.0)
    cw.CreateHorizontalApertureAttr(10.0 * Ww / cs_.WRIST_CAM.K[0, 0])
    cw.CreateVerticalApertureAttr(10.0 * Hw / cs_.WRIST_CAM.K[0, 0])
    cw.CreateClippingRangeAttr(Gf.Vec2f(0.07, 2.0))
    sizes = {'3q': P3Q, 'wrist': (1280, 800), 'head': (1280, 720)}
    paths = {'3q': '/World/RecCam3Q', 'wrist': WRISTCAM, 'head': HEADCAM}
    rps = {v: rep.create.render_product(paths[v], sizes[v]) for v in sizes}
    anns = {}
    for v, rpd in rps.items():
        a = rep.AnnotatorRegistry.get_annotator('rgb')
        a.attach([rpd])
        anns[v] = a
    font_b = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
    font_m = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
    font_s = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)

    def look_at_M(eye, tgp):
        f = tgp - eye
        f = f / np.linalg.norm(f)
        sx_ = np.cross(f, [0, 0, 1.0])
        sx_ /= np.linalg.norm(sx_)
        u = np.cross(sx_, f)
        return mat_from(np.column_stack([sx_, u, -f]), eye)
    # 3/4 camera: aimed between the robot and the section's scan station, height from the target row of this level (per-level camera height)
    row = np.array([M[:3, 3] for (_nm, _pth, M) in cab.cartons[level]])
    z_row = float(row[:, 2].mean())
    x_st = float(plan['scan']['stations'][0])
    x_mid = 0.5 * (float(trc[0]) + x_st)
    z_aim = 0.5 * z_row + 0.1
    tgt_pt = np.array([x_mid, -0.45, z_aim])
    eye = np.array([x_mid + args.cam_side, -(args.cam_back + 0.4 * (z_row - 0.6)), z_aim + args.cam_height])
    set_matrix(stage.GetPrimAtPath('/World/RecCam3Q'), look_at_M(eye, tgt_pt))
    print(f'3q camera eye {np.round(eye, 2).tolist()} target {np.round(tgt_pt, 2).tolist()} (row z {z_row:.3f}, robot x {trc[0]:+.3f}, station x {x_st:+.3f})', flush=True)

    def set_state(tp, lifts0):
        te = min(tp, t_cap)                                                   # nothing after the capture is played
        q = q_full.copy()
        if tp >= 0.0:
            q[arm_idx['left']] = arm_at(plan, 'left', te)
        else:
            q[arm_idx['left']] = 0.0
        q[arm_idx['right']] = 0.0                                             # right arm stays at home (no right segment starts before the capture, asserted above)
        q[lift_i] = lift_at(plan, max(te, -1.0), lifts0) if tp >= 0.0 else lifts0
        q[sl_i] = slider_at(plan, te) if tp >= 0.0 else plan['slider_left']
        q[sr_i] = plan['slider_right']
        art.set_joint_positions(q.reshape(1, -1))
        art.set_joint_position_targets(q.reshape(1, -1))
        art.set_joint_velocities(np.zeros((1, len(q))))
        sim.step(render=False)
        return q
    # settle (cartons drop onto the shelf), robot held kinematically at home
    for _ in range(int(1.5 * 240)):
        set_state(-1.0, lifts[0])
    for _ in range(8):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
    import omni.physics.tensors as pt
    sview = pt.create_simulation_view('numpy')
    rbvs = [sview.create_rigid_body_view(f'/World/Cartons/Shelf_0{k}/*') for k in sorted(cab.cartons)]
    carton_pos = lambda: np.vstack([np.array(r.get_transforms())[:, :3] for r in rbvs])
    pos_cartons = carton_pos().copy()
    ffp = None
    if not args.still_only:
        ffp = subprocess.Popen(['/usr/bin/ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', str(out / f'{tag}.mp4')], stdin=subprocess.PIPE)
    state['recording'] = True
    log, still_saved = [], False
    first, last = (cap_frame, cap_frame) if args.still_only else (0, n_frames - 1)
    if args.max_frames:
        last = min(last, args.max_frames - 1)
    for k in range(first, last + 1):
        tv = k / FPS
        tp = tv - HOME_HOLD_S                                                 # plan clock (negative = home hold)
        q = set_state(tp, lifts[0])
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        im = {v: Image.fromarray(np.ascontiguousarray(a.get_data()[..., :3])) for v, a in anns.items()}
        canvas = Image.new('RGB', (W, H), (18, 22, 30))
        canvas.paste(im['3q'], (0, CAP_H))
        canvas.paste(im['wrist'].resize((PW, PH), Image.LANCZOS), (P3Q[0], CAP_H))
        canvas.paste(im['head'].resize(PHD, Image.LANCZOS), (P3Q[0], CAP_H + PH))
        dr = ImageDraw.Draw(canvas, 'RGBA')
        dr.rectangle([0, 0, W, CAP_H], fill=(20, 32, 58, 255))
        dr.text((20, 8), f"Level {level}  |  {section} section  |  AMR shift {shift:+.3f} m  |  lift {q[lift_i]:+.3f} m  |  left slider {q[sl_i]:+.3f} m", font=font_b, fill=(255, 255, 255, 255))
        phase = 'HOME' if tp < 0.0 else ('moving' if tp < t_arr else ('CAPTURE' if abs(tp - t_cap) < 0.15 else 'scan pose'))
        dr.text((20, 48), f"home -> capture pose        t = {max(tp, 0.0):4.1f} s   {phase}", font=font_m, fill=(255, 220, 90, 255))
        for txt, (px, py) in (('left wrist camera (capture image)', (P3Q[0] + 8, CAP_H + 6)), ('head camera', (P3Q[0] + 8, CAP_H + PH + 6)), ('outside 3/4 view', (8, CAP_H + 6))):
            tw = dr.textlength(txt, font=font_s)
            dr.rectangle([px - 4, py - 2, px + tw + 6, py + 28], fill=(0, 0, 0, 150))
            dr.text((px, py), txt, font=font_s, fill=(255, 255, 255, 255))
        yb = CAP_H + PH + PHD[1] + 24
        dr.text((P3Q[0] + 20, yb), f"cabinet shifted {-shift:+.3f} m in the robot frame", font=font_m, fill=(200, 200, 200, 255))
        dr.text((P3Q[0] + 20, yb + 36), f"level {level} target row, {len(row)} cartons", font=font_m, fill=(200, 200, 200, 255))
        dr.text((P3Q[0] + 20, yb + 72), "kinematic replay of the plan,", font=font_m, fill=(200, 200, 200, 255))
        dr.text((P3Q[0] + 20, yb + 104), "no pick, no AMR driving", font=font_m, fill=(200, 200, 200, 255))
        if ffp is not None:
            ffp.stdin.write(canvas.tobytes())
        if k == cap_frame or args.still_only:
            canvas.save(out / 'stills' / f'{tag}.png')
            still_saved = True
            log_cap = dict(frame=k, t_plan=tp, lift=float(q[lift_i]), slider_left=float(q[sl_i]), q_left=q[arm_idx['left']].tolist())
        if k % 60 == 0:
            print(f'frame {k}/{n_frames} t_plan {tp:+.2f} lift {q[lift_i]:+.3f}', flush=True)
    state['recording'] = False
    if ffp is not None:
        ffp.stdin.close()
        ffp.wait()
    # carton drift check (cartons are untouched by a kinematic replay unless the robot hits them)
    drift = float(np.linalg.norm(carton_pos() - pos_cartons, axis=1).max())
    res = dict(tag=tag, level=level, section=section, shift_m=shift, home_lift=lifts[0], scan_lift=log_cap['lift'] if still_saved else None, scan_slider=log_cap['slider_left'] if still_saved else None,
               t_arrival_s=t_arr, t_capture_s=t_cap, clip_s=t_clip, frames=n_frames, fps=FPS, capture_frame=cap_frame, q_left_scan=log_cap['q_left'] if still_saved else None,
               right_segments_before_capture=right_before_cap, robot_contacts=[dict(a=a, b=b, n=n) for (a, b), n in sorted(contacts.items())], robot_non_ground_contacts=[dict(a=a, b=b, n=n) for (a, b), n in sorted(contacts.items()) if 'GroundPlane' not in a + b],
               robot_carton_contacts=[dict(a=a, b=b, n=n) for (a, b), n in sorted(contacts.items()) if '/World/Cartons' in a + b],
               carton_max_drift_m=drift, n_cartons=len(pos_cartons), camera3q=dict(eye=eye.tolist(), target=tgt_pt.tolist()), plan=str(args.plan))
    (out / 'json' / f'{tag}.json').write_text(json.dumps(res, indent=1, default=float))
    print('RESULT', tag, 'robot contacts', len(contacts), 'non-ground', len(res['robot_non_ground_contacts']), 'carton contacts', len(res['robot_carton_contacts']), 'max carton drift mm', round(drift * 1000, 3), flush=True)
    del csub
    app.close()


if __name__ == '__main__':
    main()
