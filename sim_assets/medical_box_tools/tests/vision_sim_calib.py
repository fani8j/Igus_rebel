"""P1 analysis (no Isaac): ChArUco intrinsics + hand-eye of both cameras from the rendered captures of tests/vision_sim_isaac.py, compared with the ground truth.  NEW file.
  python3 tests/vision_sim_calib.py --data-dir <dir with head_*.npz / wrist_*.npz> --out tests/results/vision_sim/calib.json [--seeds 10]
Per camera: noise-free run (real detector error of the rendered, distorted image only) and N noisy runs (corner noise 0.25 px, robot pose noise 0.5 mm / 0.05 deg per pose; see tools/charuco_calib_sim.py).
Ground truth = Isaac USD world transforms (in the robot frame).  The robot pose given to the solver = URDF FK of the MEASURED joint angles (+ pose noise in the noisy runs).
Error metrics:  intrinsics  (fx, fy, cx, cy in px; distortion coefficients; reprojection RMS);  hand-eye X  (translation mm, rotation deg);  and the equivalent error AT THE WORKING POINT
(head: the T2 spine point seen from the head camera; wrist: a point 0.21 m in front of the wrist camera), which is what the converter actually experiences.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import charuco_calib_sim as cs  # noqa: E402
import vsim_poses as vp  # noqa: E402


def load(data_dir, prefix):
    out = []
    for f in sorted(glob.glob(str(Path(data_dir) / f'{prefix}_*.npz'))):
        d = np.load(f)
        out.append(dict(file=f, **{k: d[k] for k in d.files}))
    return out


def detect_all(spec, cam, caps, which, save_dir=None):
    maps = cs.distort_maps(cam)
    det = cs.detector(spec)
    res = []
    for i, c in enumerate(caps):
        rgb = c[f'rgb_{which}']
        dimg = cs.distort_image(rgb, maps)
        gray = cv2.cvtColor(dimg, cv2.COLOR_RGB2GRAY)
        co, ids = cs.detect(det, gray)
        res.append((co, ids))
        if save_dir is not None and i in (0, 5, 11) and co is not None:
            vis = cv2.cvtColor(dimg, cv2.COLOR_RGB2BGR)
            cv2.aruco.drawDetectedCornersCharuco(vis, co.reshape(-1, 1, 2).astype(np.float32), ids.reshape(-1, 1).astype(np.int32), (0, 255, 0))
            cv2.imwrite(str(Path(save_dir) / f'charuco_{which}_{i:02d}.png'), cv2.resize(vis, None, fx=0.5, fy=0.5) if vis.shape[1] > 1500 else vis)
    return res


def intr_err(K, d, cam):
    return dict(fx=float(K[0, 0] - cam.K[0, 0]), fy=float(K[1, 1] - cam.K[1, 1]), cx=float(K[0, 2] - cam.K[0, 2]), cy=float(K[1, 2] - cam.K[1, 2]), dist=[float(x) for x in (d - cam.dist)])


def run_one(which, spec, cam, caps, dets, ctx, rng=None, corner_sigma=0.0, pose_noise=False, use_true_K=False):
    obs, views, keep = [], [], []
    for c, (co, ids) in zip(caps, dets):
        if co is None or len(ids) < 8:
            continue
        cc = co + (rng.normal(0, corner_sigma, co.shape) if rng is not None and corner_sigma > 0 else 0.0)
        obs.append((cc, ids))
        T6 = ctx.T6(c['q_meas'])
        if pose_noise:
            T6 = cs.noisy_T(T6, rng, 0.5, 0.05)
        views.append(cs.View(cc, ids, T6))
        keep.append(c)
    K, d, rms, errs = cs.calibrate_intrinsics(spec, obs, cam.size)
    if use_true_K:
        K, d = cam.K.copy(), cam.dist.copy()
    mode = 'to_hand' if which == 'head' else 'in_hand'
    he = cs.handeye(spec, views, K, d, mode)
    return dict(K=K, d=d, rms=rms, he=he, keep=keep, n_views=len(views))


def gt_handeye(which, keep, ctx):
    """ground-truth X (and Z) in the solver's convention from the Isaac USD transforms; returns (X_gt, Z_gt, spread (mm, deg) of the per-pose values)"""
    Xs, Zs = [], []
    for c in keep:
        T6 = ctx.T6(c['q_meas'])
        if which == 'head':
            Xs.append(c['T_robot_cam_head'])
            Zs.append(np.linalg.inv(T6) @ c['T_robot_board_tool'])
        else:
            Xs.append(np.linalg.inv(T6) @ c['T_robot_cam_wrist'])
            Zs.append(c['T_robot_board_scene'])
    X0, Z0 = Xs[0], Zs[0]
    sp = [max(cs.pose_err(x, X0)[0] for x in Xs), max(cs.pose_err(x, X0)[1] for x in Xs)]
    spz = [max(cs.pose_err(z, Z0)[0] for z in Zs), max(cs.pose_err(z, Z0)[1] for z in Zs)]
    # use the mean (robust) as GT
    def mean_T(L):
        R = L[0][:3, :3]
        from scipy.spatial.transform import Rotation as Rot
        Rm = Rot.from_matrix([T[:3, :3] for T in L]).mean().as_matrix()
        return cs.T_of(Rm, np.mean([T[:3, 3] for T in L], 0))
    return mean_T(Xs), mean_T(Zs), sp, spz


def evaluate(which, res, X_gt, Z_gt, work_pt_cam):
    X, Z = res['he']['X'], res['he']['Z']
    e = dict(X_mm=cs.pose_err(X, X_gt)[0], X_deg=cs.pose_err(X, X_gt)[1], Z_mm=cs.pose_err(Z, Z_gt)[0], Z_deg=cs.pose_err(Z, Z_gt)[1],
             X_cf_mm=cs.pose_err(res['he']['X_cf'], X_gt)[0], X_cf_deg=cs.pose_err(res['he']['X_cf'], X_gt)[1], reproj_px=res['he']['rms_px'], intr_rms_px=res['rms'])
    # error at the working point.  head: X = T_robot_cam, p_robot = X p_cam.  wrist: X = T_link6_cam; the robot-frame error at the point = T6 (X_est - X_gt) p_cam  (T6 of the first view)
    p = np.append(work_pt_cam, 1.0)
    e['work_pt_mm'] = float(np.linalg.norm((X @ p - X_gt @ p)[:3]) * 1000.0)
    Xc, Xr = res['he']['X_cf'], res['he']['X_ref']
    e['X_ref_mm'], e['X_ref_deg'] = cs.pose_err(Xr, X_gt)
    e['work_pt_cf_mm'] = float(np.linalg.norm((Xc @ p - X_gt @ p)[:3]) * 1000.0)
    e['work_pt_ref_mm'] = float(np.linalg.norm((Xr @ p - X_gt @ p)[:3]) * 1000.0)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--fig-dir', default=str(HERE / 'results' / 'vision_sim'))
    ap.add_argument('--n-use', type=int, default=0, help='use only the first n poses (study of the number of poses)')
    a = ap.parse_args()
    import os
    os.nice(19)
    ctx = vp.Ctx()
    out = {}
    for which, spec, cam in (('head', cs.HEAD_BOARD, cs.HEAD_CAM), ('wrist', cs.WRIST_BOARD, cs.WRIST_CAM)):
        caps = load(a.data_dir, which)
        if not caps:
            continue
        if a.n_use:
            caps = caps[:a.n_use]
        Path(a.fig_dir).mkdir(parents=True, exist_ok=True)
        dets = detect_all(spec, cam, caps, which, a.fig_dir)
        det_n = [0 if c is None else len(i) for c, i in dets]
        # ground truth
        res0 = run_one(which, spec, cam, caps, dets, ctx)
        X_gt, Z_gt, sp, spz = gt_handeye(which, res0['keep'], ctx)
        if which == 'head':
            # working point: the T2 spine centre seen from the head camera (T2 spine in the cabinet frame -> robot frame -> camera)
            spine = np.array(ctx.plan['spine_c'])
            spine[2] = ctx.target['c'][2]
            p_rob = ctx.Rcw @ spine + ctx.tcw
            work = (np.linalg.inv(X_gt) @ np.append(p_rob, 1.0))[:3]
        else:
            work = np.array([0.0, 0.0, 0.21])
        r = dict(n_images=len(caps), n_detected=int(sum(1 for n in det_n if n >= 8)), corners_per_image=dict(min=int(min(det_n)), mean=float(np.mean(det_n)), max=int(max(det_n))),
                 gt_spread_X_mm_deg=sp, gt_spread_Z_mm_deg=spz, X_gt=X_gt.tolist(), Z_gt=Z_gt.tolist(), working_point_cam=work.tolist(), true_K=cam.K.tolist(), true_dist=cam.dist.tolist())
        r['noise_free'] = dict(intr_err=intr_err(res0['K'], res0['d'], cam), K=res0['K'].tolist(), dist=res0['d'].tolist(), **evaluate(which, res0, X_gt, Z_gt, work),
                               X_est=res0['he']['X'].tolist(), Z_est=res0['he']['Z'].tolist(), n_views=res0['n_views'])
        res_tk = run_one(which, spec, cam, caps, dets, ctx, use_true_K=True)
        r['noise_free_trueK'] = evaluate(which, res_tk, X_gt, Z_gt, work)
        runs = []
        for s in range(a.seeds):
            rng = np.random.default_rng(100 + s)
            rs = run_one(which, spec, cam, caps, dets, ctx, rng=rng, corner_sigma=0.25, pose_noise=True)
            ev = evaluate(which, rs, X_gt, Z_gt, work)
            ev['intr_err'] = intr_err(rs['K'], rs['d'], cam)
            ev['K_est'] = rs['K'].tolist()
            ev['dist_est'] = [float(x) for x in rs['d']]
            ev['X_est'] = rs['he']['X'].tolist()
            ev['Z_est'] = rs['he']['Z'].tolist()
            runs.append(ev)
            print(which, 'seed', s, {k: round(v, 3) for k, v in ev.items() if isinstance(v, float)}, flush=True)
        keys = ('X_mm', 'X_deg', 'Z_mm', 'Z_deg', 'work_pt_mm', 'reproj_px', 'intr_rms_px', 'X_cf_mm', 'X_cf_deg', 'X_ref_mm', 'X_ref_deg', 'work_pt_cf_mm', 'work_pt_ref_mm')
        r['noisy_runs'] = runs
        r['noisy_stats'] = {k: dict(mean=float(np.mean([x[k] for x in runs])), max=float(np.max([x[k] for x in runs]))) for k in keys}
        r['noisy_stats']['intr'] = {k: dict(mean=float(np.mean([abs(x['intr_err'][k]) for x in runs])), max=float(np.max([abs(x['intr_err'][k]) for x in runs]))) for k in ('fx', 'fy', 'cx', 'cy')}
        out[which] = r
        print(which, 'noise-free', {k: round(v, 3) for k, v in r['noise_free'].items() if isinstance(v, float)})
        print(which, 'noisy', {k: (round(v['mean'], 3), round(v['max'], 3)) for k, v in r['noisy_stats'].items() if k != 'intr'})
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
