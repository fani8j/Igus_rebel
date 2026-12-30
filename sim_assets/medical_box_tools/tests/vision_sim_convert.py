"""P2 (head camera -> robot frame) and P3 (wrist refinement) analysis, no Isaac.  NEW file.
  python3 tests/vision_sim_convert.py p2 --data-dir <p2 npz dir> --calib tests/results/vision_sim/calib.json --out tests/results/vision_sim/p2.json
For every case:  stand-in detection (tools/vision_standin.py) on the rendered image -> tools/spine_pose_converter.py with (a) the ground-truth transform / intrinsics (converter error alone) and
(b) each of the N CALIBRATED hand-eye + intrinsics results of P1 (converter + calibration error).  Errors are expressed in the GT spine frame (lateral = cabinet X, depth = cabinet Y into the shelf, vertical = Z).
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import charuco_calib_sim as cs  # noqa: E402
import spine_pose_converter as spc  # noqa: E402
import vision_standin as vs  # noqa: E402
import robot_kin as rk  # noqa: E402
import parking_study as ps  # noqa: E402

CAB = rk.Cabinet()
TARGET_OF = ps.TARGETS


def gt_spine(tag, d):
    """GT spine frame + rectangle corners in the robot frame for case tag 'p2_<T>[_err]' (p3_*: always T2)"""
    t = tag.split('_')[1] if tag.startswith('p2_') else 'T2'
    shelf, box, which = TARGET_OF[t]
    item = CAB.pick(shelf, box, which)
    h, l, th = rk.BOX_DIMS[box]
    c = np.array(item['c'])
    Rcw, tcw = d['Rcw'], d['tcw']
    sp_c = c - np.array([0, l / 2, 0])
    corners_c = np.array([sp_c + [-th / 2, 0, -h / 2], sp_c + [th / 2, 0, -h / 2], sp_c + [th / 2, 0, h / 2], sp_c + [-th / 2, 0, h / 2]])
    corners_r = (Rcw @ corners_c.T).T + tcw
    T = cs.T_of(Rcw, Rcw @ sp_c + tcw)
    return dict(T=T, corners=corners_r, box=box, name=item['name'], target=t, dims=(h, l, th))


def err_in_frame(T_est, T_gt):
    d = T_gt[:3, :3].T @ (T_est[:3, 3] - T_gt[:3, 3])
    Rr = T_gt[:3, :3].T @ T_est[:3, :3]
    yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
    return dict(lat=float(d[0] * 1000), depth=float(d[1] * 1000), vert=float(d[2] * 1000), yaw=float(yaw), pitch=float(math.degrees(math.atan2(-Rr[2, 1], Rr[2, 2]))))


def run_case(tag, d, calib_runs, cfg, sigma_px, mode, n_noise=1, seed=0):
    cam = cs.HEAD_CAM
    gt = gt_spine(tag, d)
    T_rc_gt = d['T_robot_cam_head']
    corners_cam = (np.linalg.inv(T_rc_gt) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
    depth_pin = d['depth_head']
    maps = cs.distort_maps(cam)
    rng = np.random.default_rng(seed)
    depth_d = cs.distort_image(depth_pin, maps, nearest=True)
    row = dict(tag=tag, target=gt['target'], box=gt['box'])
    det = vs.spine_detection(depth_pin, corners_cam, cam.K, cam.dist, mode=mode, sigma_px=0.0, rng=None)
    if det is None:
        row['status'] = 'no_visible_spine'
        return row
    row['visible_frac'] = det['visible_frac']
    row['box_px'] = det['n_pix']
    results = []
    variants = [('gt', cam.K, cam.dist, T_rc_gt, None)] + [(f'cal{i}', np.array(r['K_est']), np.array(r['dist_est']), np.array(r['X_est']), i) for i, r in enumerate(calib_runs)]
    for name, K, dist, T_rc, i in variants:
        rr = np.random.default_rng(1000 + (i if i is not None else 99))
        dd = vs.spine_detection(depth_pin, corners_cam, cam.K, cam.dist, mode=mode, sigma_px=sigma_px, rng=rr)
        dn = cs.depth_noise(depth_d, rr, '336')
        res = spc.convert(dn, spc.Detection(dd['point_uv'], dd['corners_uv'], gt['box']), spc.CameraInfo(K, dist, cam.size), T_rc, cfg)
        pose = res['pose'] if res['ok'] else res.get('pose_if_ignored')
        e = err_in_frame(pose, gt['T']) if pose is not None else None
        results.append(dict(variant=name, ok=bool(res['ok']), reasons=res['quality']['reasons'], err=e, q={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res['quality'].items() if k not in ('gates',)}))
    row['gt_transform'] = results[0]
    row['calibrated'] = results[1:]
    return row


def summarize(rows):
    out = []
    for r in rows:
        if 'calibrated' not in r:
            out.append(dict(tag=r['tag'], status=r.get('status')))
            continue
        cal = r['calibrated']
        ok = [c for c in cal if c['ok']]
        errs = [c['err'] for c in cal if c['err'] is not None]
        st = {}
        for k in ('lat', 'depth', 'vert', 'yaw'):
            v = np.array([abs(e[k]) for e in errs]) if errs else np.array([np.nan])
            st[k] = dict(mean=float(np.mean(v)), max=float(np.max(v)))
        out.append(dict(tag=r['tag'], gate_pass=f'{len(ok)}/{len(cal)}', gt_ok=r['gt_transform']['ok'], gt_err=r['gt_transform']['err'], reasons=sorted({x for c in cal for x in c['reasons']}), stats=st,
                        partial=r['gt_transform']['q'].get('partial'), visible_frac=r.get('visible_frac'), box_px=r.get('box_px')))
    return out


WRIST_CFG = dict(yaw_prior_deg=-90.0, anchor='centre', depth_sigma=(0.0002, 0.006), range_m=(0.1, 0.6), ransac_thr=0.002, max_plane_rms=0.002, row_half_width=0.10, row_inlier_m=0.003, edge_thr=0.002, min_points=200)
HEAD_SIG = np.array([2.0, 1.5, 5.0, 0.5])          # lat, depth, vert (mm), yaw (deg): assumed 1-sigma of the head estimate for the fusion weights
WRIST_SIG = np.array([0.7, 0.7, 0.7, 0.15])


def wrist_case(tag, d, wcal, hcal, sigma_px, mode, ctx, head_cfg):
    camw, camh = cs.WRIST_CAM, cs.HEAD_CAM
    gt = gt_spine(tag, d)
    T_rw_gt = d['T_robot_cam_wrist']
    cw = (np.linalg.inv(T_rw_gt) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
    maps_w = cs.distort_maps(camw)
    depth_w = cs.distort_image(d['depth_wrist'], maps_w, nearest=True)
    T6 = ctx.T6(d['q_meas'])
    T_rh_gt = d['T_robot_cam_head']
    ch = (np.linalg.inv(T_rh_gt) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
    maps_h = cs.distort_maps(camh)
    depth_h = cs.distort_image(d['depth_head'], maps_h, nearest=True)
    row = dict(tag=tag, runs=[])
    for i in range(len(wcal) + 1):
        gtv = i == 0
        rr = np.random.default_rng(2000 + i)
        if gtv:
            Kw, dw, T_rw = camw.K, camw.dist, T_rw_gt
            Kh, dh, T_rh = camh.K, camh.dist, T_rh_gt
        else:
            Kw, dw, T_rw = np.array(wcal[i - 1]['K_est']), np.array(wcal[i - 1]['dist_est']), cs.noisy_T(T6, rr, 0.5, 0.05) @ np.array(wcal[i - 1]['X_est'])
            Kh, dh, T_rh = np.array(hcal[i - 1]['K_est']), np.array(hcal[i - 1]['dist_est']), np.array(hcal[i - 1]['X_est'])
        item = dict(variant='gt' if gtv else f'cal{i - 1}')
        dw_det = vs.spine_detection(d['depth_wrist'], cw, camw.K, camw.dist, mode=mode, sigma_px=sigma_px, rng=rr)
        dh_det = vs.spine_detection(d['depth_head'], ch, camh.K, camh.dist, mode=mode, sigma_px=sigma_px, rng=rr)
        dwn = cs.depth_noise(depth_w, rr, '305')
        dhn = cs.depth_noise(depth_h, rr, '336')
        # head
        rh = spc.convert(dhn, spc.Detection(dh_det['point_uv'], dh_det['corners_uv'], gt['box']), spc.CameraInfo(Kh, dh, camh.size), T_rh, head_cfg)
        ph = rh['pose'] if rh['ok'] else rh.get('pose_if_ignored')
        item['head'] = dict(ok=bool(rh['ok']), err=err_in_frame(ph, gt['T']) if ph is not None else None)
        for nm, edge in (('wrist', False), ('wrist_edge', True)):
            cfgw = spc.Config(**dict(WRIST_CFG, edge_refine=edge))
            rw = spc.convert(dwn, spc.Detection(dw_det['point_uv'], dw_det['corners_uv'], gt['box']), spc.CameraInfo(Kw, dw, camw.size), T_rw, cfgw)
            pw = rw['pose'] if rw['ok'] else rw.get('pose_if_ignored')
            item[nm] = dict(ok=bool(rw['ok']), reasons=rw['quality']['reasons'], err=err_in_frame(pw, gt['T']) if pw is not None else None,
                            q={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rw['quality'].items() if k != 'gates'})
            if nm == 'wrist' and ph is not None and pw is not None:
                dd = ph[:3, :3].T @ (pw[:3, 3] - ph[:3, 3])
                yawd = math.degrees(math.atan2((ph[:3, :3].T @ pw[:3, :3])[1, 0], (ph[:3, :3].T @ pw[:3, :3])[0, 0]))
                cons = abs(dd[0]) < 0.020 and abs(dd[1]) < 0.015 and abs(dd[2]) < 0.025 and abs(yawd) < 3.0
                item['consistent_with_head'] = bool(cons)
                item['head_wrist_diff_mm_deg'] = [float(dd[0] * 1000), float(dd[1] * 1000), float(dd[2] * 1000), float(yawd)]
                # inverse-variance fusion of the two estimates (lateral / depth / vertical in the head frame, yaw)
                eh, ew = np.array([item['head']['err'][k] for k in ('lat', 'depth', 'vert', 'yaw')]), np.array([item['wrist']['err'][k] for k in ('lat', 'depth', 'vert', 'yaw')])
                wh, ww = 1 / HEAD_SIG ** 2, 1 / WRIST_SIG ** 2
                ef = (eh * wh + ew * ww) / (wh + ww)
                item['fused'] = dict(lat=float(ef[0]), depth=float(ef[1]), vert=float(ef[2]), yaw=float(ef[3]), ok=bool(cons and item['wrist']['ok']))
        row['runs'].append(item)
    return row


def summarize_p3(rows):
    out = []
    for r in rows:
        cal = [x for x in r['runs'] if x['variant'] != 'gt']
        e = {}
        for nm in ('head', 'wrist', 'wrist_edge', 'fused'):
            errs = [x[nm]['err'] if nm != 'fused' else x[nm] for x in cal if nm in x and (x[nm].get('err') if nm != 'fused' else True)]
            if not errs:
                continue
            e[nm] = {k: dict(mean=float(np.mean([abs(v[k]) for v in errs])), max=float(np.max([abs(v[k]) for v in errs]))) for k in ('lat', 'depth', 'vert', 'yaw')}
        gt = r['runs'][0]
        out.append(dict(tag=r['tag'], gate_wrist=f"{sum(1 for x in cal if x['wrist']['ok'])}/{len(cal)}", consistent=f"{sum(1 for x in cal if x.get('consistent_with_head'))}/{len(cal)}",
                        gt_transform=dict(head=gt['head']['err'], wrist=gt['wrist']['err'], wrist_edge=gt['wrist_edge']['err']), calibrated=e, reasons=sorted({y for x in cal for y in x['wrist']['reasons']})))
    return out


def main_p3(a):
    import vsim_poses as vp
    ctx = vp.Ctx()
    cal = json.load(open(a.calib))
    wcal, hcal = cal['wrist']['noisy_runs'], cal['head']['noisy_runs']
    rows = []
    for f in sorted(glob.glob(str(Path(a.data_dir) / 'p3_*.npz'))):
        d = np.load(f)
        r = wrist_case(Path(f).stem, {k: d[k] for k in d.files}, wcal, hcal, a.sigma_px, a.mode, ctx, spc.Config(anchor='bottom', yaw_prior_deg=-90.0))
        rows.append(r)
        s = summarize_p3([r])[0]
        print(s['tag'], 'gate', s['gate_wrist'], 'consistent', s['consistent'], 'gt-tf wrist', {k: round(v, 2) for k, v in (s['gt_transform']['wrist'] or {}).items()}, 'cal wrist mean/max', {k: (round(v['mean'], 2), round(v['max'], 2)) for k, v in s['calibrated'].get('wrist', {}).items()},
              'head', {k: round(v['mean'], 1) for k, v in s['calibrated'].get('head', {}).items()}, s['reasons'])
    json.dump(dict(rows=rows, summary=summarize_p3(rows), mode=a.mode, sigma_px=a.sigma_px), open(a.out, 'w'), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what')
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--calib', default=str(HERE / 'results' / 'vision_sim' / 'calib.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--sigma-px', type=float, default=1.0)
    ap.add_argument('--mode', default='visible')
    a = ap.parse_args()
    import os
    os.nice(19)
    if a.what == 'p3':
        return main_p3(a)
    calib = json.load(open(a.calib))['head']['noisy_runs']
    cfg = spc.Config(anchor='bottom', yaw_prior_deg=-90.0)       # nominal parking: the AMR faces the cabinet, spine frame x = robot -y
    rows = []
    for f in sorted(glob.glob(str(Path(a.data_dir) / 'p2_*.npz'))):
        d = np.load(f)
        tag = Path(f).stem
        r = run_case(tag, {k: d[k] for k in d.files}, calib, cfg, a.sigma_px, a.mode)
        rows.append(r)
        s = summarize([r])[0]
        print(tag, s.get('gate_pass'), 'partial', s.get('partial'), 'vis', s.get('visible_frac'), 'gt-tf err', s.get('gt_err'), 'cal mean/max', {k: (round(v['mean'], 1), round(v['max'], 1)) for k, v in s.get('stats', {}).items()}, s.get('reasons'))
    json.dump(dict(rows=rows, summary=summarize(rows), mode=a.mode, sigma_px=a.sigma_px), open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
