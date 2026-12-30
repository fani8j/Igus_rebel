"""Figures of the vision study (no Isaac).  NEW file.  python3 tests/vision_sim_figures.py  -> tests/results/vision_sim/*.png"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE))
import charuco_calib_sim as cs  # noqa: E402
import vision_standin as vs  # noqa: E402
import spine_pose_converter as spc  # noqa: E402
import vision_sim_convert as vc  # noqa: E402

OUT = HERE / 'results' / 'vision_sim'
DATA = Path('/home/farhan/.cache_medicine_scratch/vision_sim')


def fig_p1():
    c = json.load(open(OUT / 'calib.json'))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    labs = ['head 336\n(eye-to-hand)', 'wrist 305\n(eye-in-hand)']
    for k, (key, ttl, unit) in enumerate((('X_mm', 'hand-eye X translation error', 'mm'), ('X_deg', 'hand-eye X rotation error', 'deg'), ('work_pt_mm', 'error at the working point\n(head: T2 spine, wrist: 0.21 m ahead)', 'mm'))):
        w = 0.25
        for i, cam in enumerate(('head', 'wrist')):
            r = c[cam]
            nf = r['noise_free'][key]
            st = r['noisy_stats'][key]
            ax[k].bar(i - w, nf, w, color='tab:green', label='noise-free' if i == 0 else None)
            ax[k].bar(i, st['mean'], w, color='tab:blue', label='noisy mean (10 seeds)' if i == 0 else None)
            ax[k].bar(i + w, st['max'], w, color='tab:red', label='noisy max' if i == 0 else None)
        ax[k].set_xticks([0, 1])
        ax[k].set_xticklabels(labs)
        ax[k].set_title(ttl)
        ax[k].set_ylabel(unit)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'p1_handeye_errors.png', dpi=110)
    plt.close(fig)


def fig_p2():
    p = json.load(open(OUT / 'p2.json'))['summary']
    rows = [r for r in p if r.get('stats')]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for k, (key, unit) in enumerate((('lat', 'mm'), ('depth', 'mm'), ('vert', 'mm'), ('yaw', 'deg'))):
        ax[k].bar(x - 0.2, [r['stats'][key]['mean'] for r in rows], 0.4, label='mean |err| over 10 calibrations')
        ax[k].bar(x + 0.2, [r['stats'][key]['max'] for r in rows], 0.4, label='max')
        ax[k].set_xticks(x)
        ax[k].set_xticklabels([r['tag'][3:] for r in rows], rotation=60)
        ax[k].set_title({'lat': 'lateral (cabinet X)', 'depth': 'depth (cabinet Y)', 'vert': 'vertical', 'yaw': 'yaw'}[key] + ' ' + unit)
    ax[0].legend()
    fig.suptitle('P2 head camera -> spine pose, calibrated transforms (T6, T7, T8 are outside the head FOV)')
    fig.tight_layout()
    fig.savefig(OUT / 'p2_head_errors.png', dpi=110)
    plt.close(fig)


def fig_p3():
    p = json.load(open(OUT / 'p3.json'))['summary']
    x = np.arange(len(p))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for k, (key, unit) in enumerate((('lat', 'mm'), ('depth', 'mm'), ('vert', 'mm'), ('yaw', 'deg'))):
        for j, (nm, col) in enumerate((('head', 'tab:orange'), ('wrist', 'tab:blue'), ('fused', 'tab:green'))):
            ax[k].bar(x + (j - 1) * 0.27, [r['calibrated'][nm][key]['mean'] for r in p], 0.27, color=col, label=nm)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels([r['tag'][3:] for r in p])
        ax[k].set_title(key + ' ' + unit + ' (mean over 10 calibrations)')
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'p3_wrist_vs_head_errors.png', dpi=110)
    plt.close(fig)


def fig_p4():
    p = json.load(open(OUT / 'p4.json'))
    steps = ['1_press', '2_vacuum', '3_pull', '4a_approach', '4b_clamp', '5_release_after_clamp', '6_extract', '7_lift50', '8_left_home']
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, k in enumerate('abc'):
        r = p['isaac'][k]
        for j, st in enumerate(steps):
            ok = r['steps_ok'][st]
            ax[0].add_patch(plt.Rectangle((j, 2 - i), 0.95, 0.9, color='tab:green' if ok else 'tab:red'))
    ax[0].set_xlim(0, len(steps))
    ax[0].set_ylim(0, 3)
    ax[0].set_xticks(np.arange(len(steps)) + 0.5)
    ax[0].set_xticklabels([s_[:11] for s_ in steps], rotation=45, ha='right')
    ax[0].set_yticks([0.45, 1.45, 2.45])
    ax[0].set_yticklabels(['(c) head + wrist', '(b) head only', '(a) nominal, no vision'])
    ax[0].set_title(f"Isaac T2 pick, parking error {p['injected']['lat_mm']} / {p['injected']['depth_mm']} mm, {p['injected']['yaw_deg']} deg")
    cats = ['PASS', 'FAIL', 'FAIL_CLOSED']
    cols = ['tab:green', 'tab:orange', 'tab:gray']
    for j, lab in enumerate(('b', 'c')):
        cnt = [sum(1 for g in p['plan_generation_10_calibrations'] if g[lab]['status'] == c_) for c_ in cats]
        bot = 0
        for c_, n, col in zip(cats, cnt, cols):
            ax[1].bar(j, n, bottom=bot, color=col, label=c_ if j == 0 else None)
            bot += n
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(['head only', 'head + wrist'])
    ax[1].set_title('re-targeted plan vs own checker, 10 calibrations')
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'p4_closed_loop.png', dpi=110)
    plt.close(fig)


def draw_box(im, pts, col, th=1):
    cv2.polylines(im, [np.round(pts).astype(np.int32)], True, col, th)


def fig_views():
    # head view: all P2 targets, crop around each spine with stand-in box (green), GT rectangle (yellow) and the converter estimate (red cross, GT transforms)
    cam = cs.HEAD_CAM
    maps = cs.distort_maps(cam)
    tiles = []
    for tag in ('p2_T2', 'p2_T2_e1', 'p2_T3', 'p2_T4', 'p2_T5', 'p2_E1'):
        d = dict(np.load(DATA / 'p2' / f'{tag}.npz'))
        gt = vc.gt_spine(tag, d)
        Tc = d['T_robot_cam_head']
        cc = (np.linalg.inv(Tc) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
        det = vs.spine_detection(d['depth_head'], cc, cam.K, cam.dist)
        im = cs.distort_image(d['rgb_head'], maps)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        gtpx = vs.pinhole_to_distorted(vs.project_pinhole(cc, cam.K), cam.K, cam.dist)
        draw_box(im, gtpx, (0, 255, 255))
        draw_box(im, det['corners_uv'], (0, 255, 0))
        dn = cs.depth_noise(cs.distort_image(d['depth_head'], maps, nearest=True), np.random.default_rng(1), '336')
        res = spc.convert(dn, spc.Detection(det['point_uv'], det['corners_uv'], gt['box']), spc.CameraInfo(cam.K, cam.dist, cam.size), Tc, spc.Config(anchor='bottom'))
        pose = res['pose'] if res['ok'] else res['pose_if_ignored']
        pc = (np.linalg.inv(Tc) @ np.append(pose[:3, 3], 1))[:3]
        uv = cam.project(pc.reshape(1, 3))[0]
        cv2.drawMarker(im, tuple(int(v) for v in uv), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        cx, cy = np.round(gtpx.mean(0)).astype(int)
        crop = im[max(0, cy - 90):cy + 90, max(0, cx - 120):cx + 120]
        crop = cv2.resize(crop, (600, 450), interpolation=cv2.INTER_CUBIC)
        e = vc.err_in_frame(pose, gt['T'])
        cv2.putText(crop, f"{tag[3:]}  ok={res['ok']} lat {e['lat']:.1f} dep {e['depth']:.1f} vert {e['vert']:.1f} mm", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(crop, f"{tag[3:]}  ok={res['ok']} lat {e['lat']:.1f} dep {e['depth']:.1f} vert {e['vert']:.1f} mm", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        tiles.append(crop)
        if tag == 'p2_T2':
            full = im.copy()
    top = np.hstack(tiles[:3])
    bot = np.hstack(tiles[3:])
    cv2.imwrite(str(OUT / 'head_standin_detections.png'), np.vstack([top, bot]))
    cv2.imwrite(str(OUT / 'head_view_T2_full.png'), cv2.resize(full, None, fx=0.5, fy=0.5))
    # wrist view at the camera stop
    camw = cs.WRIST_CAM
    mw = cs.distort_maps(camw)
    for tag in ('p3_c0', 'p3_e1'):
        d = dict(np.load(DATA / 'p3' / f'{tag}.npz'))
        gt = vc.gt_spine(tag, d)
        Tw = d['T_robot_cam_wrist']
        cw = (np.linalg.inv(Tw) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
        det = vs.spine_detection(d['depth_wrist'], cw, camw.K, camw.dist)
        im = cv2.cvtColor(cs.distort_image(d['rgb_wrist'], mw), cv2.COLOR_RGB2BGR)
        draw_box(im, vs.pinhole_to_distorted(vs.project_pinhole(cw, camw.K), camw.K, camw.dist), (0, 255, 255), 2)
        draw_box(im, det['corners_uv'], (0, 255, 0), 2)
        dn = cs.depth_noise(cs.distort_image(d['depth_wrist'], mw, nearest=True), np.random.default_rng(1), '305')
        cfg = spc.Config(**dict(vc.WRIST_CFG, edge_refine=True))
        res = spc.convert(dn, spc.Detection(det['point_uv'], det['corners_uv'], gt['box']), spc.CameraInfo(camw.K, camw.dist, camw.size), Tw, cfg)
        pose = res['pose'] if res['ok'] else res['pose_if_ignored']
        pc = (np.linalg.inv(Tw) @ np.append(pose[:3, 3], 1))[:3]
        uv = camw.project(pc.reshape(1, 3))[0]
        cv2.drawMarker(im, tuple(int(v) for v in uv), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        e = vc.err_in_frame(pose, gt['T'])
        cv2.putText(im, f"{tag[3:]} wrist at camera stop: ok={res['ok']}  lat {e['lat']:.2f} dep {e['depth']:.2f} vert {e['vert']:.2f} mm  yaw {e['yaw']:.2f} deg", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(im, f"{tag[3:]} wrist at camera stop: ok={res['ok']}  lat {e['lat']:.2f} dep {e['depth']:.2f} vert {e['vert']:.2f} mm  yaw {e['yaw']:.2f} deg", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        cv2.imwrite(str(OUT / f'wrist_view_camera_stop_{tag[3:]}.png'), im)


if __name__ == '__main__':
    for f in (fig_p1, fig_p2, fig_p3, fig_p4, fig_views):
        f()
        print('done', f.__name__)
