"""Blade-tip calibration CLI: build a side_cut_blade_tip/v1 file from saved records plus the operator's ruler values.

  python3 -m side_cut_vision.blade_tip_calib --arm left \\
      --live-frames <.../side_cut_vision/live_frames> --ref-look <.../left_04_105057> \\
      --time-from 105058 --time-to 105700 \\
      --ruler-standoff-mm 20.0 --ruler-range-mm 18.5 21.5 --ruler-below-top-mm 16.5 --flap-mm 4.0 \\
      --out-dir scan_results/side_cut_camera_align_20261021/blade_tip_20261115 --name left_blade_tip

Steps (offline only; reads records, writes files; never touches a robot, a camera or ROS):
 (a) the apex pixel: sub-pixel apex of the blade triangle on every selected frame (blade_tip.find_apex), median and
     spread over the frames; a median-image template (+ blade mask) of the patch around it;
 (b) the apex depth: for every frame the side-view chain (face plane) is run exactly as the probe does; the blade
     standoff = distance of the apex-ray point at depth z from the face plane is linear in z, so z is solved so that
     the standoff equals the ruler standoff; median over frames;
 (c) INDEPENDENT validation: the resulting height of the apex below the face top boundary (the edge of the side
     chain), against the ruler's height below the TOP SURFACE (the face boundary is the lower border of the ~4 mm
     exposed flap board, i.e. about flap_mm below the top surface), and the depth/standoff sensitivity.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from typing import List, Optional

import cv2
import numpy as np

from .blade_tip import (BladeTip, SCHEMA, blade_mask, check_blade, find_apex, p_cam_from_pixel, save_blade_tip,
                        DEFAULT_PATCH_HALF)
from .calib import sha256_file
from .detect import DetectParams
from .geom import transform_points
from .measure import measure
from .model import build_arm_model
from .record import load_record, RecordError
from .replay import _record_tool_mask
from .sideview import tip_vs_carton


def select_frames(live_dir: str, ref_look: Optional[str], tol_deg: float, t_from: Optional[str],
                  t_to: Optional[str]) -> List[str]:
    """Live-frame record folders that have a snapshot, whose folder time (HHMMSS) lies in [t_from, t_to] and whose
    joints are within tol_deg of the reference LOOK's joints (the arm at the hold)."""
    ref = None
    if ref_look:
        with open(os.path.join(ref_look, "joint_state.json")) as f:
            ref = np.array(json.load(f)["position"], dtype=float)
    out = []
    for d in sorted(os.listdir(live_dir)):
        p = os.path.join(live_dir, d)
        if not (os.path.isfile(os.path.join(p, "snapshot.json")) and os.path.isfile(os.path.join(p, "color.png"))):
            continue
        t = d.rsplit("_", 1)[-1]
        if (t_from and t < t_from) or (t_to and t > t_to):
            continue
        if ref is not None:
            try:
                with open(os.path.join(p, "joint_state.json")) as f:
                    j = json.load(f)["position"]
                if None in j or np.degrees(np.abs(np.array(j, dtype=float) - ref)).max() > tol_deg:
                    continue
            except (OSError, KeyError, ValueError, TypeError):
                continue
        out.append(p)
    return out


def _stats(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return {"n": 0}
    med = float(np.median(x))
    return {"n": int(len(x)), "median": med, "sd": float(np.std(x)), "mad": float(np.median(np.abs(x - med))),
            "min": float(x.min()), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max())}


def per_frame_side_view(path: str, params: Optional[DetectParams] = None):
    """Run the probe's measurement (TCP tip, no blade) on a record. Returns (rec, model, meas)."""
    rec = load_record(path)
    if rec.snapshot is None:
        raise RecordError(f"{path}: no snapshot")
    model = build_arm_model(rec.snapshot, rec.arm)
    mask, kind = _record_tool_mask(path, rec)
    m = measure(rec.color_rgb, rec.depth, rec.cam, rec.T_wo, model, params or DetectParams(),
                tip_world=rec.tip_world, tool_mask=mask, tool_mask_kind=kind)
    return rec, model, m


def apex_lines(rec, model, sv, uv):
    """For the apex ray at pixel uv: standoff(z) and below-face-boundary(z) in mm are linear in the depth z (the
    apex point is z * ray); evaluated through tip_vs_carton (the exact code path of the probe) at two depths.
    Returns ((s0, s1), (b0, b1), (z0, z1))."""
    z0, z1 = 0.10, 0.20
    out_s, out_b = [], []
    for z in (z0, z1):
        tip = transform_points(rec.T_wo, p_cam_from_pixel(rec.cam, uv, z).reshape(1, 3))[0]
        mm = tip_vs_carton(model, tip, sv)["measured"]
        out_s.append(mm["standoff_mm"])
        out_b.append(mm["below_top_edge_mm"])
    return tuple(out_s), tuple(out_b), (z0, z1)


def _at(lin, z):
    (v0, v1), (z0, z1) = lin
    return v0 + (v1 - v0) * (z - z0) / (z1 - z0)


def _solve(lin, target):
    (v0, v1), (z0, z1) = lin
    if abs(v1 - v0) < 1e-9:
        return None
    return z0 + (target - v0) * (z1 - z0) / (v1 - v0)


VALIDATION_TOL_MM = 3.0


def depth_table(lines, depths) -> list:
    """Median over frames of standoff / below-face-boundary at several apex depths (the sensitivity table)."""
    rows = []
    for z in depths:
        rows.append((z, float(np.median([_at(ls, z) for ls, _ in lines])), float(np.median([_at(lb, z) for _, lb in lines]))))
    return rows


def evaluate(live_dir: str, ref_look: Optional[str], tol_deg: float, bt: BladeTip) -> dict:
    """Run the probe's measurement WITH the blade calibration on every live frame that has a snapshot and report,
    for the frames at the hold (joints within tol of ref_look) and the rest: standoff, below-edge, from-corner and
    the blade-check statuses."""
    hold = set(select_frames(live_dir, ref_look, tol_deg, None, None)) if ref_look else set()
    groups = {"hold_10:50": [], "hold_11:15": [], "other": []}
    for p in select_frames(live_dir, None, 0, None, None):
        t = os.path.basename(p).rsplit("_", 1)[-1]
        key = ("hold_10:50" if t < "110000" else "hold_11:15") if p in hold else "other"
        groups[key].append(p)
    res = {}
    for key, ps in groups.items():
        st, bl, fc, tst, tbl, checks, scores, shifts, ok_n = [], [], [], [], [], {}, [], [], 0
        for p in ps:
            try:
                rec = load_record(p)
                model = build_arm_model(rec.snapshot, rec.arm)
                mask, kind = _record_tool_mask(p, rec)
                m = measure(rec.color_rgb, rec.depth, rec.cam, rec.T_wo, model, DetectParams(),
                            tip_world=rec.tip_world, tool_mask=mask, tool_mask_kind=kind, blade_tip=bt)
            except Exception as exc:                      # noqa: BLE001
                checks["error"] = checks.get("error", 0) + 1
                continue
            bc = m.blade_check or {}
            checks[bc.get("status", "none")] = checks.get(bc.get("status", "none"), 0) + 1
            if bc.get("score") is not None:
                scores.append(bc["score"])
                shifts.append(bc["shift_px"])
            if m.ok:
                ok_n += 1
            tc = (m.tip_vs_carton or {}).get("measured") or {}
            st.append(tc.get("standoff_mm"))
            bl.append(tc.get("below_top_edge_mm"))
            fc.append(tc.get("from_corner_mm"))
            tm = (m.tip_vs_carton_tcp or {}).get("measured") or {}
            tst.append(tm.get("standoff_mm"))
            tbl.append(tm.get("below_top_edge_mm"))
        res[key] = {"n": len(ps), "measurement_ok": ok_n, "blade_check": checks, "standoff_mm": _stats(st),
                    "below_face_boundary_mm": _stats(bl), "from_corner_mm": _stats(fc),
                    "tcp_standoff_mm": _stats(tst), "tcp_below_face_boundary_mm": _stats(tbl),
                    "blade_score": _stats(scores), "blade_shift_px": _stats(shifts)}
    return res


def write_report(path: str, args, bt: BladeTip, prov: dict, verdict: dict, table: list, ev: Optional[dict],
                 skipped: list) -> None:
    a = prov["apex_px"]
    st = a["stats"]
    L = []
    w = L.append
    w(f"# Blade-tip calibration ({args.arm}) - generated by side_cut_vision.blade_tip_calib\n")
    w(f"* created {prov['created']}; file `{os.path.basename(args.name)}.yaml` (schema `{SCHEMA}`), template PNG next to it.")
    w(f"* source frames: `{prov['source_frames_dir']}`; reference LOOK `{prov['reference_look']}`; "
      f"{prov['frame_selection']['n_selected']} frames selected (time {args.time_from}..{args.time_to}, joints within "
      f"{args.joint_tol_deg} deg of the LOOK).\n")
    w("## Apex pixel (step a)\n")
    w(f"* median apex ({bt.pixel_uv[0]:.2f}, {bt.pixel_uv[1]:.2f}) px at full 1280x800 over {st['n_found']}/{st['n_frames']} frames; "
      f"sd u {st['u']['sd']:.2f} / v {st['v']['sd']:.2f} px (MAD {st['u']['mad']:.2f} / {st['v']['mad']:.2f}); "
      f"min..max u {st['u']['min']:.1f}..{st['u']['max']:.1f}, v {st['v']['min']:.1f}..{st['v']['max']:.1f}; "
      f"radial rms {st['radial_sd_px']:.2f} px (= {st['radial_sd_px'] * 0.21:.2f} mm at 0.13 m).")
    if a["median_image_apex"]:
        w(f"* apex of the median image: ({a['median_image_apex'][0]:.2f}, {a['median_image_apex'][1]:.2f}) px.")
    w("* method: the blade is white/grey on saturated brown carton; the half-level boundary of the low-saturation "
      "region is located sub-pixel, a line is fitted to the lower edge and to the sloped upper-left edge and the apex "
      "is their intersection. This is the EXTRAPOLATED sharp corner: the visible tip of the thin point fades into "
      "the carton about 3-5 px to the right of it (the operator's visual (908, 410) is the visible end; the "
      "difference is 3-4 px = 0.7-0.9 mm). On the grey-background home frames the saturation method does not work "
      "(not used there; those frames are only used by the blade check).\n")
    w("## Depth from the ruler standoff (step b)\n")
    d = prov["depth_solve"]
    w(f"* ruler standoff {args.ruler_standoff_mm} mm (range {args.ruler_range_mm[0]}..{args.ruler_range_mm[1]}), "
      f"{len(prov['depth_frames'])} frames: **depth_m = {bt.depth_m:.4f}** (per-frame median {d['per_frame_stats_m']['median']:.4f}, "
      f"sd {d['per_frame_stats_m']['sd'] * 1000:.2f} mm, p5..p95 {d['per_frame_stats_m']['p5'] * 1000:.1f}..{d['per_frame_stats_m']['p95'] * 1000:.1f} mm)."
      + (f" OVERRIDDEN to {args.depth_mm} mm." if args.depth_mm is not None else ""))
    lo, hi = d["depth_for_standoff_range_m"]
    w(f"* sensitivity: standoff {args.ruler_range_mm[0]} mm -> depth {lo * 1000:.1f} mm, standoff {args.ruler_range_mm[1]} mm -> "
      f"depth {hi * 1000:.1f} mm (about 1.1 mm of depth per mm of standoff).")
    w(f"* p_cam_m (`{bt.camera_frame}`) = ({bt.p_cam_m[0] * 1000:.1f}, {bt.p_cam_m[1] * 1000:.1f}, {bt.p_cam_m[2] * 1000:.1f}) mm.\n")
    w("## Independent validation (step c)\n")
    v = prov["validation_below_face_boundary_mm"]
    w(f"* the ruler gives the blade {args.ruler_below_top_mm} mm below the TOP SURFACE; the side chain's edge is the face's top "
      f"boundary, about {args.flap_mm} mm below the top surface (lower border of the exposed flap board), so the ruler "
      f"implies **{verdict['expected_below_face_boundary_mm']:.1f} mm below the face boundary**.")
    m = v["measured"]
    w(f"* measured with the calibrated apex at that depth: median **{m['median']:.2f} mm** below the face boundary "
      f"(sd {m['sd']:.2f}, p5..p95 {m['p5']:.2f}..{m['p95']:.2f}, {m['n']} frames). Difference {verdict['difference_mm']:+.1f} mm; "
      f"tolerance {verdict['tolerance_mm']} mm: **{'PASS' if verdict['passed'] else 'FAIL'}**.")
    w("\n| apex depth mm | standoff mm | below face boundary mm |\n|---|---|---|")
    for z, s_, b_ in table:
        w(f"| {z * 1000:.0f} | {s_:.1f} | {b_:.1f} |")
    w("\nThe height below the boundary changes by about 0.36 mm per mm of depth along the apex ray (the apex is far off "
      "the optical axis and the ray descends), it is NOT independent of the depth.\n")
    if not verdict["passed"]:
        w("**The two ruler numbers (standoff and height) cannot both be met on the apex ray: the standoff fixes the depth "
          "(about 127 mm) and there the apex is level with the face boundary, the ruler wants 12.5 mm below it. The ray "
          "meets the face plane at about 149 mm, 8 mm below the boundary. See the Mismatches in the report to the lead.**\n")
    w("## Evaluation of the finished calibration on all live frames\n")
    if ev:
        w("| group | frames | measurement ok | standoff mm (median, sd) | below face boundary mm | from corner mm | TCP standoff / below | blade_check |")
        w("|---|---|---|---|---|---|---|---|")
        for k, g in ev.items():
            def ms(x):
                return "-" if not x.get("n") else f"{x['median']:.1f} ({x['sd']:.1f})"
            w(f"| {k} | {g['n']} | {g['measurement_ok']} | {ms(g['standoff_mm'])} | {ms(g['below_face_boundary_mm'])} | "
              f"{ms(g['from_corner_mm'])} | {ms(g['tcp_standoff_mm'])} / {ms(g['tcp_below_face_boundary_mm'])} | {g['blade_check']} |")
    else:
        w("(skipped)")
    w("\nBlade-check thresholds (blade_tip.py): NCC window +-15 px, ok = best >= 0.55 and shift <= 4 px; moved = best >= 0.80, "
      "shift > 6 px and score at the expected pixel < 0.45; contrast ratio of the matched patch 0.5..1.6; otherwise "
      "unreadable.")
    w("\n(Tuning evidence of the thresholds on the 2026-11-15 frames: see the hand-written section of the committed "
      "REPORT.md; hold frames: all ok, NCC median 0.98, shift 0-1 px.)")
    if skipped:
        w(f"\nSkipped depth frames: {len(skipped)} (e.g. {skipped[:3]})")
    w("\nOverlays: `apex_overlays.png` (yellow cross = calibrated apex, orange box = template patch).")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def run(args) -> dict:
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    frames = select_frames(args.live_frames, args.ref_look, args.joint_tol_deg, args.time_from, args.time_to) \
        if args.live_frames else []
    frames += [os.path.abspath(r) for r in (args.records or [])]
    if not frames:
        raise SystemExit("no frames selected")
    # ---- (a) the apex pixel on every selected frame
    apex, apex_names, med_stack, bgrs = [], [], [], []
    for p in frames:
        bgr = cv2.imread(os.path.join(p, "color.png"), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[1] != 1280:
            continue
        a = find_apex(bgr)
        if a is not None:
            apex.append(a)
            apex_names.append(os.path.basename(p))
        bgrs.append(bgr)
    if len(apex) < 10:
        raise SystemExit(f"apex found on only {len(apex)} frames")
    A = np.array(apex)
    uv = np.median(A, axis=0)
    apex_stats = {"u": _stats(A[:, 0]), "v": _stats(A[:, 1]), "n_found": len(apex), "n_frames": len(bgrs),
                  "radial_sd_px": float(np.sqrt(np.mean(np.sum((A - uv) ** 2, axis=1))))}
    med_img = np.median(np.array(bgrs[::max(1, len(bgrs) // 80)]), axis=0).astype(np.uint8)
    uv_med_img = find_apex(med_img)
    # ---- the template patch
    l, u, r, dn = DEFAULT_PATCH_HALF
    box = (int(round(uv[0])) - l, int(round(uv[1])) - u, l + r, u + dn)
    template = cv2.cvtColor(med_img, cv2.COLOR_BGR2GRAY)[box[1]:box[1] + box[3], box[0]:box[0] + box[2]].copy()
    mask = blade_mask(med_img, box)
    # ---- (b) the depth from the ruler standoff, on the calibration frames (subsampled: the chain is slow)
    depth_frames = frames[::max(1, len(frames) // args.max_depth_frames)]
    targets = [args.ruler_standoff_mm, args.ruler_range_mm[0], args.ruler_range_mm[1]]
    zs = [[], [], []]
    used, skipped, hand_eye, lines = [], [], None, []
    rec0 = None
    for p in depth_frames:
        try:
            rec, model, m = per_frame_side_view(p)
        except RecordError as exc:
            skipped.append((os.path.basename(p), str(exc)[:60]))
            continue
        if m.sideview is None or not m.sideview.ok:
            skipped.append((os.path.basename(p), ",".join(m.reasons)[:60]))
            continue
        (s0, s1), (b0, b1), zz = apex_lines(rec, model, m.sideview, uv)
        if None in (s0, s1, b0, b1):
            skipped.append((os.path.basename(p), "tip_not_measurable"))
            continue
        lines.append((((s0, s1), zz), (((b0, b1)), zz)))
        z = [_solve(lines[-1][0], t) for t in targets]
        if any(v is None or not np.isfinite(v) for v in z):
            skipped.append((os.path.basename(p), "no_depth_solution"))
            continue
        for k in range(3):
            zs[k].append(z[k])
        used.append(os.path.basename(p))
        rec0 = rec0 or rec
        if hand_eye is None:
            cp = os.path.join(p, "calib.yaml")
            if os.path.isfile(cp):
                hand_eye = {"record_copy": cp, "sha256": sha256_file(cp),
                            "original_path": (rec.measurement or {}).get("meta", {}).get("calib_path"),
                            "recorded_sha256": (rec.measurement or {}).get("meta", {}).get("calib_sha256"),
                            "recorded_status": (rec.measurement or {}).get("meta", {}).get("calib_status")}
    if len(used) < 5:
        raise SystemExit(f"side-view chain ok on only {len(used)} frames")
    depth = float(np.median(zs[0])) if args.depth_mm is None else args.depth_mm / 1000.0
    depth_lo_standoff, depth_hi_standoff = float(np.median(zs[1])), float(np.median(zs[2]))
    p_cam = p_cam_from_pixel(rec0.cam, uv, depth)
    bt = BladeTip(args.arm, rec0.cam.frame_id, (float(uv[0]), float(uv[1])), depth, p_cam, box, template, mask,
                  0.0, {})
    stand = [_at(ls, depth) for ls, _ in lines]
    below = [_at(lb, depth) for _, lb in lines]
    below_lo = [_at(lb, depth_lo_standoff) for _, lb in lines]
    below_hi = [_at(lb, depth_hi_standoff) for _, lb in lines]
    # reference NCC of the template on the calibration frames (in-sample: the template is their median)
    scores = []
    for bgr in bgrs[::max(1, len(bgrs) // 60)]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        c = check_blade(rgb, bt, uv)
        if c["score"] is not None:
            scores.append(c["score_at_expected"])
    ref_ncc = float(np.median(scores)) if scores else 0.0
    bt.ref_ncc = ref_ncc
    below_s = _stats(below)
    expected_below_edge = args.ruler_below_top_mm - args.flap_mm
    prov = {
        "created": _dt.datetime.now().replace(microsecond=0).isoformat(),
        "tool": "side_cut_vision.blade_tip_calib",
        "source_frames_dir": os.path.abspath(args.live_frames) if args.live_frames else None,
        "reference_look": os.path.abspath(args.ref_look) if args.ref_look else None,
        "frame_selection": {"time_from": args.time_from, "time_to": args.time_to,
                            "joint_tol_deg": args.joint_tol_deg, "n_selected": len(frames)},
        "apex_frames": {"n_found": len(apex), "first": apex_names[0], "last": apex_names[-1]},
        "depth_frames": used,
        "apex_px": {"median": [float(uv[0]), float(uv[1])], "median_image_apex": None if uv_med_img is None
                    else [float(uv_med_img[0]), float(uv_med_img[1])], "stats": apex_stats},
        "ruler": {"standoff_mm": args.ruler_standoff_mm, "standoff_range_mm": list(args.ruler_range_mm),
                  "below_top_surface_mm": args.ruler_below_top_mm, "flap_board_mm": args.flap_mm,
                  "expected_below_face_boundary_mm": expected_below_edge,
                  "note": "operator ruler at the 10:50 hold of 2026-11-15 (left arm at left_04_105057)"},
        "depth_solve": {"depth_m": depth, "per_frame_stats_m": _stats(zs[0]),
                        "depth_for_standoff_range_m": [depth_lo_standoff, depth_hi_standoff],
                        "standoff_mm_check": _stats(stand)},
        "validation_below_face_boundary_mm": {"measured": below_s,
                                              "at_standoff_range_depths": [_stats(below_lo), _stats(below_hi)],
                                              "expected_from_ruler": expected_below_edge},
        "hand_eye": hand_eye,
        "skipped_depth_frames": skipped[:20],
        "notes": args.notes or "apex = intersection of the fitted lower and upper-left blade edges (sub-pixel); "
                               "depth solved from the ruler standoff, NOT from the depth image at the blade "
                               "(the blade/handpiece region is masked and the stereo depth is invalid there)",
    }
    vm = below_s.get("median")
    verdict = {"expected_below_face_boundary_mm": expected_below_edge, "measured_below_face_boundary_mm": vm,
               "difference_mm": None if vm is None else vm - expected_below_edge,
               "tolerance_mm": VALIDATION_TOL_MM,
               "passed": vm is not None and abs(vm - expected_below_edge) <= VALIDATION_TOL_MM}
    prov["validation_below_face_boundary_mm"]["verdict"] = verdict
    if args.depth_mm is not None:
        prov["depth_solve"]["override_depth_mm"] = args.depth_mm
    bt.provenance = prov
    yaml_path = os.path.join(out_dir, args.name + ".yaml")
    save_blade_tip(yaml_path, bt)
    _write_overlays(out_dir, frames, uv, box, bt)
    ev = None
    if args.live_frames and not args.no_eval:
        ev = evaluate(args.live_frames, args.ref_look, args.joint_tol_deg, bt)
        prov["evaluation"] = ev
        save_blade_tip(yaml_path, bt)
    table = depth_table(lines, [0.110, 0.120, 0.127, 0.130, 0.136, 0.140, 0.145, 0.149])
    write_report(os.path.join(out_dir, "REPORT.md"), args, bt, prov, verdict, table, ev, skipped)
    return {"yaml": yaml_path, "uv": uv, "depth": depth, "apex_stats": apex_stats, "provenance": prov,
            "ref_ncc": ref_ncc, "verdict": verdict}


def _write_overlays(out_dir: str, frames: List[str], uv, box, bt: BladeTip) -> None:
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    tiles = []
    for p in pick:
        bgr = cv2.imread(os.path.join(p, "color.png"))
        x0, y0 = int(uv[0]) - 70, int(uv[1]) - 55
        crop = bgr[y0:y0 + 110, x0:x0 + 140].copy()
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cx, cy = int(round((uv[0] - x0) * 4)), int(round((uv[1] - y0) * 4))
        cv2.drawMarker(crop, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        cv2.rectangle(crop, (int((box[0] - x0) * 4), int((box[1] - y0) * 4)),
                      (int((box[0] + box[2] - x0) * 4), int((box[1] + box[3] - y0) * 4)), (255, 160, 0), 1)
        cv2.putText(crop, os.path.basename(p), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
    rows = [np.hstack(tiles[i:i + 3]) for i in (0, 3)]
    cv2.imwrite(os.path.join(out_dir, "apex_overlays.png"), np.vstack(rows))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="blade_tip_calib", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["left", "right"])
    ap.add_argument("--live-frames", help="folder of live-frame records (probe --save-live-frames-s)")
    ap.add_argument("--records", nargs="*", help="extra LOOK/live record folders")
    ap.add_argument("--ref-look", help="reference LOOK record: only frames with joints within --joint-tol-deg of it")
    ap.add_argument("--joint-tol-deg", type=float, default=0.3)
    ap.add_argument("--time-from", help="HHMMSS, folder-name time lower bound")
    ap.add_argument("--time-to", help="HHMMSS, upper bound")
    ap.add_argument("--max-depth-frames", type=int, default=60, help="frames used for the depth solve (the "
                    "side-view chain is slow); the apex uses every selected frame")
    ap.add_argument("--ruler-standoff-mm", type=float, default=20.0)
    ap.add_argument("--ruler-range-mm", type=float, nargs=2, default=[18.5, 21.5])
    ap.add_argument("--ruler-below-top-mm", type=float, default=16.5, help="blade tip below the TOP SURFACE")
    ap.add_argument("--flap-mm", type=float, default=4.0, help="top surface to the face's top boundary (exposed flap)")
    ap.add_argument("--depth-mm", type=float, default=None, help="override: use this apex depth (mm) instead of the "
                    "one solved from the ruler standoff (recorded in the provenance)")
    ap.add_argument("--no-eval", action="store_true", help="skip the evaluation of the finished calibration on all "
                    "frames of --live-frames (slow: runs the chain on every frame)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--notes", default="")
    args = ap.parse_args(argv)
    args.name = args.name or f"{args.arm}_blade_tip"
    res = run(args)
    st = res["apex_stats"]
    p = res["provenance"]
    print(f"{res['yaml']}\n apex px ({res['uv'][0]:.2f}, {res['uv'][1]:.2f}) sd ({st['u']['sd']:.2f}, {st['v']['sd']:.2f}) "
          f"over {st['n_found']}/{st['n_frames']} frames\n depth {res['depth'] * 1000:.1f} mm "
          f"(standoff {args.ruler_range_mm[0]}..{args.ruler_range_mm[1]} mm -> {p['depth_solve']['depth_for_standoff_range_m'][0] * 1000:.1f}.."
          f"{p['depth_solve']['depth_for_standoff_range_m'][1] * 1000:.1f} mm)\n below face boundary "
          f"{p['validation_below_face_boundary_mm']['measured'].get('median')} mm (ruler-implied "
          f"{p['validation_below_face_boundary_mm']['expected_from_ruler']}); ref NCC {res['ref_ncc']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
