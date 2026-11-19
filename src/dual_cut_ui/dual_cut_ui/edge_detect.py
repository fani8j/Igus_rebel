"""Find the real top edge of a carton face in an after-inspection photo (colour + aligned depth), for the truth drawing tool.

Operator 2026-11-16: the right wrist camera has no hand-eye calibration (capture.py mount 'seed_from_left_UNCALIBRATED'), so the
projected line (meta predicted.line_px) lands up to ~200 px off the real edge.  The depth image does not depend on that guess:
1. fit the face plane (RANSAC) to depth pixels around the predicted line;
2. walk up from inside the face, per column along the line, to where the pixels leave that plane -> edge points; robust line fit;
3. mm along the edge: pixels on the detected line are intersected with the face plane (3D); the face's two ends are where the
   plane stops just below the edge.  If both ends are found and the measured length agrees with the snapshot's line length
   (12 %), mm = distance from the end nearer to the predicted 0-mm end, scaled to the snapshot length; otherwise the predicted
   end points are projected onto the detected line (only the sideways error is corrected).
Returns line_px samples in the SAME convention as the meta's predicted.line_px (sample i = span_mm[0] + (span_mm[1] -
span_mm[0]) * i / (n - 1) mm), or None when no edge is found (the caller keeps the predicted line).  Read-only on the photos.
"""
from typing import List, Optional

import numpy as np

TOL_M = 0.008


def _unit_up(p0, p1):
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    return d, (-n if n[1] > 0 else n)                      # n = image "up"


def detect(depth_mm: np.ndarray, meta: dict, n_out: Optional[int] = None) -> Optional[dict]:
    import cv2
    K = np.asarray(meta["camera_info"]["K"], float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    raw = meta["predicted"]["line_px"]
    pts = np.array([p for p in raw if p], float)
    if len(pts) < 2:
        return None
    n_out = n_out or len(raw)
    p0, p1 = pts[0], pts[-1]
    d, up = _unit_up(p0, p1)
    H, W = depth_mm.shape[:2]
    rng = np.random.default_rng(0)

    def ray(u, v):
        return np.array([(u - cx) / fx, (v - cy) / fy, 1.0])

    def P(u, v):
        if not (0 <= u < W and 0 <= v < H):
            return None
        z = float(depth_mm[int(v), int(u)]) / 1000.0
        return None if z <= 0 else ray(u, v) * z

    cand = []
    for t in np.linspace(0.1, 0.9, 30):
        base = p0 + (p1 - p0) * t
        for s in np.arange(-400, 260, 12):
            q = P(*(base + up * s))
            if q is not None:
                cand.append(q)
    if len(cand) < 50:
        return None
    Q = np.array(cand)
    best = None
    for _ in range(300):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        nn = np.cross(b - a, c - a)
        if np.linalg.norm(nn) < 1e-9:
            continue
        nn /= np.linalg.norm(nn)
        k = int((np.abs((Q - a) @ nn) < TOL_M).sum())
        if best is None or k > best[0]:
            best = (k, nn, a)
    if best is None or best[0] < 40:
        return None
    _, nn, a = best

    def on_plane(u, v):
        q = P(u, v)
        return None if q is None else abs((q - a) @ nn) < TOL_M

    edge = []
    for t in np.linspace(0.05, 0.95, 60):
        base = p0 + (p1 - p0) * t
        last = None
        for s in np.arange(-400, 300, 3):
            u, v = base + up * s
            r = on_plane(u, v)
            if r is None:
                continue
            if r:
                last = (u, v)
            elif last is not None:
                edge.append(last)
                break
    if len(edge) < 10:
        return None
    E = np.array(edge)
    best = None
    for _ in range(200):
        i, j = rng.choice(len(E), 2, replace=False)
        dd = E[j] - E[i]
        if np.linalg.norm(dd) < 20:
            continue
        nr = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
        inl = np.abs((E - E[i]) @ nr) < 6
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 8:
        return None
    vx, vy, x0, y0 = cv2.fitLine(E[best].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    o, ld = np.array([x0, y0], float), np.array([vx, vy], float)
    if ld @ d < 0:
        ld = -ld                                            # same direction as predicted 0 mm -> end
    ang = float(np.degrees(np.arccos(np.clip(abs(ld @ d), -1, 1))))
    if ang > 15.0:
        return None

    def to3d(px):                                           # pixel on the line -> point on the face plane
        r = ray(*px)
        den = r @ nn
        return None if abs(den) < 1e-9 else r * ((a @ nn) / den)

    # face extent along the detected edge: where the plane stops just BELOW it
    t0 = float((p0 - o) @ ld)
    t1 = float((p1 - o) @ ld)
    tm = 0.5 * (t0 + t1)

    def inside(t):
        r = on_plane(*(o + ld * t - up * 8))
        return bool(r)

    def walk(sign):
        t, miss, last = tm, 0, None
        while abs(t - tm) < 3000:
            t += sign * 3
            u, v = o + ld * t
            if not (0 <= u < W and 0 <= v < H):
                return None                                 # ran out of the image: end not visible
            ok = inside(t)
            if ok:
                last, miss = t, 0
            else:
                miss += 1
                if miss > 6:
                    return last
        return None
    span = [float(x) for x in meta.get("span_mm") or [0.0, float(meta.get("line_len_mm") or 0.0)]]
    L = float(meta.get("line_len_mm") or 0.0)
    ta, tb = walk(-1), walk(+1)
    out_pts: List[Optional[List[float]]] = []
    source = "detected_edge_projected_ends"
    if ta is not None and tb is not None and span[0] <= 1.0 and span[1] >= L - 1.0 and L > 0:
        A, B = to3d(o + ld * ta), to3d(o + ld * tb)
        if A is not None and B is not None:
            meas = float(np.linalg.norm(B - A)) * 1000.0
            if abs(meas - L) / L <= 0.12:
                source = "detected_edge_and_corners"
                for i in range(n_out):
                    s_mm = span[0] + (span[1] - span[0]) * i / (n_out - 1)
                    X = A + (B - A) * (s_mm / L)
                    x = X / X[2]
                    out_pts.append([float(fx * x[0] + cx), float(fy * x[1] + cy)])
    if not out_pts:
        for i in range(n_out):
            u = p0 + (p1 - p0) * i / (n_out - 1)           # predicted sample, moved perpendicular onto the detected line
            t = float((u - o) @ ld)
            q = o + ld * t
            out_pts.append([float(q[0]), float(q[1])])
    shift = float(np.mean([abs(float((np.array(q) - p) @ up)) for q, p in zip(out_pts, np.linspace(p0, p1, n_out))]))
    return {"line_px": out_pts, "source": source, "mean_shift_px": round(shift, 1), "angle_deg": round(ang, 2),
            "edge_points": int(best.sum())}
