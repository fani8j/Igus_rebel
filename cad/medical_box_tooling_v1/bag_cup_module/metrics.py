"""Candidate metrics (all in link6 unless noted): interference / distances (OCC), keep-out, camera + scanner occlusion (v7 method), wrist clearance (v7 wrist.py), flange-screw access,
swap access + cartridge removal sweep, free cone / tilted-bag-plane test, pressed pose vs carton + neighbours, mass / CoG."""
import math, sys, os, importlib.util, time
import numpy as np, trimesh
from scipy.spatial import cKDTree
import params as P
import context as CX
from parts import L
from meshlib_local import to_mesh
from OCP.BRepExtrema import BRepExtrema_DistShapeShape

V7 = P.V7
RB, T_BL, T_LB = V7.RB, V7.T_BL, V7.T_LB


def occ_dist(a, b):
    d = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped); d.Perform(); return d.Value()


def bbox_gap(a, b):
    ba, bb = a.BoundingBox(), b.BoundingBox()
    return max(ba.xmin - bb.xmax, bb.xmin - ba.xmax, ba.ymin - bb.ymax, bb.ymin - ba.ymax, ba.zmin - bb.zmax, bb.zmin - ba.zmax)


def pair_table(new_parts, tool_shapes, near=15.0, skip=(), exact_dist=True):
    """new parts x tool shapes: boolean overlap volume + exact distance for pairs whose bounding boxes are < `near` apart.  skip = set of (new, tool) pairs that are designed contacts."""
    rows = []
    for d in new_parts:
        for tn, ts in tool_shapes.items():
            if (d['name'], tn) in skip:
                continue
            g = bbox_gap(d['shape'], ts)
            if g > near:
                continue
            v = L.common_vol(d['shape'], ts)
            dist = occ_dist(d['shape'], ts) if (exact_dist and v < 0.01) else 0.0
            rows.append(dict(new=d['name'], tool=tn, overlap_mm3=float(v), distance_mm=float(dist)))
    return rows


def mesh_dict(parts, tol=0.1):
    return {d['name']: to_mesh(d['shape'], tol=tol, ang=0.2) for d in parts}


def surf_pts(m, n, seed=0):
    p, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.vstack([p, np.asarray(m.vertices)])


# ------------------------------------------------------------------------------------------------ keep-out (left)
def keepout_left(new_meshes):
    """v7 rule: nothing but the pads / bar above P z = LIP_Z - 40 = 119.  z_P of every module vertex (T_LB)."""
    zmax = {}
    for n, m in new_meshes.items():
        p = np.asarray(m.vertices) @ T_LB[:3, :3].T + T_LB[:3, 3]
        zmax[n] = float(p[:, 2].max())
    zm = max(zmax.values())
    return dict(limit_z_P=V7.KEEPOUT_Z, max_z_P_by_part={k: round(v, 2) for k, v in zmax.items()}, max_z_P=round(zm, 2), margin_mm=round(V7.KEEPOUT_Z - zm, 2), pass_=bool(zm <= V7.KEEPOUT_Z - 0.05))


# ------------------------------------------------------------------------------------------------ camera / scanner (left), exactly the v7 rays
def _tool_P_meshes(exclude=()):
    out = {}
    for n, m in CX.left_meshes().items():
        if n in exclude:
            continue
        mm = m.copy(); mm.apply_transform(T_LB); out[n] = mm
    return out


def camera_occlusion(new_meshes, ngrid=(45, 33)):
    Tc = V7.T_CAM
    hf, vf = V7.C.CAMERA['depth_fov_deg']
    ZS = V7.LIP_Z + V7.APPROACH_GAP
    ths = np.degrees(np.arctan(np.linspace(-math.tan(math.radians(hf / 2)), math.tan(math.radians(hf / 2)), ngrid[0])))
    phs = np.degrees(np.arctan(np.linspace(-math.tan(math.radians(vf / 2)), math.tan(math.radians(vf / 2)), ngrid[1])))
    O3 = [np.array([0, 0, 0.05]), np.array([-9.0, 0, 0.05]), np.array([9.0, 0, 0.05])]
    o, d = [], []
    for p in O3:
        for th in ths:
            for ph in phs:
                dl = np.array([math.tan(math.radians(th)), math.tan(math.radians(ph)), 1.0]); dl /= np.linalg.norm(dl)
                o.append((Tc @ np.append(p, 1))[:3]); d.append(Tc[:3, :3] @ dl)
    o = np.array(o); d = np.array(d)
    tool = _tool_P_meshes(exclude=('camera_gemini305',))
    newP = {}
    for n, m in new_meshes.items():
        mm = m.copy(); mm.apply_transform(T_LB); newP[n] = mm

    def frac(meshes):
        if not meshes:
            return 0.0
        ri = trimesh.ray.ray_triangle.RayMeshIntersector(trimesh.util.concatenate(list(meshes)))
        loc, ir, _ = ri.intersects_location(o, d, multiple_hits=False)
        dz = np.where(d[:, 2] > 1e-6, d[:, 2], 1e-6)
        lim = (ZS - o[:, 2]) / dz
        hit = np.zeros(len(o), bool)
        for l_, i_ in zip(loc, ir):
            if np.linalg.norm(l_ - o[i_]) < lim[i_]:
                hit[i_] = True
        return float(hit.mean())
    base = frac(list(tool.values()))
    both = frac(list(tool.values()) + list(newP.values()))
    by_part = {n: frac([m]) for n, m in newP.items()}
    return dict(blocked_pct_tool_only=100 * base, blocked_pct_with_module=100 * both, blocked_pct_by_new_part={k: 100 * v for k, v in by_part.items() if v > 0}, n_rays=int(len(o)),
                pass_=bool(both <= base + 1e-9))


def scanner_occlusion(new_meshes):
    Ts = V7.T_SCAN
    hf, vf = V7.SCAN_FOV_DEG; th_, tv_ = V7.SCAN_FOV_TOL_DEG
    pupil = (Ts @ np.array([0, 0, V7.SCAN_PUPIL_A, 1.0]))[:3]

    def dirs(hfov, vfov, n=(15, 15)):
        out = []
        for th in np.degrees(np.arctan(np.linspace(-math.tan(math.radians(hfov / 2)), math.tan(math.radians(hfov / 2)), n[0]))):
            for ph in np.degrees(np.arctan(np.linspace(-math.tan(math.radians(vfov / 2)), math.tan(math.radians(vfov / 2)), n[1]))):
                dl = np.array([math.tan(math.radians(th)), math.tan(math.radians(ph)), 1.0]); dl /= np.linalg.norm(dl)
                out.append(Ts[:3, :3] @ dl)
        return np.array(out)
    tool = _tool_P_meshes(exclude=('scanner_se4710',))
    newP = []
    for n, m in new_meshes.items():
        mm = m.copy(); mm.apply_transform(T_LB); newP.append(mm)
    res = {}
    for tag, dv in (('nominal_42x28', dirs(hf, vf)), ('with_pointing_tolerance_44x32', dirs(hf + 2 * th_, vf + 2 * tv_))):
        O = np.tile(pupil, (len(dv), 1))
        out = {}
        for k, ms in (('tool_only', list(tool.values())), ('with_module', list(tool.values()) + newP)):
            ri = trimesh.ray.ray_triangle.RayMeshIntersector(trimesh.util.concatenate(ms))
            loc, ir, _ = ri.intersects_location(O, dv, multiple_hits=False)
            out[k] = int(sum(1 for l_, i_ in zip(loc, ir) if np.linalg.norm(l_ - O[i_]) < 300.0))
        res[tag] = dict(n_rays=int(len(dv)), clipped_tool_only=out['tool_only'], clipped_with_module=out['with_module'])
    res['pass_'] = bool(all(v['clipped_with_module'] <= v['clipped_tool_only'] for v in res.values() if isinstance(v, dict)))
    return res


# ------------------------------------------------------------------------------------------------ wrist (v7 method, both arms: the ReBeL wrist is the same)
_WR = {}


def wrist_clearance(new_meshes, per_part=2500, q5_step=6.0, q6_step=22.0, thr=3.0, n_pts=8000, existing_pts=None):
    WR = CX.wrist_mod()
    if 'W' not in _WR:
        _WR['W'] = WR.Wrist(60000)
    W = _WR['W']
    pts = np.vstack([surf_pts(m, per_part, seed=3) for m in new_meshes.values()])
    rng = np.random.default_rng(0)
    if len(pts) > n_pts:
        pts = pts[rng.choice(len(pts), n_pts, replace=False)]
    q5d = np.arange(-94.0, 94.1, q5_step)
    if q5d[-1] < 93.9:
        q5d = np.append(q5d, 94.0)                         # the joint limit +94 deg is always in the grid (the -94..+92 grid made full_q5_range_all_q6 unreachable)
    q5s = np.radians(q5d); q6s = np.radians(np.arange(-176.0, 176.1, q6_step))
    M = np.zeros((len(q6s), len(q5s))); who = [[None] * len(q5s) for _ in q6s]
    for i, q6 in enumerate(q6s):
        for j, q5 in enumerate(q5s):
            d = W.distances(pts, q5, q6)
            k = min(d, key=d.get); M[i, j] = d[k]; who[i][j] = k
    runs = []
    for i in range(len(q6s)):
        ok = M[i] >= thr; best = None; j = 0
        while j < len(ok):
            if ok[j]:
                k = j
                while k + 1 < len(ok) and ok[k + 1]:
                    k += 1
                if best is None or (k - j) > (best[1] - best[0]):
                    best = (j, k)
                j = k + 1
            else:
                j += 1
        runs.append(None if best is None else (float(math.degrees(q5s[best[0]])), float(math.degrees(q5s[best[1]]))))
    imin = np.unravel_index(np.argmin(M), M.shape)
    link_min = {}
    for i in range(len(q6s)):
        for j in range(len(q5s)):
            w = who[i][j]
            if w not in link_min or M[i, j] < link_min[w][0]:
                link_min[w] = (float(M[i, j]), float(math.degrees(q5s[j])), float(math.degrees(q6s[i])))
    # static: module points below the flange plane vs the link6 housing
    l6 = cKDTree(WR.link_points('link6', 120000))
    below = pts[pts[:, 2] < V7.FLANGE_Z + 3.0]
    d_l6 = float(l6.query(below)[0].min()) if len(below) else None
    full = all(r is not None and r[0] <= -93.9 and r[1] >= 93.9 for r in runs)
    allowed_all = [r for r in runs if r is not None]
    lo = max(r[0] for r in allowed_all) if len(allowed_all) == len(runs) else None
    hi = min(r[1] for r in allowed_all) if len(allowed_all) == len(runs) else None
    return dict(threshold_mm=thr, overall_min_mm=float(M.min()), overall_min_at_q5_q6_deg=[float(math.degrees(q5s[imin[1]])), float(math.degrees(q6s[imin[0]]))], closest_link_at_min=who[imin[0]][imin[1]],
                per_link_minimum_mm={k: dict(mm=round(v[0], 1), q5_deg=v[1], q6_deg=v[2]) for k, v in link_min.items()}, fraction_of_grid_clear=float((M >= thr).mean()),
                allowed_q5_for_all_q6_deg=[lo, hi], full_q5_range_all_q6=bool(full), q5_grid_deg=np.degrees(q5s).round(1).tolist(), q6_grid_deg=np.degrees(q6s).round(1).tolist(),
                allowed_q5_run_per_q6_deg=[None if r is None else [round(r[0], 1), round(r[1], 1)] for r in runs],
                n_points=int(len(pts)), lowest_z_mm=float(pts[:, 2].min()), n_below_flange_plane=int(len(below)), min_distance_below_flange_to_link6_mm=d_l6,
                method='module surface samples vs link4 / motor4 / motor5 / link5 meshes (v7 wrist.py, KD-tree ~1 mm), q5 -94..94 step %.0f, q6 -176..176 step %.0f, q4 = 0; link6 housing only for points below the flange plane' % (q5_step, q6_step),
                pass_=bool(float(M.min()) >= thr and (d_l6 is None or d_l6 >= thr)))


# ------------------------------------------------------------------------------------------------ free cone / tilted bag plane
def cup_frame_axes(T_LC, size):
    c = P.CUPS[size]
    lip_C = np.array([P.X_END + c['height'], 0.0, P.Z_AX])
    lip = (T_LC @ np.append(lip_C, 1))[:3]
    ax = T_LC[:3, 0]
    return lip, ax, c


def free_cone(others_meshes, T_LC, size, half_deg=30.0, tilt_deg=30.0, n=4000):
    """others_meshes: every tool/module part EXCEPT the cup.  (a) the user's cone: apex at the lip centre, half angle 30 deg beyond the lip (no other point inside); (b) a flat bag touching the lip rim,
    tilted by up to `tilt_deg` about any axis in the lip plane: no other point may be on the outer side of that plane (clearance = min over azimuths and over all points of the plane distance).
    Returns the cone violation count, the largest tilt for which every azimuth is clear (capped at 60 deg) and the minimum plane clearance at `tilt_deg`."""
    lip, ax, c = cup_frame_axes(T_LC, size)
    Rl = c['od_min'] * P.LIP_OD_RATIO / 2
    pts = np.vstack([surf_pts(m, n, seed=5) for m in others_meshes.values()])
    rel = pts - lip
    a = rel @ ax                                            # axial coordinate beyond the lip (> 0 = further out)
    lat = rel - np.outer(a, ax)
    r = np.linalg.norm(lat, axis=1)
    in_cone = (a > 0) & (r < a * math.tan(math.radians(half_deg)))
    # an orthonormal basis of the lip plane
    e1 = np.cross(ax, [0, 0, 1.0]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.cross(ax, [0, 1.0, 0]); e2 = np.cross(ax, e1)

    def clearance(theta_deg):
        th = math.radians(theta_deg); worst = 1e9
        for phi in np.radians(np.arange(0, 360, 10.0)):
            u = math.cos(phi) * e1 + math.sin(phi) * e2                      # azimuth of the tilt direction (rim point Q on that side)
            nrm = math.cos(th) * ax + math.sin(th) * u
            Q = lip + Rl * u
            s = rel @ nrm - (Q - lip) @ nrm                               # signed distance of every point beyond the plane (>0 = in front of the plane = collision)
            worst = min(worst, -float(s.max()))
        return worst
    ths = np.arange(0, 60.1, 5.0)
    cl = [clearance(t) for t in ths]
    ok = [t for t, v in zip(ths, cl) if v > 0]
    max_ok = 0.0
    for t, v in zip(ths, cl):
        if v > 0:
            max_ok = float(t)
        else:
            break
    return dict(lip_centre_link6=lip.round(3).tolist(), cup_axis_link6=ax.round(5).tolist(), lip_radius_mm=Rl, cone_half_angle_deg=half_deg, n_points_in_cone=int(in_cone.sum()),
                nearest_other_point_in_front_of_lip_plane_mm=float(a.max()) if len(a) else None,
                clearance_at_tilt_mm={str(int(t)): round(v, 2) for t, v in zip(ths, cl)}, max_clear_tilt_deg=max_ok, clearance_at_30deg_mm=round(clearance(tilt_deg), 2),
                pass_cone=bool(in_cone.sum() == 0), pass_tilt30=bool(clearance(tilt_deg) > 0), pass_=bool(in_cone.sum() == 0 and clearance(tilt_deg) > 0),
                max_axial_coordinate_of_other_points_mm=float(a.max()))


# ------------------------------------------------------------------------------------------------ swap access
LIFT, SLIDE = P.SCREW_UNSCREW_TRAVEL + 1.0, 30.0   # removal: the captive screw jacks the cartridge up while it is unscrewed (thread tail 6 mm): lift 7 mm = tail 1 mm clear of the seat (dowels 4 mm are clear after 4), slide 30 mm along +x_C, lift out 60 mm


def swap_access(new_parts_C_names, others_meshes, T_LC, mod_shapes_C, size, step=1.0):
    """(1) free hand space at the thumb-screw head: (a) a fingertip cylinder r 7 x 12 mm above the head along +z_C, (b) the two pinch sectors beside the head (+-20 deg around +-y_C, radius 6.5..14, head height) free of other parts;
    (2) the cartridge + cup + captive screw (+ E-clip) removal path: lift 7 mm (+z_C; the screw is unscrewed ~9 turns and jacks the cartridge up by its E-clip), slide 30 mm along +x_C, lift out 60 mm along +z_C: collisions of the moving cartridge + cup + screw
    (surface samples, ray-cast inside test) with `others_meshes` (all static parts incl. the receiver)."""
    sx, sy = P.SCREW['xy']
    head_top = np.array([sx, sy, P.BASE_T + P.SCREW['head_h']])
    mv = [mod_shapes_C[k][1] for k in ('cup_cartridge', 'bag_cup', 'retaining_clip')]
    mv_screw = mod_shapes_C['thumb_screw_m4'][1]
    static = trimesh.util.concatenate([m for m in others_meshes.values()])
    th = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    hand_a = np.array([[sx + rr * math.cos(t), sy + rr * math.sin(t), head_top[2] + zz] for rr in (0.0, 3.5, 7.0) for t in th for zz in np.linspace(0.5, 12.0, 6)])
    sect = []
    for sg in (-1, 1):
        for ang in np.radians(np.linspace(-20, 20, 5)):
            for rr in np.linspace(6.5, 14.0, 5):
                for zz in np.linspace(P.BASE_T + 0.3, head_top[2] + 1.0, 4):
                    sect.append([sx + rr * math.sin(ang), sy + sg * rr * math.cos(ang), zz])
    hand_b = np.array(sect)
    # pinch sectors must be free of the OTHER parts only (the cartridge base itself is below z = BASE_T): exclude points inside the head's own cylinder
    ia = static.contains(hand_a @ T_LC[:3, :3].T + T_LC[:3, 3]); ib = static.contains(hand_b @ T_LC[:3, :3].T + T_LC[:3, 3])
    ptsC = np.vstack([surf_pts(m, 3000, seed=7) for m in mv])
    ptsS = surf_pts(mv_screw, 3000, seed=8)
    path = []
    for z in np.arange(0, LIFT + 1e-9, step * 0.92): path.append((0.0, 0.0, min(z, LIFT)))
    for x in np.arange(step, SLIDE + 1e-9, step): path.append((x, 0.0, LIFT))
    for z in np.arange(LIFT + step, LIFT + 60.0 + 1e-9, step * 2): path.append((SLIDE, 0.0, z))
    # clearance model: the receiver's seat plane (z_C <= 0.05: the cartridge sits on it by design) and the screw shank in its insert hole are not counted; everything above the seat plane is
    rest = {n: mm for n, mm in others_meshes.items() if n != 'receiver'}
    kd = cKDTree(surf_pts(trimesh.util.concatenate(list(rest.values())), 60000, seed=9))
    if 'receiver' in others_meshes:
        rp = surf_pts(others_meshes['receiver'], 80000, seed=9)
        Ti = np.linalg.inv(T_LC)
        rpC = rp @ Ti[:3, :3].T + Ti[:3, 3]
        flank = (np.abs(rpC[:, 1]) >= P.SEAT_HY - 0.1) & (rpC[:, 2] <= 3.6)         # outlet boss flank beside the seat (1 mm from the cartridge side, designed seat guide while the cartridge is on the dowels)
        kd_rec = cKDTree(rp[(rpC[:, 2] > 0.05) & ~flank])                       # used while lift < 5.0 (dowels 4.0 mm + 1 mm)
        kd_rec_up = cKDTree(rp[rpC[:, 2] > 0.05])                               # used once the cartridge is clear of the dowels (lift >= 5.0): every receiver feature counts
    else:
        kd_rec = kd_rec_up = None
    first_hit = None; dmin = 1e9; where = None
    for k, (dx, dy, dz) in enumerate(path):
        if k == 0:
            continue                                  # start: cartridge on the seat (designed contact)
        pm = (ptsC + np.array([dx, dy, dz])) @ T_LC[:3, :3].T + T_LC[:3, 3]
        ps = (ptsS + np.array([dx, dy, dz])) @ T_LC[:3, :3].T + T_LC[:3, 3]          # the screw shank is in / leaves its insert hole by design: only checked against the other parts
        d = float(min(kd.query(pm)[0].min(), kd.query(ps)[0].min(), (kd_rec_up if dz >= 5.0 else kd_rec).query(pm)[0].min() if kd_rec is not None else 1e9))
        if d < dmin:
            dmin = d; where = path[k]
        if d < 0.5 and first_hit is None:          # surface-to-surface proximity (< 0.5 mm) = contact (steps are 1 mm, parts are thicker than that)
            first_hit = (k, path[k])
    return dict(fingertip_cylinder_r7_h20_points=int(len(hand_a)), fingertip_cylinder_points_inside_parts=int(ia.sum()), pinch_sectors_points=int(len(hand_b)), pinch_sectors_points_inside_parts=int(ib.sum()),
                hand_space_free=bool(ib.sum() == 0), fingertip_cylinder_free=bool(ia.sum() == 0),
                removal_path='lift %.1f (+z_C), slide %.0f (+x_C), lift 60 (+z_C)' % (LIFT, SLIDE), removal_first_collision=None if first_hit is None else dict(step=first_hit[0], offset_mm=first_hit[1]),
                removal_min_clearance_mm=dmin, removal_min_clearance_at_offset_mm=None if where is None else [float(x) for x in where], clearance_ge_2mm=bool(dmin >= 2.0), pass_=bool(ib.sum() == 0 and first_hit is None and dmin >= 0.5))


def attach_screw_access(cand, tool_shapes, max_tilt_deg=25.0):
    """driver column r 3 x 60 mm from the head position outwards (cand['screws'][i]['p_head'], direction = -axis_in); straight, else tilted up to max_tilt_deg about the 4 in-plane directions.
    Blocked by the tool shapes or any new part except the screws themselves.  Returns, per screw, the smallest tilt that is free (None = blocked)."""
    parts = [d for d in cand['parts'] if not d['name'].startswith(('m4_attach', 'm5x60', 'm4x22'))]
    res = {}
    for i, s in enumerate(cand['screws']):
        d0 = -np.asarray(s['axis_in'], float); d0 /= np.linalg.norm(d0)
        p0 = np.asarray(s['p_head'], float)
        # two in-plane tilt axes
        a1 = np.cross(d0, [0, 1.0, 0]);
        if np.linalg.norm(a1) < 1e-6: a1 = np.cross(d0, [1.0, 0, 0])
        a1 /= np.linalg.norm(a1); a2 = np.cross(d0, a1)
        best = None
        for tilt in np.arange(0.0, max_tilt_deg + 0.1, 5.0):
            for az in (np.radians(np.arange(0, 360, 45.0)) if tilt > 0 else [0.0]):
                dd = math.cos(math.radians(tilt)) * d0 + math.sin(math.radians(tilt)) * (math.cos(az) * a1 + math.sin(az) * a2)
                col = L.ocyl(p0 + dd * 0.5, p0 + dd * 60.0, 3.0)
                blocked = [n for n, sh in tool_shapes.items() if L.common_vol(col, sh) > 0.01] + [d['name'] for d in parts if L.common_vol(col, d['shape']) > 0.01]
                if not blocked:
                    best = (float(tilt), float(math.degrees(az))); break
            if best:
                break
        res[s['name']] = dict(free_at_tilt_deg=None if best is None else best[0], azimuth_deg=None if best is None else best[1], direction_straight=d0.round(3).tolist())
    return res


# ------------------------------------------------------------------------------------------------ flange-screw access (left)
def flange_screw_access(new_parts):
    out = {}
    for k in range(6):
        d = V7.access_dir_L(k); x, y = V7.FLANGE_HOLES[k]
        p0 = np.array([x, y, V7.HUB_Z1])
        col = L.ocyl(p0, p0 + d * V7.ACCESS_LEN, V7.ACCESS_R)
        blk = [(nd['name'], round(L.common_vol(col, nd['shape']), 1)) for nd in new_parts if L.common_vol(col, nd['shape']) > 0.01]
        out[str(k)] = dict(direction=d.round(3).tolist(), blocked_by=blk)
    return out


# ------------------------------------------------------------------------------------------------ mass / CoG
def module_mass(parts_L, mesh_cache=None):
    tot = 0.0; com = np.zeros(3); rows = {}
    Itot = []
    for d in parts_L:
        m = d['mass'] if d.get('mass') is not None else d['shape'].Volume() * P.PRINT_DENSITY * P.PRINT_FILL_EQ
        me = (mesh_cache or {}).get(d['name']) or to_mesh(d['shape'], tol=0.1, ang=0.2)
        c = np.array(me.center_mass) if me.is_watertight else np.array(me.bounding_box.centroid)
        I = np.array(me.moment_inertia) / me.volume * m if me.is_watertight else np.zeros((3, 3))
        rows[d['name']] = (float(m), c.tolist()); Itot.append((m, c, I)); tot += m; com += m * c
    com /= tot
    Ic = np.zeros((3, 3))
    for m, c, I in Itot:
        r = c - com; Ic += I + m * ((r @ r) * np.eye(3) - np.outer(r, r))
    return dict(mass=tot, com=com, inertia=Ic, bodies=rows)


def combine(m1, m2):
    """combine two mass models (about their CoGs, same frame)"""
    mt = m1['mass'] + m2['mass']
    c = (m1['mass'] * m1['com'] + m2['mass'] * m2['com']) / mt
    I = np.zeros((3, 3))
    for m in (m1, m2):
        r = m['com'] - c; I += m['inertia'] + m['mass'] * ((r @ r) * np.eye(3) - np.outer(r, r))
    return dict(mass=mt, com=c, inertia=I)
