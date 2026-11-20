"""v7 tool vs ReBeL wrist: static fit on link6 + the clearance map over joint 5 / joint 6 (and joint 4 for motor4).  python wrist_check.py  -> data/wrist.json
Uses wrist.py (link4 / motor4 / motor5 / link5 meshes of igus_rebel_description, point-to-surface distances) and the exported visual meshes of this folder (link6 frame)."""
import os, sys, json, math, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import wrist as WR

HERE = os.path.dirname(os.path.abspath(__file__))
THR = 3.0                                   # mm: required tool-to-wrist clearance
t0 = time.time()
W = WR.Wrist(60000)
pts, per = WR.tool_surface_points(os.path.join(HERE, 'meshes', 'visual'), per_part=1500)
rng = np.random.default_rng(0)
sel = rng.choice(len(pts), min(10000, len(pts)), replace=False)
P = pts[sel]
# printed body + purchased parts (flexible tubes included: they are rigidly dressed, stiff phi4 / phi6 PU)
q5s = np.radians(np.arange(-94.0, 94.1, 6.0))
q6s = np.radians(np.arange(-176.0, 176.1, 22.0))
M = np.zeros((len(q6s), len(q5s)))
who = [[None] * len(q5s) for _ in q6s]
for i, q6 in enumerate(q6s):
    for j, q5 in enumerate(q5s):
        d = W.distances(P, q5, q6)
        k = min(d, key=d.get)
        M[i, j] = d[k]; who[i][j] = k
    print('q6', round(math.degrees(q6)), 'min over q5 %.1f' % M[i].min(), flush=True)
# allowed q5 interval per q6 (largest contiguous run of >= THR around q5 = 0 if q5 = 0 is allowed, else largest run)
runs = []
for i, q6 in enumerate(q6s):
    ok = M[i] >= THR
    best = None; j = 0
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
allowed_all = [r for r in runs if r is not None]
full_range = sum(1 for r in runs if r is not None and r[0] <= -93.9 and r[1] >= 93.9)
lo = max(r[0] for r in allowed_all) if len(allowed_all) == len(runs) else None
hi = min(r[1] for r in allowed_all) if len(allowed_all) == len(runs) else None
# link5 clearance depends on q6 only (tool and link5 are both rigid in the q5 turn) -> row of the same map at q5 = 0, per link
per_link = {}
for q6 in (0.0, math.pi / 2, -math.pi / 2, math.pi):
    per_link['q6=%+.0f' % math.degrees(q6)] = {k: round(v, 1) for k, v in W.distances(P, 0.0, q6).items()}
# minimum over everything per link
min_link = {}
for i, q6 in enumerate(q6s):
    for j, q5 in enumerate(q5s):
        pass
# static: lowest tool point, link6 housing
lowest = float(pts[:, 2].min())
by_part_low = {}
import trimesh, glob
for f in sorted(glob.glob(os.path.join(HERE, 'meshes', 'visual', '*.stl'))):
    m = trimesh.load(f, force='mesh'); by_part_low[os.path.basename(f)[:-4]] = round(float(m.bounds[0][2] * 1000), 2)
from scipy.spatial import cKDTree
l6 = cKDTree(WR.link_points('link6', 120000))
# tool points below the link6 top (z < 52.7 + 0) : their distance to the link6 mesh
below = pts[pts[:, 2] < 52.7 + 0.01]
d_l6 = l6.query(below)[0] if len(below) else np.array([])
# worst pose summary (per link)
imin = np.unravel_index(np.argmin(M), M.shape)
# per-link minima over the whole grid
link_min = {}
for i, q6 in enumerate(q6s):
    for j, q5 in enumerate(q5s):
        if who[i][j] not in link_min or M[i, j] < link_min[who[i][j]][0]:
            link_min[who[i][j]] = (float(M[i, j]), float(math.degrees(q5)), float(math.degrees(q6)))
res = dict(threshold_mm=THR, n_tool_points=int(len(P)), q5_grid_deg=np.degrees(q5s).round(1).tolist(), q6_grid_deg=np.degrees(q6s).round(1).tolist(), min_distance_map_mm=M.round(1).tolist(),
           closest_link_map=[[w for w in r] for r in who], overall_min_mm=float(M.min()), overall_min_at_q5_q6_deg=[float(math.degrees(q5s[imin[1]])), float(math.degrees(q6s[imin[0]]))],
           per_link_minimum_over_grid_mm={k: dict(mm=round(v[0], 1), q5_deg=v[1], q6_deg=v[2]) for k, v in link_min.items()},
           allowed_q5_run_per_q6_deg=[None if r is None else [round(r[0], 1), round(r[1], 1)] for r in runs], q6_with_full_q5_range=int(full_range), n_q6=len(q6s),
           allowed_q5_all_q6_deg=[lo, hi], fraction_of_grid_clear=float((M >= THR).mean()),
           q5_zero_clear_all_q6=bool(all(M[i, int(np.argmin(np.abs(q5s)))] >= THR for i in range(len(q6s)))),
           distances_q5_0_mm=per_link, lowest_tool_z_link6_mm=lowest, lowest_z_by_part_mm=by_part_low, n_points_below_flange_plane=int(len(below)), min_distance_below_flange_to_link6_mm=float(d_l6.min()) if len(d_l6) else None,
           method='tool surface samples (visual meshes) vs surface samples of link4 / motor4 (q4 = 0) / motor5 / link5 (KD-tree, ~0.6 mm sample pitch, tool sample pitch ~2 mm: values within ~1.5 mm); '
                  'kinematics from the URDF: joint5 axis -y at (0, 18.2, 0) of motor5, joint6 offset 76.8 mm; link6 housing is static (only the points below the flange plane are tested against it)',
           seconds=round(time.time() - t0))
json.dump(res, open(os.path.join(HERE, 'data', 'wrist.json'), 'w'), indent=1)
print('overall min %.1f mm at q5/q6 %s ; clear fraction %.2f ; allowed q5 for all q6: %s ; full range for %d of %d q6 values' % (res['overall_min_mm'], res['overall_min_at_q5_q6_deg'], res['fraction_of_grid_clear'], res['allowed_q5_all_q6_deg'], full_range, len(q6s)))
print(res['per_link_minimum_over_grid_mm'])
