"""v8 tool vs ReBeL wrist over joint 5 / joint 6, with and without the bag-cup module (v7 wrist.py method, imported read only).  -> data/wrist.json
    python wrist_check.py        Meshes: link4 / motor4 / motor5 / link5 of this checkout; tool: meshes/visual (+ bag_cup_module left visuals), link6 frame."""
import os, sys, json, math, glob, time
sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import importlib.util
import numpy as np, trimesh
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location('v7wrist', os.path.join(P.TOOLING, 'suction_tool_v7', 'wrist.py'))
WR = importlib.util.module_from_spec(_s); _s.loader.exec_module(WR)
WR.MESH = os.path.dirname(P.LINK6_DAE)
THR = (3.0, 10.0)
CAP = 60.0                                  # distances above this are reported as CAP (keeps the KD queries fast)
Q5 = np.append(np.arange(-94.0, 93.9, 4.0), 94.0)
Q6 = np.arange(-177.0, 177.1, 6.0)


def points(files, n_total=9000, seed=3):
    ms = {}
    for f in files:
        m = trimesh.load(f, force='mesh'); m.apply_scale(1000.0)
        ms[os.path.basename(f)[:-4]] = m
    area = sum(m.area for m in ms.values())
    pts, owner = [], []
    for n, m in ms.items():
        p = trimesh.sample.sample_surface(m, max(200, int(n_total * m.area / area)), seed=seed)[0]
        p = np.vstack([p, m.vertices[:: max(1, len(m.vertices) // 400)]])
        pts.append(p); owner += [n] * len(p)
    return np.vstack(pts), np.array(owner)


def run(W, pts, owner):
    M = np.zeros((len(Q6), len(Q5))); link = np.empty(M.shape, object)
    for i, q6 in enumerate(np.radians(Q6)):
        p5 = W.to_link5(pts, q6)
        d5 = float(W.tree_l5.query(p5)[0].min())                        # link5 turns with the tool: independent of q5
        for j, q5 in enumerate(np.radians(Q5)):
            pm = W.to_motor5(pts, q5, q6)
            d = {k: float(t.query(pm, distance_upper_bound=CAP)[0].min()) for k, t in W.tree_m5frame.items()}
            d['motor4'] = min(float(W.tree_motor4(q4).query(pm, distance_upper_bound=CAP)[0].min()) for q4 in (0.0,))
            d['link5'] = d5
            d = {k: min(v, CAP) for k, v in d.items()}
            k = min(d, key=d.get); M[i, j], link[i, j] = d[k], k
    res = {}
    for thr in THR:
        ok = M >= thr
        col = ok.all(axis=0)                                            # q5 values clear for EVERY q6
        j0 = int(np.argmin(np.abs(Q5)))
        lo = hi = None
        if col[j0]:
            lo = hi = j0
            while lo > 0 and col[lo - 1]:
                lo -= 1
            while hi < len(Q5) - 1 and col[hi + 1]:
                hi += 1
        runs = []
        for i in range(len(Q6)):
            if ok[i, j0]:
                a = b = j0
                while a > 0 and ok[i, a - 1]:
                    a -= 1
                while b < len(Q5) - 1 and ok[i, b + 1]:
                    b += 1
                runs.append([float(Q5[a]), float(Q5[b])])
            else:
                runs.append(None)
        res['threshold_%gmm' % thr] = dict(allowed_q5_for_all_q6_deg=None if lo is None else [float(Q5[lo]), float(Q5[hi])], fraction_of_grid_clear=round(float(ok.mean()), 4),
                                            q6_without_restriction=int(ok.all(axis=1).sum()), n_q6=len(Q6),
                                            q6_deg_blocked_at_q5_0=[float(q) for q, r in zip(Q6, runs) if r is None], allowed_q5_run_around_0_per_q6_deg=runs)
    im = np.unravel_index(np.argmin(M), M.shape)
    per_link = {}
    for k in ('link4', 'motor4', 'motor5', 'link5'):
        mask = link == k
        if mask.any():
            v = np.where(mask, M, 1e9); i, j = np.unravel_index(np.argmin(v), M.shape)
            per_link[k] = dict(min_mm_where_closest=round(float(v[i, j]), 1), q5_deg=float(Q5[j]), q6_deg=float(Q6[i]))
    q6, q5 = np.radians(Q6[im[0]]), np.radians(Q5[im[1]])
    pm = W.to_motor5(pts, q5, q6)
    tree = W.tree_l5 if link[im] == 'link5' else W.tree_motor4(0.0) if link[im] == 'motor4' else W.tree_m5frame[link[im]]
    dd = tree.query(W.to_link5(pts, q6) if link[im] == 'link5' else pm)[0]
    res.update(overall_min_mm=round(float(M.min()), 1), overall_min_at_q5_q6_deg=[float(Q5[im[1]]), float(Q6[im[0]])], closest_link=link[im], closest_tool_part=str(owner[int(np.argmin(dd))]),
               per_link=per_link, min_over_q6_per_q5_mm={str(float(q)): round(float(M[:, j].min()), 1) for j, q in enumerate(Q5) if j % 4 == 0 or q == 94.0})
    return res


def main():
    t0 = time.time()
    W = WR.Wrist(60000)
    tool = sorted(glob.glob(os.path.join(HERE, 'meshes', 'visual', '*.stl')))
    bag = [f for f in sorted(glob.glob(os.path.join(P.BAG_DIR, 'meshes', 'visual', 'left_*.stl'))) if 'v8_pad' not in f]
    out = dict(grid=dict(q5_deg=[float(Q5[0]), float(Q5[-1]), 4.0], q6_deg=[float(Q6[0]), float(Q6[-1]), 6.0], q4_deg=0.0, poses=len(Q5) * len(Q6)),
               method='tool surface samples (~2.5 mm) vs link4 / motor4 / motor5 / link5 surface samples (KD-tree): values within about 1.5 mm; wrist only (links 1-3 and the other arm are NOT covered)')
    for tag, files, n in (('without_bag_cup', tool, 9000), ('with_bag_cup', tool + bag, 11000)):
        pts, owner = points(files, n)
        out[tag] = run(W, pts, owner)
        out[tag]['lowest_tool_z_link6_mm'] = round(float(pts[:, 2].min()), 1)
        print(tag, out[tag]['overall_min_mm'], out[tag]['closest_link'], out[tag]['closest_tool_part'], {t: out[tag]['threshold_%gmm' % t]['allowed_q5_for_all_q6_deg'] for t in THR}, round(time.time() - t0), 's', flush=True)
    out['pass'] = bool(out['with_bag_cup']['threshold_3mm']['fraction_of_grid_clear'] == 1.0 and out['without_bag_cup']['threshold_3mm']['fraction_of_grid_clear'] == 1.0)
    json.dump(out, open(os.path.join(HERE, 'data', 'wrist.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
