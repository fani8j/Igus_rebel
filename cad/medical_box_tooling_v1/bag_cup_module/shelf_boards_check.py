"""Left bag-cup module (L1) pressed on a shelf carton WITH the shelf boards / cabinet front trim / side walls (step 3a).
Frame: pad frame P (as suction_tool_v7/render.py 'pressed_on_shelf2'): z = pad axis (spine plane at the compressed TCP z0 = 154), x = vertical (+x up as in that render), y = carton thickness = cabinet x.
Cabinet geometry from sim_assets/medical_box_tools/data/cabinet_geometry.json (= medicine_cabinet_filled.usda): shelf boards 20 mm thick, front edge 50 mm behind the cabinet front plane, cartons with the spine 70 mm behind it (=> board front edge 20 mm in front of the spine),
front trim |x| 0.472 .. 0.49, y 0 .. 0.012 (58..70 mm in front of the spine), body walls at |x| = 0.49.  Carton on the shelf floor: lower board 1 mm below the carton bottom, upper board = (clear height - carton h - 1 mm) above it.
Neighbours 15 mm proud as in the tool studies.      python shelf_boards_check.py            -> data/shelf_boards_check.json
"""
import os, sys, json, math
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, trimesh
import params as P
import candidates as CA
import metrics as M
import context as CX
from meshlib_local import to_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = '/home/farhan/orca/workspaces/igus_rebel_ros2/box-3d/sim_assets/medical_box_tools'
TARGETS = {'T1': (1, 'ultimaster_nagomi', 'mid'), 'T2': (2, 'accuforce', 'mid'), 'T3': (3, 'agent_monorail', 'mid'), 'T4': (3, 'conqueror_nc_pro', 'mid'), 'T5': (4, 'angiolite', 'mid'),
           'T6': (5, 'agent_monorail', 'mid'), 'T7': (6, 'accuforce', 'mid'), 'T8': (6, 'conqueror_nc_pro', 'mid'), 'E1': (3, 'agent_monorail', 'last'), 'E2': (6, 'angiolite', 'first')}
Z0 = float(P.V7.COMPRESSED_TCP_Z)            # spine plane when pressed (pads compressed)
BOARD_T, BOARD_D, SETBACK_FRONT = 20.0, 350.0, 20.0     # board thickness, depth, board front edge in front of the spine plane
NB = 15.0


def dist_aabb(pts, lo, hi):
    c = (lo + hi) / 2; h = (hi - lo) / 2
    d = np.maximum(np.abs(pts - c) - h, 0.0)
    return np.linalg.norm(d, axis=1)


def main():
    d = json.load(open(os.path.join(SIM, 'data', 'cabinet_geometry.json')))
    boxes = {k: (np.array(v[0]) * 1000, np.array(v[1]) * 1000) for k, v in d['boxes'].items()}
    top = {k: boxes['Shelf_0%d' % k][1][2] for k in range(1, 8)}
    clear = {k: boxes['Shelf_0%d' % (k + 1)][0][2] - top[k] for k in range(1, 7)}
    dims = {k: (v[0] * 1000, v[1] * 1000, v[2] * 1000) for k, v in d['carton_dims_m_h_l_t'].items()}      # h, l, t
    cand = CA.build('L1')
    T_LB = P.V7.T_LB
    mods = {}
    for dd in cand['parts']:
        m = to_mesh(dd['shape'], tol=0.1, ang=0.2); m.apply_transform(T_LB)
        mods[dd['name']] = M.surf_pts(m, 3000, seed=5)
    allp = np.vstack(list(mods.values()))
    tool_p = []
    for n, m in CX.left_meshes().items():
        m = m.copy(); m.apply_transform(T_LB); tool_p.append(M.surf_pts(m, 2000, seed=5))
    tool_p = np.vstack(tool_p)
    info = dict(frame='pad frame P; +x_P = up (as the v7 render); module x_P range %.1f .. %.1f' % (allp[:, 0].min(), allp[:, 0].max()),
                module_bbox_P_mm=[allp.min(0).round(1).tolist(), allp.max(0).round(1).tolist()], tool_bbox_P_mm=[tool_p.min(0).round(1).tolist(), tool_p.max(0).round(1).tolist()], z0=Z0)
    rows = {}
    for tname, (shelf, box, which) in TARGETS.items():
        h, l, t = dims[box]
        items = d['cartons']['Shelf_0%d' % shelf]
        order = sorted([i for i, it in enumerate(items) if it['box'] == box], key=lambda i: items[i]['c'][0])
        tg = items[{'mid': order[len(order) // 2], 'first': order[0], 'last': order[-1]}[which]]
        c0 = tg['c'][0] * 1000
        gap_up = clear[shelf] - h - 1.0
        zf = Z0 - SETBACK_FRONT
        lower = (np.array([-h / 2 - 1.0 - BOARD_T, -490.0, zf]), np.array([-h / 2 - 1.0, 490.0, zf + BOARD_D]))
        upper = (np.array([h / 2 + gap_up, -490.0, zf]), np.array([h / 2 + gap_up + BOARD_T, 490.0, zf + BOARD_D]))
        # carton + proud neighbours
        tgt = (np.array([-h / 2, -t / 2, Z0]), np.array([h / 2, t / 2, Z0 + l]))
        nbs = [(np.array([-h / 2, s * t - t / 2, Z0 - NB]), np.array([h / 2, s * t + t / 2, Z0 + l])) for s in (-1, 1)]
        # lateral walls: carton centre c0 (cabinet x, mm); wall x = -490 / +490, trim x = -472 / +472 (cabinet y 0..12 -> z_P = Z0 - 70 .. Z0 - 58); sign of y_P ambiguous -> both
        trims = {}
        for s in (+1, -1):
            for wx, nm in ((-490.0, 'L'), (490.0, 'R')):
                yw_in = s * (wx - c0)
                # trim inner face at +-472 (the front trim stands 18 mm inside the body wall)
                wxt = -472.0 if wx < 0 else 472.0
                yt_in = s * (wxt - c0)
                # trim block: from the inner trim face outward 18 mm (to the wall plane), z_P = Z0-70 .. Z0-58, tall
                ya, yb = sorted((yt_in, s * (wx - c0)))
                trims['trim_%s_s%+d' % (nm, s)] = (np.array([-500.0, ya, Z0 - 70.0]), np.array([500.0, yb, Z0 - 58.0]))
                ya2, yb2 = (yw_in, yw_in + (60.0 if yw_in > 0 else -60.0))
                ya2, yb2 = sorted((ya2, yb2))
                trims['wall_%s_s%+d' % (nm, s)] = (np.array([-500.0, ya2, Z0 - 70.0]), np.array([500.0, yb2, Z0 + 350.0]))
        res = dict(shelf=shelf, box=box, which=which, carton_h=h, carton_t=t, clear_height_mm=round(clear[shelf], 1), gap_above_carton_mm=round(gap_up, 1), carton_centre_x_cab_mm=round(c0, 1),
                   wall_to_carton_edge_mm=[round(c0 - t / 2 + 472.0, 1), round(472.0 - c0 - t / 2, 1)])
        def mind(lohi):
            out = {n: float(dist_aabb(p, *lohi).min()) for n, p in mods.items()}
            k = min(out, key=out.get)
            return round(out[k], 2), k

        def mind_tool(lohi):
            return round(float(dist_aabb(tool_p, *lohi).min()), 2)
        res['lower_board'] = mind(lower); res['upper_board'] = mind(upper)
        res['carton_and_neighbours'] = min((mind(b) for b in [tgt] + nbs), key=lambda r: r[0])
        res['trim_walls'] = {n: mind(b) for n, b in trims.items()}
        res['tool_alone'] = dict(lower_board=mind_tool(lower), upper_board=mind_tool(upper), carton_and_neighbours=min(mind_tool(b) for b in [tgt] + nbs), min_trim_wall=min(mind_tool(b) for b in trims.values()))
        res['min_trim_wall'] = min(res['trim_walls'].values(), key=lambda r: r[0])
        # if the tool were rolled 180 deg about the pad axis the module would meet the upper board instead
        res['min_board_overall'] = min([res['lower_board'], res['upper_board']], key=lambda r: r[0])
        res['min_all'] = min([res['lower_board'], res['upper_board'], res['carton_and_neighbours'], res['min_trim_wall']], key=lambda r: r[0])
        rows[tname] = res
        print(tname, 'shelf', shelf, box, 'lower', res['lower_board'], 'upper', res['upper_board'], 'carton', res['carton_and_neighbours'], 'trim/wall', res['min_trim_wall'], 'tool alone', res['tool_alone'], flush=True)
    out = dict(info=info, targets=rows, min_lower_board_mm=min(r['lower_board'][0] for r in rows.values()), min_upper_board_mm=min(r['upper_board'][0] for r in rows.values()),
               min_over_all_mm=min(r['min_all'][0] for r in rows.values()))
    json.dump(out, open(os.path.join(HERE, 'data', 'shelf_boards_check.json'), 'w'), indent=1)
    print('min lower %.2f upper %.2f overall %.2f' % (out['min_lower_board_mm'], out['min_upper_board_mm'], out['min_over_all_mm']))


if __name__ == '__main__':
    main()
