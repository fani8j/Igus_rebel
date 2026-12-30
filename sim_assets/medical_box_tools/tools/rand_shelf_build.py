#!/usr/bin/env python3
"""Random-shelf layouts of the grasp benchmark (simulation only).  Run with the USD venv python:
    "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/rand_shelf_build.py --out <dir> --boxes <set dir with catalog_boxes.yaml and usd/> --layouts 1,2,3,4
Shelves 1..6 are filled left to right with boxes drawn at random from the box set (placement rules of medical_boxes/shelf_layout.yaml, orientation of medical_boxes/tools/build_shelf.py, up_end drawn per box).
Per layout: <out>/layouts/L<k>/{cabinet_filled.usda, scene.usda, cabinet_geometry.json, targets.json}; targets = per level 2..6 one random box in each third of the shelf.  No product data in this file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
BOXES = TOOLS.parent / 'medical_boxes'
sys.path.insert(0, str(BOXES / 'tools'))
import build_shelf as bs  # noqa: E402

SEED = 20261222
LEVELS_FILLED, LEVELS_TARGET = (1, 2, 3, 4, 5, 6), (2, 3, 4, 5, 6)
THIRDS = ('left', 'middle', 'right')
UP_ENDS = ('+X', '-X')


EDGE = {1: lambda d: -d[2], 2: lambda d: d[0] + d[2]}      # --spacer-mm: the boxes next to the spacers = the 12 best of the ones that fit: layout 1 the thinnest, layout 2 the tallest / thickest
SPACER_SETBACK, SPACER_H, SPACER_L = 0.020, 0.200, 0.250                                  # block behind the front trim: front 20 mm behind the spines


def layout(k, out, box_dir, cat, spacer=0.0):
    spec = yaml.safe_load(open(BOXES / 'shelf_layout.yaml'))
    pl = spec['placement']
    cab_abs = str((BOXES / 'usd' / spec['cabinet']).resolve())
    cubes, _rel, cab_top, left_in, right_in, back_y = bs.cabinet_geometry(cab_abs, spec['cabinet_prim'])
    x_lo, x_hi = left_in + pl['side_margin_m'], right_in - pl['side_margin_m']
    if spacer:
        x_lo, x_hi = left_in + spacer + pl['gap_between_m'], right_in - spacer - pl['gap_between_m']
    ids = sorted(cat)
    dims = {i: (cat[i]['dims_mm']['height'] / 1000, cat[i]['dims_mm']['length'] / 1000, cat[i]['dims_mm']['thickness'] / 1000) for i in ids}
    rng = np.random.default_rng([SEED, k])
    d = out / 'layouts' / f'L{k}'
    d.mkdir(parents=True, exist_ok=True)

    # ---- the stock filled cabinet (cabinet, physics, ground, materials) with its cartons replaced
    src = Sdf.Layer.FindOrOpen(str(BOXES / 'usd' / 'medicine_cabinet_filled.usda'))
    fn = d / 'cabinet_filled.usda'
    if fn.exists():
        fn.unlink()
    layer = Sdf.Layer.CreateNew(str(fn))
    layer.TransferContent(src)
    cab_spec = layer.GetPrimAtPath('/World/Cabinet')
    cab_spec.referenceList.ClearEdits()
    cab_spec.referenceList.prependedItems = [Sdf.Reference(cab_abs, Sdf.Path(spec['cabinet_prim']))]
    del layer.GetPrimAtPath('/World').nameChildren['Cartons']
    st = Usd.Stage.Open(layer)
    UsdGeom.Xform.Define(st, '/World/Cartons')          # Xform (not Scope) so the height error of the Isaac test moves cartons and cabinet together
    counters = {}
    for lv in LEVELS_FILLED:
        sh = f'Shelf_{lv:02d}'
        info = bs.shelf_info(sh, cubes, cab_top, back_y)
        pool = [i for i in ids if pl['drop_height_m'] + dims[i][0] + pl['min_top_clearance_m'] <= info['clear'] + 1e-9
                and info['front_y'] + pl['spine_setback_m'] + dims[i][1] <= info['back_limit'] + 1e-9]
        UsdGeom.Scope.Define(st, f'/World/Cartons/{sh}')
        x = x_lo
        row = []
        if spacer:                                          # both ends touch a spacer; the leftover gap is in the middle of the shelf
            edge = sorted(pool, key=lambda i: -EDGE[k](dims[i]))[:12]
            first, last = (edge[int(rng.integers(len(edge)))] for _ in range(2))
            row, xe = [(first, x_lo)], x_lo + dims[first][2] + pl['gap_between_m']
            end = x_hi - dims[last][2]
            while True:
                b_ = pool[int(rng.integers(len(pool)))]
                if xe + dims[b_][2] + pl['gap_between_m'] > end:
                    break
                row.append((b_, xe))
                xe += dims[b_][2] + pl['gap_between_m']
            half, left_over = len(row) // 2, end - xe
            row = [(b_, x_ + (left_over if i >= half else 0.0)) for i, (b_, x_) in enumerate(row)] + [(last, end)]
        while True:
            if spacer:
                if not row:
                    break
                box, x = row.pop(0)
            else:
                box = pool[int(rng.integers(len(pool)))]
            up = UP_ENDS[int(rng.integers(2))]
            h, ln, t = dims[box]
            if x + t > x_hi + 1e-9:
                break
            counters[box] = counters.get(box, 0) + 1
            p = st.DefinePrim(f'/World/Cartons/{sh}/{box}_{counters[box]:03d}', 'Xform')
            p.GetReferences().AddReference(Sdf.Reference(str((box_dir / 'usd' / f'{box}.usda').resolve())))
            m = Gf.Matrix4d(1.0)
            m.SetRotateOnly(Gf.Matrix3d(*bs.carton_rotation(up).T.flatten()).ExtractRotation().GetQuat())
            m.SetTranslateOnly(Gf.Vec3d(x + t / 2, info['front_y'] + pl['spine_setback_m'] + ln / 2, info['top'] + pl['drop_height_m'] + h / 2))
            x_ = UsdGeom.Xformable(p)
            x_.ClearXformOpOrder()
            x_.AddTransformOp().Set(m)
            x += t + pl['gap_between_m']
        if spacer:
            for nm, xc_ in (('L', left_in + spacer / 2), ('R', right_in - spacer / 2)):
                q = UsdGeom.Cube.Define(st, f'/World/Cabinet/Spacer_{nm}_{lv:02d}')
                q.CreateSizeAttr(1.0)
                q.AddTranslateOp().Set(Gf.Vec3d(xc_, info['front_y'] + pl['spine_setback_m'] + SPACER_SETBACK + SPACER_L / 2, info['top'] + SPACER_H / 2))
                q.AddScaleOp().Set(Gf.Vec3f(spacer, SPACER_L, SPACER_H))
                UsdPhysics.CollisionAPI.Apply(q.GetPrim())
    layer.Save()

    # ---- robot scene = the v7 test scene with this cabinet (same lip fix), absolute references
    scene = (TOOLS / 'usd' / 'cabinet_robot_test_scene_v7.usda').read_text()
    for old, new in (('@../../medical_boxes/usd/medicine_cabinet_filled.usda@', f'@{fn.resolve()}@'),
                     ('@./d200_dual_arm_medical_v7.usda@', f'@{(TOOLS / "usd" / "d200_dual_arm_medical_v7.usda").resolve()}@')):
        assert scene.count(old) == 1, old
        scene = scene.replace(old, new)
    (d / 'scene.usda').write_text(scene)

    # ---- geometry json (format and lip fix of tools/dump_cabinet.py)
    s = Usd.Stage.Open(str(fn))
    bb = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render, UsdGeom.Tokens.guide])
    boxes = {}
    for ch in s.GetPrimAtPath('/World/Cabinet/Cabinet').GetChildren():
        r = bb.ComputeWorldBound(ch).ComputeAlignedRange()
        if r.IsEmpty() or ch.GetName().startswith('ShelfLip'):
            continue
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        if ch.GetName().startswith('Shelf_'):
            lo[1] = 0.05
        boxes[ch.GetName()] = [lo.tolist(), hi.tolist()]
    cartons, used = {}, {}
    xc = UsdGeom.XformCache()
    for lv in LEVELS_FILLED:
        items = []
        for c in s.GetPrimAtPath(f'/World/Cartons/Shelf_{lv:02d}').GetChildren():
            M = np.array(xc.GetLocalToWorldTransform(c)).T
            box = c.GetName().rsplit('_', 1)[0]
            used[box] = dims[box]
            assert c.GetAttribute('physics:mass').Get(), c.GetPath()
            items.append(dict(name=c.GetName(), path=str(c.GetPath()), box=box, c=M[:3, 3].tolist(), R=M[:3, :3].tolist()))
        if spacer:                                          # the planner treats a spacer like a neighbouring box
            used['spacer'] = (SPACER_H, SPACER_L, spacer)
            for nm in 'LR':
                M = np.array(xc.GetLocalToWorldTransform(s.GetPrimAtPath(f'/World/Cabinet/Spacer_{nm}_{lv:02d}'))).T
                items.append(dict(name=f'spacer_{nm}_{lv:02d}', path=f'/World/Cabinet/Spacer_{nm}_{lv:02d}', box='spacer', c=M[:3, 3].tolist(), R=np.eye(3).tolist()))
        cartons[f'Shelf_{lv:02d}'] = items
    (d / 'cabinet_geometry.json').write_text(json.dumps(dict(boxes=boxes, carton_dims_m_h_l_t=used, cartons=cartons)))

    # ---- targets: one box in each third of the carton-centre span of every level
    wall_lo, wall_hi = left_in, right_in
    tg = []
    trng = np.random.default_rng([SEED, k, 1])
    for lv in LEVELS_TARGET:
        items = sorted((it for it in cartons[f'Shelf_{lv:02d}'] if it['box'] != 'spacer'), key=lambda it: it['c'][0])
        x0, x1 = items[0]['c'][0], items[-1]['c'][0]
        e1, e2 = x0 + (x1 - x0) / 3, x0 + 2 * (x1 - x0) / 3
        for si, third in enumerate(THIRDS):
            idx = [i for i, it in enumerate(items) if (it['c'][0] < e1 if si == 0 else (e1 <= it['c'][0] < e2 if si == 1 else it['c'][0] >= e2))]
            i = idx[int(trng.integers(len(idx)))]
            if spacer:
                if third == 'middle':
                    continue
                i = 0 if third == 'left' else len(items) - 1
            it = items[i]
            h, ln, t = dims[it['box']]
            nb = lambda j: None if not 0 <= j < len(items) else dict(name=items[j]['name'], dims_m_h_l_t=list(dims[items[j]['box']]))
            tg.append(dict(tag=f'L{k}_s{lv}_{third}', layout=k, level=lv, third=third, carton=it['name'], box=it['box'], dims_m_h_l_t=[h, ln, t], x=it['c'][0], z=it['c'][2],
                           left=nb(i - 1), right=nb(i + 1), dist_left_wall_m=it['c'][0] - t / 2 - wall_lo, dist_right_wall_m=wall_hi - it['c'][0] - t / 2, n_on_shelf=len(items)))
    (d / 'targets.json').write_text(json.dumps(dict(seed=[SEED, k], placement=pl, targets=tg), indent=1))
    print(f'layout L{k}:', {sh: len(v) for sh, v in cartons.items()}, 'targets', len(tg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--boxes', required=True)
    ap.add_argument('--layouts', default='1,2,3,4')
    ap.add_argument('--spacer-mm', type=float, default=0.0, help='opt-in: fixed block of this width at both side walls of every level; layouts 1, 2 only; targets = the boxes next to the blocks')
    a = ap.parse_args()
    box_dir = Path(a.boxes)
    cat = yaml.safe_load(open(box_dir / 'catalog_boxes.yaml'))['boxes']
    for k in a.layouts.split(','):
        layout(int(k), Path(a.out), box_dir, cat, a.spacer_mm / 1000)


if __name__ == '__main__':
    main()
