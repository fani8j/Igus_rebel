"""Build / export the chosen placements (LEFT = L1, RIGHT = R1): step/{left,right,common}/*.step, step/assembly_{left,right}.step (existing tool + module), stl/*.stl (printable parts, watertight),
meshes/{visual,collision}, urdf/bag_cup_module.urdf.xacro, data/mass.json, data/printed_parts.json.    python build.py [--no-collision] [--size B40-2]"""
import os, sys, json, math
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, trimesh
import cadquery as cq
import params as P
import parts as pa
import candidates as CA
import context as CX
import place as PL
import metrics as M
from parts import L
from meshlib_local import to_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('step/left', 'step/right', 'step/common', 'stl', 'meshes/visual', 'meshes/collision', 'urdf', 'data', 'renders'):
    os.makedirs(os.path.join(HERE, d), exist_ok=True)
COL = {'printed': (0.93, 0.55, 0.12), 'purchased': (0.55, 0.62, 0.74), 'printed_delta': (0.95, 0.35, 0.1)}
SPECIAL = {'bag_cup': (0.15, 0.35, 0.85), 'cup_cartridge': (0.2, 0.8, 0.45), 'receiver': (0.93, 0.55, 0.12), 'v8_pad_left': (0.95, 0.35, 0.1), 'o_ring': (0.05, 0.05, 0.05)}
RIGHT_REPLACED = {'R1': ['hw_06', 'hw_08'], 'R1m': ['hw_06', 'hw_07', 'hw_08', 'hw_09']}   # stock M5x55 bolts (+ the nuts, which move into the foot, for R1m)
CHOSEN = dict(P.CHOSEN)


def rm(path, ext, prefix=''):
    for f in os.listdir(path):
        if f.endswith(ext) and f.startswith(prefix):
            os.remove(os.path.join(path, f))


def watertight(m):
    if not m.is_watertight:
        trimesh.repair.fill_holes(m); trimesh.repair.fix_normals(m)
    return m


def export_arm(arm, cand, size):
    parts = cand['parts']
    sdir = os.path.join(HERE, 'step', arm)
    rm(sdir, '.step')
    asm = cq.Assembly(name='%s_arm_with_bag_cup' % arm)
    # existing tool for context
    if arm == 'left':
        for n, sh in CX.left_shapes().items():
            asm.add(sh, name='v7_' + n, color=cq.Color(0.72, 0.74, 0.78))
    else:
        for n, sh in CX.right_shapes('open').items():
            if n in RIGHT_REPLACED[cand['name']]:
                continue
            asm.add(sh, name='gripper_' + n, color=cq.Color(0.72, 0.74, 0.78))
    summary = []
    for d in parts:
        nm = d['name']
        fn = nm + ('_left' if nm == 'receiver' and arm == 'left' else '_right' if nm == 'receiver' else '')
        cq.exporters.export(d['shape'], os.path.join(sdir, fn + '.step'))
        c = SPECIAL.get(nm, COL.get(d['kind'], COL['purchased']))
        asm.add(d['shape'], name=nm, color=cq.Color(*c))
        if d['kind'] in ('printed', 'printed_delta'):
            summary.append(dict(arm=arm, part=fn, kind=d['kind'], volume_cm3=d['shape'].Volume() / 1000, mass_g=(d['shape'].Volume() * P.PRINT_DENSITY * P.PRINT_FILL_EQ * 1000), material=P.PRINT_MATERIAL, orient=d.get('orient')))
    asm.save(os.path.join(HERE, 'step', 'assembly_%s.step' % arm), 'STEP')
    return summary


def export_stl(arm, cand):
    out = {}
    for d in cand['parts']:
        if d['kind'] not in ('printed', 'printed_delta'):
            continue
        nm = d['name']
        fn = nm if nm != 'receiver' else 'receiver_%s' % arm
        if nm == 'cup_cartridge':
            # print position = frame C (seat face on the bed, z up); identical for both arms
            T_inv = np.linalg.inv(cand['T_LC'])
            sh = L.move(d['shape'], T_inv)
            frame = 'cartridge frame C (seat face z = 0 on the bed, +z up)'
        else:
            sh = d['shape']; frame = 'link6 frame (mm); orient on the bed in the slicer, see README print notes'
        m = watertight(to_mesh(sh, tol=0.03, ang=0.1))
        m.export(os.path.join(HERE, 'stl', fn + '.stl'))
        out[fn] = dict(watertight=bool(m.is_watertight), volume_cm3=float(m.volume / 1000) if m.is_watertight else None, frame=frame, bbox_mm=m.bounds.round(2).tolist())
    return out


def export_visual_collision(arm, cand, do_collision=True):
    import coacd
    coacd.set_log_level('error')
    names = []
    pieces = []
    vd = os.path.join(HERE, 'meshes', 'visual'); cd = os.path.join(HERE, 'meshes', 'collision')
    for d in cand['parts']:
        nm = d['name'] if d['name'] != 'receiver' else 'receiver'
        fn = '%s_%s' % (arm, nm)
        m = to_mesh(d['shape'], tol=0.2, ang=0.3)
        mm = m.copy(); mm.apply_scale(0.001); mm.export(os.path.join(vd, fn + '.stl')); names.append(fn)
        if d['name'] in ('tube_stub', 'o_ring') or d['name'].startswith(('m4', 'm5', 'dowel', 'thumb')):
            continue
        nmax = {'receiver': 10, 'cup_cartridge': 8, 'bag_cup': 4, 'v8_pad_left': 2}.get(d['name'], 1)
        if nmax > 1 and do_collision:
            res = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=0.07, max_convex_hull=nmax, preprocess_mode='auto', seed=1, merge=True)
            hulls = [trimesh.convex.convex_hull(trimesh.Trimesh(v, f)) for v, f in res]
        else:
            hulls = [trimesh.convex.convex_hull(m)]
        for i, h in enumerate(hulls):
            h = h.copy(); h.apply_scale(0.001)
            f = 'meshes/collision/%s_%02d.stl' % (fn, i); h.export(os.path.join(HERE, f)); pieces.append(dict(file=f, source=fn, volume_mm3=float(h.volume * 1e9)))
    return names, pieces


def xyzrpy(T):
    (x, y, z), (r, p, yw) = PL.rpy_xyz(T)
    return 'xyz="%.6f %.6f %.6f" rpy="%.8f %.8f %.8f"' % (x / 1000, y / 1000, z / 1000, r, p, yw)


def write_xacro(info):
    mesh_dir = 'file://' + os.path.join(HERE, 'meshes')
    L_ = ['<?xml version="1.0"?>',
          '<!-- Generated by build.py (bag_cup_module).  Quick-change bag cup (cartridge + receiver + cup proxy) for the left suction tool v7 (v8 pad delta) and the right gripper_tool.  Units SI (metres), parent = link6 of the arm.',
          '     The v8 pad (printed into the v7 tool_body) is part of the module visual here only for the left macro; the v7 xacro itself is untouched. Mesh paths: macro parameter mesh_dir (default = meshes/ of this checkout). -->',
          '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">']
    for arm in ('left', 'right'):
        a = info[arm]
        I = np.array(a['inertia_kg_mm2']) * 1e-6; com = np.array(a['com_mm']) / 1000
        L_.append('  <xacro:macro name="%s_bag_cup" params="prefix parent mesh_dir:=%s">' % (arm, mesh_dir))
        L_.append('    <link name="${prefix}bag_cup_module">')
        L_.append('      <inertial><origin xyz="%.6f %.6f %.6f" rpy="0 0 0"/><mass value="%.5f"/><inertia ixx="%.6e" ixy="%.6e" ixz="%.6e" iyy="%.6e" iyz="%.6e" izz="%.6e"/></inertial>' %
                  (com[0], com[1], com[2], a['mass_kg'], I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2]))
        for n in a['visual']:
            L_.append('      <visual><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="${mesh_dir}/visual/%s.stl"/></geometry></visual>' % n)
        for p in a['collision']:
            L_.append('      <collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="${mesh_dir}/%s"/></geometry></collision>' % p['file'].replace('meshes/', ''))
        L_.append('    </link>')
        L_.append('    <joint name="${prefix}bag_cup_module_joint" type="fixed"><parent link="${parent}"/><child link="${prefix}bag_cup_module"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>')
        for nm, T in (('bag_cup_tcp', a['T_tcp']), ('bag_cup_tcp_compressed', a['T_tcp_compressed'])):
            L_.append('    <link name="${prefix}%s"/>' % nm)
            L_.append('    <joint name="${prefix}%s_joint" type="fixed"><parent link="${prefix}bag_cup_module"/><child link="${prefix}%s"/><origin %s/></joint>' % (nm, nm, xyzrpy(np.array(T))))
        L_.append('  </xacro:macro>')
    L_.append('</robot>')
    open(os.path.join(HERE, 'urdf', 'bag_cup_module.urdf.xacro'), 'w').write('\n'.join(L_) + '\n')


if __name__ == '__main__':
    size = P.CUP_SIZE
    do_col = '--no-collision' not in sys.argv
    info = {}; printed = []; stl = {}
    rm(os.path.join(HERE, 'stl'), '.stl'); rm(os.path.join(HERE, 'meshes/visual'), '.stl'); rm(os.path.join(HERE, 'meshes/collision'), '.stl')
    pieces_all = {}
    for arm, nm in CHOSEN.items():
        cand = CA.build(nm, size)
        printed += export_arm(arm, cand, size)
        stl.update(export_stl(arm, cand))
        vis, pcs = export_visual_collision(arm, cand, do_col)
        Ttcp, Tcomp = PL.tcp_frames(cand['T_LC'], size)
        mm = M.module_mass(cand['parts'])
        info[arm] = dict(candidate=nm, visual=vis, collision=pcs, mass_kg=mm['mass'], com_mm=mm['com'].tolist(), inertia_kg_mm2=mm['inertia'].tolist(), bodies={k: round(v[0] * 1000, 2) for k, v in mm['bodies'].items()},
                         T_LC=cand['T_LC'].tolist(), T_tcp=Ttcp.tolist(), T_tcp_compressed=Tcomp.tolist())
        print(arm, nm, 'mass %.1f g' % (mm['mass'] * 1000), flush=True)
    # common frame-C exports
    for d in pa.build_module(size, -1):
        if d['name'] in ('cup_cartridge', 'receiver_core', 'bag_cup'):
            cq.exporters.export(d['shape'], os.path.join(HERE, 'step', 'common', d['name'] + '_frameC.step'))
    write_xacro(info)
    json.dump(info, open(os.path.join(HERE, 'data', 'mass.json'), 'w'), indent=1)
    json.dump(dict(printed=printed, stl=stl), open(os.path.join(HERE, 'data', 'printed_parts.json'), 'w'), indent=1)
    print('built; stl watertight:', {k: v['watertight'] for k, v in stl.items()})
