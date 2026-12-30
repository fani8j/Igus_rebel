"""Build and export v8 (built in P, exported in link6): step/, stl/, meshes/visual (m), meshes/collision (m, convex), urdf/left_suction_tool.urdf.xacro, data/mass.json, data/printed_parts.json.
    python build.py [--no-collision]"""
import os, sys, json
sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, trimesh
import cadquery as cq
import params as P
import parts as pa
import lib as Lb
from meshlib import to_mesh
import massprops

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('step/parts', 'stl', 'meshes/visual', 'meshes/collision', 'urdf', 'data', 'renders'):
    os.makedirs(os.path.join(HERE, d), exist_ok=True)
COL = {'printed': (0.93, 0.55, 0.12), 'purchased': (0.55, 0.62, 0.74)}
SPECIAL = {'camera_gemini305': (0.15, 0.65, 0.3), 'scanner_se4710': (0.85, 0.2, 0.2), 'decoder_pl3307': (0.1, 0.45, 0.2), 'collector': (0.8, 0.8, 0.85), 'spigot': (0.75, 0.6, 0.2),
           'pad_L': (0.2, 0.2, 0.25), 'pad_M': (0.2, 0.2, 0.25), 'pad_R': (0.2, 0.2, 0.25)}


def rm(path, ext):
    for f in os.listdir(path):
        if f.endswith(ext):
            os.remove(os.path.join(path, f))


def export_cad(parts):
    rm(os.path.join(HERE, 'step/parts'), '.step'); rm(os.path.join(HERE, 'stl'), '.stl')
    asm = cq.Assembly(name='left_suction_tool_v8')
    summary = []
    for d in parts:
        nm, sh = d['name'], d['shape']
        cq.exporters.export(sh, os.path.join(HERE, 'step/parts/%s.step' % nm))
        asm.add(sh, name=nm, color=cq.Color(*SPECIAL.get(nm, COL[d['kind']])))
        if d['kind'] == 'printed' or nm in ('collector', 'spigot'):
            m = to_mesh(sh, tol=0.03, ang=0.1)
            m.export(os.path.join(HERE, 'stl/%s.stl' % nm))
            bb = sh.BoundingBox()
            summary.append(dict(part=nm, volume_cm3=sh.Volume() / 1000, mass_g=massprops.body_mass(d) * 1000, bbox_mm=[bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax],
                                watertight=bool(m.is_watertight), mesh_bodies=len(m.split(only_watertight=False)), solids=len(sh.Solids())))
    asm.save(os.path.join(HERE, 'step/assembly.step'), 'STEP')
    json.dump(summary, open(os.path.join(HERE, 'data/printed_parts.json'), 'w'), indent=1)
    return summary


def export_visual(parts):
    rm(os.path.join(HERE, 'meshes/visual'), '.stl')
    names = []
    for d in parts:
        m = to_mesh(d['shape'], tol=0.12, ang=0.3); m.apply_scale(0.001)
        m.export(os.path.join(HERE, 'meshes/visual/%s.stl' % d['name'])); names.append(d['name'])
    return names


MAX_HULLS = {'collector': 3, 'tool_body': 40, 'pad_L': 4, 'pad_M': 4, 'pad_R': 4, 'elbow_L': 2, 'elbow_R': 2}


def export_collision(parts):
    import coacd
    coacd.set_log_level('error')
    rm(os.path.join(HERE, 'meshes/collision'), '.stl')
    man = dict(frame='link6', units='metres', note='convex pieces; tubes excluded; camera = hull envelope', pieces=[])
    tot_h = tot_v = 0.0
    for d in parts:
        if d['name'].startswith(('tube_', 'trunk_')):
            continue
        m = to_mesh(d['shape'], tol=0.15, ang=0.3)
        n = MAX_HULLS.get(d['name'], 1)
        if n > 1:
            res = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=0.06, max_convex_hull=n, preprocess_mode='auto', seed=1, merge=True)
            pieces = [trimesh.convex.convex_hull(trimesh.Trimesh(v, f)) for v, f in res]
        else:
            pieces = [trimesh.convex.convex_hull(m)]
        hv = 0.0
        for i, h in enumerate(pieces):
            hv += h.volume
            h = h.copy(); h.apply_scale(0.001)
            fn = 'meshes/collision/%s_%02d.stl' % (d['name'], i); h.export(os.path.join(HERE, fn))
            man['pieces'].append(dict(file=fn, source=d['name']))
        man.setdefault('hull_over_part_volume', {})[d['name']] = round(hv / d['shape'].Volume(), 3)
        tot_h += hv; tot_v += d['shape'].Volume()
    man['n_pieces'] = len(man['pieces']); man['total_hull_over_total_volume'] = round(tot_h / tot_v, 3)
    json.dump(man, open(os.path.join(HERE, 'meshes/collision/manifest.json'), 'w'), indent=1)
    return man


def xyzrpy(T):
    R = T[:3, :3]
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        r = np.arctan2(R[2, 1], R[2, 2]); p = np.arctan2(-R[2, 0], sy); y = np.arctan2(R[1, 0], R[0, 0])
    else:
        r = np.arctan2(-R[1, 2], R[1, 1]); p = np.arctan2(-R[2, 0], sy); y = 0.0
    return 'xyz="%.6f %.6f %.6f" rpy="%.8f %.8f %.8f"' % (T[0, 3] / 1000, T[1, 3] / 1000, T[2, 3] / 1000, r, p, y)


def write_xacro(vis, man, mp):
    I = mp['inertia'] * 1e-6; com = mp['com'] / 1000
    T_opt = P.T_CAM.copy(); T_opt[:3, 0] = -P.T_CAM[:3, 0]; T_opt[:3, 1] = -P.T_CAM[:3, 1]

    def at(x, z):
        T = np.eye(4); T[:3, 3] = [x, 0, z]
        return T
    frames = [('suction_tcp', at(0, P.LIP_Z)), ('suction_tcp_compressed', at(0, P.LIP_Z - 5.0)), ('wrist_camera_mount', P.T_CAM), ('wrist_camera_color_optical_frame', T_opt), ('scanner_optical_frame', P.T_SCAN)]
    frames += [('pad_%d_suction_frame' % (i + 1), at(x, P.LIP_Z)) for i, x in enumerate(P.PAD_X)]
    o = ['<?xml version="1.0"?>',
         '<!-- Generated by build.py (suction_tool_v8, stage 1). Left-arm suction tool, 50 deg bend. SI units; frame = link6. Mesh paths: macro parameter mesh_dir. -->',
         '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">',
         '  <xacro:macro name="left_suction_tool" params="prefix parent mesh_dir:=file://%s">' % os.path.join(HERE, 'meshes'),
         '    <link name="${prefix}suction_tool">',
         '      <inertial><origin xyz="%.6f %.6f %.6f" rpy="0 0 0"/><mass value="%.5f"/><inertia ixx="%.6e" ixy="%.6e" ixz="%.6e" iyy="%.6e" iyz="%.6e" izz="%.6e"/></inertial>' %
         (com[0], com[1], com[2], mp['mass'], I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2])]
    for n in vis:
        o.append('      <visual><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="${mesh_dir}/visual/%s.stl"/></geometry></visual>' % n)
    for p in man['pieces']:
        o.append('      <collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="${mesh_dir}/%s"/></geometry></collision>' % p['file'].replace('meshes/', ''))
    o += ['    </link>', '    <joint name="${prefix}suction_tool_joint" type="fixed">', '      <parent link="${parent}"/><child link="${prefix}suction_tool"/><origin xyz="0 0 0" rpy="0 0 0"/>', '    </joint>']
    for n, T in frames:
        o.append('    <link name="${prefix}%s"/>' % n)
        o.append('    <joint name="${prefix}%s_joint" type="fixed"><parent link="${prefix}suction_tool"/><child link="${prefix}%s"/><origin %s/></joint>' % (n, n, xyzrpy(P.T_BL @ T)))
    o += ['  </xacro:macro>', '</robot>']
    open(os.path.join(HERE, 'urdf/left_suction_tool.urdf.xacro'), 'w').write('\n'.join(o) + '\n')


if __name__ == '__main__':
    parts = [dict(d, shape=Lb.move(d['shape'], P.T_BL)) for d in pa.build_parts()]
    summary = export_cad(parts)
    print('body', pa.BODY_INFO, 'trunk', pa.TRUNK_INFO)
    print(json.dumps(summary, indent=None))
    vis = export_visual(parts)
    man = export_collision(parts) if '--no-collision' not in sys.argv else json.load(open(os.path.join(HERE, 'meshes/collision/manifest.json'))) if os.path.exists(os.path.join(HERE, 'meshes/collision/manifest.json')) else dict(pieces=[], n_pieces=0)
    mp = massprops.assembly_props(parts)
    screws = sum(v for k, v in P.MASS_FASTENERS.items() if k != 'note')
    json.dump(dict(mass_kg_without_screws=mp['mass'], screws_kg=screws, mass_kg_with_screws=mp['mass'] + screws, com_mm=mp['com'].tolist(), inertia_kg_mm2=mp['inertia'].tolist(), bodies=mp['bodies']),
              open(os.path.join(HERE, 'data/mass.json'), 'w'), indent=1)
    write_xacro(vis, man, mp)
    print('mass %.4f kg (+ screws %.4f)  CoG %s  collision pieces %d' % (mp['mass'], screws, np.round(mp['com'], 1), man['n_pieces']))
