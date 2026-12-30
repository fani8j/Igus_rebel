"""Renders of the exported v8 parts (VTK off-screen) -> renders/*.png.  Pad frame P: x pad row (up at press), y across, z pad axis.
    python render.py"""
import os, sys, glob, math
sys.dont_write_bytecode = True
import numpy as np, trimesh, vtk
from vtk.util import numpy_support as ns
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'renders')
V7 = os.path.join(P.TOOLING, 'suction_tool_v7')
COL = {'tool_body': (0.93, 0.56, 0.14), 'camera_gemini305': (0.20, 0.62, 0.34), 'scanner_se4710': (0.80, 0.18, 0.18), 'decoder_pl3307': (0.08, 0.40, 0.18), 'collector': (0.80, 0.82, 0.86),
       'spigot': (0.85, 0.68, 0.20), 'trunk_tube': (0.18, 0.45, 0.90), 'tube': (0.18, 0.45, 0.90), 'pad': (0.16, 0.16, 0.20), 'elbow': (0.45, 0.75, 0.95), 'fit': (0.45, 0.75, 0.95),
       'nut': (0.55, 0.58, 0.62), 'washer': (0.70, 0.72, 0.76), 'bag': (0.29, 0.67, 0.78)}


def colour(n):
    if n in COL:
        return COL[n]
    return next((v for k, v in COL.items() if n.startswith(k)), (0.6, 0.6, 0.6))


def L2P(m):
    m.apply_transform(P.T_LB)
    return m


def load_dir(folder, scale=1000.0):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, '*.stl'))):
        m = trimesh.load(f, force='mesh'); m.apply_scale(scale)
        out[os.path.basename(f)[:-4]] = m
    return out


def v8():
    out = {n: L2P(m) for n, m in load_dir(os.path.join(HERE, 'meshes', 'visual')).items()}
    out['tool_body'] = L2P(trimesh.load(os.path.join(HERE, 'stl', 'tool_body.stl'), force='mesh'))
    return out


def bag():
    return {'bag_' + n: L2P(m) for n, m in load_dir(os.path.join(P.BAG_DIR, 'meshes', 'visual')).items() if n.startswith('left_') and 'v8_pad' not in n}


def actor(m, col, offset=(0, 0, 0), opacity=1.0):
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.asarray(m.vertices, float) + offset, deep=True))
    cells = vtk.vtkCellArray()
    for f in m.faces:
        cells.InsertNextCell(3, [int(i) for i in f])
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
    nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(pd); nrm.SetFeatureAngle(30); nrm.SplittingOn(); nrm.Update()
    mp = vtk.vtkPolyDataMapper(); mp.SetInputData(nrm.GetOutput())
    a = vtk.vtkActor(); a.SetMapper(mp)
    pr = a.GetProperty(); pr.SetColor(*col); pr.SetAmbient(0.28); pr.SetDiffuse(0.70); pr.SetSpecular(0.12); pr.SetSpecularPower(20); pr.SetOpacity(opacity)
    ed = vtk.vtkFeatureEdges(); ed.SetInputData(pd); ed.BoundaryEdgesOff(); ed.NonManifoldEdgesOff(); ed.ManifoldEdgesOff(); ed.FeatureEdgesOn(); ed.SetFeatureAngle(28); ed.ColoringOff(); ed.Update()
    em = vtk.vtkPolyDataMapper(); em.SetInputData(ed.GetOutput())
    e = vtk.vtkActor(); e.SetMapper(em); e.GetProperty().SetColor(0.08, 0.08, 0.08); e.GetProperty().SetLineWidth(1.2); e.GetProperty().SetOpacity(opacity)
    return [a, e]


def shot(actors, direction, up, fn, size=(1400, 1100), labels=(), zoom=1.0):
    ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
    for a in actors:
        ren.AddActor(a)
    win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetMultiSamples(8); win.SetSize(*size); win.AddRenderer(ren)
    b = ren.ComputeVisiblePropBounds()
    c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
    d = np.array(direction, float); d /= np.linalg.norm(d)
    u = np.array(up, float); u -= d * (u @ d); u /= np.linalg.norm(u)
    r = np.cross(u, d)
    corners = np.array([[x, y, z] for x in b[0:2] for y in b[2:4] for z in b[4:6]]) - c
    hw, hh = np.abs(corners @ r).max(), np.abs(corners @ u).max()
    cam = ren.GetActiveCamera(); cam.ParallelProjectionOn()
    cam.SetFocalPoint(*c); cam.SetPosition(*(c + d * 1000)); cam.SetViewUp(*u)
    cam.SetParallelScale(max(hh, hw * size[1] / size[0]) * 1.06 / zoom)
    ren.ResetCameraClippingRange()
    for text, x, y in labels:
        t = vtk.vtkTextActor(); t.SetInput(text); t.SetDisplayPosition(int(x), int(y)); t.GetTextProperty().SetColor(0, 0, 0); t.GetTextProperty().SetFontSize(26); ren.AddViewProp(t)
    win.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(win); f.Update()
    w = vtk.vtkPNGWriter(); w.SetFileName(os.path.join(OUT, fn)); w.SetInputConnection(f.GetOutputPort()); w.Write()
    print(fn, flush=True)


def scene(ms, extra=None, offsets=None, shift=(0, 0, 0)):
    out = []
    for n, m in ms.items():
        out += actor(m, colour(n), np.array((offsets or {}).get(n, (0, 0, 0)), float) + shift)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t = v8(); withbag = dict(t, **bag())
    up = (1, 0, 0)                                    # pad row up, as at press
    ISO = (0.55, -0.72, -0.42)
    shot(scene(t), ISO, up, 'iso.png')
    shot(scene(t), (0.5, 0.75, -0.4), up, 'iso_right.png')
    shot(scene(t), (0, 0, 1), up, 'front.png')                      # seen from the box side
    shot(scene(t), (0, -1, 0), up, 'side.png')                      # from -y (sensor block side)
    shot(scene(t), (1, 0, 0), (0, 0, 1), 'top.png')                 # from above at press
    shot(scene(t), (-0.45, -0.3, -0.85), up, 'rear.png')            # from the wrist
    shot(scene(withbag), ISO, up, 'iso_with_bagcup.png')
    shot(scene(withbag), (0, -1, 0), up, 'side_with_bagcup.png')
    shot(scene({'tool_body': t['tool_body']}), ISO, up, 'body_iso.png')
    shot(scene({'tool_body': t['tool_body']}), (-0.6, 0.7, -0.35), up, 'body_iso_back.png')
    ex = {}
    for n in t:
        x = {'L': -1, 'R': 1}.get(n[-1], 0)
        if n.startswith(('pad_', 'nut_front_')):
            ex[n] = (0, 0, 55 if n.startswith('pad_') else 30)
        elif n.startswith(('washer_', 'nut_rear_')):
            ex[n] = (0, 45, 0) if n.endswith('M') else (0, 0, -15 if n.startswith('washer') else -28)
        elif n == 'spigot':
            ex[n] = (0, 0, 38)
        elif n == 'collector':
            ex[n] = (0, 60, 0)
        elif n.startswith(('fit_', 'tube_', 'elbow_')):
            ex[n] = (x * {'f': 30, 't': 22, 'e': 14}[n[0]], 60 if n.startswith(('fit_', 'tube_')) else 0, -20 if n.startswith('elbow') else 0)
        elif n == 'camera_gemini305':
            ex[n] = (0, -55, 0)
        elif n == 'scanner_se4710':
            ex[n] = tuple(P.T_SCAN[:3, 2] * 45)
        elif n == 'decoder_pl3307':
            ex[n] = (0, -50, -10)
        elif n == 'trunk_tube':
            ex[n] = (0, 0, -55)
    shot(scene(t, offsets=ex), ISO, up, 'exploded.png', size=(1600, 1300))
    # section y = 0: keep y < 0
    cut = {}
    for n, m in t.items():
        if m.bounds[1][1] > 0 and m.bounds[0][1] < 0:
            s = m.slice_plane([0, 0, 0], [0, -1, 0], cap=True)
        else:
            s = m if m.bounds[1][1] <= 0 else None
        if s is not None and len(s.faces):
            cut[n] = s
    shot(scene(cut), (0, 1, 0), up, 'section_y0.png')
    zc = {n: m for n, m in cut.items()}
    shot(scene(zc), (0, 1, 0), up, 'section_y0_collector.png', zoom=2.6)
    # v7 vs v8, both in link6 (flange at the same place), side view along link6 y
    def to_l(ms):
        return {n: m.copy().apply_transform(P.T_BL) for n, m in ms.items()}
    a = {n: m for n, m in load_dir(os.path.join(V7, 'meshes', 'visual')).items()}
    a['tool_body'] = trimesh.load(os.path.join(V7, 'stl', 'tool_body.stl'), force='mesh')
    b = to_l(t)
    for fn, d, u in (('v7_vs_v8_side.png', (0, -1, 0), (0, 0, 1)), ('v7_vs_v8_iso.png', (0.6, -0.65, 0.45), (0, 0, 1))):
        r = np.cross(np.array(u, float), np.array(d, float) / np.linalg.norm(d)); r /= np.linalg.norm(r)
        va = np.vstack([m.vertices for m in a.values()]) @ r; vb = np.vstack([m.vertices for m in b.values()]) @ r
        gap = r * (va.max() - vb.min() + 45.0)
        shot(scene(a) + scene(b, shift=gap), d, u, fn, size=(1800, 1000), labels=(('v7 (40 deg)', 40, 950), ('v8 (50 deg)', 960, 950)))


if __name__ == '__main__':
    main()
