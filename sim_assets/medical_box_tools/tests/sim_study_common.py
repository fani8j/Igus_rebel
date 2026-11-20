"""Shared harness for the sim studies 1 (release tipping) and 2 (neighbour drag).  NEW file, imports only from existing modules (nothing existing is edited).

One Isaac Sim process, kinematic tool carriers (no arms, scene usd/cabinet_grasp_test_scene.usda = the stocked cabinet), the suction carrier SX as in tests/test_cabinet_grasp.py
(press 5 mm, 0.15 s vacuum delay, Surface Gripper + calibrated limits + SuctionLimitMonitor, pull along the spine normal).  The gripper carrier GR is deactivated (not needed).

run_case() = one pick: settle -> press -> vacuum -> pull P at a given speed -> (dwell | immediate) release -> tool retracts 100 mm and parks aside -> nothing touches the carton for POST_S.
Options: proud (target stands this many mm out of its row at the start), mass of the target, carton-carton friction (physics material on every carton of the shelf, shelf friction unchanged),
constant lateral force on each immediate neighbour (packing pressure, applied to the neighbour's rigid body every physics step with the PhysX tensor API).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from isaac_common import *            # noqa: E402,F401
import numpy as np                    # noqa: E402
import tool_api                       # noqa: E402
from test_cabinet_grasp import (BOX, TARGETS, Cabinet, mat_from, set_matrix, quat_wxyz, SUCTION_TCP_COMP, VACUUM_DELAY_S, SPEED_APPROACH)   # noqa: E402

DT = 1 / 240.0
SX, GR = '/World/Tools/SX', '/World/Tools/GR'
SG = SX + '/tool/surface_gripper'
SCENE_MU = dict(dyn=0.3, stat=0.35, mode='average')          # carton material of the scene (accuforce.usda / angiolite.usda "cardboard")
SHELF_MU = dict(dyn=0.25, stat=0.30, mode='min')             # painted_steel of the cabinet (shelves, walls)
POST_S = 3.0
PULL_LAG_S = 0.028         # s: measured over-travel after the last pull command = 1.4 mm at 50 mm/s -> stop commanding PULL_LAG_S * speed early so that the net pull lands on the nominal value
G = 9.81


class Rig:
    def __init__(self):
        self.app = start_app(extra_exts=('isaacsim.robot.surface_gripper',))
        print('### STAGE_OPEN')
        from pxr import UsdPhysics, PhysxSchema, PhysicsSchemaTools
        self.stage, self.sim = open_scene(self.app, 'cabinet_grasp_test_scene.usda', DT)
        self.cab = Cabinet(self.stage)
        self.iface = tool_api.suction_interface()
        pr = self.stage.GetPrimAtPath(GR)
        if pr.IsValid():
            pr.SetActive(False)
        self.contacts = {}

        def on_contact(headers, data):
            for h in headers:
                a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                self.contacts[(a0, a1)] = self.contacts.get((a0, a1), 0) + 1
        from omni.physx import get_physx_simulation_interface
        self._csub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        self.deinst = set()
        self.orig = {}                      # carton prim path -> (mass, inertia) of the scene
        self.sx_verts_bodies = None

    # ------------------------------------------------------------------ helpers
    def prepare_shelf(self, shelf):
        """de-instance the cartons of one shelf (session edit only) so that their physics material / mass can be overridden per carton; record scene mass / inertia"""
        if shelf in self.deinst:
            return
        for nm, pth, M in self.cab.cartons[shelf]:
            p = self.stage.GetPrimAtPath(pth)
            p.SetInstanceable(False)
        self.deinst.add(shelf)
        for nm, pth, M in self.cab.cartons[shelf]:
            p = self.stage.GetPrimAtPath(pth)
            self.orig[pth] = (float(p.GetAttribute('physics:mass').Get()), tuple(float(x) for x in p.GetAttribute('physics:diagonalInertia').Get()))

    def set_materials(self, shelf, mu):
        """carton-carton friction mu (dynamic mu, static mu + 0.05 as in the scene) on EVERY carton of the shelf.  Combine mode per case so that the carton-to-SHELF friction stays at the scene's value
        (painted_steel 0.25 / 0.30, combine 'min', which wins over the cartons' 'average'): mu <= 0.25 -> carton mode 'max' (pair carton-shelf = max(mu, shelf) = shelf; carton-carton = mu),
        mu > 0.25 -> carton mode 'min' (carton-shelf = min(mu, shelf) = shelf; carton-carton = mu).  mu None = the scene's cardboard material unchanged (0.30 / 0.35, 'average')."""
        from pxr import Sdf
        if mu is None:
            dyn, stat, mode = SCENE_MU['dyn'], SCENE_MU['stat'], SCENE_MU['mode']
        else:
            dyn, stat = float(mu), float(mu) + 0.05
            mode = 'max' if mu <= SHELF_MU['dyn'] + 1e-9 else 'min'
        for nm, pth, M in self.cab.cartons[shelf]:
            m = self.stage.GetPrimAtPath(pth + '/Physics/cardboard')
            assert m.IsValid(), pth
            m.GetAttribute('physics:dynamicFriction').Set(dyn)
            m.GetAttribute('physics:staticFriction').Set(stat)
            m.GetAttribute('physxMaterial:frictionCombineMode').Set(mode)
        return dict(carton_dyn=dyn, carton_static=stat, carton_mode=mode)

    def place_sx(self, T, ly0, lz0):
        from pxr import Gf
        base = SX
        stage = self.stage
        set_matrix(stage.GetPrimAtPath(base + '/root'), mat_from(T[:3, :3], T[:3, 3]))
        Ty = T.copy()
        Ty[:3, 3] = T[:3, 3] + T[:3, 1] * ly0
        set_matrix(stage.GetPrimAtPath(base + '/stage_body'), mat_from(Ty[:3, :3], Ty[:3, 3]))
        Tz = Ty.copy()
        Tz[:3, 3] = Ty[:3, 3] + T[:3, 2] * lz0
        set_matrix(stage.GetPrimAtPath(base + '/tool'), mat_from(Tz[:3, :3], Tz[:3, 3]))
        rj = stage.GetPrimAtPath(base + '/joints/root_joint')
        rj.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*[float(x) for x in T[:3, 3]]))
        w, x, y, z = quat_wxyz(T[:3, :3])
        rj.GetAttribute('physics:localRot0').Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        for jn, v in (('jy', ly0), ('jz', lz0)):
            jp = stage.GetPrimAtPath(f'{base}/joints/SX_{jn}')
            jp.GetAttribute('state:linear:physics:position').Set(float(v))
            jp.GetAttribute('drive:linear:physics:targetPosition').Set(float(v))

    # ------------------------------------------------------------------ one case
    def run_case(self, tname, *, proud=0.0, mass=None, mu=None, side_force=0.0, pull=0.10, speed=0.05, release='dwell', post_s=POST_S, series=True, tag=''):
        """proud, pull in m; mass kg (None = scene mass); mu carton-carton friction (None = scene); side_force N on each immediate neighbour toward the target; speed m/s of the pull;
        release 'dwell' (tool at rest 0.3 s, then vent) or 'dynamic' (vent on the last step of the pull ramp, no dwell)."""
        from scipy.spatial.transform import Rotation as Rot
        import omni.physics.tensors as pt
        from pxr import Gf, PhysxSchema
        stage, sim, cab, iface = self.stage, self.sim, self.cab, self.iface
        t_wall0 = time.time()
        shelf, box, which = TARGETS[tname]
        h, l, t = BOX[box]
        name, tpath, Mc = cab.pick(shelf, box, which)
        sim.stop()
        self.prepare_shelf(shelf)
        matinfo = self.set_materials(shelf, mu)
        # ---- target: position (proud), mass
        Rc = Mc[:3, :3]
        c = Mc[:3, 3].copy()
        c[1] -= proud                                       # toward the robot (-Y)
        set_matrix(stage.GetPrimAtPath(tpath), mat_from(Rc, c))
        m0, I0 = self.orig[tpath]
        mt = m0 if mass is None else float(mass)
        tp = stage.GetPrimAtPath(tpath)
        tp.GetAttribute('physics:mass').Set(float(mt))
        tp.GetAttribute('physics:diagonalInertia').Set(Gf.Vec3f(*[float(x * mt / m0) for x in I0]))
        PhysxSchema.PhysxContactReportAPI.Apply(tp).CreateThresholdAttr(0.0)
        spine_y = c[1] - l / 2
        # ---- suction carrier
        Rs = np.column_stack([[0, 0, 1], [1, 0, 0], [0, 1, 0]]).astype(float)
        Ts = np.eye(4)
        Ts[:3, :3] = Rs
        Ts[:3, 3] = np.array([c[0], spine_y, c[2]]) - Rs[:, 2] * SUCTION_TCP_COMP
        self.place_sx(Ts, 0.0, -0.030)
        tool_api.set_vacuum_level(stage, SG, 50.0)
        co_phys, sh_phys = tool_api.physical_limits(stage, SG)
        self.contacts.clear()
        sim.initialize_physics()
        sim.play()
        from isaacsim.core.prims import Articulation
        sx = Articulation(SX + '/root')
        sx.initialize()
        sdof = {n: i for i, n in enumerate(sx.dof_names)}
        sview = pt.create_simulation_view('numpy')
        rbv = sview.create_rigid_body_view(f'/World/Cartons/Shelf_0{shelf}/*')
        paths = [str(p) for p in rbv.prim_paths]
        ti = paths.index(tpath)
        N = len(paths)

        def poses():
            tr = np.array(rbv.get_transforms())
            return tr[:, :3].astype(float), tr[:, 3:7].astype(float)            # xyzw
        pos0, q0 = poses()
        order = np.argsort(pos0[:, 0])
        rank = list(order).index(ti)
        left_n, right_n = int(order[rank - 1]), int(order[rank + 1])           # immediate neighbours (smaller / larger X)
        adj = [int(order[r]) for r in (rank - 2, rank - 1, rank + 1, rank + 2)]
        mon = tool_api.SuctionLimitMonitor(sx, iface, SG, co_phys).attach()
        tgt = np.zeros(len(sx.dof_names))
        tgt[sdof['SX_jy']], tgt[sdof['SX_jz']] = 0.0, -0.030
        cur = tgt.copy()
        Fvec = np.zeros((N, 3), np.float32)
        if side_force:
            Fvec[left_n] = (side_force, 0, 0)                                   # left neighbour pushed toward +X (the target)
            Fvec[right_n] = (-side_force, 0, 0)
        idx_all = np.arange(N, dtype=np.uint32)
        use_force = bool(side_force)
        S = dict(i=0, phase='settle')
        W = dict(t_release=None)                                                # filled at the release
        tl = []                                                                 # time series (sampled)
        trk = dict(nb_dy_max=np.zeros(4), nb_dy_min=np.zeros(4), nb_tilt=0.0, nb_dz_min=0.0, shelf_disp=0.0, tilt_max_post=-1e9, tilt_min_post=1e9, tilt_abs_post=0.0)
        ref = dict(pos=pos0.copy(), q=q0.copy(), R0=Rot.from_quat(q0[ti]))

        def tilt_x(q):
            """rotation of the target about the world X axis (= the shelf edge) relative to the start orientation, deg; + = nose (spine) down, rear up"""
            rv = (Rot.from_quat(q) * ref['R0'].inv()).as_rotvec()
            return float(np.degrees(rv[0])), float(np.degrees(np.linalg.norm(rv)))

        def sample(post):
            pos, q = poses()
            dy = pos[adj, 1] - ref['pos'][adj, 1]
            trk['nb_dy_max'] = np.maximum(trk['nb_dy_max'], dy)
            trk['nb_dy_min'] = np.minimum(trk['nb_dy_min'], dy)
            for k, i in enumerate(adj):
                trk['nb_tilt'] = max(trk['nb_tilt'], float(np.degrees((Rot.from_quat(q[i]) * Rot.from_quat(ref['q'][i]).inv()).magnitude())))
                trk['nb_dz_min'] = min(trk['nb_dz_min'], float(pos[i, 2] - ref['pos'][i, 2]))
            oth = [i for i in range(N) if i != ti]
            trk['shelf_disp'] = max(trk['shelf_disp'], float(np.linalg.norm(pos[oth] - ref['pos'][oth], axis=1).max()))
            tx, tabs = tilt_x(q[ti])
            if post:
                trk['tilt_max_post'] = max(trk['tilt_max_post'], tx)
                trk['tilt_min_post'] = min(trk['tilt_min_post'], tx)
                trk['tilt_abs_post'] = max(trk['tilt_abs_post'], tabs)
            if series and S['i'] % 12 == 0 and (post or S['phase'] in ('pull',)):
                tl.append([round(S['i'] * DT, 3), S['phase'], round(float(pos[ti, 1]) * 1000, 3), round(float(pos[ti, 2]) * 1000, 3), round(tx, 3)])
            return pos, q

        def step(n=1):
            for _ in range(n):
                sx.set_joint_position_targets(cur.reshape(1, -1))
                if use_force:
                    rbv.apply_forces(Fvec, idx_all, True)
                sim.step(render=False)
                S['i'] += 1
                if S['i'] % 4 == 0:
                    sample(W['t_release'] is not None)

        def ramp(dof, target, spd):
            a = float(cur[sdof[dof]])
            n = max(1, int(abs(target - a) / spd / DT))
            for k in range(n):
                cur[sdof[dof]] = a + (target - a) * (k + 1) / n
                step(1)

        def tpose():
            pos, q = poses()
            return pos[ti].copy(), q[ti].copy()
        R = dict(case=dict(target=tname, shelf=shelf, box=box, carton=name, proud_mm=proud * 1000, mass_kg=mt, scene_mass_kg=m0, mu_cc=mu, side_force_N=side_force, pull_mm=pull * 1000, speed_mm_s=speed * 1000,
                           release=release, tag=tag), material=matinfo, notes=[])
        # ---- settle (the side force is on from the start: packing pressure)
        pos_init = pos0.copy()
        step(int(1.0 / DT))
        pos0, q0 = poses()
        settle_dx = [float(x) * 1000 for x in (pos0[adj, 0] - pos_init[adj, 0])]
        ref.update(pos=pos0.copy(), q=q0.copy(), R0=Rot.from_quat(q0[ti]))
        trk.update(nb_dy_max=np.zeros(4), nb_dy_min=np.zeros(4), nb_tilt=0.0, nb_dz_min=0.0, shelf_disp=0.0)
        c0, _ = tpose()
        com_edge0 = float(c0[1] - cab.front_edge_y)
        S['phase'] = 'press'
        ramp('SX_jz', 0.0, SPEED_APPROACH)
        step(int(0.3 / DT))
        S['phase'] = 'vacuum'
        step(int(VACUUM_DELAY_S / DT))
        tool_api.suction_close(iface, SG)
        step(int(0.3 / DT))
        stt, objs = tool_api.suction_status(iface, SG), list(iface.get_gripped_objects(SG))
        R['vacuum'] = dict(status=stt, gripped=objs, ok=(stt == 'Closed' and len(objs) == 1 and objs[0].startswith(tpath)))
        # ---- pull: closed loop on the carton's net displacement from its rest pose (before the press), constant commanded speed
        S['phase'] = 'pull'
        y_rest = float(c0[1])
        n_max = int((pull + 0.02) / speed / DT)
        status_closed_throughout = True
        k_done = 0
        for k in range(n_max):
            cur[sdof['SX_jz']] -= speed * DT
            step(1)
            k_done += 1
            if tool_api.suction_status(iface, SG) != 'Closed':
                status_closed_throughout = False
                break
            if y_rest - float(tpose()[0][1]) >= pull - PULL_LAG_S * speed:       # the carton keeps moving a little after the last command (tool deceleration / pad spring)
                break
        pre_state_dyn = tpose()
        if release == 'dwell':
            S['phase'] = 'hold'
            step(int(0.3 / DT))
        pos_pre, q_pre = tpose()
        pos_all_pre, q_all_pre = poses()
        tx_pre, tabs_pre = tilt_x(q_pre)
        status_pre = tool_api.suction_status(iface, SG)
        net_pull = (y_rest - float(pos_pre[1])) * 1000
        pull_dist_from_vac = (float(pre_state_dyn[0][1]) - float(pos_pre[1]))
        trk_pull = dict(nb_dy_max=trk['nb_dy_max'].copy(), nb_dy_min=trk['nb_dy_min'].copy(), nb_tilt=trk['nb_tilt'], nb_dz_min=trk['nb_dz_min'], shelf_disp=trk['shelf_disp'])
        R['pull'] = dict(net_pull_mm=net_pull, status_closed_throughout=status_closed_throughout, status_before_release=status_pre, monitor_tripped=mon.tripped_at, max_pad_tension_N=mon.max_tension,
                         coaxial_limit_per_pad_N=co_phys, shear_limit_per_pad_N=sh_phys, weight_N=mt * G, tilt_x_before_release_deg=tx_pre, z_before_release_mm=float(pos_pre[2]) * 1000,
                         com_y_before_release_mm=float(pos_pre[1]) * 1000, com_margin_to_shelf_edge_mm=float(pos_pre[1] - cab.front_edge_y) * 1000,
                         com_margin_analytic_mm=com_edge0 * 1000 - net_pull)
        # ---- release
        S['phase'] = 'release'
        W['t_release'] = S['i'] * DT
        sample(True)
        tool_api.suction_open(iface, SG)
        step(int(0.3 / DT))
        S['phase'] = 'retract'
        ramp('SX_jz', cur[sdof['SX_jz']] - 0.100, 0.05)
        side = -1.0 if c[0] > 0 else 1.0
        ramp('SX_jy', side * 0.30, 0.15)
        S['phase'] = 'observe'
        step(int(post_s / DT))
        S['phase'] = 'end'
        pos_f, q_f = tpose()
        pos_all_f, q_all_f = poses()
        tx_f, tabs_f = tilt_x(q_f)
        # ---- contacts of the target with the shelf below / anything else
        shelf_below = f'Shelf_0{shelf - 1}' if shelf > 1 else None
        hit_below = False
        cont = {}
        for (a0, a1), n in self.contacts.items():
            if not a0 or not a1:
                continue
            for a, b in ((a0, a1), (a1, a0)):
                if a.startswith(tpath):
                    key = 'cabinet:' + b.split('/')[-1] if b.startswith('/World/Cabinet') else ('carton' if b.startswith('/World/Cartons') else ('tool' if b.startswith(SX) else b[:40]))
                    cont[key] = cont.get(key, 0) + n
                    if shelf_below and b.startswith('/World/Cabinet') and ('/' + shelf_below) in b:
                        hit_below = True
        d_post = pos_f - pos_pre
        drop = float(pos_pre[2] - pos_f[2]) * 1000
        fell = bool(abs(tabs_f) >= 45.0 or drop >= 50.0 or pos_f[2] < cab.shelf_top[shelf] + 0.02)
        dy_final = (pos_all_f[adj, 1] - ref['pos'][adj, 1]) * 1000
        nb_tilt_final = [float(np.degrees((Rot.from_quat(q_all_f[i]) * Rot.from_quat(ref['q'][i]).inv()).magnitude())) for i in adj]
        nb_dz_final = [float(pos_all_f[i, 2] - ref['pos'][i, 2]) * 1000 for i in adj]
        nb_dxy_final = [float(np.linalg.norm(pos_all_f[i, :2] - ref['pos'][i, :2])) * 1000 for i in adj]
        R['release'] = dict(
            tilt_x_final_deg=tx_f, tilt_total_final_deg=tabs_f, tilt_x_max_after_release_deg=trk['tilt_max_post'], tilt_x_min_after_release_deg=trk['tilt_min_post'], tilt_total_max_after_release_deg=trk['tilt_abs_post'],
            com_drop_mm=drop, movement_after_release_mm=float(np.linalg.norm(d_post)) * 1000, movement_after_release_y_mm=float(d_post[1]) * 1000, movement_after_release_z_mm=float(d_post[2]) * 1000,
            com_margin_final_mm=float(pos_f[1] - cab.front_edge_y) * 1000, fell_off=fell, hit_shelf_below=hit_below, target_contacts=cont, status_after=tool_api.suction_status(iface, SG),
            neighbour_disp_max_after_release_mm=float(np.max(np.linalg.norm(pos_all_f[adj] - pos_all_pre[adj], axis=1))) * 1000)
        names_adj = ['L2', 'L1', 'R1', 'R2']
        R['neighbours'] = dict(order=names_adj, dy_max_mm=[float(x) * 1000 for x in trk['nb_dy_max']], dy_min_mm=[float(x) * 1000 for x in trk['nb_dy_min']], dy_final_mm=[float(x) for x in dy_final],
                               dy_abs_max_mm=float(np.max(np.maximum(np.abs(trk['nb_dy_max']), np.abs(trk['nb_dy_min']))) * 1000),
                               dy_abs_max_during_pull_mm=float(np.max(np.maximum(np.abs(trk_pull['nb_dy_max']), np.abs(trk_pull['nb_dy_min']))) * 1000),
                               tilt_max_deg=trk['nb_tilt'], tilt_final_deg=nb_tilt_final, dz_min_mm=trk['nb_dz_min'] * 1000, dz_final_mm=nb_dz_final, dxy_final_mm=nb_dxy_final,
                               shelf_max_disp_mm=trk['shelf_disp'] * 1000, settle_dx_mm=settle_dx)
        R['wall_s'] = time.time() - t_wall0
        R['sim_s'] = S['i'] * DT
        if series:
            R['series_t_phase_y_z_tiltx'] = tl
        mon.detach()
        sim.stop()
        return R
