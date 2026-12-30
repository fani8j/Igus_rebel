"""Pose sampler for the ChArUco calibration poses of the vision study (left arm, S60 parking), plain python (robot_kin / KDL, no Isaac).  NEW file.

HEAD (eye-to-hand): board rigidly on the left tool at M = T_link6_board (unknown to the solver); camera = Gemini 336 on the stand (fixed).  Board poses are sampled in the camera view, the link6 pose follows from M,
KDL IK (left arm) gives joints; kept when visible (all pattern corners inside the image with margin, incidence < 60 deg), the arm / tool / board are clear of AMR, stand, right arm (at its waiting pose) and cabinet.
WRIST (eye-in-hand): board fixed in the robot frame in front of the cabinet at the camera stop; camera poses sampled at 15 .. 35 cm; link6 from the nominal T_link6_cam; same IK / clearance screen.
Frames: robot frame = URDF world (d200_base_footprint).  Cabinet placement from the plan (cabinet_to_world).
  python3 tools/vsim_poses.py --n-head 22 --n-wrist 22 --out data/vsim_poses.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot_kin as rk                      # noqa: E402
import charuco_calib_sim as cs              # noqa: E402

URDF = '/home/farhan/.cache_medicine_scratch/medicine_v7.urdf'
PLAN = HERE.parent / 'data' / 'plans' / 'topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json'
# nominal pose of the wrist camera optical frame in link6 (tool frame values of the v7 USD, as tools/spine_estimator.py)
AX = np.array([[-0.7660444436317502, 2.749941004298152e-9, 0.6427876090754413], [-3.5897930298416118e-9, -1.0, 0.0], [0.6427876090754413, -2.307474478727574e-9, 0.7660444436317502]])
T_L6_CAM_NOM = cs.T_of(AX.T, [0.030854, 0.03265, 0.09977])
# head board mount (TRUE value, unknown to the solver): board frame in link6.  Board z (into the paper) = -link6 z rotated; the visible face looks along +link6 z (out of the flange), offset by a bracket.
HEAD_MOUNT = cs.T_of(Rot.from_euler('xyz', [180, 0, 0], degrees=True).as_matrix() @ Rot.from_euler('xyz', [12, -9, 20], degrees=True).as_matrix(), [0.060, -0.045, 0.110])


class Ctx:
    def __init__(self):
        self.R = rk.Robot(URDF)
        self.plan = json.load(open(PLAN))
        p = self.plan
        self.lift, self.sl, self.sr = p['lift'][0], p['slider_left'], p['slider_right']
        self.Rcw, self.tcw = np.array(p['cabinet_to_world']['R']), np.array(p['cabinet_to_world']['t'])    # robot <- cabinet: x_r = Rcw x_c + tcw
        q = {'lift_joint': self.lift, 'slider_left_joint': self.sl, 'slider_right_joint': self.sr}
        T = self.R.subtree('world', np.eye(4), q)
        self.T_cam_head = T['gemini336L_rgb_optical_frame']
        self.Tb_left = T['arm_left_base_link']
        self.Tb_right = T['arm_right_base_link']
        self.T6_to_tcp = np.linalg.inv(self.R.subtree('arm_left_base_link', np.eye(4), {})['arm_left_link6']) @ self.R.subtree('arm_left_base_link', np.eye(4), {})['arm_left_suction_tcp_compressed']
        self.q_left_home = np.array(p['arms']['left'][0]['q'][0])
        self.q_left_cap = np.array(p['arms']['left'][0]['q'][-1])
        self.q_right_home = np.array(p['arms']['right'][0]['q'][0])
        self.cab = rk.Cabinet()
        self.static = self.R.static_points(self.lift, self.sl, self.sr)
        shelf, box, which = {'T2': (2, 'accuforce', 'mid')}['T2']
        self.target = self.cab.pick(shelf, box, which)
        self.obbs = self.cab.static_obbs(shelf, self.target)
        self.right_pts = self.R.arm_points('right', self.Tb_right, self.q_right_home)

    def T6(self, q):
        qd = dict(zip(self.R.arm_joints['left'], q))
        return self.R.subtree('arm_left_base_link', self.Tb_left, qd)['arm_left_link6']

    def dls_ik(self, Tt, q0, iters=120, tol_p=2e-4, tol_r=2e-3):
        """damped least squares IK of the suction TCP frame (robot_kin FK, numeric Jacobian), joint limits by clipping"""
        qmin, qmax = self.R.qmin['left'], self.R.qmax['left']
        q = np.clip(np.array(q0, float), qmin + 1e-4, qmax - 1e-4)
        for _ in range(iters):
            T = self.R.fk_tcp('left', q)
            ep = Tt[:3, 3] - T[:3, 3]
            er = Rot.from_matrix(Tt[:3, :3] @ T[:3, :3].T).as_rotvec()
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q
            J = np.zeros((6, 6))
            for k in range(6):
                dq = q.copy()
                dq[k] += 1e-6
                Tk = self.R.fk_tcp('left', dq)
                J[:3, k] = (Tk[:3, 3] - T[:3, 3]) / 1e-6
                J[3:, k] = Rot.from_matrix(Tk[:3, :3] @ T[:3, :3].T).as_rotvec() / 1e-6
            e = np.concatenate([ep, er * 0.5])
            lam = 0.05
            dqs = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + np.clip(dqs, -0.3, 0.3), qmin + 1e-4, qmax - 1e-4)
        return None

    def ik_link6(self, T6, seeds):
        Tb = np.linalg.inv(self.Tb_left) @ T6 @ self.T6_to_tcp
        best = None
        rng = np.random.default_rng(5)
        for si, s in enumerate(list(seeds) + [seeds[0] + rng.normal(0, 0.4, 6) for _ in range(3)]):
            q = self.dls_ik(Tb, s)
            if q is not None and (best is None or np.linalg.norm(q - seeds[0]) < np.linalg.norm(best - seeds[0])):
                best = q
            if best is not None and si >= 1:
                break
        return best

    def clearance(self, q, extra_pts=None):
        """min distance (m) of the left arm + tool to AMR/stand/right arm/cabinet+cartons (point samples) and the left arm (excl. neighbours of the chain) vs stand"""
        A, Tp = self.R.arm_points('left', self.Tb_left, q)
        P = np.vstack([A, Tp] + ([extra_pts] if extra_pts is not None else []))
        from scipy.spatial import cKDTree
        out = {}
        Q = np.vstack([Tp] + ([extra_pts] if extra_pts is not None else []))
        for k in ('amr', 'stand'):
            out[k] = float(cKDTree(self.static[k]).query(Q)[0].min())
        out['right'] = float(cKDTree(np.vstack(self.right_pts)).query(Q)[0].min())
        Pc = (P - self.tcw) @ self.Rcw          # cabinet frame (Rcw orthonormal: x_c = Rcw^T (x_r - t))
        dmin = 9.0
        for c, h in self.obbs.values():
            dmin = min(dmin, float(rk.obb_dist_pts(Pc, c, np.eye(3), h).min()))
        out['cabinet'] = dmin
        return out


def board_corners_cam(spec, Tcb):
    P = np.asarray(spec.board().getChessboardCorners(), float)
    return (Tcb[:3, :3] @ P.T).T + Tcb[:3, 3]


def paper_corners_board(spec):
    w, h = spec.size_m
    m = spec.margin_m
    return np.array([[-m, -m, 0], [w + m, -m, 0], [w + m, h + m, 0], [-m, h + m, 0]])


def visible(spec, cam, Tcb, margin=50, max_inc=60.0, dist=(0.1, 3.0)):
    Pc = board_corners_cam(spec, Tcb)
    if np.any(Pc[:, 2] < 0.05):
        return False
    px = cam.project(Pc)
    W, H = cam.size
    if not np.all((px[:, 0] > margin) & (px[:, 0] < W - margin) & (px[:, 1] > margin) & (px[:, 1] < H - margin)):
        return False
    n = Tcb[:3, :3] @ np.array([0, 0, 1.0])            # into the paper; the viewer sits at -n
    ctr = Tcb[:3, 3] + Tcb[:3, :3] @ np.array([spec.size_m[0] / 2, spec.size_m[1] / 2, 0])
    cosv = n @ ctr / np.linalg.norm(ctr)
    d = np.linalg.norm(ctr)
    return cosv > math.cos(math.radians(max_inc)) and dist[0] < d < dist[1]


def sample_head(ctx, n, rng, mount=HEAD_MOUNT, spec=cs.HEAD_BOARD, cam=cs.HEAD_CAM, tries=6000):
    out = []
    seeds_pool = [ctx.q_left_home, ctx.q_left_cap]
    Mi = np.linalg.inv(mount)
    for _ in range(tries):
        if len(out) >= n:
            break
        d = rng.uniform(0.55, 1.15)
        # board centre ray inside the central 70 % of the image
        u = rng.uniform(0.2, 0.8) * cam.size[0]
        v = rng.uniform(0.2, 0.8) * cam.size[1]
        ray = np.linalg.solve(cam.K, [u, v, 1.0])
        ctr = ray / ray[2] * d * 0.95
        # board facing the camera (viewer at -z_board): z_board ~ +z_cam, random tilt <= 48 deg about a random axis + roll
        Rt = Rot.from_rotvec(np.radians(rng.uniform(0, 48)) * (lambda a: a / np.linalg.norm(a))(rng.normal(size=3))).as_matrix()
        Rr = Rot.from_euler('z', rng.uniform(-180, 180), degrees=True).as_matrix()
        Rcb = Rt @ Rr
        Tcb = cs.T_of(Rcb, ctr - Rcb @ np.array([spec.size_m[0] / 2, spec.size_m[1] / 2, 0]))
        if not visible(spec, cam, Tcb, max_inc=58.0):
            continue
        T6 = ctx.T_cam_head @ Tcb @ Mi
        seeds = [s for s in seeds_pool] + [o['q'] for o in out[-3:]]
        q = ctx.ik_link6(T6, seeds)
        if q is None:
            continue
        # board plate points (robot frame) for the clearance screen
        Tb_r = ctx.T_cam_head @ Tcb
        bp = (Tb_r[:3, :3] @ paper_corners_board(spec).T).T + Tb_r[:3, 3]
        cl = ctx.clearance(q, extra_pts=bp)
        if cl['amr'] < 0.03 or cl['stand'] < 0.03 or cl['right'] < 0.06 or cl['cabinet'] < 0.04:
            continue
        out.append(dict(q=[float(x) for x in q], dist=float(d), clr={k: round(v, 3) for k, v in cl.items()}))
    return out


def sample_wrist(ctx, n, rng, board_T_robot, spec=cs.WRIST_BOARD, cam=cs.WRIST_CAM, tries=8000):
    """board_T_robot = T_robot_board.  camera poses 15 .. 35 cm from the board centre"""
    out = []
    ctr_b = np.array([spec.size_m[0] / 2, spec.size_m[1] / 2, 0.0])
    Tn = np.linalg.inv(T_L6_CAM_NOM)
    for _ in range(tries):
        if len(out) >= n:
            break
        d = rng.uniform(0.15, 0.35)
        u = rng.uniform(0.25, 0.75) * cam.size[0]
        v = rng.uniform(0.25, 0.75) * cam.size[1]
        ray = np.linalg.solve(cam.K, [u, v, 1.0])
        ctr = ray / ray[2] * d
        Rt = Rot.from_rotvec(np.radians(rng.uniform(0, 38)) * (lambda a: a / np.linalg.norm(a))(rng.normal(size=3))).as_matrix()
        Rr = Rot.from_euler('z', rng.uniform(-35, 35) + rng.choice([0, 180]), degrees=True).as_matrix()
        Rcb = Rt @ Rr
        Tcb = cs.T_of(Rcb, ctr - Rcb @ ctr_b)
        if not visible(spec, cam, Tcb, margin=-300, max_inc=50.0, dist=(0.10, 0.5)):
            continue
        # >= 60 % of the pattern corners inside the image
        px = cam.project(board_corners_cam(spec, Tcb))
        inside = np.mean((px[:, 0] > 20) & (px[:, 0] < cam.size[0] - 20) & (px[:, 1] > 20) & (px[:, 1] < cam.size[1] - 20))
        if inside < 0.6:
            continue
        T_cam = board_T_robot @ np.linalg.inv(Tcb)
        T6 = T_cam @ Tn
        seeds = [ctx.q_left_cap, ctx.q_left_home] + [o['q'] for o in out[-3:]]
        q = ctx.ik_link6(T6, seeds)
        if q is None:
            continue
        cl = ctx.clearance(q)
        if cl['amr'] < 0.03 or cl['stand'] < 0.03 or cl['right'] < 0.06 or cl['cabinet'] < 0.03:
            continue
        out.append(dict(q=[float(x) for x in q], dist=float(d), inside=float(inside), clr={k: round(v, 3) for k, v in cl.items()}))
    return out


def wrist_board_pose(ctx, back=0.26, up=0.0):
    """board fixed in the robot frame on a stand in front of the cabinet: centred on the optical axis of the camera at the capture stop, `back` m in front of the cabinet face plane... faces the robot"""
    T6 = ctx.T6(ctx.q_left_cap)
    Tcam = T6 @ T_L6_CAM_NOM
    # cabinet front plane in the robot frame: y_c = 0 -> normal Rcw @ [0,1,0] points INTO the cabinet
    n_in = ctx.Rcw @ np.array([0, 1.0, 0])
    p_face = ctx.tcw                       # a point of the plane
    # intersect the optical axis with the plane parallel to the face, `back` m in front
    o, a = Tcam[:3, 3], Tcam[:3, 2]
    s = ((p_face - n_in * back) - o) @ n_in / (a @ n_in)
    ctr = o + a * s + np.array([0, 0, up])
    # board faces the robot: viewer at -z_board -> z_board = n_in (into the cabinet); x_board along robot -y... choose x along cabinet X (lateral) with y down
    zb = n_in
    yb = np.array([0, 0, -1.0])
    xb = np.cross(yb, zb)
    Rb = np.column_stack([xb, yb, zb])
    ctr_b = np.array([cs.WRIST_BOARD.size_m[0] / 2, cs.WRIST_BOARD.size_m[1] / 2, 0.0])
    return cs.T_of(Rb, ctr - Rb @ ctr_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-head', type=int, default=22)
    ap.add_argument('--n-wrist', type=int, default=22)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--back', type=float, default=0.10, help='wrist board plane distance in front of the cabinet face (m)')
    ap.add_argument('--out', default=str(HERE.parent / 'data' / 'vsim_poses.json'))
    a = ap.parse_args()
    ctx = Ctx()
    rng = np.random.default_rng(a.seed)
    head = sample_head(ctx, a.n_head, rng)
    print('head poses', len(head), flush=True)
    Tb = wrist_board_pose(ctx, back=a.back)
    wrist = sample_wrist(ctx, a.n_wrist, rng, Tb)
    print('wrist poses', len(wrist), flush=True)
    json.dump(dict(head=head, wrist=wrist, head_mount=HEAD_MOUNT.tolist(), wrist_board_T_robot=Tb.tolist(), plan=PLAN.name, lift=ctx.lift, sl=ctx.sl, sr=ctx.sr,
                   q_left_home=ctx.q_left_home.tolist(), q_left_cap=ctx.q_left_cap.tolist(), q_right_home=ctx.q_right_home.tolist(), T_L6_CAM_NOM=T_L6_CAM_NOM.tolist()), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
