"""ChArUco calibration toolkit for the vision -> robot chain study (plain numpy / cv2 / scipy, no Isaac, no ROS).  NEW file.

Contents
  * board definitions (HEAD board for the Gemini 336 on the stand, WRIST board for the Gemini 305), texture generation, printable size
  * camera models (true sim intrinsics + Brown-Conrady distortion applied to the pinhole renders, because Isaac renders a pinhole), noise models
  * ChArUco detection, intrinsics calibration, PnP, hand-eye (eye-to-hand and eye-in-hand) closed form + joint corner-reprojection refinement
  * error metrics against ground truth

Conventions: T_a_b = pose of frame b expressed in frame a (4x4, column vectors).  Camera frame = OpenCV optical (z forward, x right, y down).
Board frame = OpenCV ChArUco frame (origin at the top-left chessboard corner, x along the columns, y down the rows, z INTO the paper, i.e. away from the viewer).
Noise models (ASSUMED, no datasheet numbers in the repo):
  corner noise      sigma 0.25 px i.i.d. per detected ChArUco corner (added on top of the real detector error of the rendered image)
  robot pose noise  sigma 0.5 mm per axis, 0.05 deg per axis per recorded pose (igus ReBeL repeatability scale)
  depth noise 336   sigma_z = 0.5 mm + 2.0 mm/m^2 * z^2  (1.8 mm at 0.8 m), 2 % random invalid (0) pixels + invalid at depth edges
  depth noise 305   sigma_z = 0.2 mm + 6.0 mm/m^2 * z^2  (0.44 mm at 0.2 m, 0.74 mm at 0.3 m), 1 % invalid
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

# ------------------------------------------------------------------ small transform helpers


def T_of(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return T_of(R.T, -R.T @ t)


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_err(Ta, Tb):
    """(translation error mm, rotation error deg) of Ta relative to Tb"""
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000.0), rot_err_deg(Ta[:3, :3], Tb[:3, :3])


def rvec_T(rvec, tvec):
    return T_of(cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0], tvec)


def T_rvec(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def noisy_T(T, rng, sig_mm=0.5, sig_deg=0.05):
    dR = Rot.from_rotvec(np.radians(rng.normal(0, sig_deg, 3))).as_matrix()
    return T_of(T[:3, :3] @ dR, T[:3, 3] + rng.normal(0, sig_mm / 1000.0, 3))


# ------------------------------------------------------------------ boards
@dataclass
class BoardSpec:
    name: str
    dict_name: str
    squares: tuple          # (columns, rows)
    square_m: float
    marker_m: float
    margin_m: float         # white paper margin around the chessboard area
    first_id: int = 0

    @property
    def size_m(self):
        return self.squares[0] * self.square_m, self.squares[1] * self.square_m

    @property
    def paper_m(self):
        w, h = self.size_m
        return w + 2 * self.margin_m, h + 2 * self.margin_m

    def board(self):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dict_name))
        nm = (self.squares[0] * self.squares[1]) // 2
        ids = np.arange(self.first_id, self.first_id + nm, dtype=np.int32)
        b = cv2.aruco.CharucoBoard(self.squares, self.square_m, self.marker_m, d, ids)
        return b

    def texture(self, px_per_mm=8):
        w, h = self.paper_m
        W, H = int(round(w * 1000 * px_per_mm)), int(round(h * 1000 * px_per_mm))
        m = int(round(self.margin_m * 1000 * px_per_mm))
        img = self.board().generateImage((W, H), marginSize=m, borderBits=1)
        return img


# HEAD: Gemini 336 on the stand looks at the left flange board from 0.6 .. 1.2 m.  A3-printable: 10 x 7 squares of 40 mm = 400 x 280 mm + 10 mm margin = 420 x 300 (A3 = 420 x 297: use 9 mm margin -> 418 x 298)
HEAD_BOARD = BoardSpec('head_a3', 'DICT_5X5_100', (10, 7), 0.040, 0.030, 0.0085, first_id=0)
# WRIST: Gemini 305 at 15 .. 35 cm.  A4-printable: 9 x 6 squares of 30 mm = 270 x 180 mm + 12 mm margin = 294 x 204 (A4 = 297 x 210)
WRIST_BOARD = BoardSpec('wrist_a4', 'DICT_4X4_50', (9, 6), 0.030, 0.022, 0.012, first_id=0)


# ------------------------------------------------------------------ camera models
@dataclass
class CamModel:
    name: str
    size: tuple             # (W, H)
    K: np.ndarray
    dist: np.ndarray        # k1 k2 p1 p2 k3 (applied to the pinhole render; zeros = pinhole)

    def project(self, P_cam):
        """3D points in the camera frame (n,3) -> distorted pixels"""
        pts, _ = cv2.projectPoints(np.asarray(P_cam, float).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return pts.reshape(-1, 2)


def _K(w, h, fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


# Real Gemini 336 colour camera_info of this repo (scan_results/cleanup_mock_20261110/.../camera_geometry.json): 1920 x 1080, plumb_bob.  The sim renders a pinhole; the principal point offset
# (977, 549 vs 960, 540) is NOT rendered, so the true sim principal point is the image centre; the distortion is applied afterwards (distort_image).
HEAD_CAM = CamModel('gemini336_color', (1920, 1080), _K(1920, 1080, 1037.817, 1037.817, 960.0, 540.0), np.array([0.007052, -0.049205, 0.000261, 0.000092, 0.033208]))
# Gemini 305: no camera_info in the repo; ASSUMED pinhole fx = fy = 640 px at 1280 x 800 (as tests/study_camera_capture.py) + a mild ASSUMED plumb_bob distortion.
WRIST_CAM = CamModel('gemini305_color', (1280, 800), _K(1280, 800, 640.0, 640.0, 640.0, 400.0), np.array([-0.05, 0.02, 0.0002, -0.0001, 0.0]))


def distort_maps(cam: CamModel):
    """cv2.remap maps that turn a rendered PINHOLE image (camera matrix K) into the image a real lens with `dist` would give"""
    W, H = cam.size
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pd = np.stack([u, v], -1).reshape(-1, 1, 2)
    pu = cv2.undistortPoints(pd, cam.K, cam.dist, P=cam.K).reshape(H, W, 2)
    return pu[..., 0].astype(np.float32), pu[..., 1].astype(np.float32)


def distort_image(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def depth_noise(depth, rng, model='336', scale=1.0):
    """add sigma_z(z) noise + invalid pixels (value 0) to a depth image in m"""
    z = depth.astype(np.float32)
    ok = np.isfinite(z) & (z > 0)
    if model == '336':
        inv = 0.02
        sig = 0.0005 + 0.0020 * z * z          # m   (2.0 mm per m^2)
    else:
        sig = 0.0002 + 0.0060 * z * z
        inv = 0.01
    z = z + rng.normal(0, 1, z.shape).astype(np.float32) * sig.astype(np.float32) * scale
    bad = rng.random(z.shape) < inv
    # depth edges (gradient > 8 mm / px) invalid, like a stereo matcher
    gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
    gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1]))
    bad |= (gx > 0.02) | (gy > 0.02)
    z[~ok | bad] = 0.0
    return z


# ------------------------------------------------------------------ detection
def detector(spec: BoardSpec):
    return cv2.aruco.CharucoDetector(spec.board())


def detect(det, gray):
    """returns (corners (n,2) float32, ids (n,))  or (None, None)"""
    c, i, _, _ = det.detectBoard(gray)
    if c is None or len(c) == 0:
        return None, None
    return c.reshape(-1, 2).astype(np.float64), i.reshape(-1).astype(int)


def board_points(spec: BoardSpec, ids):
    P = spec.board().getChessboardCorners()          # (n,3) in the board frame
    return np.asarray(P, float)[np.asarray(ids)]


# ------------------------------------------------------------------ intrinsics
def calibrate_intrinsics(spec, obs, size, flags=0, K0=None):
    """obs: list of (corners, ids).  returns (K, dist, rms, per_view_err list)"""
    obj = [board_points(spec, i).astype(np.float32) for c, i in obs]
    img = [c.astype(np.float32) for c, i in obs]
    rms, K, d, rv, tv = cv2.calibrateCamera(obj, img, size, K0, None, flags=flags)
    errs = []
    for o, p, r, t in zip(obj, img, rv, tv):
        pr, _ = cv2.projectPoints(o, r, t, K, d)
        errs.append(float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - p) ** 2, 1)))))
    return K, d.ravel()[:5], float(rms), errs


def solve_pnp(spec, corners, ids, K, dist):
    """T_cam_board from one detection (IPPE init for a planar target, then LM refinement); None if < 6 corners"""
    if corners is None or len(ids) < 6:
        return None
    obj = board_points(spec, ids)
    ok, rv, tv = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj, corners, K, dist, rv, tv)
    return rvec_T(rv, tv)


# ------------------------------------------------------------------ hand-eye
@dataclass
class View:
    corners: np.ndarray        # (n,2)
    ids: np.ndarray            # (n,)
    T_rl: np.ndarray           # recorded robot pose of the moving link (link6) in the robot frame (with pose noise)
    T_cb: np.ndarray = None    # PnP board pose in the camera (filled by prepare)


def prepare(spec, views, K, dist):
    out = []
    for v in views:
        T = solve_pnp(spec, v.corners, v.ids, K, dist)
        if T is not None:
            out.append(View(v.corners, v.ids, v.T_rl, T))
    return out


def closed_form_handeye(views, mode):
    """Closed form with cv2.calibrateHandEye.  eye-in-hand: X = T_link_cam directly.  eye-to-hand: the standard trick (feed the inverted robot poses): X = T_robot_cam.
    The second unknown is then the mean of the implied constant (board in link / board in robot)."""
    if mode == 'in_hand':
        Rg = [v.T_rl[:3, :3] for v in views]
        tg = [v.T_rl[:3, 3].reshape(3, 1) for v in views]
    else:
        Rg = [inv_T(v.T_rl)[:3, :3] for v in views]
        tg = [inv_T(v.T_rl)[:3, 3].reshape(3, 1) for v in views]
    Rt = [v.T_cb[:3, :3] for v in views]
    tt = [v.T_cb[:3, 3].reshape(3, 1) for v in views]
    best = None
    for m in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_DANIILIDIS):
        R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=m)
        X = T_of(R, t)
        if mode == 'in_hand':
            Z = np.mean([v.T_rl @ X @ v.T_cb for v in views], axis=0)          # B = A X C (board in robot)
        else:
            Z = np.mean([inv_T(v.T_rl) @ X @ v.T_cb for v in views], axis=0)    # inv(A) X C = Y  (board in link)  [X = T_robot_cam]
        # project Z to SO(3) properly
        U, _, Vt = np.linalg.svd(Z[:3, :3])
        Z[:3, :3] = U @ Vt
        Zres = _reproj_cost(views, mode, X, Z)
        if best is None or Zres < best[0]:
            best = (Zres, X, Z, m)
    return best[1], best[2]


def _model_T_cb(mode, X, Z, T_rl):
    if mode == 'in_hand':
        return inv_T(T_rl @ X) @ Z                # cam <- board = inv(A X) B
    return inv_T(X) @ T_rl @ Z                    # cam <- board = inv(X) A Y


def _reproj_cost(views, mode, X, Z, K=None, dist=None, spec=None):
    # cheap pose-space cost for the closed form selection (translation of the board in the camera), metres
    return float(np.mean([np.linalg.norm(_model_T_cb(mode, X, Z, v.T_rl)[:3, 3] - v.T_cb[:3, 3]) for v in views]))


def refine_handeye(spec, views, K, dist, mode, X0, Z0, robust_px=2.0, fix_pose_noise=True):
    """joint refinement of X and Z by minimising the ChArUco corner reprojection error of all views (intrinsics fixed)"""
    objs = [board_points(spec, v.ids) for v in views]
    pix = [v.corners for v in views]

    def pack(X, Z):
        return np.concatenate([*T_rvec(X), *T_rvec(Z)])

    def unpack(p):
        return rvec_T(p[0:3], p[3:6]), rvec_T(p[6:9], p[9:12])

    def res(p):
        X, Z = unpack(p)
        out = []
        for v, o, px in zip(views, objs, pix):
            Tcb = _model_T_cb(mode, X, Z, v.T_rl)
            r, t = T_rvec(Tcb)
            pr, _ = cv2.projectPoints(o, r, t, K, dist)
            out.append((pr.reshape(-1, 2) - px).ravel())
        return np.concatenate(out)
    s = least_squares(res, pack(X0, Z0), loss='huber', f_scale=robust_px, x_scale=1.0, method='trf', max_nfev=200)
    X, Z = unpack(s.x)
    r = res(s.x)
    return X, Z, float(np.sqrt(np.mean(r ** 2) * 2))     # rms of the 2D point error (px)


def refine_handeye_prior(spec, views, K, dist, mode, X0, Z0, sig_px=0.25, sig_mm=0.5, sig_deg=0.05, robust_px=3.0):
    """bundle adjustment: X, Z AND a small correction of every recorded robot pose (prior sigma = robot repeatability), minimising corner reprojection / sig_px + pose correction / sigma.
    Needed because plain refinement treats the robot poses as exact; with noisy poses the closed form can then be better than the plain refinement."""
    n = len(views)
    objs = [board_points(spec, v.ids) for v in views]
    pix = [v.corners for v in views]
    w_t, w_r = 1.0 / (sig_mm / 1000.0), 1.0 / math.radians(sig_deg)

    def unpack(p):
        X, Z = rvec_T(p[0:3], p[3:6]), rvec_T(p[6:9], p[9:12])
        d = p[12:].reshape(n, 6)
        return X, Z, d

    def res(p):
        X, Z, d = unpack(p)
        out = []
        for v, o, px, di in zip(views, objs, pix, d):
            Tr = v.T_rl @ rvec_T(di[3:6], di[0:3])          # correction in the link frame
            Tcb = _model_T_cb(mode, X, Z, Tr)
            r, t = T_rvec(Tcb)
            pr, _ = cv2.projectPoints(o, r, t, K, dist)
            out.append(((pr.reshape(-1, 2) - px) / sig_px).ravel())
            out.append(di[:3] * w_t)
            out.append(di[3:] * w_r)
        return np.concatenate(out)
    p0 = np.concatenate([*T_rvec(X0), *T_rvec(Z0), np.zeros(6 * n)])
    # sparsity: every residual block depends on X, Z (12) and its own 6 pose parameters
    from scipy.sparse import lil_matrix
    sizes = [2 * len(v.ids) + 6 for v in views]
    S = lil_matrix((sum(sizes), 12 + 6 * n), dtype=int)
    r0 = 0
    for i, sz in enumerate(sizes):
        S[r0:r0 + sz, 0:12] = 1
        S[r0:r0 + sz, 12 + 6 * i:12 + 6 * i + 6] = 1
        r0 += sz
    s = least_squares(res, p0, loss='huber', f_scale=robust_px, jac_sparsity=S, method='trf', max_nfev=100, x_scale='jac')
    X, Z, _ = unpack(s.x)
    r = res(s.x)
    n_px = sum(2 * len(v.ids) for v in views)
    return X, Z, float(np.sqrt(np.mean(r ** 2)))



def handeye(spec, views, K, dist, mode):
    """full pipeline: PnP -> closed form -> refinement.  returns dict(X, Z, X_cf, Z_cf, rms_px, n)"""
    pv = prepare(spec, views, K, dist)
    X0, Z0 = closed_form_handeye(pv, mode)
    X1, Z1, rms = refine_handeye(spec, pv, K, dist, mode, X0, Z0)
    X, Z, chi = refine_handeye_prior(spec, pv, K, dist, mode, X0, Z0)
    return dict(X=X, Z=Z, X_cf=X0, Z_cf=Z0, X_ref=X1, Z_ref=Z1, rms_px=rms, chi_rms=chi, n=len(pv))
