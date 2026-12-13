"""Pure logic of a hub MODEL RUN (phase 5, stage 2; MOCK ONLY): gates, segments, holds, envelope, statistics and the platform
independent loop.  Nothing here imports rclpy or zmq at import time (the rollout module's own imports are numpy / cv2 / yaml).

One set of gates: the pure parts of ``tools/groot_inference/groot_ros_rollout.py`` are imported BY PATH as a module (``rollout()``);
``api_problems()`` pins the names and parameter lists this code relies on, so a change there fails loudly (a test calls it).

What is checked is what is sent: a segment is built ONCE (``build_segment``): the live measured pose at t = 0, then the gated policy
points, finite-difference velocities (zero at both ends: every segment ends at rest, like the replay goals).  The very same
``(tt, pos, vel)`` arrays go to the collision / path check and into the goal.

Nothing is ever sent by this module; ``PolicyLoop`` talks to a ``Platform`` (the ROS side lives in policy_job.py).
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import sys
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..util import END_STATUS, status_for_end  # noqa: F401  (pure mapping end_code -> run status, shared with runs.py)

TOOLS = Path(__file__).resolve().parents[3]
ROLLOUT_PATH = TOOLS / "groot_inference" / "groot_ros_rollout.py"
_MOCAP = TOOLS / "mocap_dataset"
if str(_MOCAP) not in sys.path:
    sys.path.insert(0, str(_MOCAP))
import replay_episode as R  # noqa: E402

MOCK_ONLY_TEXT = "model runs are mock-only in this version"

# ----------------------------------------------------------------------------------------------------------- hub limits
HUB_DEFAULTS = {
    "time_limit_s": 60.0,           # default run time limit
    "time_limit_cap_s": 180.0,      # hard cap: a request above it is refused
    "max_dev_deg": 60.0,            # run envelope: max deviation of any joint from the start pose (a request may only lower it)
    "max_segments": 400,            # segment count cap (observe: query count cap)
    "obs_age_max_s": 0.5,           # camera frame and joint state used for a query must be younger than this when the goal is sent
    "inference_max_s": 1.0,         # a reply later than this is not used (hold)
    "path_check_deadline_s": 1.0,   # per-segment collision / path check budget (a timeout is a hold)
    "hold_limit_s": 10.0,           # more than this many seconds of holds in a row ends the run
    "frozen_s": 3.0,                # the same camera frame content for this long while messages keep arriving = frozen
    "query_timeout_s": 3.0,         # server call timeout (the config's own timeout counts when it is smaller)
    "first_query_timeout_s": 30.0,  # the first query of a run may take longer (warm-up), never beyond this
    "max_vel": 0.35,                # per-joint velocity cap of a segment [rad/s] (the replay default; the config's max_joint_vel counts when smaller)
    "max_acc": 0.40,                # peak acceleration cap of a segment [rad/s^2] (replay default)
    "pace_s": 0.2,                  # observe: pause between queries (the config's observe.period_s counts when larger)
}
LIMIT_REQUEST_KEYS = ("time_limit_s", "max_dev_deg", "max_segments")     # what a page may ask for; every other limit is fixed


class PolicyError(Exception):
    """A refusal before anything runs (nothing was sent)."""


class SegmentDropped(Exception):
    """Raised from the send hook: this segment is not sent (nothing was transmitted); the loop makes a new query."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class PathCheckTimeout(Exception):
    pass


class PathCheckRefused(Exception):
    pass


# --------------------------------------------------------------------------------------------- the rollout module (by path)
_ROLLOUT = None
_ROLLOUT_LOCK = threading.Lock()

# name -> expected leading parameter names (functions, classes: their __init__ without self)
ROLLOUT_API = {
    "backend_of": ["cfg"],
    "load_config": ["path", "sets"],
    "validate_turbovla_config": ["cfg", "args"],
    "preprocess_image": ["data", "pp", "video_size", "name"],
    "turbovla_rgb": ["data", "model", "pp"],
    "build_observation": ["videos", "q", "instruction", "model"],
    "process_groot_reply": ["raw", "q_now", "limits", "cfg", "eef_raw", "fresh_gate"],
    "validate_groot_config": ["cfg"],
    "eef_keys": ["model"],
    "eef_gap_cm": ["eef_raw", "chunk", "row"],
    "fit_image": ["bgr", "size", "fit", "name"],
    "build_observation_turbovla": ["images", "q", "step", "arm", "state_dim"],
    "normalize_chunk": ["raw", "chunk_len", "dof"],
    "tv_normalize_chunk": ["raw", "horizon", "dim"],
    "evaluate_gates": ["chunk", "q_now", "limits", "gates", "train_min", "train_max", "horizon"],
    "evaluate_gates_turbovla": ["chunk", "q_now", "limits", "gates", "train_min", "train_max", "arm"],
    "evaluate_target_gates": ["target", "q_now", "limits", "gates", "train_min", "train_max"],
    "trajectory_times": ["q_now", "qs", "dt", "vmax"],
    "tv_arm_channels": ["model"],
    "chunk_summary": ["chunk", "q_now", "arm"],
    "compare_modality": ["info", "cfg"],
    "compare_modality_turbovla": ["reply", "cfg"],
    "parse_modality_reply": ["reply"],
    "ACTTemporalEnsembler": ["horizon", "action_dim", "decay"],
    "Gr00tClient": ["host", "port", "timeout_s", "api_token", "label"],
}
ROLLOUT_METHODS = {("Gr00tClient", "call"): ["endpoint", "data", "timeout_s", "stop_event", "retries"],
                   ("Gr00tClient", "get_action_full"): ["observation", "stop_event", "retries", "timeout_s"],
                   ("Gr00tClient", "close"): [],
                   ("ACTTemporalEnsembler", "step"): ["chunk", "step"]}
ROLLOUT_CLASSES = ("ServerError", "ServerTimeout", "Interrupted")


def rollout():
    """The groot_ros_rollout module, imported by path (no side effects: its main() sits behind ``if __name__ == "__main__"``)."""
    global _ROLLOUT
    with _ROLLOUT_LOCK:
        if _ROLLOUT is None:
            spec = importlib.util.spec_from_file_location("groot_ros_rollout_for_hub", str(ROLLOUT_PATH))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _ROLLOUT = mod
        return _ROLLOUT


def _params(obj) -> list:
    return [p for p in inspect.signature(obj).parameters if p != "self"]


def api_problems(mod=None) -> list:
    """Problems between the names / signatures this module relies on and the rollout module ([] = all good)."""
    mod = mod or rollout()
    out = []
    for name, want in ROLLOUT_API.items():
        obj = getattr(mod, name, None)
        if obj is None:
            out.append(f"{name}: missing")
            continue
        got = _params(obj)
        if got[:len(want)] != want:
            out.append(f"{name}: parameters {got}, expected to start with {want}")
    for (cls, meth), want in ROLLOUT_METHODS.items():
        c = getattr(mod, cls, None)
        m = getattr(c, meth, None) if c is not None else None
        if m is None:
            out.append(f"{cls}.{meth}: missing")
            continue
        got = _params(m)
        if got[:len(want)] != want:
            out.append(f"{cls}.{meth}: parameters {got}, expected to start with {want}")
    for cn in ROLLOUT_CLASSES:
        if not inspect.isclass(getattr(mod, cn, None)):
            out.append(f"{cn}: missing")
    return out


# ------------------------------------------------------------------------------------------------------------------ config
GROOT_REQUIRED = {"model": ["state_key", "action_key", "language_key", "video_size", "chunk_len", "fps"],
                  "gates": ["first_step_max_rad", "max_step_rad", "urdf_inset_rad", "training_margin_rad", "max_chunk_disp_rad",
                            "state_in_training_range", "validate_full_chunk"],
                  "execution": ["horizon", "max_joint_vel", "max_steps", "max_time_s"],
                  "freshness": ["max_image_age_s", "max_joint_age_s", "max_image_header_age_s", "check_image_size"],
                  "server": ["timeout_s", "first_query_timeout_s", "get_action_retries", "api_token"],
                  "training_range": ["min", "max"], "preprocess": ["mode"], "observe": ["period_s", "max_queries"], "ros": ["joints"]}


def load_policy_config(path) -> dict:
    """The rollout config (every key required, as in the rollout client) of either backend; PolicyError when it can not drive a run."""
    mod = rollout()
    try:
        cfg = mod.load_config(str(path))
    except Exception as e:                                       # noqa: BLE001 - unreadable file, invalid YAML, ...
        raise PolicyError(f"rollout config {path}: {type(e).__name__}: {str(e)[:120]}") from None
    if not isinstance(cfg, dict):
        raise PolicyError(f"rollout config {path}: not a mapping")
    backend = mod.backend_of(cfg)
    try:
        if backend == "turbovla":
            mod.validate_turbovla_config(cfg, SimpleNamespace(horizon=None))
        elif backend == "groot":
            for sect, keys in GROOT_REQUIRED.items():
                if not isinstance(cfg.get(sect), dict):
                    raise ValueError(f"groot config: section {sect!r} missing")
                for k in keys:
                    if k not in cfg[sect]:
                        raise ValueError(f"groot config: {sect}.{k} missing")
            for k in ("cameras", "instruction"):
                if k not in cfg:
                    raise ValueError(f"groot config: {k!r} missing")
            if not 1 <= int(cfg["execution"]["horizon"]) <= int(cfg["model"]["chunk_len"]):
                raise ValueError("execution.horizon must be within 1..model.chunk_len")
            if len(cfg["training_range"]["min"]) != 6 or len(cfg["training_range"]["max"]) != 6:
                raise ValueError("6 training_range entries expected")
            mod.validate_groot_config(cfg)              # the optional EEF-variant keys (model.eef, preprocess.fit, gates.joint_upper_rad, ...)
        else:
            raise ValueError(f"policy.backend {backend!r} unknown (groot | turbovla)")
        if not isinstance(cfg.get("cameras"), dict) or not cfg["cameras"]:
            raise ValueError("cameras missing")
        for k, c in cfg["cameras"].items():
            if not (isinstance(c, dict) and isinstance(c.get("topic"), str) and len(c.get("expected_size") or ()) == 2):
                raise ValueError(f"cameras.{k}: topic / expected_size missing")
    except (ValueError, KeyError, TypeError) as e:
        raise PolicyError(f"rollout config {path}: {e}") from None
    return cfg


def config_arm(cfg: dict) -> str | None:
    """arm_left / arm_right from the config (turbovla: model.arm_channels; else the joint names), None when it does not say."""
    m = cfg.get("model") or {}
    ac = m.get("arm_channels")
    if isinstance(ac, (list, tuple)) and len(ac) == 2:
        return "arm_left" if list(ac) == [0, 6] else "arm_right" if list(ac) == [7, 13] else None
    joints = (cfg.get("ros") or {}).get("joints") or []
    if joints and all(isinstance(j, str) for j in joints):
        if all(j.startswith("arm_left_") for j in joints):
            return "arm_left"
        if all(j.startswith("arm_right_") for j in joints):
            return "arm_right"
    return None


def config_variant(cfg: dict) -> str | None:
    """'eef' | 'joint' for a groot config (model.eef present or not), None for TurboVLA."""
    if rollout().backend_of(cfg) != "groot":
        return None
    return "eef" if rollout().eef_keys(cfg["model"]) is not None else "joint"


def uses_fit(cfg: dict) -> bool:
    """A config with preprocess.mode opencv_fit judges the aspect of the camera frames (preprocess.fit); the mock cameras then publish the
    dataset's OWN frame size (what a real camera of that dataset delivers) instead of resizing to the config's expected_size."""
    return rollout().backend_of(cfg) == "groot" and (cfg.get("preprocess") or {}).get("mode") == "opencv_fit"


def effective_limits(cfg: dict, request: dict | None = None, mode: str = "execute") -> dict:
    """The limits that apply to a run: the STRICTER of the rollout config and the hub defaults; a request may only lower them (time limit
    up to the hard cap).  Returns {name: {"value", "source", "text"}}-free flat dict plus ``rows`` (read-only list for the page)."""
    req = dict(request or {})
    unknown = sorted(set(req) - set(LIMIT_REQUEST_KEYS))
    if unknown:
        raise PolicyError(f"limit(s) {unknown} can not be set (only {list(LIMIT_REQUEST_KEYS)})")
    h = HUB_DEFAULTS
    e = cfg.get("execution") or {}
    srv = cfg.get("server") or {}

    def num(v, what, lo, hi):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo < v <= hi:
            raise PolicyError(f"{what} must be a number in ({lo:g}, {hi:g}], got {v!r}")
        return float(v)
    t_cfg = float(e.get("max_time_s", h["time_limit_cap_s"]))
    tl = num(req.get("time_limit_s", h["time_limit_s"]), "time_limit_s", 0.0, h["time_limit_cap_s"])
    time_limit = min(tl, t_cfg, h["time_limit_cap_s"])
    dev = num(req.get("max_dev_deg", h["max_dev_deg"]), "max_dev_deg", 0.0, h["max_dev_deg"])
    segs = req.get("max_segments", h["max_segments"])
    if isinstance(segs, bool) or not isinstance(segs, int) or not 0 < segs <= h["max_segments"]:
        raise PolicyError(f"max_segments must be an integer in 1..{h['max_segments']}")
    cfg_vel = float(e.get("max_joint_vel", h["max_vel"]))
    lim = {"time_limit_s": time_limit, "max_dev_deg": dev, "max_segments": segs,
           "obs_age_max_s": min(h["obs_age_max_s"], float((cfg.get("freshness") or {}).get("max_image_age_s", h["obs_age_max_s"]))),
           "joint_age_max_s": float((cfg.get("freshness") or {}).get("max_joint_age_s", 0.2)),
           "inference_max_s": h["inference_max_s"], "path_check_deadline_s": h["path_check_deadline_s"],
           "hold_limit_s": h["hold_limit_s"], "frozen_s": h["frozen_s"],
           "query_timeout_s": min(h["query_timeout_s"], float(srv.get("timeout_s", h["query_timeout_s"]))),
           "first_query_timeout_s": min(h["first_query_timeout_s"], float(srv.get("first_query_timeout_s", h["first_query_timeout_s"]))),
           "max_vel": min(h["max_vel"], cfg_vel), "max_acc": h["max_acc"],
           "pace_s": max(h["pace_s"], float((cfg.get("observe") or {}).get("period_s", 0.0))),
           "retries": int(srv.get("get_action_retries", 0))}
    lim["rows"] = limit_rows(cfg, lim, mode)
    return lim


def limit_rows(cfg: dict, lim: dict, mode: str) -> list:
    g = cfg.get("gates") or {}
    rows = [("time limit", f"{lim['time_limit_s']:g} s (hard cap {HUB_DEFAULTS['time_limit_cap_s']:g} s)"),
            ("envelope", f"no joint further than {lim['max_dev_deg']:g} deg from the start pose"),
            ("segment cap", f"{lim['max_segments']} {'segments' if mode == 'execute' else 'queries'}"),
            ("observation age", f"camera frame and joint state younger than {lim['obs_age_max_s']:g} s when a goal is sent"),
            ("inference", f"a reply later than {lim['inference_max_s']:g} s is not used (hold)"),
            ("collision / path check", f"{lim['path_check_deadline_s']:g} s per segment (a timeout is a hold)"),
            ("holds", f"more than {lim['hold_limit_s']:g} s of holds in a row ends the run"),
            ("segment speed", f"<= {lim['max_vel']:g} rad/s per joint, <= {lim['max_acc']:g} rad/s^2 (timing is stretched, never compressed)")]
    for k in ("first_step_max_rad", "row_step_max_rad", "max_target_step_rad", "max_step_rad", "max_chunk_disp_rad", "max_segment_disp_rad",
              "urdf_inset_rad", "training_margin_rad"):
        if k in g:
            rows.append((f"gate {k}", f"{g[k]:g}"))
    caps = g.get("joint_upper_rad")
    if isinstance(caps, (list, tuple)) and any(c is not None for c in caps):
        rows.append(("gate joint_upper_rad", ", ".join(f"j{i + 1} <= {c:g}" for i, c in enumerate(caps) if c is not None)))
    if g.get("training_clamp"):
        rows.append(("gate training_clamp", f"targets up to {g.get('training_margin_rad', 0):g} rad beyond the training range are clamped onto it, beyond that refused"))
    if "max_eef_gap_cm" in g:
        rows.append(("gate max_eef_gap_cm", "record only (null)" if g["max_eef_gap_cm"] is None else f"{g['max_eef_gap_cm']:g} cm"))
    if isinstance(cfg.get("model"), dict) and isinstance(cfg["model"].get("eef"), dict):
        rows.append(("EEF model", f"state also carries {cfg['model']['eef'].get('state_key')} (FK of the measured joints); the {cfg['model']['eef'].get('action_key')} output is a cross-check, never executed"))
    if (cfg.get("preprocess") or {}).get("mode") == "opencv_fit":
        vs, fit = cfg["model"]["video_size"], cfg["preprocess"].get("fit")
        what = {"stretch": "the whole picture is squashed to the model size, as in the training recordings", "crop": "the picture is centre-cropped to the model's aspect ratio, then resized",
                "refuse": "a camera whose aspect ratio differs is refused before anything moves"}.get(fit, "")
        rows.append(("camera fit", f"{fit} (for a camera whose aspect differs from {vs[0]}x{vs[1]} by more than 1 %: {what})"))
    return [{"name": a, "value": b} for a, b in rows]


# ----------------------------------------------------------------------------------------------------------------- segments
def finite_diff_velocities(tt, pos) -> np.ndarray:
    """Central differences on the (irregular) time grid; zero at the first and the last point (the arm starts and ends at rest)."""
    tt, pos = np.asarray(tt, float), np.asarray(pos, float)
    v = np.zeros_like(pos)
    for i in range(1, len(tt) - 1):
        v[i] = (pos[i + 1] - pos[i - 1]) / (tt[i + 1] - tt[i - 1])
    return v


def peak_vel_acc(tt, pos, vel) -> tuple[float, float]:
    """(peak |velocity|, peak |acceleration|) of the cubic Hermite spline the controller follows (dense sample + exact knot accelerations)."""
    tt, pos, vel = np.asarray(tt, float), np.asarray(pos, float), np.asarray(vel, float)
    grid = np.linspace(0.0, float(tt[-1]), max(2, int(float(tt[-1]) * 200)))
    pv = float(np.abs(R.hermite_eval(tt, pos, vel, grid, deriv=1)).max())
    pa = float(np.abs(R.knot_accelerations(tt, pos, vel)).max())
    return pv, pa


def build_segment(q_live, points, dt: float, vmax: float, amax: float) -> dict:
    """The segment that is checked AND sent: ``tt`` (K+1,), ``pos`` (K+1, 6), ``vel`` (K+1, 6).  Row 0 is the live measured pose at
    t = 0; the policy points follow, timed 1/rate per step and stretched so that no step exceeds ``vmax``; velocities by finite
    differences; the whole timing is stretched (never compressed) until the spline's peak velocity <= vmax and peak acceleration <= amax."""
    q_live = np.asarray(q_live, float)
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 6 or len(points) < 1:
        raise PolicyError(f"segment points have shape {points.shape}, expected (n, 6)")
    if not (np.isfinite(q_live).all() and np.isfinite(points).all()):
        raise PolicyError("non-finite value in a segment")
    times = rollout().trajectory_times(q_live, points, dt, vmax)
    tt = np.r_[0.0, times]
    pos = np.vstack([q_live, points])
    nominal = float(tt[-1])
    scale = 1.0
    for _ in range(6):
        vel = finite_diff_velocities(tt, pos)
        pv, pa = peak_vel_acc(tt, pos, vel)
        need = max(pv / vmax if vmax > 0 else 1.0, math.sqrt(pa / amax) if amax > 0 else 1.0, 1.0)
        if need <= 1.0 + 1e-9:
            break
        f = need * 1.001
        tt, scale = tt * f, scale * f
    else:
        raise PolicyError("a segment could not be fitted into the speed / acceleration limits")
    return {"tt": tt, "pos": pos, "vel": vel, "peak_vel": pv, "peak_acc": pa, "n_points": int(len(points)),
            "duration_s": float(tt[-1]), "nominal_s": nominal, "stretch": float(tt[-1] / max(1e-9, len(points) * dt))}


def segments_identical(a, b) -> bool:
    """True when two (tt, pos, vel) triples are exactly the same arrays (what was checked == what is sent)."""
    return len(a) == len(b) == 3 and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


# ----------------------------------------------------------------------------------------------------------------- envelope
class Envelope:
    def __init__(self, start_q, limit_deg: float):
        self.start = np.asarray(start_q, float)
        self.limit_deg = float(limit_deg)
        self.max_dev_deg = 0.0

    def deviation_deg(self, q) -> float:
        q = np.atleast_2d(np.asarray(q, float))
        return float(np.degrees(np.abs(q - self.start).max()))

    def check(self, q) -> tuple[bool, float]:
        d = self.deviation_deg(q)
        if math.isfinite(d):
            self.max_dev_deg = max(self.max_dev_deg, d)
        return d <= self.limit_deg, d

    def record(self) -> dict:
        return {"max_dev_from_start_deg": round(self.max_dev_deg, 3), "limit_deg": self.limit_deg,
                "reference": "the live pose when the run started"}


def needs_approach(execute: bool, diff_rad: float, tol_rad: float) -> bool:
    """The approach (a goal that moves the arm to the episode's first pose) exists ONLY in execute mode.  Observe never moves the arm at any
    step: no approach is offered, confirmed or sent, however far the live pose is from the episode's start."""
    return bool(execute) and float(diff_rad) > float(tol_rad)


# -------------------------------------------------------------------------------------------------------------------- holds
class Holds:
    """Holds with their reasons.  ``add`` merges consecutive entries of the same reason; ``ok()`` (a cycle that made progress) closes the
    group and restarts the 'in a row' sum; ``in_row_s`` > limit ends the run."""

    def __init__(self, limit_s: float):
        self.limit_s = float(limit_s)
        self.entries: list[dict] = []
        self.in_row_s = 0.0
        self._open = False

    def add(self, reason: str, seconds: float) -> None:
        seconds = max(0.0, float(seconds))
        if self._open and self.entries and self.entries[-1]["reason"] == reason:
            self.entries[-1]["seconds"] += seconds
            self.entries[-1]["count"] += 1
        else:
            self.entries.append({"reason": reason, "seconds": seconds, "count": 1})
        self._open = True
        self.in_row_s += seconds

    def ok(self) -> None:
        self._open = False
        self.in_row_s = 0.0

    @property
    def over(self) -> bool:
        return self.in_row_s > self.limit_s

    def record(self) -> list:
        return [{"reason": e["reason"], "seconds": round(e["seconds"], 3), "count": e["count"]} for e in self.entries]


def summarize_ms(vals) -> dict:
    v = [float(x) for x in vals if isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return {"median": None, "p95": None, "max": None}
    a = np.asarray(v)
    return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


# ----------------------------------------------------------------------------------------------------- policy / chunk gates
class ChunkPolicy:
    """Turns a server reply into gated points, per backend, with the rollout client's own functions and config (nothing loosened).

    turbovla  ensemble.mode act: the ACT-ensembled 6-joint target of the controlled arm (one point per segment);
              ensemble.mode chunk: the first ``chunk_exec_steps`` raw rows (the controlled arm's 6 channels of the 14).
    groot     the first ``execution.horizon`` rows of the (chunk_len, 6) chunk.
    """

    def __init__(self, cfg: dict, limits):
        self.R = rollout()
        self.cfg = cfg
        self.limits = np.asarray(limits, float)
        self.backend = self.R.backend_of(cfg)
        self.gates_cfg = cfg["gates"]
        self.tmin, self.tmax = cfg["training_range"]["min"], cfg["training_range"]["max"]
        m = cfg["model"]
        if self.backend == "turbovla":
            self.arm = self.R.tv_arm_channels(m)
            self.mode = (cfg.get("ensemble") or {}).get("mode", "act")
            if self.mode not in ("act", "chunk"):
                raise PolicyError(f"ensemble.mode {self.mode!r} unknown (act | chunk)")
            self.n_exec = int((cfg.get("ensemble") or {}).get("chunk_exec_steps", 10))
            if self.mode == "chunk" and not 1 <= self.n_exec <= int(m["chunk_len"]):
                raise PolicyError(f"ensemble.chunk_exec_steps {self.n_exec} not in 1..{m['chunk_len']}")
            self.dt = 1.0 / float(m["control_rate_hz"])
            self.ens = None
            self.reset()
        else:
            self.arm, self.mode, self.dt = None, "chunk", 1.0 / float(m["fps"])
            self.n_exec = int(cfg["execution"]["horizon"])
            self.ens = None
        self.eef = self.backend == "groot" and self.R.eef_keys(cfg["model"]) is not None       # an EEF model: every query line carries eef_gap_cm

    def reset(self) -> None:
        if self.backend == "turbovla" and self.mode == "act":
            self.ens = self.R.ACTTemporalEnsembler(self.cfg["ensemble"]["horizon"], self.cfg["model"]["action_dim"], self.cfg["ensemble"]["decay"])

    @property
    def next_step(self) -> int:
        return self.ens.next_step if self.ens is not None else 0

    def preprocess(self, data, slot: str = "image"):
        c = self.cfg
        if self.backend == "turbovla":
            return self.R.turbovla_rgb(data, c["model"], c["preprocess"])
        return self.R.preprocess_image(data, c["preprocess"], c["model"]["video_size"], slot)

    def observation(self, videos: dict, q, instruction: str, step: int):
        c = self.cfg
        if self.backend == "turbovla":
            return self.R.build_observation_turbovla(videos, q, step, self.arm, c["model"]["state_dim"])
        return self.R.build_observation(videos, q, instruction, c["model"])

    def evaluate(self, action, info, q_now, step: int) -> dict:
        """-> {"gates": [...], "ok": bool, "points": (n, 6) | None, "summary": dict | None, "target": (6,) | None}"""
        info = info if isinstance(info, dict) else {}
        out = {"gates": [], "ok": False, "points": None, "summary": None, "target": None, "eef_gap_cm": None, "notes": {}}
        gates = out["gates"]
        q_now = np.asarray(q_now, float)
        c, Rm = self.cfg, self.R
        key = "actions" if self.backend == "turbovla" else c["model"]["action_key"]
        raw = action.get(key) if isinstance(action, dict) else None
        if raw is None:
            gates.append({"name": "shape", "ok": False,
                          "detail": f"reply has no {key!r} (reply: {list(action) if isinstance(action, dict) else type(action).__name__})"})
            return out
        if self.backend == "turbovla":
            if "step" in info and info["step"] != step:                       # a stale / mismatched answer never enters the ensembler
                gates.append({"name": "reply_step", "ok": False, "detail": f"reply is for step {info['step']!r}, requested step {step}"})
                return out
            m = c["model"]
            chunk, prob = Rm.tv_normalize_chunk(raw, m["chunk_len"], m["action_dim"])
            gates.append({"name": "shape", "ok": prob is None, "detail": f"{chunk.shape}" if prob is None else prob})
            gates += Rm.evaluate_gates_turbovla(chunk, q_now, self.limits, self.gates_cfg, self.tmin, self.tmax, self.arm)
            if chunk is not None and np.isfinite(chunk).all():
                out["summary"] = Rm.chunk_summary(chunk, q_now, self.arm)
            if not all(g["ok"] for g in gates):
                return out
            if self.mode == "act":
                if step != self.ens.next_step:
                    gates.append({"name": "reply_step", "ok": False, "detail": f"ensembler expects step {self.ens.next_step}, reply is for {step}"})
                    return out
                full = self.ens.step(chunk, step=step)
                target = full[self.arm].copy()
                gates += Rm.evaluate_target_gates(target, q_now, self.limits, self.gates_cfg, self.tmin, self.tmax)
                out["target"] = target
                pts = target[None]
            else:
                pts = chunk[:self.n_exec][:, self.arm].copy()
                disp = float(np.abs(pts - q_now).max())
                cap = float(self.gates_cfg.get("max_segment_disp_rad", 0.3))
                gates.append({"name": "segment_displacement", "ok": bool(disp <= cap),
                              "detail": f"max |segment - state| over {len(pts)} steps = {disp:.4f} rad, limit {cap}"})
            out["points"] = pts
        else:
            ek = Rm.eef_keys(c["model"])
            # shape, clamps, gates and the EEF gap: the rollout client's own function (the terminal tool calls the same one); only the
            # joint targets (single_arm) can ever become a segment: the EEF output is judged, never executed
            pr = Rm.process_groot_reply(raw, q_now, self.limits, c, eef_raw=action.get(ek[1]) if ek and isinstance(action, dict) else None)
            chunk = pr["chunk"]
            gates += pr["gates"]
            out["notes"], out["eef_gap_cm"] = pr["notes"], pr["eef_gap_cm"]
            out["summary"] = {"shape": list(np.asarray(raw).shape)} if chunk is None else {
                "shape": list(chunk.shape), "row0_minus_state_max": float(np.abs(chunk[0] - q_now).max())}
            if all(g["ok"] for g in gates) and chunk is not None:
                out["points"] = chunk[:self.n_exec].copy()
        out["ok"] = all(g["ok"] for g in gates) and out["points"] is not None
        return out


# --------------------------------------------------------------------------------------------------------------- inference
class Stopped(Exception):
    """A stop arrived while a server call was in flight (nothing is sent after it)."""


def run_inference(client, obs, stop_event: threading.Event, spin, timeout_s: float, retries: int = 0, clock=time.monotonic):
    """One ``get_action_full`` in a worker thread; the caller keeps spinning (``spin(0.02)``) so ROS stays alive.  Returns
    ``(action, info, seconds)``.  Raises the client's error (ServerError / ServerTimeout) or ``Stopped`` when ``stop_event`` was set; any
    exception out of ``spin`` (KeyboardInterrupt of a signal) sets the stop event, waits for the worker (the client polls it every 50 ms) and is
    re-raised.  The call is interruptible by the stop event and has its own timeout."""
    box = {}

    def work():
        try:
            box["res"] = client.get_action_full(obs, stop_event, retries=retries, timeout_s=timeout_s)
        except BaseException as e:                                  # noqa: BLE001
            box["err"] = e
    th = threading.Thread(target=work, name="policy-call", daemon=True)
    t0 = clock()
    th.start()
    try:
        while th.is_alive():
            spin(0.02)
            if stop_event.is_set():
                break
    except BaseException:
        stop_event.set()
        th.join(2.0)
        raise
    th.join(2.0 if stop_event.is_set() else 0.0)
    if stop_event.is_set() and "res" not in box:
        raise Stopped("stopped while the policy server call was in flight")
    if "err" in box:
        if type(box["err"]).__name__ == "Interrupted":
            raise Stopped("stopped while the policy server call was in flight")
        raise box["err"]
    if "res" not in box:
        raise Stopped("the policy server call did not return")
    action, info = box["res"]
    return action, info, clock() - t0


# ------------------------------------------------------------------------------------------------------------ the loop
class Platform:
    """What the loop needs from its surroundings (policy_job.RosPlatform implements it; tests use a fake).

    now() -> float                    monotonic seconds
    spin(dt)                          let ROS callbacks run (may raise KeyboardInterrupt = a latched stop)
    check_stop()                      raise KeyboardInterrupt when a stop is latched
    q() -> (ndarray(6) | None, age_s | None)
    cameras() -> {slot: None | {"data": uint8 ndarray (jpeg bytes), "age": s, "n": message count}}
    path_check(tt, pos, vel, deadline_s) -> dict | None   None = no check configured; PathCheckTimeout / PathCheckRefused otherwise
    send_segment(label, tt, pos, vel, pre_send_check) -> dict   execute only; raises SegmentDropped (nothing sent) or R.Abort
    emit(event, **kw)                 protocol line to the manager
    """


class RunEnd(Exception):
    def __init__(self, code: int, end_code: str, reason: str):
        super().__init__(reason)
        self.code, self.end_code, self.reason = code, end_code, reason


class PolicyLoop:
    """The run: query -> gates -> segment -> checks -> (execute: send | observe: record what would have been sent).  Both modes run the
    same code path up to the send; observe never calls ``send_segment``."""

    FIRST_STAGE = "start"

    def __init__(self, platform, client, policy: ChunkPolicy, cfg: dict, limits: dict, mode: str, instruction: str,
                 start_q, stop_event: threading.Event, qlog, start_pose_hint=None):
        self.p, self.client, self.policy, self.cfg, self.lim, self.mode = platform, client, policy, cfg, limits, mode
        self.instruction = instruction
        self.stop_event = stop_event
        self.qlog = qlog                                   # callable(dict): one queries.jsonl line
        self.env = Envelope(start_q, limits["max_dev_deg"])
        self.holds = Holds(limits["hold_limit_s"])
        self.counts = {"queries": 0, "segments_sent": 0, "segments_dropped": 0, "holds": 0}
        self.first_refusal_gate = None
        self.latency_ms: list = []
        self.server_ms: list = []
        self.eef_gaps: list = []                           # EEF models: the eef gap (cm) of every query that has one
        self.path_ms: list = []
        self.tracking: list = []                           # per sent segment: {"max_err_deg", "rms_n", "rms_sum", "residual_deg", "peak_vel"}
        self.seg_times: list = []
        self.t0 = None
        self.crc: dict = {}                                # slot -> (crc, since, n at since)
        self.last_inference_ms = None
        self.last_hold = None
        self.step_count = 0
        self.frame_seen = None                             # state-synced mock cameras: the newest episode frame index any camera message carried

    # ---- helpers
    def elapsed(self) -> float:
        return self.p.now() - self.t0

    def _progress(self, **kw):
        self.p.emit("policy_progress", mode=self.mode, elapsed_s=round(self.elapsed(), 2), time_limit_s=self.lim["time_limit_s"],
                    queries=self.counts["queries"], segments_sent=self.counts["segments_sent"], segments_dropped=self.counts["segments_dropped"],
                    holds=self.counts["holds"], hold_s=round(self.holds.in_row_s, 2), inference_ms=self.last_inference_ms,
                    hold_reason=self.last_hold, **kw)

    def _hold(self, reason: str, seconds: float, qrec: dict | None = None):
        """Wait ``seconds`` (spinning) because of ``reason``; recorded.  Ends the run when the holds in a row exceed the limit."""
        t_end = self.p.now() + seconds
        while self.p.now() < t_end:
            self.p.check_stop()
            self.p.spin(0.02)
        self._note_hold(reason, seconds)

    def _note_hold(self, reason: str, seconds: float):
        new = not (self.holds._open and self.holds.entries and self.holds.entries[-1]["reason"] == reason)
        self.holds.add(reason, seconds)
        if new:
            self.counts["holds"] += 1
        self.last_hold = reason
        self.qlog({"type": "hold", "t_s": round(self.elapsed(), 3), "reason": reason, "seconds": round(seconds, 3)})
        if self.holds.over:
            raise RunEnd(0, "hold_limit", f"ended: hold limit ({self.holds.in_row_s:.1f} s of holds in a row, last reason: {reason})")

    def _frozen(self, slot: str, cam: dict) -> bool:
        """A camera is frozen when it keeps delivering messages but nothing new arrives for ``frozen_s``.  Real cameras: the same image content
        (crc).  The mock camera player (state-synced playback) shows the SAME frame on purpose while the arm has not reached the next frame's
        pose, so for it the image content proves nothing: it sends a heartbeat (a fresh stamp in every message, ``cam["hb"]``) and the rule
        looks at that instead (same stamp in new messages = a stuck stream; a missing stream is caught by the age rule)."""
        hb = cam.get("hb")
        crc = hb if hb is not None else zlib.crc32(np.asarray(cam["data"], dtype=np.uint8).tobytes())
        prev = self.crc.get(slot)
        now = self.p.now()
        if prev is None or prev[0] != crc:
            self.crc[slot] = (crc, now, cam["n"])
            return False
        return now - prev[1] >= self.lim["frozen_s"] and cam["n"] - prev[2] >= 3

    def _inputs(self):
        """-> (q, q_age, cams, hold reason | None).  A hold reason means: nothing is queried / sent now."""
        q, qa = self.p.q()
        if q is None or qa is None or not np.isfinite(q).all():
            return q, qa, None, "joint state missing"
        if qa > self.lim["joint_age_max_s"]:
            return q, qa, None, f"joint state stale ({qa:.2f} s)"
        cams = self.p.cameras()
        for cam in cams.values():
            if cam is not None and cam.get("frame") is not None:
                self.frame_seen = cam["frame"] if self.frame_seen is None else max(self.frame_seen, cam["frame"])
        for slot, cam in cams.items():
            if cam is None:
                return q, qa, cams, f"camera {slot} never received"
            if cam["age"] > self.lim["obs_age_max_s"]:
                return q, qa, cams, f"camera {slot} stale ({cam['age']:.2f} s)"
        for slot, cam in cams.items():
            if self._frozen(slot, cam):
                return q, qa, cams, f"camera {slot} frozen (same frame for {self.lim['frozen_s']:g} s)"
        return q, qa, cams, None

    # ---- the run
    def run(self) -> tuple[int, str, str]:
        """-> (exit code, end_code, reason).  Code 0 = the run ended by its own rules (time / segment cap / hold limit / envelope / gate refusal
        are reported through end_code); a nonzero code is a failed or stopped goal (see replay_job.Job.map_result)."""
        for _ in range(15):                                # a long confirmation wait does not spin ROS: take in the newest joint state / frames first
            self.p.check_stop()
            self.p.spin(0.02)
        self.t0 = self.p.now()
        self.policy.reset()
        idx = 0
        try:
            while True:
                self.p.check_stop()
                if self.elapsed() > self.lim["time_limit_s"]:
                    raise RunEnd(0, "time_limit", f"ended: time limit {self.lim['time_limit_s']:g} s")
                cap = self.counts["segments_sent"] if self.mode == "execute" else self.counts["queries"]
                if cap >= self.lim["max_segments"]:
                    raise RunEnd(0, "segment_cap", f"ended: {'segment' if self.mode == 'execute' else 'query'} cap {self.lim['max_segments']}")
                idx += 1
                self._cycle(idx)
        except RunEnd as e:
            return e.code, e.end_code, e.reason
        except Stopped:
            raise KeyboardInterrupt from None

    def _cycle(self, idx: int):
        lim, p = self.lim, self.p
        t_cycle = p.now()
        q, qa, cams, why = self._inputs()
        if why:
            self._progress(step=idx)
            self._hold(why, 0.1)
            return
        rec = {"type": "query", "idx": idx, "t_s": round(self.elapsed(), 3), "mode": self.mode, "state": q, "joint_age_s": round(qa, 3),
               "image_age_s": {k: round(c["age"], 3) for k, c in cams.items()}, "verdict": None, "sent": False}
        if self.policy.eef:
            rec["eef_gap_cm"] = None                          # filled when the reply was judged (None = no gap could be computed for this query)
        frames = {k: c["frame"] for k, c in cams.items() if c.get("frame") is not None}
        if frames:                                         # state-synced mock cameras: the episode frame each camera showed at this query
            rec["frame_index"] = next(iter(frames.values()))
            if len(set(frames.values())) > 1:
                rec["frame_index_by_slot"] = frames
        # preprocess (exactly the rollout's functions); the frames used are the ones copied here
        try:
            videos = {}
            for slot, cam in cams.items():
                video, (w, h) = self.policy.preprocess(cam["data"], slot)
                exp = self.cfg["cameras"][slot]["expected_size"]
                if self.cfg["freshness"]["check_image_size"] and [w, h] != list(exp):
                    raise ValueError(f"image {slot} is {w}x{h}, training used {exp[0]}x{exp[1]}")
                videos[slot] = video
        except Exception as e:                                      # noqa: BLE001
            rec.update(verdict="input_error", problems=[str(e)])
            self.counts["queries"] += 1
            self.qlog(rec)
            self._hold(f"input error: {str(e)[:120]}", 0.2)
            return
        step = self.policy.next_step
        obs = self.policy.observation(videos, q, self.instruction, step)
        t_obs = p.now()
        first = self.counts["queries"] == 0
        timeout = lim["first_query_timeout_s"] if first else lim["query_timeout_s"]
        self._progress(step=idx, stage="inference")
        try:
            action, info, secs = run_inference(self.client, obs, self.stop_event, p.spin, timeout, lim["retries"], clock=p.now)
        except Stopped:
            raise
        except Exception as e:                                      # noqa: BLE001 - ServerError / ServerTimeout / anything the client raises
            rec.update(verdict="server_error", problems=[f"{type(e).__name__}: {str(e)[:200]}"])
            self.counts["queries"] += 1
            self.qlog(rec)
            self._note_hold(f"server: {type(e).__name__}", max(0.1, p.now() - t_obs))
            return
        self.counts["queries"] += 1
        ms = round(secs * 1000.0, 1)
        rec["latency_ms"] = ms
        self.last_inference_ms = ms
        self.latency_ms.append(ms)
        info = info if isinstance(info, dict) else {}
        if isinstance(info.get("inference_ms"), (int, float)):
            rec["server_ms"] = float(info["inference_ms"])
            self.server_ms.append(float(info["inference_ms"]))
        if secs > lim["inference_max_s"] and not first:
            rec.update(verdict="hold", problems=[f"inference took {secs:.2f} s (> {lim['inference_max_s']:g} s): reply not used"])
            self.qlog(rec)
            self._note_hold("inference slow", secs)
            return
        # the state for the gates is read AFTER the reply (the arm may have moved while waiting)
        q2, qa2 = p.q()
        if q2 is None or qa2 is None or qa2 > lim["joint_age_max_s"] or not np.isfinite(q2).all():
            rec.update(verdict="hold", problems=["joint state stale after the reply"])
            self.qlog(rec)
            self._note_hold("joint state stale", 0.1)
            return
        res = self.policy.evaluate(action, info, q2, step)
        rec["gates"] = res["gates"]
        rec["state_at_send"] = q2
        for k_, v_ in (res.get("notes") or {}).items():
            rec[k_] = v_
        if res.get("eef_gap_cm") is not None:                # EEF models: |predicted EEF position - FK of the predicted joints| in cm
            rec["eef_gap_cm"] = round(float(res["eef_gap_cm"]), 3)
            self.eef_gaps.append(float(res["eef_gap_cm"]))
        if res["summary"] is not None:
            rec["chunk_summary"] = res["summary"]
        if res["target"] is not None:
            rec["target"] = res["target"]
        if not res["ok"]:
            bad = [g for g in res["gates"] if not g["ok"]]
            rec.update(verdict="refuse", problems=[f"{g['name']}: {g['detail']}" for g in bad])
            self.counts["segments_dropped"] += 1
            if self.first_refusal_gate is None and bad:
                self.first_refusal_gate = bad[0]["name"]
            self.qlog(rec)
            if self.mode == "execute":
                raise RunEnd(0, "gate_refused", "ended: refused by gate " + "; ".join(f"{g['name']} ({g['detail']})" for g in bad)[:300])
            self._observe_pause(t_cycle)
            return
        # the segment: built once; these arrays are what the path check sees and what is sent
        try:
            seg = build_segment(q2, res["points"], self.policy.dt, lim["max_vel"], lim["max_acc"])
        except PolicyError as e:
            rec.update(verdict="refuse", problems=[f"segment: {e}"])
            self.counts["segments_dropped"] += 1
            if self.first_refusal_gate is None:
                self.first_refusal_gate = "segment"
            self.qlog(rec)
            if self.mode == "execute":
                raise RunEnd(0, "gate_refused", f"ended: segment refused ({e})")
            self._observe_pause(t_cycle)
            return
        ok, dev = self.env.check(seg["pos"])
        rec["segment"] = {"n_points": seg["n_points"], "duration_s": round(seg["duration_s"], 3), "stretch": round(seg["stretch"], 2),
                          "peak_vel": round(seg["peak_vel"], 4), "peak_acc": round(seg["peak_acc"], 4), "max_dev_from_start_deg": round(dev, 2)}
        if not ok:
            rec.update(verdict="refuse", problems=[f"envelope: {dev:.1f} deg from the start pose (limit {lim['max_dev_deg']:g} deg)"])
            self.counts["segments_dropped"] += 1
            self.first_refusal_gate = self.first_refusal_gate or "envelope"
            self.qlog(rec)
            raise RunEnd(0, "envelope", f"ended: envelope ({dev:.1f} deg from the start pose, limit {lim['max_dev_deg']:g} deg)")
        triple = (seg["tt"], seg["pos"], seg["vel"])
        # collision / path check of exactly this triple, 1 s budget
        tpc = p.now()
        try:
            pc = p.path_check(*triple, lim["path_check_deadline_s"])
        except PathCheckTimeout as e:
            rec.update(verdict="hold", problems=[f"path check: {e}"])
            self.qlog(rec)
            self._note_hold("path check timeout", p.now() - tpc)
            return
        except PathCheckRefused as e:
            rec.update(verdict="refuse", problems=[f"path check: {e}"])
            self.counts["segments_dropped"] += 1
            self.first_refusal_gate = self.first_refusal_gate or "path_check"
            self.qlog(rec)
            raise RunEnd(0, "path_check_refused", f"ended: path check refused the segment ({str(e)[:200]})")
        if pc is not None:
            pms = round((p.now() - tpc) * 1000.0, 1)
            self.path_ms.append(pms)
            rec["path_check"] = {"ok": True, "ms": pms, "states": pc.get("checked_states")}
        else:
            rec["path_check"] = {"ok": None, "note": "no collision check is configured for this target"}
        if self.mode == "observe":
            rec.update(verdict="pass", sent=False, would_send={"n_points": seg["n_points"], "duration_s": round(seg["duration_s"], 3),
                                                                 "end_pose": seg["pos"][-1], "peak_vel": round(seg["peak_vel"], 4)})
            self.qlog(rec)
            self.holds.ok()
            self._progress(step=idx)
            self._observe_pause(t_cycle)
            return
        # execute: the observation of this query (camera frames AND the joint state) must be younger than obs_age_max_s when the goal is
        # sent; checked from run_goal's pre-send hook, i.e. after the standstill wait, directly before the send
        recv = {k: p.now() - c["age"] for k, c in cams.items()}
        recv["joint_state"] = p.now() - qa

        def pre_send_check():
            now = p.now()
            old = {k: now - t for k, t in recv.items() if now - t > lim["obs_age_max_s"]}
            if old:
                k = max(old, key=old.get)
                raise SegmentDropped(f"the observation of the query is too old at the send: {k} {old[k]:.2f} s (limit {lim['obs_age_max_s']:g} s)")

        label = f"seg_{self.counts['segments_sent'] + 1:04d}"
        rec["label"] = label
        try:
            out = p.send_segment(label, seg["tt"], seg["pos"], seg["vel"], pre_send_check)
        except SegmentDropped as e:
            rec.update(verdict="dropped", problems=[e.reason])
            self.counts["segments_dropped"] += 1
            self.qlog(rec)
            self._note_hold("observation too old", 0.0)
            return
        rec.update(verdict="pass", sent=True)
        self.counts["segments_sent"] += 1
        self.holds.ok()
        tr = out.get("tracking") or {}
        self.tracking.append(tr)
        self.seg_times.append(round(p.now() - t_cycle, 3))
        rec["exec"] = {k: out.get(k) for k in ("status", "code", "executed_s", "worst_err_deg", "reason")}
        rec["tracking"] = tr
        rec["cycle_s"] = self.seg_times[-1]
        self.qlog(rec)
        self._progress(step=idx, track_err_deg=tr.get("max_err_deg"))
        if out.get("code"):
            raise RunEnd(out["code"], "goal_ended", out.get("reason") or f"goal ended with exit code {out['code']}")
        cur = p.q()[0]
        if cur is not None:
            ok, dev = self.env.check(cur)
            if not ok:
                raise RunEnd(0, "envelope", f"ended: envelope ({dev:.1f} deg from the start pose, limit {lim['max_dev_deg']:g} deg)")

    def _observe_pause(self, t_cycle: float):
        wait = self.lim["pace_s"] - (self.p.now() - t_cycle)
        end = self.p.now() + max(0.0, wait)
        while self.p.now() < end:
            self.p.check_stop()
            self.p.spin(0.02)

    # ---- numbers for the run record
    def record_fields(self) -> dict:
        errs = [t for t in self.tracking if t]
        n = sum(t.get("rms_n", 0) for t in errs)
        rms = math.sqrt(sum(t.get("rms_sum", 0.0) for t in errs) / n) if n else None
        mx = [t["max_err_deg"] for t in errs if isinstance(t.get("max_err_deg"), (int, float))]
        res = [t["residual_deg"] for t in errs if isinstance(t.get("residual_deg"), (int, float))]
        pv = [t["peak_vel"] for t in errs if isinstance(t.get("peak_vel"), (int, float))]
        tracking = None
        if self.mode == "execute" and errs:                  # no segment sent (e.g. refused at the first query): no tracking error to report
            tracking = {"segments": len(errs), "max_err_deg": round(max(mx), 3) if mx else None,
                        "rms_err_deg": round(rms, 3) if rms is not None else None,
                        "max_residual_deg": round(max(res), 3) if res else None, "peak_vel": round(max(pv), 4) if pv else None}
        inf = {"n": len(self.latency_ms), "latency_ms": summarize_ms(self.latency_ms),
               "server_ms": summarize_ms(self.server_ms) if self.server_ms else None}
        if self.eef_gaps:                                  # additive: only EEF models have it
            g = summarize_ms(self.eef_gaps)
            inf["eef_gap_cm"] = {"n": len(self.eef_gaps), "median": g["median"], "max": g["max"]}
        return {"inference": inf,
                "tracking": tracking, "envelope": self.env.record(), "holds": self.holds.record(),
                "path_check_segments": {"n": len(self.path_ms), "worst_ms": max(self.path_ms) if self.path_ms else None},
                "segment_times_s": self.seg_times,
                "counts": dict(self.counts), "first_refusal_gate": self.first_refusal_gate}


def mock_only_problem(is_mock: bool) -> str | None:
    return None if is_mock else MOCK_ONLY_TEXT
