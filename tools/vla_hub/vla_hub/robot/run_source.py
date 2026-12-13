"""Inference run (or vla_hub run record) -> joint time series for replay.

    load_run(path, signal) -> (t (N,) s from the first sample, q (N, 6) rad, arm or None, info dict)

Sources
  * a GR00T / TurboVLA rollout directory (``queries.jsonl``, written by tools/groot_inference/groot_ros_rollout.py) or the
    file itself.  signal ``measured``: ``state`` of every query at ``t_wall`` (where the arm really was; sparse, 0.5-0.9 s).
    signal ``commanded``: the points that were actually sent (``sent`` true), stitched on the run's wall-clock axis:
      - GR00T / TurboVLA chunk mode with the full ``chunk`` in the record: ``chunk[:exec.n_points]`` at the cumulative times
        of ``trajectory_times`` (nominal dt per step, stretched to ``execution.max_joint_vel``) rescaled to the recorded
        ``exec.duration_s``;
      - TurboVLA ACT mode: the one ensembled ``ensemble.target`` per query at ``exec.duration_s``;
      - TurboVLA chunk mode (the record only keeps the segment's last row): ``segment.last`` at ``exec.duration_s``.
    A segment starts at ``t_wall + latency_ms`` of its query; the first sample is ``state_at_send`` of the first sent query.
  * a vla_hub run record directory (``run.json`` + ``joints.csv``): the measured (or commanded) columns at the logged rate.

Fail closed: too few samples, non-finite values, a time gap above ``max_gap_s`` (the run paused: the message says where)
and unreadable files are refused with RunSourceError.  A missing ``end`` record and garbage lines are tolerated.

REAL target (``real=True``): the arm must be KNOWN (an inference run: from its joint names or controller action only; the "camera
keys" / "arm_channels" guesses do not count; a vla_hub run record: its ``arm``), the signal must be ``measured`` (an inference run's
reconstructed command is never replayed on the real arm), the time gap limit is REAL_MAX_GAP_S and the joint step between
consecutive samples at most REAL_MAX_STEP_DEG (checked after the row filtering of a run record, refusing with the sample index).
Provenance of a run record (original source, mock / real origin, status) is in ``info``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

SIGNALS = ("measured", "commanded")
DEFAULT_MAX_GAP_S = 5.0
REAL_MAX_GAP_S = 2.0
REAL_MAX_STEP_DEG = 15.0
MOCK_PLUGIN = "mock_components/GenericSystem"
MIN_SAMPLES = 5


class RunSourceError(ValueError):
    """The run can not be used as a replay source."""


def _read_jsonl(path: Path):
    rows, bad = [], 0
    try:
        text = path.read_text(errors="replace")
    except OSError as e:
        raise RunSourceError(f"cannot read {path}: {e}") from e
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            bad += 1
    return rows, bad


def detect_arm(meta: dict | None, strict: bool = False):
    """(arm or None, how).  Priority: arm-prefixed joint names, controller action, camera keys, TurboVLA arm_channels.
    strict=True (real target): only the joint names and the controller action count."""
    cfg = (meta or {}).get("config") or {}
    ros = cfg.get("ros") or {}
    for j in ros.get("joints") or []:
        for arm in ("arm_left", "arm_right"):
            if isinstance(j, str) and j.startswith(arm + "_"):
                return arm, "joint names"
    action = ros.get("action") or ""
    for arm in ("arm_left", "arm_right"):
        if isinstance(action, str) and f"/{arm}_" in action:
            return arm, "controller action"
    if strict:
        return None, "not determinable from the run's joint names or controller action (camera keys / arm_channels are guesses)"
    cams = list((cfg.get("cameras") or {}).keys())
    wr, wl = any("wrist_right" in c for c in cams), any("wrist_left" in c for c in cams)
    if wr != wl:
        return ("arm_right" if wr else "arm_left"), "camera keys (the controller is the single-arm one)"
    ac = (cfg.get("model") or {}).get("arm_channels")
    if isinstance(ac, list) and len(ac) == 2:
        return ("arm_left" if ac[0] == 0 else "arm_right" if ac[0] == 7 else None), "model.arm_channels"
    return None, "not determinable from the run config"


def joint_order(names, real: bool, where: str):
    """(arm or None, order or None) from a run's joint-name list.  The list must be exactly the six joints <arm>_joint1..6 of ONE arm (any
    order); `order[i]` = the index in the list of <arm>_joint(i+1), used to re-order state columns by name.  A list that is not that:
    real -> RunSourceError; mock -> (None, None) (the old behaviour: no re-ordering)."""
    if not names:
        if real:
            raise RunSourceError(f"{where}: the arm of this run is not known from a complete joint-name list: not exactly the six joints of one arm")
        return None, None
    arms = [a for a in ("arm_left", "arm_right") if any(isinstance(j, str) and j.startswith(a + "_") for j in names)]
    ok = (isinstance(names, list) and len(names) == 6 and len(arms) == 1 and all(isinstance(j, str) for j in names)
          and sorted(names) == sorted(f"{arms[0]}_joint{i}" for i in range(1, 7)))
    if not ok:
        if real:
            raise RunSourceError(f"{where}: the run's joint names {names!r} are not exactly the six joints of one arm: refusing on a real target")
        return None, None
    return arms[0], [names.index(f"{arms[0]}_joint{i}") for i in range(1, 7)]


def _vec6(v, what: str, where: str) -> np.ndarray:
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        raise RunSourceError(f"{where}: {what} is not numeric") from None
    if a.shape != (6,):
        raise RunSourceError(f"{where}: {what} has shape {a.shape}, expected (6,)")
    if not np.isfinite(a).all():
        raise RunSourceError(f"{where}: {what} contains non-finite values")
    return a


def _trajectory_times(q_now, qs, dt: float, vmax: float) -> np.ndarray:
    """Same rule as groot_ros_rollout.trajectory_times: nominal dt per step, stretched so |dq|/segment <= vmax."""
    prev, t, out = np.asarray(q_now, float), 0.0, []
    for q in qs:
        need = float(np.max(np.abs(q - prev))) / vmax if vmax > 0 else 0.0
        t += max(dt, need)
        out.append(t)
        prev = q
    return np.asarray(out)


def _sent_segment(r: dict, meta_cfg: dict, where: str):
    """(points (n,6), times (n,) from send, kind) of one sent query."""
    ex = r.get("exec") or {}
    n = ex.get("n_points")
    dur = ex.get("duration_s")
    if not isinstance(dur, (int, float)) or not math.isfinite(dur) or dur <= 0:
        raise RunSourceError(f"{where}: sent query without a valid exec.duration_s")
    ens = r.get("ensemble")
    if isinstance(ens, dict) and ens.get("target") is not None:                    # TurboVLA ACT: one ensembled target
        return np.asarray([_vec6(ens["target"], "ensemble.target", where)]), np.asarray([float(dur)]), "ensemble.target"
    chunk = r.get("chunk")
    if isinstance(chunk, list) and chunk and isinstance(n, int) and 1 <= n <= len(chunk):
        try:
            c = np.asarray(chunk, dtype=float)
        except (TypeError, ValueError):
            raise RunSourceError(f"{where}: chunk is not numeric") from None
        if c.ndim == 2 and c.shape[1] != 6:                                          # 14-channel model rows
            ac = (meta_cfg.get("model") or {}).get("arm_channels")
            if not (isinstance(ac, list) and len(ac) == 2 and ac[1] - ac[0] == 6 and ac[1] <= c.shape[1]):
                raise RunSourceError(f"{where}: chunk rows have {c.shape[1]} channels and model.arm_channels is unusable")
            c = c[:, ac[0]:ac[1]]
        if c.ndim != 2 or c.shape[1] != 6:
            raise RunSourceError(f"{where}: chunk has shape {c.shape}")
        pts = c[:n]
        if not np.isfinite(pts).all():
            raise RunSourceError(f"{where}: chunk contains non-finite values")
        q0 = _vec6(r.get("state_at_send", r.get("state")), "state_at_send", where)
        fps = (meta_cfg.get("model") or {}).get("fps") or (meta_cfg.get("model") or {}).get("control_rate_hz") or 15.0
        vmax = float((meta_cfg.get("execution") or {}).get("max_joint_vel") or 0.0)
        times = _trajectory_times(q0, pts, 1.0 / float(fps), vmax)
        times = times * (float(dur) / float(times[-1]))                              # exact recorded duration
        return pts, times, "chunk[:n_points]"
    seg = r.get("segment")
    if isinstance(seg, dict) and seg.get("last") is not None:                          # TurboVLA chunk mode
        return np.asarray([_vec6(seg["last"], "segment.last", where)]), np.asarray([float(dur)]), "segment.last"
    raise RunSourceError(f"{where}: sent query has no usable chunk / ensemble.target / segment to reconstruct the command")


def _finish(t, q, arm, info, max_gap_s, min_samples, source, max_step_deg=None):
    t, q = np.asarray(t, float), np.asarray(q, float)
    if len(t) < min_samples:
        raise RunSourceError(f"{source}: only {len(t)} usable sample(s) for signal {info['signal']!r}, need at least {min_samples}")
    if not (np.isfinite(t).all() and np.isfinite(q).all()):
        raise RunSourceError(f"{source}: non-finite time or joint value")
    dt = np.diff(t)
    if np.any(dt <= 0):
        i = int(np.argmax(dt <= 0))
        raise RunSourceError(f"{source}: time not strictly increasing between sample {i + 1} and {i + 2} "
                             f"(t={t[i] - t[0]:.3f} -> {t[i + 1] - t[0]:.3f} s after the first sample)")
    if max_gap_s is not None and float(dt.max()) > max_gap_s:
        i = int(np.argmax(dt))
        raise RunSourceError(f"{source}: time gap of {dt[i]:.1f} s > {max_gap_s:g} s between sample {i + 1} and {i + 2} "
                             f"(t={t[i] - t[0]:.1f} -> {t[i + 1] - t[0]:.1f} s after the first sample): the run paused here")
    if max_step_deg is not None and len(t) > 1:
        step = np.degrees(np.abs(np.diff(q, axis=0)).max(1))
        if float(step.max()) > max_step_deg:
            i = int(np.argmax(step))
            raise RunSourceError(f"{source}: joint step of {step[i]:.1f} deg > {max_step_deg:g} deg between sample {i + 1} and {i + 2} "
                                 f"(t={t[i] - t[0]:.2f} -> {t[i + 1] - t[0]:.2f} s after the first sample): refusing on a real target")
    info.update(n_samples=int(len(t)), duration_s=float(t[-1] - t[0]), max_dt_s=float(dt.max()) if len(dt) else 0.0)
    return t - t[0], q, arm, info


def load_run(path, signal: str, max_gap_s: float | None = DEFAULT_MAX_GAP_S, min_samples: int = MIN_SAMPLES, real: bool = False):
    """See the module docstring.  Raises RunSourceError.  real=True: the rules of a real target (see above)."""
    if signal not in SIGNALS:
        raise RunSourceError(f"signal must be one of {SIGNALS}, got {signal!r}")
    step = None
    if real:
        max_gap_s = REAL_MAX_GAP_S if max_gap_s is None else min(max_gap_s, REAL_MAX_GAP_S)
        step = REAL_MAX_STEP_DEG
    p = Path(path).expanduser()
    if p.is_dir() and (p / "run.json").is_file():
        out = _load_record(p, signal, max_gap_s, min_samples, step)
        if real and out[2] is None:
            raise RunSourceError(f"{p}: the run record has no arm (run.json arm): refusing on a real target")
        return out
    qf = p / "queries.jsonl" if p.is_dir() else p
    if not qf.is_file():
        raise RunSourceError(f"{path}: neither a run directory with queries.jsonl nor a vla_hub run record (run.json)")
    if real and signal != "measured":
        raise RunSourceError("on a real target an inference run is replayed from its measured states only (not its reconstructed command)")
    return _load_queries(qf, signal, max_gap_s, min_samples, real, step)


def _load_queries(qf: Path, signal: str, max_gap_s, min_samples, real: bool = False, max_step_deg=None):
    rows, bad = _read_jsonl(qf)
    meta = next((r for r in rows if r.get("type") == "meta"), None)
    cfg = (meta or {}).get("config") or {}
    arm, how = detect_arm(meta, strict=real)
    names = (cfg.get("ros") or {}).get("joints")
    jarm, order = joint_order(names, real, str(qf))
    if real:
        act = (cfg.get("ros") or {}).get("action") or ""
        for a in ("arm_left", "arm_right"):
            if isinstance(act, str) and f"/{a}_" in act and a != jarm and names:
                raise RunSourceError(f"{qf}: the controller action {act} belongs to {a} but the joint names are those of {jarm}: conflict, refusing")
        if names is not None and jarm is None:
            raise RunSourceError(f"{qf}: no usable joint names")
        if jarm is not None:
            # G6: the controller action must POSITIVELY name the same arm; a missing, non-text or unrecognised action is no agreement
            if not (isinstance(act, str) and f"/{jarm}_" in act):
                raise RunSourceError(f"{qf}: the controller action {act!r} does not name {jarm} (the arm of the joint names): the run's arm is not "
                                     "confirmed by two independent facts, refusing on a real target")
            arm, how = jarm, "joint names and controller action"
    if real and arm is None:
        raise RunSourceError(f"{qf}: the arm of this run is not known ({how}): refusing on a real target; an inference run needs "
                             "arm-prefixed joint names or a controller action in its config")
    queries = [r for r in rows if r.get("type") == "query"]
    end = next((r for r in reversed(rows) if r.get("type") == "end"), None)
    info = {"source": "queries.jsonl", "path": str(qf.parent), "signal": signal, "arm": arm, "arm_source": how,
            "backend": (cfg.get("policy") or {}).get("backend") or ("turbovla" if any(r.get("backend") == "turbovla" for r in queries) else "groot"),
            "mode": (meta or {}).get("mode"), "n_queries": len(queries), "n_sent": sum(1 for r in queries if r.get("sent") is True),
            "skipped_lines": bad, "has_end_record": end is not None, "end": end and {k: end.get(k) for k in ("code", "reason")},
            "joint_names": (cfg.get("ros") or {}).get("joints"), "action": (cfg.get("ros") or {}).get("action")}
    if not queries:
        raise RunSourceError(f"{qf}: no query records")
    ts, qs = [], []
    for r in queries:
        where = f"query {r.get('idx', '?')}"
        t_wall = r.get("t_wall")
        if not isinstance(t_wall, (int, float)) or isinstance(t_wall, bool) or not math.isfinite(t_wall):
            raise RunSourceError(f"{where}: missing or non-finite t_wall")
        if signal == "measured":
            ts.append(float(t_wall))
            v = _vec6(r.get("state"), "state", where)
            qs.append(v[order] if order is not None else v)               # columns re-ordered BY NAME to joint1..6
    if signal == "measured":
        return _finish(ts, np.asarray(qs), arm, info, max_gap_s, min_samples, str(qf), max_step_deg)

    # commanded: stitch the sent segments
    T, Q, kinds = [], [], set()
    for r in queries:
        if r.get("sent") is not True:
            continue
        where = f"query {r.get('idx', '?')}"
        lat = r.get("latency_ms")
        t_send = float(r["t_wall"]) + (float(lat) / 1000.0 if isinstance(lat, (int, float)) and math.isfinite(lat) else 0.0)
        pts, tf, kind = _sent_segment(r, cfg, where)
        kinds.add(kind)
        if not T:                                                  # the arm's real start pose anchors the first segment
            T.append(t_send)
            Q.append(_vec6(r.get("state_at_send", r.get("state")), "state_at_send", where))
        for tt, pp in zip(t_send + tf, pts):
            if tt > T[-1] + 1e-6:                                  # drop points that would go back in time (overlap)
                T.append(float(tt))
                Q.append(pp)
    if not T:
        raise RunSourceError(f"{qf}: no sent query (mode {info['mode']!r}: nothing was commanded in this run)")
    info["command_from"] = sorted(kinds)
    return _finish(T, np.asarray(Q), arm, info, max_gap_s, min_samples, str(qf), max_step_deg)


def _load_record(d: Path, signal: str, max_gap_s, min_samples, max_step_deg=None):
    try:
        rec = json.loads((d / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise RunSourceError(f"{d}/run.json: {e}") from e
    if not (isinstance(rec, dict) and str(rec.get("schema", "")).startswith("vla_hub.run/")):
        raise RunSourceError(f"{d}/run.json: not a vla_hub run record (schema {rec.get('schema') if isinstance(rec, dict) else None!r})")
    arm = rec.get("arm") if rec.get("arm") in ("arm_left", "arm_right") else None
    jf = d / (((rec.get("files") or {}).get("joint_log")) or "joints.csv")
    if not jf.is_file():
        raise RunSourceError(f"{d}: joint log {jf.name} missing")
    t, q, c, phase = [], [], [], []
    try:
        with open(jf, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    t.append(float(row["t_s"]))
                    q.append([float(row[f"q{i}"]) for i in range(1, 7)])
                    c.append([float(row[f"c{i}"]) if row.get(f"c{i}", "") != "" else float("nan") for i in range(1, 7)])
                    phase.append(row.get("phase", ""))
                except (KeyError, ValueError, TypeError):
                    continue                                       # garbage row
    except (OSError, csv.Error) as e:
        raise RunSourceError(f"{jf}: {e}") from e
    t, q, c, phase = np.asarray(t), np.asarray(q).reshape(-1, 6), np.asarray(c).reshape(-1, 6), np.asarray(phase)
    sel = phase == "replay" if rec.get("kind") == "replay" and (phase == "replay").any() else np.ones(len(t), bool)
    data = q if signal == "measured" else c
    sel = sel & np.isfinite(data).all(1)
    info = {"source": "vla_hub run record", "path": str(d), "signal": signal, "arm": arm, "arm_source": "run.json",
            "kind": rec.get("kind"), "status": rec.get("status"), "target": rec.get("target"), "run_id": rec.get("id")}
    hw = (rec.get("hardware") or {}).get("expected")
    info["origin"] = "mock" if hw == MOCK_PLUGIN else ("real" if isinstance(hw, str) and hw else None)
    info["original_source"] = rec.get("source")
    info["original_reason"] = rec.get("reason")
    # a run record is monotonic by construction; drop non-increasing rows (a restarted clock) instead of refusing the file
    t, data = t[sel], data[sel]
    keep = np.r_[True, np.diff(t) > 0] if len(t) else np.zeros(0, bool)
    info["dropped_rows"] = int((~keep).sum())
    return _finish(t[keep], data[keep], arm, info, max_gap_s, min_samples, str(jf), max_step_deg)
