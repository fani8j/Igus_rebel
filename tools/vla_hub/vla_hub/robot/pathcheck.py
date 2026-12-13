"""Collision check of the trajectory the engine is about to send, through a MoveIt ``GetStateValidity`` service.

What it does: samples the cubic-Hermite trajectory that will actually be sent (``hermite_eval`` on tt/pos/vel) so that consecutive
checked states differ by at most ``step_deg`` in EVERY joint, builds for each sample a full RobotState (the newest /joint_states of
ALL joints of both arms, at most 0.3 s old, with the six joints of the replayed arm overridden), and asks the service whether it is
valid for the arm's planning group.  The CURRENT state is checked first (the model must not already be in collision).

What it does NOT cover (also in the README): the tool tip (xeg32_tool_tip) has no collision geometry; objects missing from the
planning scene (the carton, anything not modelled); calibration error; tracking lag of the real arm; cables; people; the other arm
moving after the check.  A passed check is not a proof of clearance.

``sample_states`` and ``check_states`` are pure / injectable so that they are unit-tested without ROS; ``MoveItClient`` is the thin
rclpy wrapper used by the job.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

_MOCAP = Path(__file__).resolve().parents[3] / "mocap_dataset"
if str(_MOCAP) not in sys.path:
    sys.path.insert(0, str(_MOCAP))
import replay_episode as R  # noqa: E402

CHECK_TIMEOUT_S = 60.0
SERVICE_WAIT_S = 5.0
CALL_TIMEOUT_S = 5.0
INFLIGHT = 12
MAX_STATE_AGE_S = 0.3
DENSE_MAX_DT_S = 0.005
RESEND_AFTER_S = 2.0             # a service request without an answer is re-sent (the first response of a new client can be lost
MAX_TRIES = 4                    # while its reader is not yet matched by the server; the query is idempotent)


class PathCheckError(Exception):
    """The check could not be completed or found a problem; the message is the refusal text."""


def _hermite_extrema_times(tau, q, v):
    """Times (within each segment) where a joint of the cubic Hermite spline has a local extremum: roots of the quadratic derivative."""
    out = []
    for i in range(len(tau) - 1):
        h = float(tau[i + 1] - tau[i])
        if h <= 0:
            continue
        for j in range(q.shape[1]):
            q0, q1, v0, v1 = q[i, j], q[i + 1, j], v[i, j], v[i + 1, j]
            d = q1 - q0
            # dq/ds (s in 0..1) = A s^2 + B s + C   with   q(s)=h00 q0 + h10 h v0 + h01 q1 + h11 h v1
            A = 3 * h * (v0 + v1) - 6 * d
            B = 6 * d - h * (4 * v0 + 2 * v1)
            C = h * v0
            if abs(A) < 1e-15:
                roots = [-C / B] if abs(B) > 1e-15 else []
            else:
                disc = B * B - 4 * A * C
                roots = [] if disc < 0 else [(-B + math.sqrt(disc)) / (2 * A), (-B - math.sqrt(disc)) / (2 * A)]
            out += [float(tau[i]) + r * h for r in roots if 0.0 < r < 1.0]
    return out


def sample_states(tt, pos, vel, step_deg: float):
    """(times (M,), states (M, 6) rad) along the Hermite trajectory that is actually sent.  F9: EVERY knot is a sample, every segment is
    sampled at several interior points plus the analytic extremum of each joint's cubic, and the grid is then subdivided until no two
    neighbouring points differ by more than step_deg in any joint; the final selection keeps all knots / extrema and consecutive samples
    differ by at most step_deg in every joint (verified; PathCheckError when that cannot be reached within the size cap)."""
    tt, pos, vel = np.asarray(tt, float), np.asarray(pos, float), np.asarray(vel, float)
    step = math.radians(step_deg)
    times = set(float(x) for x in tt)
    forced = set(times)                                              # knots
    for i in range(len(tt) - 1):
        h = float(tt[i + 1] - tt[i])
        n_int = max(4, int(math.ceil(h / 0.01)))
        for k in range(1, n_int):
            times.add(float(tt[i]) + h * k / n_int)
    for t in _hermite_extrema_times(tt, pos, vel):                   # the true extremum of every joint in every segment
        times.add(t)
        forced.add(t)
    T = np.array(sorted(times))
    for _ in range(40):                                              # subdivide where neighbouring samples are further apart than step
        if len(T) > 3_000_000:
            raise PathCheckError(f"trajectory too long / fast to sample ({len(T)} points needed for a {step_deg:g} deg step)")
        q = R.hermite_eval(tt, pos, vel, T)
        bad = np.flatnonzero(np.abs(np.diff(q, axis=0)).max(1) > step)
        if not len(bad):
            break
        T = np.unique(np.concatenate([T, (T[bad] + T[bad + 1]) / 2.0]))
    else:
        raise PathCheckError(f"trajectory too fast to sample for a {step_deg:g} deg step")
    q = R.hermite_eval(tt, pos, vel, T)
    forced_idx = set(np.searchsorted(T, sorted(forced)).tolist())
    keep, last = [0], q[0]
    for i in range(1, len(T)):
        if float(np.abs(q[i] - last).max()) > step:                   # sample i would exceed the bound: keep the one before it
            keep.append(i - 1)
            last = q[i - 1]
        if i in forced_idx and keep[-1] != i:
            keep.append(i)
            last = q[i]
    if keep[-1] != len(T) - 1:
        keep.append(len(T) - 1)
    keep = np.array(sorted(set(keep)))
    out_t, out_q = T[keep], q[keep]
    if len(out_q) > 1 and float(np.abs(np.diff(out_q, axis=0)).max()) > step + 1e-12:
        raise PathCheckError("internal: the sampling bound does not hold")           # fail closed
    return out_t, out_q


class StateSource:
    """Newest /joint_states of every joint (a subscription of the job's node); ``all_fresh`` raises when any is too old."""

    def __init__(self, node, topic: str, spin):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        self.pos, self.rx, self.spin = {}, {}, spin
        node.create_subscription(JointState, topic, self._cb, qos_profile_sensor_data)

    def _cb(self, msg):
        now = time.monotonic()
        for n, p in zip(msg.name, msg.position):
            if math.isfinite(p):
                self.pos[n], self.rx[n] = float(p), now
            else:
                self.pos.pop(n, None)                           # D6: a newer, explicitly invalid value invalidates the cached one
                self.rx.pop(n, None)

    def snapshot(self, needed, wait_s: float = 2.0):
        """(names, positions) of ALL joints seen; every one of `needed` must be at most MAX_STATE_AGE_S old (waits up to wait_s)."""
        t0 = time.monotonic()
        while True:
            now = time.monotonic()
            old = [n for n in needed if n not in self.rx or now - self.rx[n] > MAX_STATE_AGE_S]
            self.last_old = old
            if not old:
                names = sorted(self.pos)
                stale = [n for n in names if now - self.rx[n] > MAX_STATE_AGE_S]
                if not stale:
                    return names, [self.pos[n] for n in names]
                old = stale
            if now - t0 > wait_s:
                missing = [n for n in old if n not in self.rx]
                raise PathCheckError(f"no fresh joint state (<= {MAX_STATE_AGE_S:g} s) for every joint of every arm: missing {missing}, "
                                     f"stale {[n for n in old if n in self.rx]}")
            self.spin(0.01)


class MoveItClient:
    """GetStateValidity through the job's own node; ``call`` / ``begin`` / ``poll`` are the only methods the checker uses."""

    def __init__(self, node, service: str, spin):
        from moveit_msgs.srv import GetStateValidity
        self.srv, self.node, self.spin, self.service = GetStateValidity, node, spin, service
        self.cli = node.create_client(GetStateValidity, service)

    def wait(self, timeout=SERVICE_WAIT_S) -> bool:
        t0 = time.monotonic()
        while not self.cli.service_is_ready():
            if time.monotonic() - t0 > timeout:
                return False
            self.spin(0.05)
        return True

    def begin(self, names, positions, group):
        req = self.srv.Request()
        req.group_name = group
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = [float(x) for x in positions]
        return self.cli.call_async(req)

    @staticmethod
    def result(fut):
        r = fut.result()
        contacts = [(c.contact_body_1, c.contact_body_2) for c in r.contacts]
        return bool(r.valid), contacts


def check_states(begin, result, names, base_pos, arm_names, states, times, group, deadline_s: float, spin,
                 progress=None, now=time.monotonic) -> dict:
    """Check `states` (M, 6) for the arm joints `arm_names` over the base joint vector (`names`/`base_pos`).  `begin(names, positions,
    group)` -> future-like with done() / exception() ; `result(fut)` -> (valid, [(body1, body2)]).  Returns {checked, invalid} where
    invalid = None or {"index", "t", "q_deg", "contacts"}.  Raises PathCheckError on a service error or when the time is up."""
    idx = {n: i for i, n in enumerate(names)}
    missing = [n for n in arm_names if n not in idx]
    if missing:
        raise PathCheckError(f"the joint states do not contain {missing}")
    t_end = now() + deadline_s
    inflight, nxt, checked = [], 0, 0                 # inflight items: [index, future, time sent, tries]
    first_bad = None
    base = list(base_pos)

    def state_vec(i):
        p = list(base)
        for k, n in enumerate(arm_names):
            p[idx[n]] = float(states[i][k])
        return p

    while nxt < len(states) or inflight:
        while nxt < len(states) and len(inflight) < INFLIGHT and first_bad is None:
            inflight.append([nxt, begin(names, state_vec(nxt), group), now(), 1])
            nxt += 1
        if first_bad is not None and not inflight:
            break
        spin(0.002)
        t = now()
        if t > t_end:
            raise PathCheckError(f"the collision check did not finish within {deadline_s:g} s ({checked} of {len(states)} states)")
        for item in list(inflight):
            i, fut, t_sent, tries = item
            if not fut.done():
                if t - t_sent > RESEND_AFTER_S:
                    if tries >= MAX_TRIES:
                        raise PathCheckError(f"the collision service did not answer state {i + 1} after {tries} requests")
                    item[1], item[2], item[3] = begin(names, state_vec(i), group), t, tries + 1
                continue
            inflight.remove(item)
            if fut.exception() is not None:
                raise PathCheckError(f"the collision service failed: {fut.exception()}")
            valid, contacts = result(fut)
            checked += 1
            if not valid and (first_bad is None or i < first_bad["index"]):
                first_bad = {"index": i, "t": float(times[i]) if times is not None else None,
                             "q_deg": [round(math.degrees(float(x)), 2) for x in states[i]], "contacts": contacts}
        if progress:
            progress(checked, len(states))
    return {"checked": checked, "invalid": first_bad}


def contacts_text(contacts) -> str:
    if not contacts:
        return "no contact pair was reported"
    return "; ".join(f"{a} <-> {b}" for a, b in contacts[:6])


def run_path_check(label: str, tt, pos, vel, *, step_deg: float, group: str, arm_names, source: StateSource, client: MoveItClient,
                   spin, progress=None, deadline_s: float = CHECK_TIMEOUT_S, now=time.monotonic, needed=None, canary=None) -> dict:
    """The whole check of one trajectory.  ``needed`` = every joint of every arm of the target (each fresh <= 0.3 s, else refused);
    ``canary`` = a joint state of the replayed arm that a working scene MUST report invalid, queried first (all other joints live):
    a "valid" canary means the service does not see collisions and nothing it says is trusted.
    Returns {"ok", "checked_states", "detail", "joints_sent", "other_arm_deg"}; raises PathCheckError (refusal text)."""
    t0 = now()
    times, states = sample_states(tt, pos, vel, step_deg)
    if not client.wait():
        raise PathCheckError(f"the collision service {client.service} is not available (the check is required)")
    names, base = source.snapshot(list(needed) if needed is not None else list(arm_names))
    cur = np.array([base[names.index(n)] for n in arm_names])
    if canary is not None:
        rc = check_states(client.begin, client.result, names, base, arm_names, np.asarray(canary, float)[None, :], None, group,
                          min(10.0, deadline_s), spin, now=now)
        if rc["invalid"] is None:
            raise PathCheckError(f"{label}: the collision service does not see collisions: the canary state {group} "
                                 f"{[round(math.degrees(float(x)), 1) for x in canary]} deg (known to collide) was reported valid: "
                                 "is the planning scene loaded?")
    r0 = check_states(client.begin, client.result, names, base, arm_names, cur[None, :], None, group, min(10.0, deadline_s), spin, now=now)
    if r0["invalid"] is not None:
        raise PathCheckError(f"{label}: the model says the robot is in collision NOW ({contacts_text(r0['invalid']['contacts'])}): "
                             "the current state is not valid; refusing (fix the scene / the robot pose first)")
    r = check_states(client.begin, client.result, names, base, arm_names, states, times, group, max(1.0, deadline_s - (now() - t0)), spin,
                     progress=progress, now=now)
    bad = r["invalid"]
    if bad is not None:
        raise PathCheckError(f"{label}: collision at t={bad['t']:.2f} s of the {label} trajectory (state {bad['index'] + 1} of "
                             f"{len(states)}), joints [deg] {bad['q_deg']}: {contacts_text(bad['contacts'])}")
    other = {n: round(math.degrees(base[names.index(n)]), 2) for n in (needed or ()) if n not in arm_names}
    return {"ok": True, "checked_states": r["checked"] + 1, "joints_sent": len(names), "other_arm_deg": other,
            "detail": f"{label}: {r['checked']} states along the trajectory (every <= {step_deg:g} deg) and the current state are valid"
                      + (" (canary reported invalid)" if canary is not None else "")}
