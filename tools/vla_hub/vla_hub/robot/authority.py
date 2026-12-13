"""Motion AUTHORITY as a pure function of evidence (no ROS, no clock of its own).

"Authority" = strict exclusion of other command sources: the hub does not arbitrate, it refuses.  ``evaluate_authority`` returns a
list of named checks ``{"name", "ok", "detail"}``; motion may be granted only when every one is ok.  The guard (guard.py) builds
the evidence from live ROS data and refreshes it continuously; every piece carries the monotonic time it was observed so that
stale evidence is itself a failed check.

Evidence (all times are monotonic seconds, ``now`` is passed in):
  graph        {"t", "nodes": [full names, duplicates kept], "traj_pubs": {arm: [nodes publishing <controller>/joint_trajectory]},
                "fjt_clients": {arm: [nodes with a send_goal client of the arm's FollowJointTrajectory action]},
                "move_clients": {arm: [... of the driver's move_joint action]}}                                  <= GRAPH_MAX_AGE_S
  hw           {arm: {"t", "component", "failures": [..], "move_active", "seq_stuck_s"}}   latest HardwareState        <= FAST_MAX_AGE_S
  joints       {arm: {"t"}}  newest complete joint-state sample of the arm                                              <= FAST_MAX_AGE_S
  status       {arm: {"t", "goals": {uuid: status int}}}  t = last time the action status topic was seen matched to a
               publisher and its latest array was evaluated (the topic only publishes on change)                       <= FAST_MAX_AGE_S
  controllers  {"t", "states": {controller: "active"|...}, "error"}                                                    <= CONTROLLERS_MAX_AGE_S
  hwcomps      {"t", "components": [hw_owner component dicts], "error"}                                                 <= HWCOMPS_MAX_AGE_S
  description  {"t", "ips": {component: ip or None}, "error"}  robot_ip parameters of /robot_description
  controller   {arm: {"t", "holding", "detail"}}  latest controller state: desired positions steady / velocities ~0 over 0.5 s    <= FAST_MAX_AGE_S
  other_arm    {arm: {"t", "deviation_deg": float|None (pose vs lease start), "still": bool|None, "detail"}}
"""
from __future__ import annotations

import sys
from pathlib import Path

_MOCAP = str(Path(__file__).resolve().parents[3] / "mocap_dataset")
if _MOCAP not in sys.path:
    sys.path.insert(0, _MOCAP)
import hw_owner as HW  # noqa: E402

GRAPH_MAX_AGE_S = 1.0
FAST_MAX_AGE_S = 0.3
CONTROLLERS_MAX_AGE_S = 1.5
HWCOMPS_MAX_AGE_S = 3.0
DESCRIPTION_MAX_AGE_S = 600.0
SEQ_STUCK_MAX_S = 0.4            # the driver's hold tier: HardwareState.status_sequence must advance
OTHER_ARM_MAX_DEV_DEG = 0.5      # the OTHER arm may not move further than this from its pose at lease start
ACTIVE_STATUSES = (1, 2, 3)      # action_msgs/GoalStatus ACCEPTED, EXECUTING, CANCELING
TERMINAL_STATUSES = (4, 5, 6)    # SUCCEEDED, CANCELED, ABORTED


def _chk(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def _age(ev, now):
    if not isinstance(ev, dict) or ev.get("t") is None:
        return None
    return now - ev["t"]


def _fresh(name, ev, now, limit, what):
    """None when fresh, else a failed check."""
    a = _age(ev, now)
    if a is None:
        return _chk(name, False, f"no {what} evidence yet")
    if a > limit:
        return _chk(name, False, f"{what} evidence is {a:.2f} s old (limit {limit:g} s)")
    return None


def active_goals(status_arm: dict | None) -> list:
    """uuids whose latest status is ACCEPTED / EXECUTING / CANCELING."""
    return sorted(u for u, s in ((status_arm or {}).get("goals") or {}).items() if s in ACTIVE_STATUSES)


def evaluate_authority(ev: dict, tg, now: float, *, leased_uuid: str | None = None, job_node: str | None = None,
                       expected_job_node: str | None = None, lease_arm: str | None = None, leasing: bool = False) -> list:
    """The authority checks for target ``tg`` (a targets.Target with real_ready arms).

    leased_uuid:   the goal id of the current lease (the only goal that may be active); None when no lease.
    job_node:      full node name the job registered in its hello (the only node besides tg.other_command_sources.allowed_nodes that
                   may hold a send_goal client); must be unique on the graph.
    expected_job_node: before the hello of a job the manager announced: that name may hold the clients meanwhile.
    leasing:       a lease is live (our arm's controller is executing): only the OTHER arm's controller must be holding; otherwise
                   (enable, acquire) every arm's controller must be holding.
    lease_arm:     the enabled / leased arm (the others must stand still); None = no arm selected.
    """
    out = []
    arms = list(tg.arms)
    allowed = set(tg.other_command_sources.get("allowed_nodes", ()))
    forbidden = list(tg.other_command_sources.get("forbidden_nodes", ()))
    graph = ev.get("graph")

    # ---- the graph (nodes, publishers, send_goal clients)
    bad = (_chk("graph_fresh", False, f"graph evidence invalid: {graph['incomplete']}") if isinstance(graph, dict) and graph.get("incomplete")
           else _fresh("graph_fresh", graph, now, GRAPH_MAX_AGE_S, "ROS graph"))
    out.append(bad or _chk("graph_fresh", True, f"graph evidence {_age(graph, now):.2f} s old"))
    g_ok = bad is None
    nodes = set((graph or {}).get("nodes") or [])
    if g_ok:
        present = sorted(n for n in forbidden if n in nodes)
        out.append(_chk("forbidden_nodes", not present, f"forbidden node(s) present: {present}" if present else "none of "
                        f"{forbidden or '[]'} present"))
        pubs = {a: sorted(set((graph.get("traj_pubs") or {}).get(a) or []) - allowed) for a in arms}
        badp = {a: p for a, p in pubs.items() if p}
        out.append(_chk("trajectory_publishers", not badp, f"publisher(s) on a joint_trajectory topic: {badp}" if badp
                        else "no publisher on any arm's joint_trajectory topic"))
        ok_nodes = set(allowed)
        if job_node:
            ok_nodes.add(job_node)
        elif expected_job_node:
            ok_nodes.add(expected_job_node)
        offenders = {}
        for kind in ("fjt_clients", "move_clients"):
            for a in arms:
                x = sorted(set((graph.get(kind) or {}).get(a) or []) - ok_nodes)
                if x:
                    offenders[f"{a}:{kind[:-8]}"] = x
        out.append(_chk("goal_clients", not offenders, f"other send_goal client(s) on a command action: {offenders}" if offenders
                        else "no foreign send_goal client on any FollowJointTrajectory / move_joint action"))
        if job_node:
            n = sum(1 for x in (graph.get("nodes") or []) if x == job_node)
            out.append(_chk("job_node_unique", n == 1, f"node name {job_node} appears {n} times on the graph (must be exactly 1)"
                            if n != 1 else f"job node {job_node} is unique"))
    else:
        for n in ("forbidden_nodes", "trajectory_publishers", "goal_clients"):
            out.append(_chk(n, False, "no fresh graph evidence"))

    # ---- action status of BOTH arms: no foreign goal
    foreign = {}
    for a in arms:
        st = (ev.get("status") or {}).get(a)
        bad = _fresh(f"status:{a}", st, now, FAST_MAX_AGE_S, f"{a} action status")
        if bad:
            out.append(bad)
            continue
        act = [u for u in active_goals(st) if u != leased_uuid]
        if act:
            foreign[a] = act
    unproven = [a for a in arms if (ev.get("status") or {}).get(a, {}).get("proven") is False]
    out.append(_chk("foreign_goals", not foreign, f"goal(s) active that are not the leased one: {foreign}" if foreign
                    else "no foreign goal on any arm's action status topic"
                    + (f" (status delivery not yet proven on this controller generation: {unproven}; the controller-holding checks "
                       "are the other evidence)" if unproven else "")))

    # ---- controller-side evidence (E3): the status topic alone is not proof of "no foreign goal"
    for a in arms:
        if leasing and a == lease_arm:
            out.append(_chk(f"controller_holding:{a}", True, "our own controller is executing the leased goal"))
            continue
        c = (ev.get("controller") or {}).get(a)
        bad = _fresh(f"controller_holding:{a}", c, now, FAST_MAX_AGE_S, f"{a} controller state ({tg.arms[a].controller_state_topic})")
        if bad:
            out.append(bad)
        else:
            out.append(_chk(f"controller_holding:{a}", bool(c.get("holding")), c.get("detail") or ("holding" if c.get("holding") else "not holding")))

    # ---- HardwareState of BOTH arms
    for a in arms:
        spec = tg.arms[a]
        h = (ev.get("hw") or {}).get(a)
        bad = _fresh(f"hardware_state:{a}", h, now, FAST_MAX_AGE_S, f"{a} HardwareState")
        if bad:
            out.append(bad)
            continue
        probs = list(h.get("failures") or [])
        if h.get("component") != spec.hardware_component:
            probs.append(f"component {h.get('component')!r} != expected {spec.hardware_component!r}")
        if (h.get("seq_stuck_s") or 0.0) > SEQ_STUCK_MAX_S:
            probs.append(f"status_sequence stuck for {h['seq_stuck_s']:.2f} s (> {SEQ_STUCK_MAX_S:g} s): robot data frozen")
        out.append(_chk(f"hardware_state:{a}", not probs, "; ".join(probs) if probs
                        else f"healthy, move_active false, component {spec.hardware_component}"))
        j = (ev.get("joints") or {}).get(a)
        bad = _fresh(f"joint_states:{a}", j, now, FAST_MAX_AGE_S, f"{a} joint states")
        out.append(bad or _chk(f"joint_states:{a}", True, f"joint states {_age(j, now):.2f} s old"))

    # ---- controllers
    c = ev.get("controllers")
    bad = _fresh("controllers_active", c, now, CONTROLLERS_MAX_AGE_S, "list_controllers")
    if bad:
        out.append(bad)
    else:
        states = c.get("states") or {}
        notact = {tg.arms[a].controller: states.get(tg.arms[a].controller, "missing") for a in arms
                  if states.get(tg.arms[a].controller) != "active"}
        out.append(_chk("controllers_active", not notact, f"controller(s) not active: {notact}" if notact
                        else "both trajectory controllers are active"))

    # ---- hardware ownership and robot IPs
    hc = ev.get("hwcomps")
    bad = _fresh("hardware_owner", hc, now, HWCOMPS_MAX_AGE_S, "list_hardware_components")
    if bad:
        out.append(bad)
    elif hc.get("error") or not hc.get("components"):
        out.append(_chk("hardware_owner", False, hc.get("error") or "list_hardware_components returned no component"))
    else:
        probs = []
        for a in arms:
            spec = tg.arms[a]
            e = HW.evaluate_hardware(hc["components"], spec.joint_names, tg.expected_hardware)
            if not e["ok"]:
                probs.append(f"{a}: {e['detail']}")
            elif e["owners"] != [spec.hardware_component]:
                probs.append(f"{a}: joints owned by {e['owners']}, expected [{spec.hardware_component!r}]")
        out.append(_chk("hardware_owner", not probs, "; ".join(probs) if probs
                        else f"every arm's joints are owned by its expected component of class {tg.expected_hardware}"))
    d = ev.get("description")
    bad = _fresh("robot_ips", d, now, DESCRIPTION_MAX_AGE_S, "/robot_description")
    if bad:
        out.append(bad)
    elif d.get("error"):
        out.append(_chk("robot_ips", False, d["error"]))
    else:
        probs = []
        for a in arms:
            spec = tg.arms[a]
            ip = (d.get("ips") or {}).get(spec.hardware_component)
            if ip not in spec.robot_ips:
                probs.append(f"{a}: robot_ip of {spec.hardware_component} is {ip!r}, expected one of {list(spec.robot_ips)}")
        out.append(_chk("robot_ips", not probs, "; ".join(probs) if probs else "robot_ip of every component is an expected one"))

    # ---- the other arm(s) stand still
    if lease_arm is None:
        out.append(_chk("other_arm_still", True, "no arm selected"))
    else:
        probs = []
        for a in arms:
            if a == lease_arm:
                continue
            o = (ev.get("other_arm") or {}).get(a)
            bad = _fresh("other_arm_still", o, now, FAST_MAX_AGE_S, f"{a} pose")
            if bad:
                probs.append(bad["detail"])
                continue
            dev = o.get("deviation_deg")
            if dev is not None:
                if dev > OTHER_ARM_MAX_DEV_DEG:
                    probs.append(f"{a} moved {dev:.2f} deg since the lease started (limit {OTHER_ARM_MAX_DEV_DEG:g} deg)")
            elif not o.get("still"):
                probs.append(f"{a} does not stand still: {o.get('detail')}")
        out.append(_chk("other_arm_still", not probs, "; ".join(probs) if probs else "the other arm stands still"))
    return out


def all_ok(checks) -> bool:
    return all(c["ok"] for c in checks)


def first_failure(checks):
    return next((c for c in checks if not c["ok"]), None)


def failure_text(checks) -> str:
    bad = [f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    return "; ".join(bad) if bad else ""
