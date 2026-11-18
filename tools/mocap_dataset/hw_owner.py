"""Which hardware component owns an arm's joints, and the frozen-feedback rules (shared by replay_episode and tools/vla_hub).

``controller_manager_msgs/srv/ListHardwareComponents`` (Humble) answers ``component[]`` of HardwareComponentState: ``name``,
``type``, ``class_type`` (the plugin string: ``mock_components/GenericSystem`` for mock hardware, ``Igus/Rebel`` for the real
driver), ``state`` (lifecycle id 3 = active) and ``command_interfaces[]`` / ``state_interfaces[]`` (``<joint>/<interface>``).

Pure functions need no ROS; ``query_hardware`` imports rclpy lazily and needs an existing node.

Ownership is STRICT: every one of the arm's joints must be covered by an identified component.  There is no "check everything if
no owner is found" fallback: an arm whose joints no component claims is refused.

Frozen feedback: the real driver keeps /joint_states alive (retained positions) while its CRI link is in the coast/hold tiers or
latched, so fresh /joint_states do not prove fresh robot data (see src/igus_rebel_msgs/msg/HardwareState.msg).  Only hardware that
is entirely mock_components/GenericSystem is exempt from the igus_rebel_msgs/HardwareState health check; every other case (real
plugin, mixed, unclear ownership, service not answering) requires it.
"""
from __future__ import annotations

import time

SERVICE = "/controller_manager/list_hardware_components"
ACTIVE_ID = 3
MOCK_PLUGIN = "mock_components/GenericSystem"
HW_STATE_TYPE = "igus_rebel_msgs/msg/HardwareState"


def components_from_response(resp) -> list:
    """Plain dicts from a ListHardwareComponents response."""
    out = []
    for c in resp.component:
        ifs = sorted({i.name for i in list(c.command_interfaces) + list(c.state_interfaces)})
        out.append({"name": c.name, "type": c.type, "class_type": c.class_type, "state_id": int(c.state.id),
                    "state": c.state.label, "interfaces": ifs})
    return out


def joint_owners(components: list, joint_names) -> tuple:
    """({joint: [component names with an interface of that joint]}, [joints no component claims])."""
    by = {j: [c["name"] for c in components if any(i.split("/", 1)[0] == j for i in c.get("interfaces", []))] for j in joint_names}
    return by, [j for j, o in by.items() if not o]


def owners_of(components: list, joint_names) -> list:
    """Components that own at least one of the joints."""
    names = set(joint_names)
    return [c for c in components if any(i.split("/", 1)[0] in names for i in c.get("interfaces", []))]


def evaluate_hardware(components: list, joint_names, expected: str) -> dict:
    """STRICT: all joints must be claimed by identified components; every owner must report class_type == expected exactly and be
    active.  Returns {ok, detail, owners, scope, components}."""
    if not components:
        return {"ok": False, "detail": "list_hardware_components returned no component", "owners": [], "scope": "none", "components": []}
    _, uncovered = joint_owners(components, joint_names)
    owners = owners_of(components, joint_names)
    scope = "owners of the arm's joints"
    bad = []
    if uncovered:
        bad.append(f"joint(s) {uncovered} are not claimed by any component: ownership unclear, refused")
    for c in owners:
        if c["class_type"] != expected:
            bad.append(f"{c['name']}: class_type {c['class_type']!r} != expected {expected!r}")
        elif c["state_id"] != ACTIVE_ID:
            bad.append(f"{c['name']}: state {c['state']!r} (id {c['state_id']}), not active")
    ok = not bad
    detail = ("; ".join(bad) if bad else f"{len(owners)} component(s) [{', '.join(c['name'] for c in owners)}] "
                                         f"report {expected!r} and are active ({scope})")
    return {"ok": ok, "detail": detail, "owners": [c["name"] for c in owners], "scope": scope, "components": components}


def frozen_feedback_requirement(components, joint_names, error: str | None = None) -> dict:
    """Is the HardwareState health check required?  {required, owner (the single owning component name or None), detail}.
    Not required ONLY when every joint is claimed and every owner is mock_components/GenericSystem."""
    if error or not components:
        return {"required": True, "owner": None, "detail": f"hardware components unknown ({error or 'none reported'})"}
    _, uncovered = joint_owners(components, joint_names)
    owners = owners_of(components, joint_names)
    if uncovered or not owners:
        return {"required": True, "owner": None, "detail": f"ownership unclear: joint(s) {uncovered or list(joint_names)} not claimed"}
    names = [c["name"] for c in owners]
    if all(c["class_type"] == MOCK_PLUGIN for c in owners):
        return {"required": False, "owner": names[0] if len(names) == 1 else None,
                "detail": f"all joints owned by mock hardware ({MOCK_PLUGIN}: {names})"}
    kinds = sorted({c["class_type"] for c in owners})
    return {"required": True, "owner": names[0] if len(names) == 1 else None,
            "detail": f"owner(s) {names} report {kinds}" + ("" if len(names) == 1 else " (joints split over several components)")}


def hardware_state_failures(m) -> list:
    """Why one igus_rebel_msgs/HardwareState message does not prove a healthy, fresh robot link ([] = healthy)."""
    f = []
    if not m.connected:
        f.append(f"connected={m.connected}")
    if not m.activated:
        f.append(f"activated={m.activated}")
    if m.latched:
        f.append(f"latched={m.latched} (latch_reason {m.latch_reason!r})")
    if not m.status_fresh:
        f.append(f"status_fresh={m.status_fresh} (status_age_s {m.status_age_s})")
    if m.move_active:
        f.append(f"move_active={m.move_active}")
    if m.move_stop_pending:
        f.append(f"move_stop_pending={m.move_stop_pending}")
    if int(m.drives_disabled_mask) != 0:
        f.append(f"drives_disabled_mask={int(m.drives_disabled_mask):#04x}")
    return f


def hardware_state_run_failures(m) -> list:
    """The subset that must hold WHILE our goal runs.  move_active (a CRI move_joint goal of the driver is active) is ANOTHER
    motion source next to our trajectory goal: it must cancel the goal."""
    f = []
    if getattr(m, "move_active", False):
        f.append(f"move_active={m.move_active} (another motion source is active)")
    if not m.connected:
        f.append(f"connected={m.connected}")
    if not m.activated:
        f.append(f"activated={m.activated}")
    if m.latched:
        f.append(f"latched={m.latched} (latch_reason {m.latch_reason!r})")
    if int(m.drives_disabled_mask) != 0:
        f.append(f"drives_disabled_mask={int(m.drives_disabled_mask):#04x}")
    return f


def feedback_trust_failures(m) -> list:
    """Why one HardwareState message does not let us TRUST the robot feedback (connected, activated, not latched, status_fresh);
    [] = trustworthy.  Used for the standstill verification after a stop."""
    f = []
    if not m.connected:
        f.append(f"connected={m.connected}")
    if not m.activated:
        f.append(f"activated={m.activated}")
    if m.latched:
        f.append(f"latched={m.latched} (latch_reason {m.latch_reason!r})")
    if not m.status_fresh:
        f.append(f"status_fresh={m.status_fresh} (status_age_s {m.status_age_s})")
    return f


def feedback_window_failures(msgs, now: float, age_max_s: float) -> list:
    """Why the owner's HardwareState messages of one time window do not prove live robot feedback ([] = they do).
    msgs = [(receive time, message)] of the OWNING component within the window, oldest first.  Needs: at least two messages, the
    newest at most age_max_s old at `now`, every one trustworthy (feedback_trust_failures) and status_sequence advanced from
    the first to the last (a frozen /joint_states with fresh stamps leaves status_sequence standing, see HardwareState.msg)."""
    if len(msgs) < 2:
        return [f"{len(msgs)} hardware_state message(s) from the owner in the window (need at least 2)"]
    f = []
    for _, m in msgs:
        for x in feedback_trust_failures(m):
            if x not in f:
                f.append(x)
    s0, s1 = int(msgs[0][1].status_sequence), int(msgs[-1][1].status_sequence)
    if s1 <= s0:
        f.append(f"status_sequence did not advance in the window ({s0} -> {s1}): robot feedback frozen")
    age = now - msgs[-1][0]
    if age > age_max_s:
        f.append(f"the newest hardware_state message is {age:.2f} s old (limit {age_max_s:g} s)")
    return f


def query_hardware(node, spin, timeout_s: float = 5.0, service: str = SERVICE):
    """(components, error): ask <controller manager>/list_hardware_components (default SERVICE) using `node`; `spin(dt)` must spin the node."""
    from controller_manager_msgs.srv import ListHardwareComponents
    cli = node.create_client(ListHardwareComponents, service)
    try:
        t0 = time.monotonic()
        while not cli.service_is_ready():
            if time.monotonic() - t0 > timeout_s:
                return None, f"{service} not available within {timeout_s:g} s"
            spin(0.05)
        fut = cli.call_async(ListHardwareComponents.Request())
        while not fut.done():
            if time.monotonic() - t0 > timeout_s:
                return None, f"{service} did not answer within {timeout_s:g} s"
            spin(0.05)
        if fut.exception() is not None:
            return None, f"{service} failed: {fut.exception()}"
        return components_from_response(fut.result()), None
    finally:
        node.destroy_client(cli)
