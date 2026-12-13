"""Shared helpers of the real-path unit tests: a complete real target, good evidence, a fake provider for GuardCore."""
import copy
import dataclasses
import time

import yaml

from vla_hub.robot import targets as T

UUID_A = "11111111-2222-3333-4444-555555555555"
UUID_B = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def real_target(**kw):
    t = T.load_targets(T.DEFAULT_CONFIG)["real"]
    return dataclasses.replace(t, allow_motion=True, ros_domain_id=143, **kw)


def simreal_config(tmp_path, extra=None):
    """A targets file with the committed mock target and `simreal`: the real dual stack config on domain 143, allow_motion true."""
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    sim = copy.deepcopy(raw["targets"]["real"])
    sim.update(ros_domain_id=143, allow_motion=True)
    sim.update(extra or {})
    raw["targets"]["simreal"] = sim
    p = tmp_path / "targets.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def good_ev(tg, now):
    arms = list(tg.arms)
    comps = []
    for a in arms:
        s = tg.arms[a]
        comps.append({"name": s.hardware_component, "type": "system", "class_type": tg.expected_hardware, "state_id": 3, "state": "active",
                      "interfaces": [f"{j}/position" for j in s.joint_names]})
    return {"graph": {"t": now, "nodes": ["/igus_rebel_left", "/igus_rebel_right", "/controller_manager", "/vla_hub_guard"],
                      "traj_pubs": {a: [] for a in arms}, "fjt_clients": {a: [] for a in arms}, "move_clients": {a: [] for a in arms}},
            "hw": {a: {"t": now, "component": tg.arms[a].hardware_component, "failures": [], "move_active": False, "seq_stuck_s": 0.0} for a in arms},
            "joints": {a: {"t": now} for a in arms},
            "status": {a: {"t": now, "goals": {}} for a in arms},
            "controllers": {"t": now, "states": {tg.arms[a].controller: "active" for a in arms}, "error": None},
            "hwcomps": {"t": now, "components": comps, "error": None},
            "description": {"t": now, "ips": {tg.arms[a].hardware_component: tg.arms[a].robot_ips[0] for a in arms}, "error": None},
            "controller": {a: {"t": now, "holding": True, "detail": "controller holding"} for a in arms},
            "other_arm": {a: {"t": now, "deviation_deg": None, "still": True, "detail": ""} for a in arms}}


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class FakeProvider:
    """Stands in for guard.RosEvidence: evidence is built from `ev` mutations, cancels are recorded, status of uuids is scripted."""

    def __init__(self, tg, clock):
        self.tg, self.clock = tg, clock
        self.problem = None
        self.on_cancel = None
        self.mut = []                                   # callables(ev) applied on top of good evidence
        self.status = {a: {} for a in tg.arms}          # arm -> {uuid: status}
        self.seen = {a: {} for a in tg.arms}
        self.cancels = []                               # ("uuid"|"all", arm, uuid)
        self.stand = {"standstill_verified": True, "time_to_standstill_s": 0.4, "travel_after_stop_deg": 0.3, "max_excursion_deg": 0.3,
                      "standstill_detail": "fake"}
        self.lease_started = []
        self.cleared = 0
        self.gen = 1
        self.delivered = True                           # an array was delivered on the current generation (False = a deaf subscription)
        self.holding = True
        self.extra_nodes = ["/replay_episode"]          # the job's own node is on the graph while it runs
        self.cancel_effect = None                       # callable(arm, uuid) run on every cancel_uuid (e.g. mark the goal canceled)

    def spin(self, dt):
        pass

    def evidence(self, now, lease_arm=None):
        ev = good_ev(self.tg, self.clock())
        ev["graph"]["nodes"] += self.extra_nodes
        for a in self.tg.arms:
            ev["status"][a]["goals"] = dict(self.status[a])
        for m in self.mut:
            m(ev)
        return ev

    def uuid_status(self, arm, u):
        return self.seen[arm].get(u), u in self.seen[arm]

    def set_status(self, arm, u, st):
        self.status[arm][u] = st
        self.seen[arm][u] = st

    def active_goals(self, arm):
        return sorted(u for u, s in self.status[arm].items() if s in (1, 2, 3))

    # async graph snapshot (F6): by default complete immediately; `graph_ok` False = incomplete; `graph_pending` True = never completes
    graph_ok = True
    graph_pending = False

    def begin_graph_snapshot(self):
        return 1

    def graph_snapshot_result(self, tok):
        if self.graph_pending:
            return None
        return (True, "") if self.graph_ok else (False, "node /x could not be inspected")

    def status_valid_gen(self, arm, now):
        return True, self.gen

    def status_delivered(self, arm, now=None):
        return bool(self.delivered)

    def controller_holding(self, arm, now):
        return self.holding

    def standstill(self, arm, ref, now):
        return dict(self.stand)

    def cancel_uuid(self, arm, u):
        self.cancels.append(("uuid", arm, u))
        if self.cancel_effect:
            self.cancel_effect(arm, u)

    def cancel_all(self, arm):
        self.cancels.append(("all", arm, None))

    def mark_lease_start(self, arm):
        self.lease_started.append(arm)

    def clear_lease(self):
        self.cleared += 1

    def hardware_summary(self):
        return {"components": [], "ok": True, "detail": "fake", "node_count": 0, "nodes": []}

    def arm_summary(self):
        return {a: {"action_available": True, "joints": None, "joint_age_s": None} for a in self.tg.arms}


class Sink:
    """LineWriter stand-in: records every emitted object."""
    dropped = 0

    def __init__(self):
        self.objs = []

    def emit_obj(self, o, droppable=False):
        self.objs.append(o)

    def events(self, name):
        return [o for o in self.objs if o.get("event") == name]
