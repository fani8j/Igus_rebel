"""The motion lease as a pure, steppable state machine (no ROS, no sockets, injected clock).

One ``LeaseMachine`` lives in the guard.  The guard feeds it events (enable / disable / acquire / hb / release / job gone / stop) and
observations (``tick``), and executes the returned actions.  Nothing here sends anything.

States:  free  ->  leased  ->  free                (release proves a terminal goal and, for a stopped goal, a verified standstill)
                        \\->  settling -> free      (revocation, or a release that does not prove it: cancel by UUID until proven)
`settling` reports itself as "revoked" for REVOKE_WINDOW_S and as "unresolved" afterwards; either way no lease and no enable exist.

Generations: every lease has a strictly increasing ``gen``; a message with another gen is stale and ignored / answered "revoked".
Revocation is irreversible for its generation.  A lease that ends abnormally switches the enable off; the manager switches it off at the end of every job.

Actions returned (tuples):  ("notify", gen, reason)            tell the job its lease is revoked
                            ("cancel_uuid", arm, uuid)          CancelGoal with exactly this goal id
                            ("cancel_all", arm)                 CancelGoal with the zero id (only after the manager's escalate stop)
                            ("report", dict)                    to the manager
"""
from __future__ import annotations

from .authority import ACTIVE_STATUSES, TERMINAL_STATUSES  # noqa: F401  (also re-exported)

HB_TIMEOUT_S = 0.5               # no heartbeat for longer than this while the goal is live -> revoke
FIRST_HB_S = 1.0                 # ... from the grant to the first heartbeat (the engine sends within SEND_DEADLINE_S = 0.25 s)
RELEASE_GRACE_S = 12.0           # the leased goal is terminal: how long the job may take to release (cancel wait + standstill check)
CANCEL_SCHEDULE_S = (0.0, 0.3, 0.6, 1.0)
CANCEL_PERIOD_S = 1.0
STATUS_PROOF_S = 1.0             # after acceptance the leased uuid must show in a status array of the current generation within this
PENDING_RELEASE_S = 2.0           # a proven release waits this long for the status topic to show no active goal
REVOKE_WINDOW_S = 15.0           # "revoked" until this long after the revocation, then "unresolved"
# (a goal id that never showed on the status topic is NOT resolved by elapsed time: see _settle / sender_gone)
SENDER_GONE_QUIET_S = 5.0        # after job_gone: no active goal + controller holding + standstill must hold this long, continuously
ESCALATE_AFTER_S = 1.0           # manager `stop {escalate}`: cancel-all of THAT arm when the goal is still not terminal / the arm not still


def outcome_proof(o: dict | None) -> tuple:
    """(proves_end, needs_standstill, why_not) for the `outcome` of a release.

    Proves a terminal goal: sent false (the job states nothing was transmitted), or a decoded terminal_status 4/5/6.
    A goal that was stopped (cancel_confirmed is not None, or `stopped`), ended CANCELED / ABORTED, or was an anomaly also
    needs `standstill_verified is True`."""
    o = o or {}
    if o.get("sent") is False:
        return True, False, ""
    ts = o.get("terminal_status")
    if ts not in TERMINAL_STATUSES:
        return False, False, f"no decoded terminal status (terminal_status={ts!r}, acceptance_known={o.get('acceptance_known')!r})"
    needs = bool(o.get("stopped")) or o.get("cancel_confirmed") is not None or ts in (5, 6) or bool(o.get("anomaly"))
    if needs and o.get("standstill_verified") is not True:
        return True, True, "the goal was stopped but the standstill is not verified"
    return True, False, ""


class LeaseMachine:
    def __init__(self, clock):
        self.clock = clock
        self.enabled = None              # {"epoch", "arm", "deadline", "ttl_s"}
        self.last_epoch = 0
        self.disabled_reason = None
        self.state = "free"
        self.lease = None
        self.gen = 0
        self.unresolved_since = None
        self.proven = {}                 # arm -> status publisher generation on which status delivery was proven
        self.history = []                # short log of what happened (for status / tests)

    # ------------------------------------------------------------------ small helpers
    @staticmethod
    def accepted(L) -> bool:
        """Was OUR goal accepted by the action server (reported by the engine's heartbeat in phase `run`, shown on the status topic, or stated
        by the job's release)?  From then on a status array MUST exist on the controller's generation.  A RESTORED lease (a restarted
        guard that only found the record) does not know whether the goal was ever accepted: it is treated as accepted (round 5, 1.3: the
        conservative reading), so its settle gate needs a DELIVERED status array on the current generation."""
        return bool(L is not None and (L.get("accepted_t") is not None or L.get("delivery_proven_gen") is not None
                                       or L.get("accepted_unknown") is True
                                       or (L.get("outcome") or {}).get("acceptance_known") is True))

    def status_gate(self, obs: dict, L) -> bool:
        """D1 / F1: the status evidence every release / settle gate rests on.  It must be valid (matched publisher, compatible QoS,
        current); once our own goal was accepted it must also rest on an array DELIVERED on the current generation (an action server
        publishes its status only when a goal changes state, so before our first goal no array can exist: then facts are all there is)."""
        return obs.get("status_valid") is True and (not self.accepted(L) or obs.get("status_delivered") is True)

    def _log(self, s: str):
        self.history.append((self.clock(), s))
        del self.history[:-50]

    def expires_in(self):
        return None if self.enabled is None else max(0.0, self.enabled["deadline"] - self.clock())

    def is_enabled(self, arm=None) -> bool:
        e = self.enabled
        return e is not None and self.clock() < e["deadline"] and (arm is None or e["arm"] == arm)

    # ------------------------------------------------------------------ enable switch
    def enable(self, epoch: int, arm: str, ttl_s: float) -> tuple:
        """(ok, reason).  Refused while a lease exists or anything is unresolved, and for a non-increasing epoch."""
        if self.state != "free":
            return False, f"a lease is {self.state}: not enabling"
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= self.last_epoch:
            return False, f"epoch {epoch!r} is not larger than the last one ({self.last_epoch})"
        if not (isinstance(ttl_s, (int, float)) and 0 < ttl_s <= 3600):
            return False, f"ttl_s {ttl_s!r} out of range"
        self.last_epoch = epoch
        self.enabled = {"epoch": epoch, "arm": arm, "deadline": self.clock() + float(ttl_s), "ttl_s": float(ttl_s)}
        self.disabled_reason = None
        self._log(f"enabled epoch {epoch} arm {arm} ttl {ttl_s:g}")
        return True, ""

    def disable(self, reason: str) -> list:
        """Withdraw the enable.  A live lease is revoked (irreversibly).  Idempotent."""
        acts = []
        if self.enabled is not None:
            self.enabled = None
            self.disabled_reason = reason
            self._log(f"disabled: {reason}")
            acts.append(("report", {"event": "disabled", "reason": reason}))
        elif self.disabled_reason is None:
            self.disabled_reason = reason
        if self.state == "leased":
            acts += self.revoke(f"enable withdrawn: {reason}")
        return acts

    # ------------------------------------------------------------------ the lease
    def acquire(self, arm: str, goal_uuid: str, label: str, authority_ok: bool, authority_detail: str,
                healthy: bool = True, healthy_detail: str = "") -> tuple:
        now = self.clock()
        if self.state != "free":
            return "denied", f"a lease is {self.state} (one lease at a time; unresolved leases block new ones)"
        if self.enabled is None:
            return "denied", f"real motion is not enabled ({self.disabled_reason or 'no enable'})"
        if now >= self.enabled["deadline"]:
            return "denied", "the enable switch has expired"
        if self.enabled["arm"] != arm:
            return "denied", f"enabled for {self.enabled['arm']}, not {arm}"
        if not healthy:
            return "denied", f"the guard is not healthy: {healthy_detail}"
        if not authority_ok:
            return "denied", f"authority check failed: {authority_detail}"
        if not isinstance(goal_uuid, str) or len(goal_uuid) < 32:
            return "denied", "invalid goal uuid"
        self.gen += 1
        self.state = "leased"
        self.lease = {"gen": self.gen, "arm": arm, "uuid": goal_uuid, "label": label, "t_grant": now, "t_hb": now, "seq": None,
                      "hb_seen": False, "phase": None, "el_s": None, "revoked": None, "t_revoke": None, "n_cancel": 0,
                      "next_cancel": None, "terminal_t": None, "escalate": False, "t_escalate": None, "t_first_cancel": None, "last_all": None,
                      "outcome": None, "t_release": None, "stand_since": None, "terminal_seen": False, "terminal_gen": None, "terminal_by_outcome": False, "quiet_since": None, "epoch": self.enabled["epoch"],
                      "reported": False, "announced_unresolved": False, "never_seen_t0": now, "why_unresolved": None}
        self._log(f"lease gen {self.gen} {arm} {label} {goal_uuid}")
        return "granted", self.gen

    def hb(self, gen, seq, phase=None, el_s=None) -> tuple:
        """-> ("ok", gen, seq) | ("revoked", gen, reason)."""
        L = self.lease
        if L is None or gen != L["gen"]:
            return "revoked", gen, "stale generation"
        if L["revoked"]:
            return "revoked", gen, L["revoked"]
        if self.state != "leased" or L["outcome"] is not None:
            return "revoked", gen, "the lease was already released"
        L.update(t_hb=self.clock(), seq=seq, phase=phase, el_s=el_s, hb_seen=True)
        if phase == "run" and L.get("accepted_t") is None:
            L["accepted_t"] = self.clock()                  # F2: the engine reports the acceptance NOW; the delivery-proof timer starts here
        return "ok", gen, seq

    def release(self, gen, outcome: dict, uuid_status=None, active=()) -> list:
        """The job's `released` hook.  Stale generations are ignored."""
        L = self.lease
        acts = []
        if L is None or gen != L["gen"] or self.state == "free":
            return acts
        if L["outcome"] is not None:
            return acts
        L["outcome"], L["t_release"] = dict(outcome or {}), self.clock()
        if self.state == "settling":                       # already revoked: reconciliation continues, the outcome is extra evidence
            return acts
        proves, needs_stand, why = outcome_proof(L["outcome"])
        if proves and not needs_stand:
            # F1: even a proven release becomes free only in tick(): currently VALID status evidence, no active goal, controller holding
            L["pending_release"] = True
            return acts
        L["why_unresolved"] = why or "release does not prove the end of the goal"
        L["terminal_by_outcome"] = L["outcome"].get("terminal_status") in TERMINAL_STATUSES
        L["stand_since"] = self.clock() if needs_stand else None
        return self._start_settling(f"release without proof: {L['why_unresolved']}", acts)

    @staticmethod
    def _outcome_text(o) -> str:
        return f"sent={o.get('sent')} terminal_status={o.get('terminal_status')} cancel_confirmed={o.get('cancel_confirmed')} " \
               f"standstill_verified={o.get('standstill_verified')}"

    def restore(self, arm: str, uuid_text: str, why: str) -> None:
        """F11: a restarted guard found a durable record of a not-free lease: start SETTLING for that uuid (never free)."""
        now = self.clock()
        self.gen += 1
        self.state = "settling"
        self.lease = {"gen": self.gen, "arm": arm, "uuid": uuid_text, "label": "restored", "t_grant": now, "t_hb": now, "seq": None,
                      "hb_seen": False, "phase": None, "el_s": None, "revoked": why, "t_revoke": now, "n_cancel": 0, "next_cancel": now,
                      "terminal_t": None, "escalate": False, "t_escalate": None, "t_first_cancel": None, "last_all": None, "outcome": None,
                      "t_release": None, "stand_since": now, "terminal_seen": False, "terminal_gen": None, "terminal_by_outcome": False,
                      "quiet_since": None, "epoch": 0, "reported": False, "announced_unresolved": False, "never_seen_t0": now,
                      "why_unresolved": None, "accepted_unknown": True}
        self.disabled_reason = why
        self._log(f"restored settling {uuid_text}: {why}")

    def job_gone(self, reason: str) -> list:
        """Socket closed without a release / job pid gone."""
        L = self.lease
        if self.state == "leased" and L is not None and L["outcome"] is None:
            return self.revoke(reason)
        return []

    def revoke(self, reason: str) -> list:
        """Irreversible for the current generation."""
        L = self.lease
        if self.state != "leased" or L is None:
            return []
        L["revoked"] = reason
        acts = [("notify", L["gen"], reason)]
        return self._start_settling(reason, acts)

    def _start_settling(self, reason: str, acts: list) -> list:
        L = self.lease
        now = self.clock()
        self.state = "settling"
        L["t_revoke"] = L["t_revoke"] or now
        L["next_cancel"] = now
        L["stand_since"] = L["stand_since"] or now
        # every lease end switches the enable off
        acts += self.disable(f"lease {L['gen']} ended abnormally: {reason}")
        self._log(f"settling gen {L['gen']}: {reason}")
        return acts

    def _end(self, why: str, free_reason: str) -> list:
        """Lease -> free after a PROVEN end.  The enable stays on (the replay needs a second lease after the approach); the manager
        switches it off at the end of every job, and every abnormal lease end (revocation / unresolved) switches it off here."""
        L = self.lease
        self.state = "free"
        self.unresolved_since = None
        self._log(f"free: {why}")
        return [("report", {"event": "lease_end", "gen": L["gen"], "uuid": L["uuid"], "detail": why, "state": "free",
                            "outcome": L["outcome"]})]

    # ------------------------------------------------------------------ manager commands
    def stop(self, escalate: bool = False) -> tuple:
        """-> (message, actions).  Without a lease (and nothing unresolved) there is no hub motion to stop."""
        if self.state == "free" or self.lease is None:
            return "no hub motion to stop", []
        acts = []
        if self.state == "leased":
            acts += self.revoke("manager stop")
        if escalate:
            self.lease["escalate"] = True
            if self.lease["t_escalate"] is None:
                self.lease["t_escalate"] = self.clock()          # the escalation timer starts HERE, whatever a uuid cancel needs
        return "stopping: cancel by goal id" + (" (cancel-all of that arm after 1 s if needed)" if escalate else ""), acts

    def manager_gone(self) -> list:
        acts = self.disable("manager stdin closed")
        if self.state == "leased":
            acts += self.revoke("manager stdin closed")
        return acts

    # ------------------------------------------------------------------ periodic
    def tick(self, obs: dict) -> list:
        """obs: {"authority_ok": bool, "authority_detail": str, "uuid_status": int|None (latest status of the leased uuid on the
        status topic), "uuid_ever_seen": bool, "active": [uuids active on the leased arm's status topic], "standstill": dict|None
        (result of replay_episode.standstill_eval since `standstill_since`, with the hardware-state window applied)}."""
        now = self.clock()
        acts = []
        # enable ttl
        if self.enabled is not None and now >= self.enabled["deadline"]:
            acts += self.disable("enable switch expired (ttl)")
        L = self.lease
        if self.state == "leased" and L is not None:
            st = obs.get("uuid_status")
            if st in TERMINAL_STATUSES and L["terminal_t"] is None:
                L["terminal_t"] = now
            if L.get("pending_release"):
                if self.status_gate(obs, L) and not list(obs.get("active") or []) and obs.get("controller_holding") is True:
                    return acts + self._end(f"released: {self._outcome_text(L['outcome'])}", free_reason="lease released")
                if now - L["t_release"] > PENDING_RELEASE_S:
                    L["why_unresolved"] = (f"no valid status evidence / controller not holding / goal active after the release "
                                           f"(status_valid={obs.get('status_valid')}, delivered={obs.get('status_delivered')}, holding={obs.get('controller_holding')}, "
                                           f"active={sorted(obs.get('active') or [])})")
                    return acts + self._start_settling(f"release without proof: {L['why_unresolved']}", [])
                return acts
            if not obs.get("authority_ok", False):
                return acts + self.revoke(f"authority check failed: {obs.get('authority_detail')}")
            # F2: positive proof of status delivery on the current generation (the leased uuid must be RECEIVED in a status array)
            gen = obs.get("status_gen")
            # F2: the proof is owed from the ACCEPTANCE on, whatever phase the heartbeats report afterwards (a job that keeps sending
            # `stopping` / `accept` cannot dodge it); the timer starts at the acceptance, and again at a change of generation
            if L.get("accepted_t") is not None and L.get("delivery_proven_gen") != gen:
                if obs.get("status_valid") is True and obs.get("uuid_status") is not None:
                    self.proven[L["arm"]] = gen
                    L["delivery_proven_gen"] = gen
                    L["proof_t0"] = None
                else:
                    if not L.get("proof_gen_set") or L.get("proof_gen") != gen:
                        first = L.get("delivery_proven_gen") is None and not L.get("proof_gen_set")     # never proven yet: owed since the acceptance
                        L["proof_gen_set"], L["proof_gen"] = True, gen
                        L["proof_t0"] = L["accepted_t"] if first else now
                    if now - L["proof_t0"] > STATUS_PROOF_S and L["terminal_t"] is None:
                        return acts + self.revoke(f"status delivery not proven: the leased goal did not appear in a status array of the "
                                                  f"current controller generation within {STATUS_PROOF_S:g} s of its acceptance")
            if L["terminal_t"] is not None:
                if L["outcome"] is None and now - L["terminal_t"] > RELEASE_GRACE_S:
                    return acts + self.revoke(f"the goal ended but the job did not release for {RELEASE_GRACE_S:g} s")
            else:
                limit = HB_TIMEOUT_S if L["hb_seen"] else FIRST_HB_S
                if now - L["t_hb"] > limit:
                    return acts + self.revoke(f"no heartbeat for {now - L['t_hb']:.2f} s (limit {limit:g} s)")
        if self.state == "settling" and L is not None:
            acts += self._settle(obs, now)
        return acts

    def _settle(self, obs: dict, now: float) -> list:
        L, acts = self.lease, []
        st = obs.get("uuid_status")
        valid, gen = self.status_gate(obs, L), obs.get("status_gen")          # D1 / F1: after our goal was accepted: a DELIVERED array
        if (L["outcome"] or {}).get("terminal_status") in TERMINAL_STATUSES:
            L["terminal_by_outcome"] = True                         # the job's own decoded result: stays valid evidence
        if st in TERMINAL_STATUSES and valid:                       # E4: status evidence counts only while the source is valid ...
            L["terminal_seen"], L["terminal_gen"] = True, gen
        # ... and only in the publisher generation it was seen in; after a replacement the uuid is "never seen in this generation"
        terminal_ok = L["terminal_by_outcome"] or (L["terminal_seen"] and valid and L["terminal_gen"] == gen)
        holding = obs.get("controller_holding") is True            # E3/E4: the arm's controller must be holding
        stand = obs.get("standstill") or {}
        stand_ok = stand.get("standstill_verified") is True
        active = list(obs.get("active") or [])
        elapsed = now - L["t_revoke"]
        L["facts"] = self._facts(obs, L, terminal_ok, valid, holding, stand, active)
        # cancel by uuid (repeated) until the uuid shows terminal
        if not terminal_ok and L["next_cancel"] is not None and now >= L["next_cancel"]:
            L["n_cancel"] += 1
            L["t_first_cancel"] = L["t_first_cancel"] or now
            acts.append(("cancel_uuid", L["arm"], L["uuid"]))
            L["next_cancel"] = L["t_revoke"] + (CANCEL_SCHEDULE_S[L["n_cancel"]] if L["n_cancel"] < len(CANCEL_SCHEDULE_S)
                                                else CANCEL_SCHEDULE_S[-1] + (L["n_cancel"] - len(CANCEL_SCHEDULE_S) + 1) * CANCEL_PERIOD_S)
        if L["escalate"] and L["t_escalate"] is not None and now - L["t_escalate"] >= ESCALATE_AFTER_S \
                and (not terminal_ok or not stand_ok or not holding) and (L["last_all"] is None or now - L["last_all"] >= 1.0):
            L["last_all"] = now
            acts.append(("cancel_all", L["arm"]))
        # A uuid never seen terminal may only stop being covered when the SENDER can no longer submit it: the job released saying it
        # never sent (it left run_goal without a send), or the job process is verified gone (obs["job_gone"]: closed socket AND
        # dead pid).  Elapsed time alone is never evidence: a paused job can still transmit the goal later.
        released_unsent = (L["outcome"] or {}).get("sent") is False
        job_gone = bool(obs.get("job_gone"))
        never_seen_ok = (not terminal_ok) and (released_unsent or job_gone)
        base = stand_ok and not active and holding and valid          # F1: status evidence must be CURRENTLY valid on every path
        quiet_ok = True
        if never_seen_ok and job_gone and not released_unsent:
            # a request already in transit could still be accepted shortly after the sender died: the conditions must hold
            # continuously for SENDER_GONE_QUIET_S before the lease is free
            if base:
                L["quiet_since"] = L["quiet_since"] if L["quiet_since"] is not None else now
            else:
                L["quiet_since"] = None
            quiet_ok = L["quiet_since"] is not None and now - L["quiet_since"] >= SENDER_GONE_QUIET_S
        done = (terminal_ok or never_seen_ok) and base and quiet_ok
        if done:
            rep = {"event": "revoked", "reason": L["revoked"] or L["why_unresolved"], "gen": L["gen"], "uuid": L["uuid"],
                   "terminal_seen": bool(terminal_ok), "never_seen_sender_gone": bool(never_seen_ok),
                   "standstill_verified": True, "time_to_standstill_s": stand.get("time_to_standstill_s"),
                   "travel_after_stop_deg": stand.get("travel_after_stop_deg"), "max_excursion_deg": stand.get("max_excursion_deg"),
                   "elapsed_s": elapsed, "state": "free", "revoked_by_guard": bool(L["revoked"])}
            was_unres = self.unresolved_since is not None
            self.state, self.unresolved_since = "free", None
            self._log(f"free after settling ({elapsed:.1f} s)")
            acts.append(("report", rep))
            if was_unres:
                acts.append(("report", {"event": "unresolved_cleared", "gen": L["gen"], "uuid": L["uuid"]}))
            return acts
        if elapsed >= REVOKE_WINDOW_S and not L["announced_unresolved"]:
            L["announced_unresolved"] = True
            self.unresolved_since = now
            detail = f"goal {L['uuid']} on {L['arm']}: " + self.facts_text(L["facts"])
            acts.append(("report", {"event": "unresolved", "detail": detail, "goal_uuid": L["uuid"], "since": now, "gen": L["gen"],
                                    "arm": L["arm"], "reason": L["revoked"] or L["why_unresolved"], "terminal_seen": bool(terminal_ok),
                                    "standstill_verified": stand_ok, "travel_after_stop_deg": stand.get("travel_after_stop_deg"),
                                    "time_to_standstill_s": stand.get("time_to_standstill_s")}))
        return acts

    @staticmethod
    def _facts(obs: dict, L, terminal_ok, gate_ok, holding, stand, active) -> dict:
        """The settle conditions as they were at the last settle tick (round 5, 1.2): what is not met is named in `unresolved`."""
        o = L.get("outcome") or {}
        if o.get("sent") is False:
            sender = "the job released saying it never sent the goal"
        elif obs.get("job_gone"):
            sender = "the job process is gone (socket closed and pid dead)"
        elif L.get("accepted_unknown") and L.get("label") == "restored":
            sender = "unknown (restored lease: the sender is not proven gone)"
        else:
            sender = "not proven gone"
        return {"terminal_seen": bool(terminal_ok), "status_valid": obs.get("status_valid") is True,
                "status_delivered": obs.get("status_delivered") is True, "status_gate_ok": bool(gate_ok),
                "controller_holding": bool(holding), "standstill_verified": stand.get("standstill_verified") is True,
                "standstill_detail": stand.get("standstill_detail"), "sender": sender, "active": sorted(active),
                "delivery_required": bool(LeaseMachine.accepted(L))}

    @staticmethod
    def facts_text(f: dict) -> str:
        if not f:
            return "no settle observation yet"
        return (f"terminal_seen={f['terminal_seen']} status_valid={f['status_valid']} status_delivered={f['status_delivered']}"
                f"{' (required: the goal was or may have been accepted)' if f.get('delivery_required') else ''} "
                f"controller_holding={f['controller_holding']} standstill_verified={f['standstill_verified']} "
                f"({f.get('standstill_detail')}) sender: {f['sender']}; active goals {f['active']}")

    # ------------------------------------------------------------------ views
    @property
    def unresolved(self):
        L = self.lease
        if self.state != "settling" or L is None or self.unresolved_since is None:
            return None
        facts = L.get("facts") or {}
        return {"detail": f"goal {L['uuid']} on {L['arm']} is not proven ended and the arm not proven still "
                          f"({L['revoked'] or L['why_unresolved']}); {self.facts_text(facts)}", "goal_uuid": L["uuid"],
                "since": self.unresolved_since, "arm": L["arm"], "facts": facts}

    def standstill_ref(self):
        """Monotonic time since which the guard must measure standstill (None = not needed now)."""
        L = self.lease
        return L["stand_since"] if self.state == "settling" and L is not None else None

    def lease_view(self):
        L = self.lease
        if L is None or self.state == "free":
            return None
        return {"gen": L["gen"], "arm": L["arm"], "uuid": L["uuid"], "label": L["label"], "state": self.state,
                "revoked": L["revoked"], "phase": L["phase"], "el_s": L["el_s"], "age_s": self.clock() - L["t_grant"],
                "hb_age_s": self.clock() - L["t_hb"], "n_cancel": L["n_cancel"]}

    def active_uuid(self):
        L = self.lease
        return L["uuid"] if L is not None and self.state != "free" else None
