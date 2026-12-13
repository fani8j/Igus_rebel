"""The lease state machine with an injected clock: grant, heartbeat timeout, irreversible revocation, release outcomes -> FREE or
UNRESOLVED, re-acquire forbidden while unresolved, stale generations, one lease at a time."""
import pytest

from vla_hub.robot import lease as L

from support import UUID_A, UUID_B, Clock

OK = {"authority_ok": True, "authority_detail": "", "controller_holding": True, "status_valid": True, "status_delivered": True, "status_gen": 1}
STAND_OK = {"standstill_verified": True, "time_to_standstill_s": 0.4, "travel_after_stop_deg": 0.2, "max_excursion_deg": 0.2}
STAND_BAD = {"standstill_verified": False, "standstill_detail": "still moving"}
PROVEN = {"sent": True, "acceptance_known": True, "terminal_status": 4, "cancel_confirmed": None, "standstill_verified": None, "stopped": False}


def machine(enable=True):
    c = Clock()
    m = L.LeaseMachine(c)
    if enable:
        assert m.enable(1, "arm_left", 600) == (True, "")
    return m, c


def grant(m, uuid=UUID_A, arm="arm_left"):
    r = m.acquire(arm, uuid, "replay", True, "")
    assert r[0] == "granted", r
    return r[1]


def kinds(acts):
    return [a[0] for a in acts]


def test_grant_requires_enable_arm_authority_health_and_a_free_machine():
    m, c = machine(enable=False)
    assert m.acquire("arm_left", UUID_A, "x", True, "")[0] == "denied"                       # not enabled
    m.enable(1, "arm_left", 600)
    assert "enabled for arm_left" in m.acquire("arm_right", UUID_A, "x", True, "")[1]
    assert "authority check failed: boom" in m.acquire("arm_left", UUID_A, "x", False, "boom")[1]
    assert "not healthy" in m.acquire("arm_left", UUID_A, "x", True, "", healthy=False, healthy_detail="stalled")[1]
    assert m.acquire("arm_left", "short", "x", True, "")[0] == "denied"
    gen = grant(m)
    assert gen == 1 and m.state == "leased"
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"                       # two leases impossible
    c.advance(601)
    m2, c2 = machine()
    c2.advance(601)
    assert "expired" in m2.acquire("arm_left", UUID_A, "x", True, "")[1]


def test_epoch_must_increase_and_enable_is_refused_while_a_lease_exists():
    m, c = machine()
    assert m.enable(1, "arm_left", 10)[0] is False and m.enable(0, "arm_left", 10)[0] is False and m.enable(True, "arm_left", 10)[0] is False
    assert m.enable(2, "arm_left", 10)[0] is True
    grant(m)
    assert "lease" in m.enable(3, "arm_left", 10)[1]
    m2, _ = machine()
    assert m2.enable(2, "arm_left", 0)[0] is False and m2.enable(2, "arm_left", 7200)[0] is False


def test_heartbeats_keep_the_lease_and_a_missing_one_revokes_it_irreversibly():
    m, c = machine()
    gen = grant(m)
    for i in range(10):
        c.advance(0.2)
        assert m.hb(gen, i, "run", 0.2 * i) == ("ok", gen, i)
        assert m.tick({**OK, "uuid_status": 2}) == []
    c.advance(0.51)
    acts = m.tick(OK)
    assert m.state == "settling" and "notify" in kinds(acts) and "no heartbeat" in m.lease["revoked"]
    assert m.hb(gen, 99) == ("revoked", gen, m.lease["revoked"])                              # irreversible for that generation
    assert m.enabled is None and "ended abnormally" in m.disabled_reason                       # the enable goes off with it


def test_the_first_heartbeat_gets_a_longer_allowance_than_later_ones():
    m, c = machine()
    gen = grant(m)
    c.advance(0.9)
    assert m.tick(OK) == [] and m.state == "leased"
    c.advance(0.2)
    assert m.state == "leased" and "notify" in kinds(m.tick(OK))


def test_stale_generation_is_ignored_and_answered_revoked():
    m, c = machine()
    gen = grant(m)
    assert m.hb(gen + 1, 1)[0] == "revoked" and m.hb(gen - 1, 1)[0] == "revoked"
    assert m.release(gen + 5, PROVEN) == [] and m.state == "leased"


@pytest.mark.parametrize("why,fault", [
    ("authority", lambda m: m.tick({"authority_ok": False, "authority_detail": "forbidden_nodes: /dual_cut_coordinator"})),
    ("job socket closed", lambda m: m.job_gone("job socket closed without a release")),
    ("manager stop", lambda m: m.stop(escalate=False)[1]),
    ("enable withdrawn", lambda m: m.disable("operator")),
    ("manager gone", lambda m: m.manager_gone()),
])
def test_every_revocation_cause(why, fault):
    m, c = machine()
    gen = grant(m)
    acts = fault(m)
    assert m.state == "settling" and "notify" in kinds(acts), why
    assert m.hb(gen, 1)[0] == "revoked" and m.enabled is None
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"                       # no new lease while settling


def test_cancel_by_uuid_schedule_then_every_second_until_the_uuid_is_terminal():
    m, c = machine()
    gen = grant(m)
    m.revoke("test")
    t0 = c()
    seen = []
    for step in range(0, 1000):
        acts = m.tick({**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A], "standstill": STAND_BAD})
        for a in acts:
            if a[0] == "cancel_uuid":
                assert a[1:] == ("arm_left", UUID_A)
                seen.append(round(c() - t0, 2))
        c.advance(0.01)
        if c() - t0 > 6.0:
            break
    assert [abs(a - b) < 0.03 for a, b in zip(seen[:4], [0.0, 0.3, 0.6, 1.0])] == [True] * 4
    assert all(abs((b - a) - 1.0) < 0.03 for a, b in zip(seen[3:], seen[4:])) and len(seen) >= 8
    # once the uuid is seen terminal, no further cancel
    n = len(seen)
    acts = m.tick({**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_BAD})
    c.advance(2.0)
    acts += m.tick({**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_BAD})
    assert "cancel_uuid" not in kinds(acts)


def test_never_seen_is_not_resolved_by_elapsed_time_only_by_a_gone_sender():
    """D1: a paused job may still transmit the goal: 30 s (or 1000 s) of silence never retires the cover."""
    m, c = machine()
    gen = grant(m)
    m.revoke("test")
    obs = {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": False}
    cancels = []
    for _ in range(2000):                                                                  # 200 s
        cancels += [a for a in m.tick(obs) if a[0] == "cancel_uuid"]
        c.advance(0.1)
    assert m.state == "settling" and m.unresolved is not None
    late = [x for x in cancels]
    assert len(late) >= 190 and all(a[2] == UUID_A for a in late)                         # still cancelling every second, "forever"
    gone = {**obs, "job_gone": True}                                                      # positive evidence: socket closed AND pid dead
    acts = m.tick(gone)
    assert m.state == "settling"                                                          # E4: not yet: 5 s of quiet first
    acts = []
    for _ in range(60):
        c.advance(0.1)
        acts += m.tick(gone)
        if m.state == "free":
            break
    rep = [a[1] for a in acts if a[0] == "report" and a[1]["event"] == "revoked"][0]
    assert m.state == "free" and rep["never_seen_sender_gone"] is True
    # ... but job_gone alone is not enough without the other conditions
    m2, c2 = machine()
    grant(m2)
    m2.revoke("test")
    m2.tick({**obs, "job_gone": True, "standstill": STAND_BAD})
    assert m2.state == "settling"
    m2.tick({**obs, "job_gone": True, "active": [UUID_B]})
    assert m2.state == "settling"


def test_never_seen_is_resolved_by_a_release_that_says_nothing_was_sent():
    m, c = machine()
    gen = grant(m)
    m.revoke("hb")
    m.release(gen, {"sent": False}, active=[])
    m.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": False})
    assert m.state == "free"
    m2, c2 = machine()
    g2 = grant(m2)
    m2.revoke("hb")
    m2.release(g2, {"sent": True, "terminal_status": None, "acceptance_known": False}, active=[])     # claims a send: not enough
    m2.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": False})
    assert m2.state == "settling"


def test_escalation_timer_starts_at_the_stop_even_when_the_goal_is_already_terminal():
    """D3: terminal before the first cancel, arm still moving: cancel-all after 1 s, repeated every 1 s until standstill verified."""
    m, c = machine()
    grant(m)
    t0 = c()
    m.stop(escalate=True)
    obs = {**OK, "uuid_status": 4, "uuid_ever_seen": True, "active": [], "standstill": STAND_BAD}
    alls = []
    for _ in range(45):
        alls += [round(c() - t0, 2) for a in m.tick(obs) if a[0] == "cancel_all"]
        c.advance(0.1)
    assert "cancel_uuid" not in kinds(m.tick(obs)) and alls and abs(alls[0] - 1.0) < 0.11
    assert all(abs((b - a) - 1.0) < 0.11 for a, b in zip(alls, alls[1:])) and len(alls) >= 3
    m.tick({**obs, "standstill": STAND_OK})
    assert m.state == "free"


def test_a_uuid_that_was_seen_but_vanished_is_not_terminal():
    m, c = machine()
    grant(m)
    m.revoke("test")
    obs = {**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}   # last seen EXECUTING, absent now
    for _ in range(400):
        m.tick(obs)
        c.advance(0.1)
    assert m.state == "settling"
    assert m.unresolved is not None and m.unresolved["goal_uuid"] == UUID_A


def test_revocation_resolves_to_free_only_with_terminal_standstill_and_no_active_goal():
    base = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}
    for bad in ({"standstill": STAND_BAD}, {"active": [UUID_B]}, {"uuid_status": 3}):
        m, c = machine()
        grant(m)
        m.revoke("test")
        m.tick({**base, **bad})
        assert m.state == "settling", bad
    m, c = machine()
    grant(m)
    m.revoke("test")
    acts = m.tick(base)
    rep = [a[1] for a in acts if a[0] == "report"][-1]
    assert m.state == "free" and rep["event"] == "revoked" and rep["standstill_verified"] and rep["terminal_seen"]
    assert rep["time_to_standstill_s"] == 0.4 and rep["travel_after_stop_deg"] == 0.2
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"                       # the enable went off with the revocation
    m.enable(2, "arm_left", 600)
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "granted"


def test_unresolved_after_15_s_blocks_everything_and_clears_only_when_proven():
    m, c = machine()
    grant(m)
    m.revoke("test")
    obs = {**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A], "standstill": STAND_BAD}
    reports = []
    for _ in range(200):
        reports += [a[1] for a in m.tick(obs) if a[0] == "report"]
        c.advance(0.1)
    un = [r for r in reports if r["event"] == "unresolved"]
    assert len(un) == 1 and un[0]["goal_uuid"] == UUID_A and m.unresolved["goal_uuid"] == UUID_A
    assert m.enable(2, "arm_left", 600)[0] is False                                           # no enable
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"                       # no lease
    done = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}
    acts = m.tick(done)
    assert m.state == "free" and "unresolved_cleared" in [a[1]["event"] for a in acts if a[0] == "report"] and m.unresolved is None
    assert m.enable(2, "arm_left", 600)[0] is True


def test_escalate_cancel_all_only_after_one_second_and_only_for_that_arm():
    m, c = machine()
    grant(m)
    msg, acts = m.stop(escalate=True)
    assert "cancel by goal id" in msg
    obs = {**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A], "standstill": STAND_BAD}
    alls = []
    for _ in range(40):
        for a in m.tick(obs):
            if a[0] == "cancel_all":
                alls.append((round(c() - 1000.0, 2), a))
        c.advance(0.05)
    assert alls and alls[0][0] >= 1.0 and all(a[1] == ("cancel_all", "arm_left") for a in alls)
    # without escalate there is never a cancel-all
    m2, c2 = machine()
    grant(m2)
    m2.stop(escalate=False)
    for _ in range(100):
        assert "cancel_all" not in kinds(m2.tick(obs))
        c2.advance(0.1)


def test_stop_without_a_lease_does_nothing():
    m, c = machine()
    msg, acts = m.stop(escalate=True)
    assert msg == "no hub motion to stop" and acts == [] and m.state == "free" and m.enabled is not None


# ------------------------------------------------------------------ release outcomes
@pytest.mark.parametrize("outcome,active,expect_free", [
    ({"sent": False}, [], True),                                                                                        # nothing was sent
    (PROVEN, [], True),                                                                                                  # SUCCEEDED
    ({**PROVEN, "terminal_status": 5, "cancel_confirmed": True, "standstill_verified": True, "stopped": True}, [], True),  # stopped, verified
    ({**PROVEN, "terminal_status": 5, "cancel_confirmed": True, "standstill_verified": False, "stopped": True}, [], False),
    ({**PROVEN, "terminal_status": 5, "cancel_confirmed": True, "standstill_verified": None, "stopped": True}, [], False),
    ({**PROVEN, "terminal_status": None, "acceptance_known": False}, [], False),                                         # fate unknown
    ({"sent": True, "terminal_status": None}, [], False),
    ({**PROVEN, "terminal_status": 6}, [], False),                                                                       # ABORTED without proof of standstill
    ({**PROVEN, "anomaly": True}, [], False),
    ({**PROVEN, "terminal_status": 7}, [], False),                                                                       # not a terminal code
])
def test_release_outcome_free_or_unresolved(outcome, active, expect_free):
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1)
    acts = m.release(gen, outcome, active=active)
    if expect_free:
        assert m.state == "leased"                                                    # F1: free only through tick() with valid evidence
        acts = m.tick({**OK, "uuid_status": 4, "active": []})
        assert m.state == "free" and "revoked" not in [a[1].get("event") for a in acts if a[0] == "report"]
        assert m.enabled is not None                                                      # a proven release keeps the enable (replay needs a 2nd lease)
    else:
        assert m.state == "settling" and m.enabled is None                                # settling; the enable goes off
        assert m.hb(gen, 2)[0] == "revoked"


def test_proven_release_waits_for_the_status_topic_to_show_no_active_goal():
    m, c = machine()
    gen = grant(m)
    m.release(gen, PROVEN, active=[UUID_A])
    assert m.state == "leased" and m.lease["pending_release"]
    acts = m.tick({**OK, "active": [UUID_A], "uuid_status": 2})
    assert m.state == "leased" and acts == []
    c.advance(0.5)
    m.tick({**OK, "active": [], "uuid_status": 4})
    assert m.state == "free"
    # the status topic never catches up -> unresolved path after 2 s
    m2, c2 = machine()
    g2 = grant(m2)
    m2.release(g2, PROVEN, active=[UUID_A])
    c2.advance(2.1)
    m2.tick({**OK, "active": [UUID_A], "uuid_status": 2})
    assert m2.state == "settling"


def test_unproven_release_measures_standstill_itself_and_can_still_free():
    m, c = machine()
    gen = grant(m)
    o = {**PROVEN, "terminal_status": 5, "cancel_confirmed": True, "standstill_verified": False, "stopped": True}
    m.release(gen, o, active=[])
    assert m.state == "settling" and m.standstill_ref() is not None
    acts = m.tick({**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK})
    assert m.state == "free"


def test_release_after_revocation_is_extra_evidence_only():
    m, c = machine()
    gen = grant(m)
    m.revoke("hb")
    m.release(gen, PROVEN, active=[])
    assert m.state == "settling"
    m.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK})
    assert m.state == "free"                                                                # the outcome's decoded terminal status counts


def test_no_heartbeat_revocation_is_waived_once_the_goal_is_terminal_but_not_for_long():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1)
    obs = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": []}
    m.tick(obs)
    c.advance(5.0)                                                                           # the engine is cancelling / verifying standstill
    assert m.tick(obs) == [] and m.state == "leased"
    c.advance(8.0)
    acts = m.tick(obs)
    assert m.state == "settling" and "did not release" in m.lease["revoked"]


def test_ttl_expiry_disables_and_revokes_a_live_lease():
    m, c = machine()
    m.enable(2, "arm_left", 1.0)
    gen = grant(m)
    m.hb(gen, 1)
    c.advance(1.1)
    m.hb(gen, 2)
    acts = m.tick(OK)
    assert m.state == "settling"                                                                # F12: the state AND the reason (the old line let `or` win)
    assert "ttl" in m.disabled_reason and "expired" in m.disabled_reason and m.enabled is None
    assert m.lease["revoked"] and "enable withdrawn" in m.lease["revoked"] and "ttl" in m.lease["revoked"]


GONE = {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": True}


def test_after_job_gone_the_quiet_condition_must_hold_continuously_for_5_s():
    m, c = machine()
    grant(m)
    m.revoke("x")
    t0 = c()
    m.tick(GONE)
    for _ in range(40):                                                                   # 4 s quiet
        c.advance(0.1)
        m.tick(GONE)
    assert m.state == "settling"
    c.advance(0.1)
    m.tick({**GONE, "active": [UUID_B]})                                                  # a request in transit gets accepted: resets
    for _ in range(45):
        c.advance(0.1)
        m.tick(GONE)
    assert m.state == "settling"                                                          # 4.5 s since the reset
    for _ in range(10):
        c.advance(0.1)
        m.tick(GONE)
    assert m.state == "free"
    m2, c2 = machine()
    grant(m2)
    m2.revoke("x")
    for _ in range(100):
        c2.advance(0.1)
        m2.tick({**GONE, "controller_holding": False})                                    # controller not holding: never free
    assert m2.state == "settling"


def test_terminal_status_is_bound_to_the_status_generation_and_to_valid_evidence_e4():
    m, c = machine()
    grant(m)
    m.revoke("x")
    term = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_BAD, "status_gen": 1}
    m.tick(term)                                                                          # terminal seen in generation 1
    assert m.lease["terminal_seen"] and m.state == "settling"
    # the status publisher is replaced: the generation changes, evidence is invalid for now -> no conclusion
    m.tick({**term, "uuid_status": None, "uuid_ever_seen": False, "standstill": STAND_OK, "status_valid": False, "status_gen": 2})
    assert m.state == "settling"
    # valid again in generation 2, but the old terminal was seen in generation 1: "never seen in this generation" -> needs sender gone
    m.tick({**term, "uuid_status": None, "uuid_ever_seen": False, "standstill": STAND_OK, "status_gen": 2})
    assert m.state == "settling"
    cancels = [a for a in m.tick({**term, "uuid_status": None, "standstill": STAND_OK, "status_gen": 2}) if a[0] == "cancel_uuid"]
    c.advance(1.1)
    assert [a for a in m.tick({**term, "uuid_status": None, "standstill": STAND_OK, "status_gen": 2}) if a[0] == "cancel_uuid"]   # covering again
    # terminal seen again in the new generation, with valid evidence + holding + standstill: free
    m.tick({**term, "standstill": STAND_OK, "status_gen": 2})
    assert m.state == "free"


def test_the_jobs_own_decoded_terminal_status_survives_a_status_source_replacement():
    m, c = machine()
    gen = grant(m)
    m.revoke("hb")
    m.release(gen, {"sent": True, "terminal_status": 5, "acceptance_known": True, "cancel_confirmed": True, "standstill_verified": True, "stopped": True}, active=[])
    m.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "status_valid": False, "status_gen": 7})
    assert m.state == "settling"                                                         # F1/F12: invalid status evidence: NOT free
    m.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "status_gen": 7})
    assert m.state == "free"


def test_settling_needs_the_controller_holding_even_when_everything_else_is_proven():
    m, c = machine()
    grant(m)
    m.revoke("x")
    obs = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}
    m.tick({**obs, "controller_holding": False})
    assert m.state == "settling"
    m.tick(obs)
    assert m.state == "free"


@pytest.mark.parametrize("path", ["settling_terminal", "dead_sender", "released_unsent", "normal_release"])
def test_every_path_to_free_needs_currently_valid_status_evidence_f1(path):
    """A publisher disappearance clears the goal map ("no active goal" is vacuous): with status invalid the lease stays not-free."""
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "accept", 0.0)
    base = {**OK, "uuid_status": 5, "uuid_ever_seen": True, "active": [], "standstill": STAND_OK}
    if path == "normal_release":
        m.release(gen, PROVEN, active=[])
        for _ in range(60):
            c.advance(0.1)
            m.tick({**base, "status_valid": False})
        assert m.state != "free"
        return
    m.revoke("x")
    if path == "released_unsent":
        m.release(gen, {"sent": False}, active=[])
    obs = {**base, "status_valid": False}
    if path == "dead_sender":
        obs.update(uuid_status=None, uuid_ever_seen=False, job_gone=True)
    elif path == "released_unsent":
        obs.update(uuid_status=None, uuid_ever_seen=False)
    for _ in range(100):
        c.advance(0.1)
        m.tick(obs)
    assert m.state == "settling"
    for _ in range(100):                                                                  # evidence valid again: now it concludes
        c.advance(0.1)
        m.tick({**obs, "status_valid": True})
    assert m.state == "free"


def test_status_delivery_must_be_proven_after_the_acceptance_f2():
    m, c = machine()
    gen = grant(m)
    m.hb(gen, 1, "run", 0.1)
    obs = {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": []}
    for _ in range(9):
        c.advance(0.1)
        m.hb(gen, 2, "run", 0.2)
        assert m.tick(obs) == [] and m.state == "leased"
    c.advance(0.3)
    m.hb(gen, 3, "run", 0.3)
    acts = m.tick(obs)
    assert m.state == "settling" and "status delivery not proven" in m.lease["revoked"]
    # proven on a generation: remembered; another generation must be proven again
    m2, c2 = machine()
    g2 = grant(m2)
    m2.hb(g2, 1, "run", 0.1)
    m2.tick({**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A]})
    assert m2.proven["arm_left"] == 1
    for _ in range(30):                                                                   # 3 s: no further proof needed on generation 1
        c2.advance(0.1)
        m2.hb(g2, 2, "run", 0.5)
        m2.tick({**OK, "uuid_status": 2, "uuid_ever_seen": True, "active": [UUID_A]})
    assert m2.state == "leased"
    for _ in range(9):                                                                    # the publisher is replaced: generation 2, goal not in any array
        c2.advance(0.1)
        m2.hb(g2, 3, "run", 0.6)
        m2.tick({**OK, "status_gen": 2, "uuid_status": None, "uuid_ever_seen": False, "active": []})
    assert m2.state == "leased"
    c2.advance(0.3)
    m2.hb(g2, 4, "run", 0.7)
    m2.tick({**OK, "status_gen": 2, "uuid_status": None, "uuid_ever_seen": False, "active": []})
    assert m2.state == "settling" and "not proven" in m2.lease["revoked"]


def test_a_restored_lease_starts_settling_not_free_f11():
    m, c = machine(enable=False)
    m.restore("arm_left", UUID_A, "guard restarted")
    assert m.state == "settling" and m.enabled is None and m.lease["uuid"] == UUID_A
    assert m.acquire("arm_left", UUID_B, "x", True, "")[0] == "denied"
    acts = m.tick({**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": False})
    assert "cancel_uuid" in kinds(acts) and m.state == "settling"                          # covering the restored uuid
    gone = {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": True}
    for _ in range(60):
        c.advance(0.1)
        m.tick(gone)
    assert m.state == "free"


def test_each_lease_needs_its_own_status_delivery_proof_f2():
    m, c = machine()
    gen = grant(m)
    m.proven["arm_left"] = OK["status_gen"]  # an earlier lease proved this publisher
    m.hb(gen, 1, "run", 0.1)
    obs = {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": []}
    m.tick(obs)
    for i in range(12):
        c.advance(0.1)
        m.hb(gen, i + 2, "run", 0.2)
        m.tick(obs)
    assert m.state == "settling"
    assert "status delivery not proven" in m.lease["revoked"]


# ---------------------------------------------------------------- round 5: restored lease is accepted-unknown (1.3), unresolved names the unmet condition (1.2)
def _restored_gone_obs(**over):
    return {**OK, "uuid_status": None, "uuid_ever_seen": False, "active": [], "standstill": STAND_OK, "job_gone": True, **over}


def test_a_restored_lease_needs_a_delivered_status_array_to_settle_round5():
    m, c = machine(enable=False)
    m.restore("arm_left", UUID_A, "guard restarted")
    graph_only = _restored_gone_obs(status_delivered=False)             # facts say fine, but no array was ever delivered on this generation
    for _ in range(300):                                                  # 30 s: far beyond SENDER_GONE_QUIET_S
        c.advance(0.1)
        m.tick(graph_only)
    assert m.state == "settling", "graph-only evidence must not free a restored lease"
    for _ in range(80):
        c.advance(0.1)
        m.tick(_restored_gone_obs(status_delivered=True))
    assert m.state == "free"


def test_the_unresolved_detail_names_every_settle_fact_round5():
    m, c = machine(enable=False)
    m.restore("arm_left", UUID_A, "guard restarted")
    obs = _restored_gone_obs(status_delivered=False, controller_holding=False, standstill=STAND_BAD, job_gone=False)
    for _ in range(170):
        c.advance(0.1)
        m.tick(obs)
    u = m.unresolved
    assert u is not None
    d = u["detail"]
    for needle in ("terminal_seen=False", "status_valid=True", "status_delivered=False", "controller_holding=False",
                   "standstill_verified=False", "still moving", "sender:", "restored"):
        assert needle in d, (needle, d)
    assert u["facts"]["status_delivered"] is False and u["facts"]["controller_holding"] is False
    assert u["facts"]["standstill_detail"] == "still moving"
