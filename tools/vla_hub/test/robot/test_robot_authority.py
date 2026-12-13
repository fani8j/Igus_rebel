"""Authority evaluation as a pure function: every forbidden situation maps to a NAMED failed check."""
import pytest

from vla_hub.robot import authority as A

from support import UUID_A, UUID_B, good_ev, real_target

TG = real_target()
NOW = 1000.0


def ev(*muts):
    e = good_ev(TG, NOW)
    for m in muts:
        m(e)
    return e


def run(e, **kw):
    kw.setdefault("lease_arm", "arm_left")
    return A.evaluate_authority(e, TG, NOW, **kw)


def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


def test_good_evidence_passes_everything():
    checks = run(ev())
    assert A.all_ok(checks), A.failure_text(checks)
    names = {c["name"] for c in checks}
    assert {"graph_fresh", "forbidden_nodes", "trajectory_publishers", "goal_clients", "foreign_goals", "controllers_active",
            "hardware_owner", "robot_ips", "other_arm_still", "hardware_state:arm_left", "hardware_state:arm_right"} <= names


CASES = [
    ("forbidden node", lambda e: e["graph"]["nodes"].append("/dual_cut_coordinator"), {}, "forbidden_nodes"),
    ("publisher on left trajectory topic", lambda e: e["graph"]["traj_pubs"].__setitem__("arm_left", ["/servo"]), {}, "trajectory_publishers"),
    ("publisher on right trajectory topic", lambda e: e["graph"]["traj_pubs"].__setitem__("arm_right", ["/teleop"]), {}, "trajectory_publishers"),
    ("foreign fjt client on the other arm", lambda e: e["graph"]["fjt_clients"].__setitem__("arm_right", ["/cutter"]), {}, "goal_clients"),
    ("foreign move_joint client", lambda e: e["graph"]["move_clients"].__setitem__("arm_left", ["/ui"]), {}, "goal_clients"),
    ("job node is not the registered one", lambda e: e["graph"]["fjt_clients"].__setitem__("arm_left", ["/replay_episode"]), {"job_node": "/other"}, "goal_clients"),
    ("job node name twice on the graph", lambda e: e["graph"]["nodes"].extend(["/replay_episode", "/replay_episode"]), {"job_node": "/replay_episode"}, "job_node_unique"),
    ("job node absent from the graph", lambda e: None, {"job_node": "/replay_episode"}, "job_node_unique"),
    ("foreign goal executing on the left arm", lambda e: e["status"]["arm_left"]["goals"].__setitem__(UUID_B, 2), {"leased_uuid": UUID_A}, "foreign_goals"),
    ("foreign goal accepted on the other arm", lambda e: e["status"]["arm_right"]["goals"].__setitem__(UUID_B, 1), {}, "foreign_goals"),
    ("foreign goal canceling", lambda e: e["status"]["arm_right"]["goals"].__setitem__(UUID_B, 3), {}, "foreign_goals"),
    ("status evidence stale", lambda e: e["status"]["arm_left"].__setitem__("t", NOW - 0.5), {}, "status:arm_left"),
    ("status topic never matched", lambda e: e["status"]["arm_right"].__setitem__("t", None), {}, "status:arm_right"),
    ("controller of the other arm not holding", lambda e: e["controller"]["arm_right"].update(holding=False, detail="controller reference moved 3.0 deg"), {}, "controller_holding:arm_right"),
    ("our controller not holding before a lease", lambda e: e["controller"]["arm_left"].update(holding=False), {}, "controller_holding:arm_left"),
    ("controller state silent", lambda e: e["controller"]["arm_left"].__setitem__("t", NOW - 1.0), {}, "controller_holding:arm_left"),
    ("controller state never received", lambda e: e["controller"].pop("arm_right"), {}, "controller_holding:arm_right"),
    ("graph stale", lambda e: e["graph"].__setitem__("t", NOW - 1.5), {}, "graph_fresh"),
    ("hardware state latched", lambda e: e["hw"]["arm_left"].__setitem__("failures", ["latched=True"]), {}, "hardware_state:arm_left"),
    ("move_active on the other arm", lambda e: e["hw"]["arm_right"].__setitem__("failures", ["move_active=True"]), {}, "hardware_state:arm_right"),
    ("hardware state stale", lambda e: e["hw"]["arm_left"].__setitem__("t", NOW - 0.4), {}, "hardware_state:arm_left"),
    ("hardware state missing", lambda e: e["hw"].pop("arm_right"), {}, "hardware_state:arm_right"),
    ("hardware component name differs", lambda e: e["hw"]["arm_left"].__setitem__("component", "arm_right_hw"), {}, "hardware_state:arm_left"),
    ("status_sequence frozen", lambda e: e["hw"]["arm_left"].__setitem__("seq_stuck_s", 0.9), {}, "hardware_state:arm_left"),
    ("joint states stale", lambda e: e["joints"]["arm_right"].__setitem__("t", NOW - 1.0), {}, "joint_states:arm_right"),
    ("controller inactive", lambda e: e["controllers"]["states"].__setitem__("arm_left_trajectory_controller", "inactive"), {}, "controllers_active"),
    ("controller missing", lambda e: e["controllers"]["states"].pop("arm_right_trajectory_controller"), {}, "controllers_active"),
    ("list_controllers stale", lambda e: e["controllers"].__setitem__("t", NOW - 3.0), {}, "controllers_active"),
    ("hardware class is the mock plugin", lambda e: e["hwcomps"]["components"][0].__setitem__("class_type", "mock_components/GenericSystem"), {}, "hardware_owner"),
    ("hardware component not active", lambda e: e["hwcomps"]["components"][1].update(state_id=1, state="inactive"), {}, "hardware_owner"),
    ("joints owned by another component", lambda e: e["hwcomps"]["components"][0].__setitem__("name", "other_hw"), {}, "hardware_owner"),
    ("list_hardware_components error", lambda e: e["hwcomps"].update(error="timeout", components=[]), {}, "hardware_owner"),
    ("robot ip differs", lambda e: e["description"]["ips"].__setitem__("arm_left_hw", "10.0.0.1"), {}, "robot_ips"),
    ("robot ip missing", lambda e: e["description"]["ips"].pop("arm_right_hw"), {}, "robot_ips"),
    ("no robot_description", lambda e: e["description"].update(t=None), {}, "robot_ips"),
    ("other arm moved since lease start", lambda e: e["other_arm"]["arm_right"].update(deviation_deg=0.8, still=False), {}, "other_arm_still"),
    ("other arm not standing still before a lease", lambda e: e["other_arm"]["arm_right"].update(still=False, detail="moving"), {}, "other_arm_still"),
    ("other arm pose evidence stale", lambda e: e["other_arm"]["arm_right"].__setitem__("t", NOW - 1.0), {}, "other_arm_still"),
]


@pytest.mark.parametrize("name,mut,kw,expect", CASES, ids=[c[0] for c in CASES])
def test_each_forbidden_situation_is_a_named_failure(name, mut, kw, expect):
    checks = run(ev(mut), **kw)
    assert expect in failed(checks), (name, A.failure_text(checks))
    assert not A.all_ok(checks)
    assert A.first_failure(checks)["detail"]


def test_the_leased_goal_and_the_job_node_are_allowed():
    e = ev(lambda e: e["status"]["arm_left"]["goals"].__setitem__(UUID_A, 2),
           lambda e: e["graph"]["fjt_clients"].__setitem__("arm_left", ["/replay_episode"]),
           lambda e: e["graph"]["nodes"].append("/replay_episode"))
    assert A.all_ok(run(e, leased_uuid=UUID_A, job_node="/replay_episode"))
    assert "foreign_goals" in failed(run(e, leased_uuid=UUID_B, job_node="/replay_episode"))      # another uuid is foreign
    assert "goal_clients" in failed(run(e))                                                        # without a registered job node


def test_the_expected_job_node_is_tolerated_only_before_the_hello():
    e = ev(lambda e: e["graph"]["fjt_clients"].__setitem__("arm_left", ["/replay_episode"]))
    assert A.all_ok(run(e, expected_job_node="/replay_episode"))
    assert "goal_clients" in failed(run(e, expected_job_node="/other"))


def test_allowed_nodes_may_publish_and_hold_clients():
    import dataclasses
    tg = dataclasses.replace(TG, other_command_sources={"forbidden_nodes": ("/dual_cut_coordinator",), "allowed_nodes": ("/blessed",)})
    e = good_ev(tg, NOW)
    e["graph"]["traj_pubs"]["arm_left"] = ["/blessed"]
    e["graph"]["fjt_clients"]["arm_right"] = ["/blessed"]
    assert A.all_ok(A.evaluate_authority(e, tg, NOW, lease_arm="arm_left"))


def test_other_arm_deviation_limit_is_half_a_degree():
    ok = run(ev(lambda e: e["other_arm"]["arm_right"].update(deviation_deg=0.49, still=True)))
    bad = run(ev(lambda e: e["other_arm"]["arm_right"].update(deviation_deg=0.51, still=False)))
    assert A.all_ok(ok) and "other_arm_still" in failed(bad)
    assert A.all_ok(run(ev(lambda e: e["other_arm"].pop("arm_left")), lease_arm="arm_left"))      # the leased arm itself is not judged


def test_freshness_limits_are_the_documented_ones():
    assert (A.GRAPH_MAX_AGE_S, A.FAST_MAX_AGE_S, A.OTHER_ARM_MAX_DEV_DEG) == (1.0, 0.3, 0.5)
    just_ok = ev(lambda e: e["graph"].__setitem__("t", NOW - 0.99), lambda e: e["hw"]["arm_left"].__setitem__("t", NOW - 0.29))
    assert A.all_ok(run(just_ok))


def test_controller_holding_during_a_lease_excludes_only_our_own_arm():
    e = ev(lambda e: e["controller"]["arm_left"].update(holding=False, detail="executing"))
    assert "controller_holding:arm_left" in failed(run(e))                                 # before a lease (enable / acquire): both arms
    assert A.all_ok(run(e, leased_uuid=UUID_A, leasing=True))                              # during a lease: ours is executing
    e = ev(lambda e: e["controller"]["arm_right"].update(holding=False))
    assert "controller_holding:arm_right" in failed(run(e, leased_uuid=UUID_A, leasing=True))


def test_a_silent_status_topic_is_not_enough_for_no_foreign_goal_e3():
    """Status tracker settled and empty, but the other arm's controller reference is moving: foreign motion the status missed."""
    e = ev(lambda e: e["controller"]["arm_right"].update(holding=False, detail="controller reference moved 12.000 deg in 0.5 s"))
    chk = run(e)
    assert next(c for c in chk if c["name"] == "foreign_goals")["ok"] and not A.all_ok(chk)
    assert "controller_holding:arm_right" in failed(chk)


def test_an_incomplete_graph_invalidates_the_evidence_at_once_e2():
    e = ev(lambda e: e["graph"].update(t=NOW - 0.01, incomplete="node /x could not be inspected"))
    chk = run(e)
    assert {"graph_fresh", "forbidden_nodes", "trajectory_publishers", "goal_clients"} <= failed(chk)
    assert "node /x could not be inspected" in next(c for c in chk if c["name"] == "graph_fresh")["detail"]
