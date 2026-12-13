#include <gtest/gtest.h>

#include <cmath>

#include "igus_rebel_moveit_config/step_exec.hpp"

using step_exec::Leaf;
using step_exec::Phase;
using step_exec::Step;
using step_exec::StepMachine;

namespace
{
std::vector<Leaf> leftOnlyLeaves()
{
  return {
    {"current robot state", false, false},
    {"add detected carton collision object", false, false},
    {"add camera pole", false, false},
    {"approach pose outside left side cut [ompl_cartesian]", true, false},
    {"stabilize blade before left side cut", true, false},
    {"allow knife-tip contact with carton for left side cut", false, false},
    {"enter laterally into left side cut start [ompl_cartesian]", true, false},
    {"cut left side cut [ompl_cartesian]", true, false},
    {"finish pose outside left side cut [ompl_cartesian]", true, false},
    {"restore knife-tip collision checking after left side cut", false, false},
  };
}
}  // namespace

TEST(StepGrouping, SceneOnlyLeavesJoinTheNextTrajectoryAndTheTailJoinsTheLastStep)
{
  std::vector<Step> steps;
  std::string error;
  ASSERT_TRUE(step_exec::groupSteps(leftOnlyLeaves(), steps, error)) << error;
  ASSERT_EQ(steps.size(), 5U);
  EXPECT_EQ(steps[0].first_leaf, 0U);
  EXPECT_EQ(steps[0].last_leaf, 3U);
  EXPECT_EQ(steps[0].kind, "TRANSIT");
  EXPECT_EQ(steps[1].first_leaf, 4U);
  EXPECT_EQ(steps[1].kind, "DWELL");
  EXPECT_EQ(steps[2].first_leaf, 5U);  // contact allowance travels with the entry
  EXPECT_EQ(steps[2].last_leaf, 6U);
  EXPECT_EQ(steps[2].kind, "ENTRY");
  EXPECT_EQ(steps[3].first_leaf, 7U);
  EXPECT_EQ(steps[3].kind, "CUT");
  EXPECT_EQ(steps[4].first_leaf, 8U);
  EXPECT_EQ(steps[4].last_leaf, 9U);  // the final restore rides with the last step
  EXPECT_EQ(steps[4].kind, "FINISH");
  // The groups tile the leaves exactly: contiguous, no gap, no overlap.
  std::size_t expected = 0;
  for (const auto & step : steps) {
    EXPECT_EQ(step.first_leaf, expected);
    EXPECT_GE(step.last_leaf, step.first_leaf);
    EXPECT_EQ(step.trajectory_leaf, step.last_leaf == 9U ? 8U : step.last_leaf);
    expected = step.last_leaf + 1U;
  }
  EXPECT_EQ(expected, 10U);
}

TEST(StepGrouping, UnknownNameAndMultiDofAndEmptyFailClosed)
{
  std::vector<Step> steps;
  std::string error;
  auto leaves = leftOnlyLeaves();
  leaves[7].name = "mystery stage";
  EXPECT_FALSE(step_exec::groupSteps(leaves, steps, error));
  EXPECT_NE(error.find("mystery stage"), std::string::npos);
  leaves = leftOnlyLeaves();
  leaves[7].multi_dof = true;
  EXPECT_FALSE(step_exec::groupSteps(leaves, steps, error));
  EXPECT_FALSE(step_exec::groupSteps({{"scene only", false, false}}, steps, error));
  EXPECT_TRUE(steps.empty());
  // An unknown name WITHOUT a trajectory is a scene-only stage and is not an error.
  leaves = leftOnlyLeaves();
  leaves[5].name = "some scene change";
  EXPECT_TRUE(step_exec::groupSteps(leaves, steps, error)) << error;
}

TEST(JointCompare, MaxErrorAndMissingJointsFailClosed)
{
  const std::vector<std::string> names{"joint1", "joint2"};
  const std::vector<double> expected{0.1, 0.2};
  auto error = step_exec::maxJointError(names, expected, {"joint2", "joint1", "x"}, {0.203, 0.1, 9.0});
  ASSERT_TRUE(error.has_value());
  EXPECT_NEAR(*error, 0.003, 1e-12);
  EXPECT_FALSE(step_exec::maxJointError(names, expected, {"joint1"}, {0.1}).has_value());
  EXPECT_FALSE(step_exec::maxJointError(names, expected, {"joint1", "joint2"}, {0.1, NAN}).has_value());
  EXPECT_FALSE(step_exec::maxJointError({}, {}, {"joint1"}, {0.1}).has_value());
  EXPECT_FALSE(step_exec::maxJointError(names, {0.1}, {"joint1", "joint2"}, {0.1, 0.2}).has_value());
}

TEST(JointCompare, AtJointGoalToleranceBoundary)
{
  const std::map<std::string, double> goal{{"joint1", 0.5}, {"joint2", -0.25}};
  const std::vector<std::string> names{"joint1", "joint2"};
  EXPECT_TRUE(step_exec::atJointGoal(goal, names, {0.5, -0.25}, 0.005));
  EXPECT_TRUE(step_exec::atJointGoal(goal, names, {0.504, -0.254}, 0.005));
  EXPECT_FALSE(step_exec::atJointGoal(goal, names, {0.506, -0.25}, 0.005));
  EXPECT_FALSE(step_exec::atJointGoal(goal, {"joint1"}, {0.5}, 0.005));  // missing joint
  EXPECT_FALSE(step_exec::atJointGoal({}, names, {0.5, -0.25}, 0.005));  // empty goal
  EXPECT_FALSE(step_exec::atJointGoal(goal, names, {0.5, -0.25}, NAN));
  EXPECT_FALSE(step_exec::atJointGoal(goal, names, {0.5, -0.25}, -1.0));
}

TEST(CartonGuard, PointInsideInflatedBox)
{
  const Eigen::Vector3d center(0.5, 0.0, 0.1);
  const Eigen::Quaterniond rotation(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()));
  const Eigen::Vector3d dims(0.4, 0.2, 0.2);  // local x 0.4 -> world y after the 90 deg turn
  EXPECT_TRUE(step_exec::pointInsideBox(center, center, rotation, dims, 0.0));
  EXPECT_TRUE(step_exec::pointInsideBox(center + Eigen::Vector3d(0.0, 0.19, 0.0), center, rotation, dims, 0.0));
  EXPECT_FALSE(step_exec::pointInsideBox(center + Eigen::Vector3d(0.0, 0.21, 0.0), center, rotation, dims, 0.0));
  EXPECT_FALSE(step_exec::pointInsideBox(center + Eigen::Vector3d(0.0, 0.0, 0.103), center, rotation, dims, 0.0));
  EXPECT_TRUE(step_exec::pointInsideBox(center + Eigen::Vector3d(0.101, 0.0, 0.0), center, rotation, dims, 0.002));
  EXPECT_FALSE(step_exec::pointInsideBox(center + Eigen::Vector3d(0.1085, 0.0, 0.0), center, rotation, dims, 0.002));
}

TEST(StepMachineTest, FullSequenceThenDone)
{
  std::vector<Step> steps;
  std::string error;
  ASSERT_TRUE(step_exec::groupSteps(leftOnlyLeaves(), steps, error));
  StepMachine machine;
  EXPECT_NE(machine.refusal(1), "");  // no step list
  machine.prepare(7, steps);
  EXPECT_FALSE(machine.started());
  EXPECT_EQ(machine.refusal(7), "");
  EXPECT_NE(machine.refusal(8), "");  // a different plan
  for (std::size_t i = 0; i < steps.size(); ++i) {
    ASSERT_EQ(machine.refusal(7), "") << i;
    EXPECT_EQ(machine.next(), i);
    machine.dispatch();
    EXPECT_TRUE(machine.started());
    EXPECT_EQ(machine.phase(), Phase::kRunning);
    EXPECT_NE(machine.refusal(7), "");  // never while running
    machine.complete(true, "ok");
  }
  EXPECT_EQ(machine.phase(), Phase::kDone);
  EXPECT_NE(machine.refusal(7), "");
  EXPECT_EQ(machine.executed().size(), steps.size());
  const std::string json = machine.statusJson("snap\"1", true, "x");
  EXPECT_NE(json.find("\"state\":\"done\""), std::string::npos);
  EXPECT_NE(json.find("\"next_index\":-1"), std::string::npos);
  EXPECT_NE(json.find("snap\\\"1"), std::string::npos);
}

TEST(StepMachineTest, FailureAndStopAreFinalUntilReset)
{
  std::vector<Step> steps;
  std::string error;
  ASSERT_TRUE(step_exec::groupSteps(leftOnlyLeaves(), steps, error));
  StepMachine machine;
  machine.prepare(3, steps);
  machine.dispatch();
  machine.complete(false, "controller aborted");
  EXPECT_EQ(machine.phase(), Phase::kAborted);
  EXPECT_NE(machine.refusal(3).find("aborted"), std::string::npos);
  EXPECT_EQ(machine.next(), 0U);  // the failed step was NOT counted as executed
  machine.dispatch();  // a stray dispatch / completion cannot revive it
  machine.complete(true, "ok");
  EXPECT_EQ(machine.phase(), Phase::kAborted);
  machine.abort("x");
  EXPECT_NE(machine.refusal(3), "");
  machine.reset();
  EXPECT_NE(machine.refusal(3), "");  // empty list after reset
  machine.prepare(4, steps);
  EXPECT_EQ(machine.refusal(4), "");
  EXPECT_FALSE(machine.started());

  // A stop between two steps.
  machine.dispatch();
  machine.complete(true, "ok");
  EXPECT_EQ(machine.refusal(4), "");
  machine.abort("stop requested");
  EXPECT_NE(machine.refusal(4).find("stop requested"), std::string::npos);
  const std::string json = machine.statusJson("s", true, "");
  EXPECT_NE(json.find("\"state\":\"aborted\""), std::string::npos);
  EXPECT_NE(json.find("\"next_index\":-1"), std::string::npos);
}

TEST(StepMachineTest, AbortAfterDoneKeepsDone)
{
  std::vector<Step> steps;
  std::string error;
  ASSERT_TRUE(step_exec::groupSteps(leftOnlyLeaves(), steps, error));
  StepMachine machine;
  machine.prepare(1, steps);
  for (std::size_t i = 0; i < steps.size(); ++i) {
    machine.dispatch();
    machine.complete(true, "ok");
  }
  machine.abort("late stop");
  EXPECT_EQ(machine.phase(), Phase::kDone);
}

// ---- review fixes (2026-11-25) ----------------------------------------------------------------
namespace
{
std::vector<Step> sixSteps()
{
  std::vector<Step> steps;
  std::string error;
  EXPECT_TRUE(step_exec::groupSteps(leftOnlyLeaves(), steps, error));
  return steps;
}
step_exec::JointSample sample(double t, double offset = 0.0, double v = 0.0)
{
  step_exec::JointSample s;
  s.t = t;
  s.names = {"joint1", "joint2"};
  s.position = {0.5 + offset, -0.25};
  s.velocity = {v, 0.0};
  return s;
}
std::deque<step_exec::JointSample> history(double from, double to, double dt = 0.05, double offset = 0.0, double v = 0.0)
{
  std::deque<step_exec::JointSample> out;
  for (double t = from; t <= to + 1e-9; t += dt) out.push_back(sample(t, offset, v));
  return out;
}
const std::vector<std::string> kNames{"joint1", "joint2"};
const std::vector<double> kExpected{0.5, -0.25};
}  // namespace

TEST(Settled, AcceptsRestingArmAndRefusesEverythingElse)
{
  auto ok = history(10.0, 10.5);
  EXPECT_EQ(step_exec::settledRefusal(ok, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  EXPECT_NE(step_exec::settledRefusal({}, 10.0, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  EXPECT_NE(step_exec::settledRefusal(ok, 11.5, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");   // stale source stamp
  EXPECT_NE(step_exec::settledRefusal(history(10.0, 10.2), 10.25, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");  // too short
  EXPECT_NE(step_exec::settledRefusal(history(10.0, 10.5, 0.05, 0.01), 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");  // off
  EXPECT_NE(step_exec::settledRefusal(history(10.0, 10.5, 0.05, 0.0, 0.02), 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");  // moving
  auto no_velocity = history(10.0, 10.5);
  for (auto & s : no_velocity) s.velocity.clear();
  EXPECT_NE(step_exec::settledRefusal(no_velocity, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  auto one_bad = history(10.0, 10.5);
  one_bad[8].position[0] = NAN;
  EXPECT_NE(step_exec::settledRefusal(one_bad, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  auto missing = history(10.0, 10.5);
  missing[9].names = {"joint2", "joint9"};
  EXPECT_NE(step_exec::settledRefusal(missing, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  auto stampless = history(10.0, 10.5);
  stampless.back().t = 0.0;
  EXPECT_NE(step_exec::settledRefusal(stampless, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  // a transient earlier than the settle window does not matter, one inside it does
  auto earlier = history(9.0, 10.5);
  earlier[2].velocity[0] = 0.5;
  EXPECT_EQ(step_exec::settledRefusal(earlier, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
  auto inside = history(9.0, 10.5);
  inside[inside.size() - 3].velocity[0] = 0.5;
  EXPECT_NE(step_exec::settledRefusal(inside, 10.55, kNames, kExpected, 0.005, 0.3, 0.5, 0.01), "");
}

TEST(SendGate, AbortBeforeSendPreventsTheSend)
{
  step_exec::SendGate gate;
  std::string why;
  int sent = 0;
  const auto captured = gate.capture();
  gate.abort();                                           // STOP during preparation
  EXPECT_FALSE(gate.trySend(captured, true, [&] { ++sent; }, why));
  EXPECT_EQ(sent, 0);
  EXPECT_NE(why.find("stop"), std::string::npos);
  const auto fresh = gate.capture();
  EXPECT_FALSE(gate.trySend(fresh, false, [&] { ++sent; }, why));      // execution_enabled went false
  EXPECT_EQ(sent, 0);
  EXPECT_TRUE(gate.trySend(fresh, true, [&] { ++sent; }, why));
  EXPECT_EQ(sent, 1);
  gate.abort();                                            // after the send: the caller cancels (generation changed)
  EXPECT_NE(gate.capture(), fresh);
}

TEST(StepMachineTest, UncertainDispatchLatchesUnresolvedMotion)
{
  StepMachine machine;
  machine.setSession("S1");
  machine.prepare(5, sixSteps(), "dig");
  machine.dispatch();
  machine.markUnresolved("goal response not received");
  EXPECT_EQ(machine.phase(), Phase::kUnresolved);
  EXPECT_NE(machine.refusal(5).find("UNRESOLVED"), std::string::npos);
  machine.abort("stop requested");                      // a stop does not clear it
  machine.reset();                                      // neither does clear_plan / a new plan
  machine.prepare(6, sixSteps(), "dig2");
  EXPECT_EQ(machine.phase(), Phase::kUnresolved);
  EXPECT_NE(machine.refusal(6), "");
  const std::string json = machine.statusJson("s", true, "");
  EXPECT_NE(json.find("\"state\":\"unresolved\""), std::string::npos);
  EXPECT_NE(json.find("\"next_index\":-1"), std::string::npos);
  EXPECT_NE(json.find("\"stop_confirmed\":false"), std::string::npos);
  machine.resolveUnresolved("terminal result received, arm at rest");
  EXPECT_EQ(machine.phase(), Phase::kAborted);
  EXPECT_TRUE(machine.stopConfirmed());
  EXPECT_NE(machine.refusal(5), "");                    // still no further step of the old plan
  machine.reset();
  EXPECT_EQ(machine.phase(), Phase::kIdle);             // only now a new plan is possible
}

TEST(StepMachineTest, RequestBindingSessionDigestIndex)
{
  StepMachine machine;
  machine.setSession("S1");
  machine.prepare(5, sixSteps(), "abc");
  EXPECT_EQ(machine.requestRefusal("S1", "abc", 0), "");
  EXPECT_NE(machine.requestRefusal("S2", "abc", 0), "");     // executor restarted
  EXPECT_NE(machine.requestRefusal("S1", "abd", 0), "");     // plan changed
  EXPECT_NE(machine.requestRefusal("S1", "", 0), "");
  EXPECT_NE(machine.requestRefusal("S1", "abc", 1), "");     // another step than the next
  machine.dispatch();
  machine.complete(true, "ok");
  EXPECT_NE(machine.requestRefusal("S1", "abc", 0), "");     // stale confirmation of step 0
  EXPECT_EQ(machine.requestRefusal("S1", "abc", 1), "");
  machine.reset();                                           // session survives a plan reset, the digest does not
  EXPECT_EQ(machine.session(), "S1");
  EXPECT_NE(machine.requestRefusal("S1", "abc", 0), "");
}

TEST(DigestTest, DeterministicAndSensitive)
{
  auto make = [](double x, const std::string & name) {
      step_exec::Digest d;
      d.update(name);
      d.update(x);
      d.update(std::uint64_t{7});
      return d.hex();
    };
  EXPECT_EQ(make(1.0, "a"), make(1.0, "a"));
  EXPECT_NE(make(1.0, "a"), make(1.0000000001, "a"));
  EXPECT_NE(make(1.0, "a"), make(1.0, "b"));
  EXPECT_EQ(make(1.0, "a").size(), 32U);
}
