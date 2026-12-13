#include <gtest/gtest.h>

#include <cmath>
#include <tuple>

#include "dual_cut_coordinator/debug_stop.hpp"

using namespace dual_cut;

namespace
{

PlannedSegmentData seg(SegmentKind kind, const std::string & name, double from, double to, double T = 2.0)
{
  PlannedSegmentData s;
  s.kind = kind;
  s.stage_name = name;
  s.tool_carton_contact_allowed = kind == SegmentKind::Entry || kind == SegmentKind::Cut || kind == SegmentKind::Finish || kind == SegmentKind::Lift;
  s.trajectory.joint_names = {"joint1", "joint2"};
  TrajPoint a, m, b;
  a.time_s = 0.0;
  a.positions = {from, 2 * from};
  a.velocities = {0.0, 0.0};
  a.accelerations = {0.1, 0.2};
  m = a;
  m.time_s = T / 2;
  m.positions = {0.5 * (from + to), from + to};
  m.velocities = {0.3, 0.6};
  m.accelerations = {0.0, 0.0};
  b = a;
  b.time_s = T;
  b.positions = {to, 2 * to};
  b.accelerations = {-0.1, -0.2};
  s.trajectory.points = {a, m, b};
  return s;
}

ArmPhase arm(const std::string & side, std::vector<PlannedSegmentData> segs)
{
  ArmPhase a;
  a.side = side;
  a.joint_names = {"joint1", "joint2"};
  a.segments = std::move(segs);
  a.start_q = a.segments.front().trajectory.points.front().positions;
  a.end_q = a.segments.back().trajectory.points.back().positions;
  return a;
}

// zero acceleration at the rest points the prefixes start / end at (inner segment boundaries keep unequal accelerations on purpose)
void rest(ArmPhase & a, std::initializer_list<size_t> ends)
{
  a.segments.front().trajectory.points.front().accelerations = {0.0, 0.0};
  for (size_t i : ends) a.segments[i].trajectory.points.back().accelerations = {0.0, 0.0};
  a.start_q = a.segments.front().trajectory.points.front().positions;
}

// left face with the raised entry: transit -> hover (transit) -> entry -> cut -> finish -> lift
ArmPhase leftFace()
{
  ArmPhase a = arm("left", {seg(SegmentKind::Transit, "approach pose outside left side cut [x]", 0, 1),
                      seg(SegmentKind::Transit, "hover above left side cut start [x]", 1, 1.1),
                      seg(SegmentKind::Dwell, "stabilize blade before left side cut", 1.1, 1.1, 1.0),
                      seg(SegmentKind::Entry, "enter laterally into left side cut start [x]", 1.1, 1.2),
                      seg(SegmentKind::Cut, "cut left side cut [x]", 1.2, 1.5),
                      seg(SegmentKind::Finish, "finish pose outside left side cut [x]", 1.5, 1.4),
                      seg(SegmentKind::Lift, "lift clear of left side cut to hover [cartesian]", 1.4, 1.3)});
  rest(a, {1, 3});
  return a;
}

ArmPhase topSeam()
{
  ArmPhase a = arm("left", {seg(SegmentKind::Transit, "approach pose above middle seam cut [x]", 0, 1),
                      seg(SegmentKind::Dwell, "stabilize blade before middle seam cut", 1, 1, 1.0),
                      seg(SegmentKind::Entry, "descend from aligned middle seam cut start [x]", 1, 1.1),
                      seg(SegmentKind::Cut, "cut middle seam cut [x]", 1.1, 1.5),
                      seg(SegmentKind::Finish, "finish pose above middle seam cut [x]", 1.5, 1.6)});
  rest(a, {0, 2});
  return a;
}

ArmPhase rightLateral()
{
  ArmPhase a = arm("right", {seg(SegmentKind::Transit, "approach pose outside right side cut [x]", 0, 1),
                       seg(SegmentKind::Entry, "enter laterally into right side cut start [x]", 1, 1.1),
                       seg(SegmentKind::Cut, "cut right side cut [x]", 1.1, 1.4),
                       seg(SegmentKind::Finish, "finish pose outside right side cut [x]", 1.4, 1.3)});
  rest(a, {0, 1});
  return a;
}

size_t prefix(const ArmPhase & a, DebugStop m)
{
  size_t n = 99;
  const Status s = debugPrefixLength(a, m, n);
  EXPECT_TRUE(s.ok) << s.message;
  return n;
}

}  // namespace

TEST(DebugStop, Parse)
{
  DebugStop m;
  EXPECT_TRUE(debugStopFromString("none", m) && m == DebugStop::None);
  EXPECT_TRUE(debugStopFromString("approach", m) && m == DebugStop::Approach);
  EXPECT_TRUE(debugStopFromString("cut_start", m) && m == DebugStop::CutStart);
  EXPECT_FALSE(debugStopFromString("cut", m).ok);
  EXPECT_FALSE(debugStopFromString("", m).ok);
}

TEST(DebugStop, LeftFaceRaisedEntry)
{
  const ArmPhase a = leftFace();
  EXPECT_EQ(prefix(a, DebugStop::Approach), 2u);   // through the hover transit, before the dwell / entry
  EXPECT_EQ(prefix(a, DebugStop::CutStart), 4u);   // through the entry, the cut stroke is not run
}

TEST(DebugStop, TopSeam)
{
  const ArmPhase a = topSeam();
  EXPECT_EQ(prefix(a, DebugStop::Approach), 1u);
  EXPECT_EQ(prefix(a, DebugStop::CutStart), 3u);
}

TEST(DebugStop, RightLateral)
{
  const ArmPhase a = rightLateral();
  EXPECT_EQ(prefix(a, DebugStop::Approach), 1u);
  EXPECT_EQ(prefix(a, DebugStop::CutStart), 2u);
}

TEST(DebugStop, RefusesWhenNoMatchingStage)
{
  size_t n = 7;
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Transit, "a", 0, 1), seg(SegmentKind::Transit, "b", 1, 2)}), DebugStop::Approach, n).ok);   // no contact stage
  EXPECT_EQ(n, 0u);
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Transit, "a", 0, 1), seg(SegmentKind::Transit, "b", 1, 2)}), DebugStop::CutStart, n).ok);   // no cut
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Entry, "e", 0, 1), seg(SegmentKind::Cut, "c", 1, 2)}), DebugStop::Approach, n).ok);       // no transit first
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Transit, "a", 0, 1), seg(SegmentKind::Cut, "c", 1, 2)}), DebugStop::CutStart, n).ok);     // cut without an entry
  EXPECT_FALSE(debugPrefixLength(leftFace(), DebugStop::None, n).ok);
  ArmPhase empty;
  empty.side = "left";
  EXPECT_FALSE(debugPrefixLength(empty, DebugStop::CutStart, n).ok);
}

TEST(DebugStop, ReverseTrajectory)
{
  const JointTrajectory f = seg(SegmentKind::Transit, "t", 0, 1, 2.0).trajectory;
  const JointTrajectory r = reverseTrajectory(f);
  ASSERT_EQ(r.points.size(), f.points.size());
  const size_t n = f.points.size();
  for (size_t k = 0; k < n; ++k)
  {
    const TrajPoint & a = f.points[n - 1 - k];
    const TrajPoint & b = r.points[k];
    EXPECT_DOUBLE_EQ(b.time_s, f.duration() - a.time_s);
    EXPECT_EQ(b.positions, a.positions);
    EXPECT_EQ(b.accelerations, a.accelerations);
    for (size_t j = 0; j < a.velocities.size(); ++j) EXPECT_DOUBLE_EQ(b.velocities[j], -a.velocities[j]);
  }
  EXPECT_TRUE(validate(r).ok);
  EXPECT_DOUBLE_EQ(r.points.front().time_s, 0.0);
}

TEST(DebugStop, PrefixInvariants)
{
  size_t n = 0;
  // a FINISH / LIFT inside the cut_start prefix is refused
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Transit, "t", 0, 1), seg(SegmentKind::Entry, "e", 1, 2), seg(SegmentKind::Finish, "f", 2, 3),
                                              seg(SegmentKind::Cut, "c", 3, 4)}), DebugStop::CutStart, n).ok);
  EXPECT_EQ(n, 0u);
  EXPECT_FALSE(debugPrefixLength(arm("left", {seg(SegmentKind::Transit, "t", 0, 1), seg(SegmentKind::Entry, "e", 1, 2), seg(SegmentKind::Lift, "l", 2, 3),
                                              seg(SegmentKind::Cut, "c", 3, 4)}), DebugStop::CutStart, n).ok);
  // the prefix end must be at rest, with velocities present
  ArmPhase moving = leftFace();
  moving.segments[3].trajectory.points.back().velocities = {0.1, 0.0};
  EXPECT_FALSE(debugPrefixLength(moving, DebugStop::CutStart, n).ok);
  ArmPhase novel = leftFace();
  novel.segments[1].trajectory.points.back().velocities.clear();
  EXPECT_FALSE(debugPrefixLength(novel, DebugStop::Approach, n).ok);
  EXPECT_TRUE(debugPrefixLength(leftFace(), DebugStop::Approach, n).ok);
}

TEST(DebugStop, RestAccelerationIsZeroedBeforeValidation)
{
  // 2026-11-30: real MTC plans end a zero-velocity segment with a nominal |a| ~0.4 rad/s^2 (time parameterisation cap).
  size_t n = 0;
  ArmPhase a = leftFace();
  a.segments[3].trajectory.points.back().accelerations = {-0.4, 0.4};   // prefix end: v = 0, nominal a
  EXPECT_TRUE(debugPrefixLength(a, DebugStop::CutStart, n).ok);
  DebugGoals g;
  ASSERT_TRUE(buildDebugGoals(a, rightLateral(), DebugStop::CutStart, g).ok);
  for (const ArmPhase * goal : {&g.out_left, &g.ret_left})   // dispatched outbound and return: ends exactly at rest
    for (const auto * pt : {&goal->segments.front().trajectory.points.front(), &goal->segments.front().trajectory.points.back()})
      for (double x : pt->accelerations) EXPECT_EQ(x, 0.0);
  // the validated view carries the same zeroed end point as the dispatched goal
  EXPECT_EQ(g.val_out_left.segments.back().trajectory.points.back().accelerations,
            g.out_left.segments.front().trajectory.points.back().accelerations);
  a = leftFace();
  a.segments[3].trajectory.points.back().accelerations = {-1.5, 0.0};   // implausible at rest: refused
  EXPECT_FALSE(buildDebugGoals(a, rightLateral(), DebugStop::CutStart, g).ok);
  a = leftFace();
  a.segments[3].trajectory.points.back().velocities = {0.01, 0.0};      // moving at the prefix end: refused
  EXPECT_FALSE(debugPrefixLength(a, DebugStop::CutStart, n).ok);
  a = leftFace();
  a.segments[3].trajectory.points.back().velocities.clear();             // missing velocities: refused
  EXPECT_FALSE(debugPrefixLength(a, DebugStop::CutStart, n).ok);
}

TEST(DebugStop, ExecuteModeMustEqualPlanMode)
{
  DebugStop m = DebugStop::CutStart;
  EXPECT_TRUE(debugModeForExecute(true, "none", "none", m).ok);
  EXPECT_EQ(m, DebugStop::None);
  EXPECT_TRUE(debugModeForExecute(true, "approach", "approach", m).ok);
  EXPECT_EQ(m, DebugStop::Approach);
  // planned with a debug mode, executed with none (the full cut would run) and the other way round: refused, mode stays none
  EXPECT_FALSE(debugModeForExecute(true, "approach", "none", m).ok);
  EXPECT_EQ(m, DebugStop::None);
  EXPECT_FALSE(debugModeForExecute(true, "none", "cut_start", m).ok);
  EXPECT_FALSE(debugModeForExecute(true, "approach", "cut_start", m).ok);
  EXPECT_FALSE(debugModeForExecute(false, "none", "bogus", m).ok);
  EXPECT_TRUE(debugModeForExecute(false, "none", "approach", m).ok);   // no plan: refused later by the caller
}

TEST(DebugStop, GoalsAreExactlyWhatIsValidatedAndDispatched)
{
  // unequal boundary accelerations (a segment ends with -0.1 / -0.2, the next starts with 0.1 / 0.2) and unequal arm durations
  const ArmPhase left = leftFace();       // cut_start prefix 7 s, 4 segments
  const ArmPhase right = rightLateral();  // cut_start prefix 4 s, 2 segments
  DebugGoals g;
  const Status bs = buildDebugGoals(left, right, DebugStop::CutStart, g);
  ASSERT_TRUE(bs.ok) << bs.message;
  EXPECT_EQ(g.n_left, 4u);
  EXPECT_EQ(g.n_right, 2u);

  // dispatched goal = concatenate(prefix segments), held as ONE segment
  for (auto [prefix, n, out, val] : {std::tuple<const ArmPhase *, size_t, const ArmPhase *, const ArmPhase *>{&left, 4, &g.out_left, &g.val_out_left},
                                     std::tuple<const ArmPhase *, size_t, const ArmPhase *, const ArmPhase *>{&right, 2, &g.out_right, &g.val_out_right}})
  {
    std::vector<JointTrajectory> segs;
    for (size_t i = 0; i < n; ++i) segs.push_back(prefix->segments[i].trajectory);
    JointTrajectory joined;
    ASSERT_TRUE(concatenate(segs, ConcatOptions{}, joined).ok);
    ASSERT_EQ(out->segments.size(), 1u);
    const JointTrajectory & goal = out->segments[0].trajectory;
    ASSERT_EQ(goal.points.size(), joined.points.size());
    for (size_t k = 0; k < joined.points.size(); ++k)
    {
      EXPECT_DOUBLE_EQ(goal.points[k].time_s, joined.points[k].time_s);
      EXPECT_EQ(goal.points[k].positions, joined.points[k].positions);
      EXPECT_EQ(goal.points[k].velocities, joined.points[k].velocities);
      EXPECT_EQ(goal.points[k].accelerations, joined.points[k].accelerations);
    }
    // validated = dispatched: the validation segments, concatenated, give the very same goal (same points, same boundary accelerations)
    ASSERT_EQ(val->segments.size(), n);
    std::vector<JointTrajectory> vsegs;
    for (const auto & vs : val->segments) vsegs.push_back(vs.trajectory);
    JointTrajectory vjoined;
    ASSERT_TRUE(concatenate(vsegs, ConcatOptions{}, vjoined).ok);
    ASSERT_EQ(vjoined.points.size(), goal.points.size());
    for (size_t k = 0; k < goal.points.size(); ++k)
    {
      EXPECT_DOUBLE_EQ(vjoined.points[k].time_s, goal.points[k].time_s);
      EXPECT_EQ(vjoined.points[k].positions, goal.points[k].positions);
      EXPECT_EQ(vjoined.points[k].velocities, goal.points[k].velocities);
      EXPECT_EQ(vjoined.points[k].accelerations, goal.points[k].accelerations);
    }
    // contact flags are kept per segment for the validator
    for (size_t i = 0; i < n; ++i) EXPECT_EQ(val->segments[i].tool_carton_contact_allowed, prefix->segments[i].tool_carton_contact_allowed);
  }

  // return = the exact reverse of the dispatched outbound goal (times T - t, velocities negated, accelerations as they are), no hold point
  for (auto [out, ret, valret] : {std::tuple<const ArmPhase *, const ArmPhase *, const ArmPhase *>{&g.out_left, &g.ret_left, &g.val_ret_left},
                                  std::tuple<const ArmPhase *, const ArmPhase *, const ArmPhase *>{&g.out_right, &g.ret_right, &g.val_ret_right}})
  {
    const JointTrajectory & goal = out->segments[0].trajectory;
    ASSERT_EQ(ret->segments.size(), 1u);
    const JointTrajectory & rg = ret->segments[0].trajectory;
    const JointTrajectory expect = reverseTrajectory(goal);
    ASSERT_EQ(rg.points.size(), goal.points.size());
    for (size_t k = 0; k < rg.points.size(); ++k)
    {
      const TrajPoint & o = goal.points[goal.points.size() - 1 - k];
      EXPECT_DOUBLE_EQ(rg.points[k].time_s, goal.duration() - o.time_s);
      EXPECT_EQ(rg.points[k].positions, o.positions);
      EXPECT_EQ(rg.points[k].accelerations, o.accelerations);
      for (size_t j = 0; j < o.velocities.size(); ++j) EXPECT_DOUBLE_EQ(rg.points[k].velocities[j], -o.velocities[j]);
      EXPECT_EQ(rg.points[k].positions, expect.points[k].positions);
    }
    EXPECT_EQ(ret->start_q, out->end_q);
    EXPECT_EQ(ret->end_q, out->start_q);
    // the validation view of the return concatenates to the dispatched return goal
    std::vector<JointTrajectory> vs;
    for (const auto & seg : valret->segments) vs.push_back(seg.trajectory);
    JointTrajectory vj;
    ASSERT_TRUE(concatenate(vs, ConcatOptions{}, vj).ok);
    ASSERT_EQ(vj.points.size(), rg.points.size());
    for (size_t k = 0; k < rg.points.size(); ++k)
    {
      EXPECT_DOUBLE_EQ(vj.points[k].time_s, rg.points[k].time_s);
      EXPECT_EQ(vj.points[k].positions, rg.points[k].positions);
      EXPECT_EQ(vj.points[k].velocities, rg.points[k].velocities);
      EXPECT_EQ(vj.points[k].accelerations, rg.points[k].accelerations);
    }
  }
  // both arms' return goals start together (no per-arm delay) at their own first point = the terminal rest state
  EXPECT_NEAR(g.ret_left.segments[0].trajectory.points.front().time_s, 0.0, 1e-12);
  EXPECT_NEAR(g.ret_right.segments[0].trajectory.points.front().time_s, 0.0, 1e-12);
  for (const ArmPhase * a : {&g.ret_left, &g.ret_right})
  {
    const auto & pts = a->segments[0].trajectory.points;
    for (const TrajPoint * p : {&pts.front(), &pts.back()})
      for (size_t j = 0; j < p->positions.size(); ++j)
      {
        EXPECT_DOUBLE_EQ(p->velocities[j], 0.0);
        EXPECT_DOUBLE_EQ(p->accelerations[j], 0.0);
      }
  }
  // no cut stroke anywhere
  for (const ArmPhase * a : {&g.out_left, &g.out_right, &g.val_out_left, &g.val_out_right})
    for (const auto & sg : a->segments) EXPECT_NE(sg.kind, SegmentKind::Cut);
  // a missing stop point on either arm builds nothing
  EXPECT_FALSE(buildDebugGoals(left, arm("right", {seg(SegmentKind::Transit, "a", 0, 1)}), DebugStop::CutStart, g).ok);
}

TEST(DebugStop, ExecuteGateFailsClosed)
{
  const std::string m = "debug stop prefix: needs a serial phase";
  EXPECT_TRUE(debugExecuteGate(DebugStop::CutStart, "cut_start", false, true, true, "").ok);
  EXPECT_TRUE(debugExecuteGate(DebugStop::Approach, "approach", false, true, true, "").ok);
  EXPECT_FALSE(debugExecuteGate(DebugStop::None, "none", false, true, true, "").ok);
  EXPECT_FALSE(debugExecuteGate(DebugStop::CutStart, "cut_start", true, true, true, "").ok);    // side probe
  EXPECT_FALSE(debugExecuteGate(DebugStop::CutStart, "approach", false, true, true, "").ok);    // validated for another mode
  EXPECT_FALSE(debugExecuteGate(DebugStop::CutStart, "", false, true, true, "").ok);
  const Status s = debugExecuteGate(DebugStop::CutStart, "cut_start", false, false, true, m);   // the prefix itself is only serially valid
  EXPECT_FALSE(s.ok);
  EXPECT_NE(s.message.find("needs a serial phase"), std::string::npos);
  EXPECT_FALSE(debugExecuteGate(DebugStop::CutStart, "cut_start", false, true, false, m).ok);   // no validated way back
}

TEST(DebugStop, StopDecisionIsPersistent)
{
  EXPECT_FALSE(stopBlocksGoal(false, false));
  EXPECT_TRUE(stopBlocksGoal(true, false));    // requested, latch store still waiting
  EXPECT_TRUE(stopBlocksGoal(false, true));
  EXPECT_TRUE(stopBlocksGoal(true, true));
}
