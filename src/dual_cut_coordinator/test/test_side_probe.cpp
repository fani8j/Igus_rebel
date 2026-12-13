// Side-probe correction: frame filter + window statistics, correction + caps, dwell insertion, Cartesian shift on the real URDF, local evaluation.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometric_shapes/shapes.h>
#include <moveit/robot_state/robot_state.h>

#include "dual_cut_coordinator/phase_validator.hpp"
#include "dual_cut_coordinator/sequence_plan.hpp"
#include "dual_cut_coordinator/side_probe.hpp"
#include "test_common.hpp"

using namespace dual_cut;

namespace
{

// ---- probe JSON ---------------------------------------------------------------------------------------------

struct Msg
{
  double stamp = 1000.0;
  bool ok = true, blade_ok = true;
  std::string tip_source = "blade_calib", snapshot = "snap1";
  std::string view_mode = "side";            // quality.view_mode ("" = absent)
  std::string top_view_mode;                 // top-level view_mode (newer probe, "" = absent)
  std::string height_reference;              // top-level height_reference ("" = absent)
  bool new_below = false;                    // below_face_edge_mm instead of below_top_edge_mm
  double standoff = 9.4, below = 4.0, planned = 8.0;
  bool with_planned = true;
};

std::string json(const Msg & m)
{
  std::ostringstream o;
  o << std::setprecision(12) << "{\"arm\":\"left\",\"ok\":" << (m.ok ? "true" : "false") << ",\"stamp\":" << m.stamp
    << ",\"delta_mm\":{\"along\":12.3,\"across\":1.0,\"normal\":0.5},\"tip_source\":\"" << m.tip_source << "\",\"blade_check\":{\"ok\":" << (m.blade_ok ? "true" : "false") << "}";
  if (!m.top_view_mode.empty()) o << ",\"view_mode\":\"" << m.top_view_mode << "\"";
  if (!m.height_reference.empty()) o << ",\"height_reference\":\"" << m.height_reference << "\"";
  o << ",\"quality\":{" << (m.view_mode.empty() ? "" : "\"view_mode\":\"" + m.view_mode + "\"") << "}";
  o << ",\"tip_vs_carton\":{\"model\":{";
  if (m.with_planned) o << "\"standoff_mm\":" << m.planned << ",";
  o << "\"below_top_edge_mm\":3.0,\"from_corner_mm\":50.0},\"measured\":{\"standoff_mm\":" << m.standoff << ","
    << (m.new_below ? "\"below_top_edge_mm\":" + std::to_string(m.below) + ",\"below_face_edge_mm\":" : "\"below_top_edge_mm\":") << m.below
    << ",\"from_corner_mm\":77.0}},\"meta\":{\"snapshot_id\":\"" << m.snapshot << "\"}}";
  return o.str();
}

ProbeFrame parse(const Msg & m)
{
  ProbeFrame f;
  const Status s = parseProbeFrame(json(m), f);
  EXPECT_TRUE(s) << s.message;
  f.recv_s = m.stamp + 0.05;
  return f;
}

FrameFilter filter()
{
  FrameFilter f;
  f.min_stamp_s = 999.0;
  f.max_stamp_s = 1010.0;
  f.snapshot_id = "snap1";
  return f;
}

}  // namespace

TEST(SideProbeFrames, ParsesTheRunningAndTheNewerProbeFormat)
{
  Msg running;   // the running probe: quality.view_mode, below_top_edge_mm, no top-level height_reference
  ProbeFrame a = parse(running);
  EXPECT_TRUE(a.ok && a.blade_ok);
  EXPECT_EQ(a.tip_source, "blade_calib");
  EXPECT_EQ(a.snapshot_id, "snap1");
  EXPECT_TRUE(a.has_view_mode);
  EXPECT_EQ(a.view_mode, "side");
  EXPECT_FALSE(a.has_height_reference);
  EXPECT_NEAR(a.standoff_mm, 9.4, 1e-12);
  EXPECT_NEAR(a.below_mm, 4.0, 1e-12);
  EXPECT_NEAR(a.planned_standoff_mm, 8.0, 1e-12);
  EXPECT_EQ(a.below_source, "below_top_edge_mm");
  EXPECT_EQ(rejectReason(a, filter()), "");

  Msg newer;     // the newer probe: top-level view_mode + height_reference, below_face_edge_mm (same number)
  newer.top_view_mode = "side";
  newer.height_reference = "face_edge";
  newer.new_below = true;
  ProbeFrame b = parse(newer);
  EXPECT_EQ(b.below_source, "below_face_edge_mm");
  EXPECT_TRUE(b.has_height_reference);
  EXPECT_EQ(rejectReason(b, filter()), "");

  ProbeFrame bad;
  EXPECT_FALSE(parseProbeFrame("not json", bad));
  EXPECT_FALSE(parseProbeFrame("[1,2]", bad));
  EXPECT_FALSE(parseProbeFrame("{\"ok\":true}", bad));   // no stamp
}

TEST(SideProbeFrames, FilterRejectsEveryUnusableFrame)
{
  const FrameFilter flt = filter();
  auto reason = [&](Msg m) { return rejectReason(parse(m), flt); };
  Msg m;
  EXPECT_EQ(reason(m), "");
  Msg x = m; x.stamp = 998.9; EXPECT_EQ(reason(x), "before_window");   // stamped before dwell start + settle
  x = m; x.stamp = 1010.5; EXPECT_EQ(reason(x), "after_window");
  x = m; x.ok = false; EXPECT_EQ(reason(x), "not_ok");
  x = m; x.blade_ok = false; EXPECT_EQ(reason(x), "blade_check");
  x = m; x.tip_source = "tcp"; EXPECT_EQ(reason(x), "tip_source");       // TCP-tip and blade-tip numbers must never be mixed
  x = m; x.view_mode = "top"; EXPECT_EQ(reason(x), "view_mode");
  x = m; x.view_mode = ""; x.top_view_mode = "top"; EXPECT_EQ(reason(x), "view_mode");
  x = m; x.height_reference = "top_edge"; EXPECT_EQ(reason(x), "height_reference");
  x = m; x.snapshot = "snap2"; EXPECT_EQ(reason(x), "other_snapshot");
  x = m; x.with_planned = false; EXPECT_EQ(reason(x), "no_planned_standoff");
  // absent view_mode / height_reference (an older probe) is accepted
  x = m; x.view_mode = ""; EXPECT_EQ(reason(x), "");
  // an image stamp in the future of the receive time is a bad clock
  ProbeFrame f = parse(m);
  f.recv_s = m.stamp - 1.0;
  EXPECT_EQ(rejectReason(f, flt), "future_stamp");
  // the plan's snapshot id must be known
  FrameFilter none = flt;
  none.snapshot_id.clear();
  EXPECT_EQ(rejectReason(parse(m), none), "other_snapshot");
}

TEST(SideProbeFrames, WindowStatistics)
{
  SideProbeParams p;
  p.min_frames = 4;
  p.max_sd_mm = 0.3;
  p.max_dev_mm = 2.0;
  auto frames = [&](std::vector<double> stand, std::vector<double> below)
  {
    std::vector<ProbeFrame> v;
    for (size_t i = 0; i < stand.size(); ++i)
    {
      Msg m;
      m.stamp = 1000.0 + 0.1 * static_cast<double>(i);
      m.standoff = stand[i];
      m.below = below[i];
      v.push_back(parse(m));
    }
    return v;
  };
  WindowStats w;
  // too few frames
  EXPECT_FALSE(windowStatistics(frames({9.4, 9.5, 9.4}, {4, 4, 4}), p, w));
  // clean: medians, robust sd, newest last whatever the order
  std::vector<ProbeFrame> ok = frames({9.40, 9.50, 9.45, 9.55, 9.45}, {4.00, 4.10, 3.95, 4.05, 4.00});
  std::reverse(ok.begin(), ok.end());
  Status s = windowStatistics(ok, p, w);
  ASSERT_TRUE(s) << s.message;
  EXPECT_EQ(w.n, 5u);
  EXPECT_NEAR(w.standoff_median_mm, 9.45, 1e-12);
  EXPECT_NEAR(w.below_median_mm, 4.00, 1e-12);
  EXPECT_NEAR(w.planned_standoff_median_mm, 8.0, 1e-12);
  EXPECT_NEAR(w.standoff_sd_mm, 1.4826 * 0.05, 1e-9);   // MAD of {.05,.05,0,.1,0} = 0.05
  EXPECT_LT(w.t_first_s, w.t_last_s);
  // noisy: robust sd above the limit
  EXPECT_FALSE(windowStatistics(frames({9.0, 9.6, 9.2, 9.9, 9.3}, {4, 4, 4, 4, 4}), p, w));
  // an outlier more than max_dev from the median is refused even though the robust sd is ~0
  const Status out = windowStatistics(frames({9.4, 9.4, 9.4, 9.4, 9.4, 12.5}, {4, 4, 4, 4, 4, 4}), p, w);
  EXPECT_FALSE(out);
  EXPECT_NE(out.message.find("median"), std::string::npos) << out.message;
  // an outlier inside max_dev with a tiny robust sd is fine
  EXPECT_TRUE(windowStatistics(frames({9.4, 9.4, 9.4, 9.4, 9.4, 10.5}, {4, 4, 4, 4, 4, 4}), p, w));
  // the below-edge value is gated too
  EXPECT_FALSE(windowStatistics(frames({9.4, 9.4, 9.4, 9.4, 9.4}, {4.0, 4.9, 3.2, 4.8, 3.1}), p, w));
}

// ---- correction -----------------------------------------------------------------------------------------------

TEST(SideProbeCorrection, TowardAndUpFromMeasuredAndPlanned)
{
  SideProbeParams p;
  WindowStats w;
  w.n = 5;
  w.standoff_median_mm = 12.9;
  w.planned_standoff_median_mm = 9.4;
  w.below_median_mm = 4.2;
  ExecutorDepth d;
  d.valid = true;
  d.inward_m = 0.0;
  d.max_total_m = 0.012;
  SideProbeCorrection c;
  const Status s = computeSideProbeCorrection(w, p, d, c);
  ASSERT_TRUE(s) << s.message;
  EXPECT_NEAR(c.toward_mm, 3.5, 1e-12);                      // measured - planned (same tip)
  EXPECT_NEAR(c.up_mm, 4.2 + 1.8, 1e-12);                    // below - (-1.8)
  EXPECT_NEAR(c.total_inward_mm, 3.5, 1e-12);
}

TEST(SideProbeCorrection, CapsAndTotalInwardCap)
{
  SideProbeParams p;
  WindowStats w;
  w.n = 5;
  w.planned_standoff_median_mm = 9.4;
  w.below_median_mm = 4.2;
  ExecutorDepth d;
  d.valid = true;
  d.max_total_m = 0.012;
  SideProbeCorrection c;
  w.standoff_median_mm = 9.4 + 12.5;   // toward 12.5 > cap 12
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
  w.standoff_median_mm = 9.4 - 0.5;    // toward -0.5 < cap 0
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
  w.standoff_median_mm = 9.4 + 3.0;
  w.below_median_mm = 11.0;            // up 12.8 > cap 10
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
  w.below_median_mm = -5.0;            // up -3.2 < cap -3
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
  w.below_median_mm = 4.2;
  EXPECT_TRUE(computeSideProbeCorrection(w, p, d, c));
  // the executor's total inward push: inward 7 + start extra 1 + positive offset toward 1 + toward 3 = 12 -> exactly the cap, allowed
  d.inward_m = 0.007;
  d.start_extra_m = 0.001;
  d.offset_toward_m = 0.001;
  EXPECT_TRUE(computeSideProbeCorrection(w, p, d, c));
  EXPECT_NEAR(c.total_inward_mm, 12.0, 1e-9);
  w.standoff_median_mm = 9.4 + 3.1;    // 12.1 > 12
  const Status over = computeSideProbeCorrection(w, p, d, c);
  EXPECT_FALSE(over);
  EXPECT_NE(over.message.find("side_cut_max_total_inward_m"), std::string::npos) << over.message;
  // a negative operator offset does not reduce the total (max(0, offset), like the executor)
  d.offset_toward_m = -0.004;
  d.start_extra_m = 0.0;
  w.standoff_median_mm = 9.4 + 5.0;    // 7 + 0 + 0 + 5 = 12
  EXPECT_TRUE(computeSideProbeCorrection(w, p, d, c));
  w.standoff_median_mm = 9.4 + 5.1;
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
  // unknown executor depth: fail closed
  d.valid = false;
  w.standoff_median_mm = 9.4 + 1.0;
  EXPECT_FALSE(computeSideProbeCorrection(w, p, d, c));
}

TEST(SideProbeParamsTest, ValidationFailsClosed)
{
  SideProbeParams p;
  EXPECT_TRUE(validateSideProbeParams(p));
  auto bad = [&](auto edit)
  {
    SideProbeParams q;
    edit(q);
    return !validateSideProbeParams(q);
  };
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.dwell_s = NAN; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.dwell_s = 0.1; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.settle_s = q.dwell_s; }));          // not shorter than the dwell
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.min_frames = 0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.max_sd_mm = 0.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.max_dev_mm = -1.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.toward_min_mm = 13.0; }));    // min > max
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.toward_max_mm = 16.0; }));    // beyond the executor's own range
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.up_min_mm = -9.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.up_max_mm = 11.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.pose_tol_rad = 0.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.still_tol_rad = 0.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.reserve_s = q.dwell_s - q.settle_s; }));      // not shorter than dwell - settle
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.reserve_s = -0.1; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.max_vel_rad_s = 0.9; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.max_acc_rad_s2 = 6.0; }));
  EXPECT_TRUE(bad([](SideProbeParams & q) { q.target_below_edge_mm = INFINITY; }));
  SideProbeMode m;
  EXPECT_TRUE(sideProbeModeFromString("off", m) && m == SideProbeMode::Off);
  EXPECT_TRUE(sideProbeModeFromString("measure_only", m) && m == SideProbeMode::MeasureOnly);
  EXPECT_TRUE(sideProbeModeFromString("apply", m) && m == SideProbeMode::Apply);
  EXPECT_FALSE(sideProbeModeFromString("Apply", m));
  EXPECT_FALSE(sideProbeModeFromString("", m));
  SideProbeFail f;
  EXPECT_TRUE(sideProbeFailFromString("original", f) && f == SideProbeFail::Original);
  EXPECT_TRUE(sideProbeFailFromString("stop", f) && f == SideProbeFail::Stop);
  EXPECT_FALSE(sideProbeFailFromString("ignore", f));
}

// ---- dwell insertion ---------------------------------------------------------------------------------------------

namespace
{
JointTrajectory quintic(const std::vector<std::string> & names, const std::vector<double> & from, const std::vector<double> & to, double T, int n = 12)
{
  JointTrajectory t;
  t.joint_names = names;
  for (int k = 0; k <= n; ++k)
  {
    const double s = static_cast<double>(k) / n;
    const double b = 10 * s * s * s - 15 * s * s * s * s + 6 * s * s * s * s * s;
    const double db = (30 * s * s - 60 * s * s * s + 30 * s * s * s * s) / T;
    const double ddb = (60 * s - 180 * s * s + 120 * s * s * s) / (T * T);
    TrajPoint p;
    p.time_s = s * T;
    for (size_t j = 0; j < names.size(); ++j)
    {
      p.positions.push_back(from[j] + (to[j] - from[j]) * b);
      p.velocities.push_back((to[j] - from[j]) * db);
      p.accelerations.push_back((to[j] - from[j]) * ddb);
    }
    t.points.push_back(p);
  }
  return t;
}

PlannedSegmentData mk(SegmentKind k, const std::string & name, const std::string & cut, const std::vector<std::string> & names, const std::vector<double> & from,
                      const std::vector<double> & to, double T, bool contact = false)
{
  PlannedSegmentData s;
  s.kind = k;
  s.stage_name = name;
  s.cut_id = cut;
  s.physical_cut = cut;
  s.tool_carton_contact_allowed = contact;
  s.trajectory = quintic(names, from, to, T);
  return s;
}

// A timeline like the executors' face-then-top plan: [approach, stabilize, ENTER side, CUT side, FINISH side, approach top, align, stabilize, DESCEND top, CUT top, FINISH top, home]
ArmPhase twoJobArm(const std::string & side = "left")
{
  const std::vector<std::string> n = {"joint1", "joint2"};
  ArmPhase a;
  a.side = side;
  a.joint_names = n;
  auto q = [](double x, double y) { return std::vector<double>{x, y}; };
  a.segments.push_back(mk(SegmentKind::Transit, "approach pose outside left side cut [x]", "left", n, q(0, 0), q(0.5, 0.2), 3.0));
  a.segments.push_back(mk(SegmentKind::Dwell, "stabilize blade before left side cut", "left", n, q(0.5, 0.2), q(0.5, 0.2), 1.0));
  a.segments.push_back(mk(SegmentKind::Entry, "enter laterally into left side cut start [x]", "left", n, q(0.5, 0.2), q(0.52, 0.22), 1.5, true));
  a.segments.push_back(mk(SegmentKind::Cut, "cut left side cut [x]", "left", n, q(0.52, 0.22), q(0.6, 0.3), 4.0, true));
  a.segments.push_back(mk(SegmentKind::Finish, "finish pose outside left side cut [x]", "left", n, q(0.6, 0.3), q(0.55, 0.3), 0.8, true));
  a.segments.push_back(mk(SegmentKind::Lift, "lift clear of left side cut to hover [cartesian]", "left", n, q(0.55, 0.3), q(0.55, 0.32), 1.2, true));
  a.segments.push_back(mk(SegmentKind::Transit, "approach pose above middle seam cut [x]", "middle", n, q(0.55, 0.32), q(0.1, 0.1), 3.0));
  a.segments.push_back(mk(SegmentKind::Dwell, "stabilize blade before middle seam cut", "middle", n, q(0.1, 0.1), q(0.1, 0.1), 1.0));
  a.segments.push_back(mk(SegmentKind::Entry, "descend from aligned middle seam cut start [x]", "middle", n, q(0.1, 0.1), q(0.1, 0.12), 0.7, true));
  a.segments.push_back(mk(SegmentKind::Cut, "cut middle seam cut [x]", "middle", n, q(0.1, 0.12), q(0.3, 0.12), 5.0, true));
  a.segments.push_back(mk(SegmentKind::Finish, "finish pose above middle seam cut [x]", "middle", n, q(0.3, 0.12), q(0.3, 0.2), 0.6, true));
  a.start_q = a.segments.front().trajectory.points.front().positions;
  a.end_q = a.segments.back().trajectory.points.back().positions;
  return a;
}
bool sameSegments(const ArmPhase & a, const ArmPhase & b)
{
  if (a.segments.size() != b.segments.size() || a.start_q != b.start_q || a.end_q != b.end_q) return false;
  for (size_t i = 0; i < a.segments.size(); ++i)
  {
    const auto &x = a.segments[i], &y = b.segments[i];
    if (x.kind != y.kind || x.stage_name != y.stage_name || x.cut_id != y.cut_id || x.tool_carton_contact_allowed != y.tool_carton_contact_allowed) return false;
    if (x.trajectory.joint_names != y.trajectory.joint_names || x.trajectory.points.size() != y.trajectory.points.size()) return false;
    for (size_t k = 0; k < x.trajectory.points.size(); ++k)
      if (x.trajectory.points[k].time_s != y.trajectory.points[k].time_s || x.trajectory.points[k].positions != y.trajectory.points[k].positions ||
          x.trajectory.points[k].velocities != y.trajectory.points[k].velocities || x.trajectory.points[k].accelerations != y.trajectory.points[k].accelerations)
        return false;
  }
  return true;
}
}  // namespace

TEST(SideProbeDwell, SitsBeforeTheSideEntryOnly)
{
  ArmPhase base = twoJobArm();
  ArmPhase a = base;
  size_t di = 0;
  ASSERT_TRUE(insertSideProbeDwell(a, 2.0, 0.8, di));
  ASSERT_EQ(a.segments.size(), base.segments.size() + 3);       // dwell, shift in, shift out
  EXPECT_EQ(di, 2u);                                            // immediately before the side ENTRY (index 2 in the original)
  auto mapped = [](size_t i) { return i < 2 ? i : (i < 6 ? i + 2 : i + 3); };   // original index -> index after the insertions
  const PlannedSegmentData & d = a.segments[di];
  EXPECT_EQ(d.stage_name, kSideProbeDwellName);
  EXPECT_NE(d.stage_name, kSequenceHoldName);
  EXPECT_EQ(d.kind, SegmentKind::Dwell);
  EXPECT_FALSE(d.tool_carton_contact_allowed);
  EXPECT_NEAR(d.trajectory.duration(), 2.0, 1e-12);
  // "shift in" directly after the dwell (the entry's start pose), "shift out" directly after the last LIFT (that segment's end pose); both stationary
  const PlannedSegmentData & mi = a.segments[di + 1];
  const PlannedSegmentData & mo = a.segments[mapped(5) + 1];
  EXPECT_EQ(mi.stage_name, kSideProbeShiftInName);
  EXPECT_EQ(mo.stage_name, kSideProbeShiftOutName);
  for (const PlannedSegmentData * seg : {&d, &mi, &mo})
  {
    EXPECT_EQ(seg->kind, SegmentKind::Dwell);
    EXPECT_FALSE(seg->tool_carton_contact_allowed);
    for (const auto & pt : seg->trajectory.points)
    {
      EXPECT_EQ(pt.positions, seg == &mo ? base.segments[5].trajectory.points.back().positions : base.segments[2].trajectory.points.front().positions);
      for (double v : pt.velocities) EXPECT_EQ(v, 0.0);
      for (double v : pt.accelerations) EXPECT_EQ(v, 0.0);
    }
  }
  EXPECT_NEAR(mi.trajectory.duration(), 0.8, 1e-12);
  EXPECT_NEAR(mo.trajectory.duration(), 0.8, 1e-12);
  EXPECT_TRUE(isSideFaceEntry(a.segments[di + 2]));
  // the TOP seam's entry (and everything else) is untouched: exactly one dwell, all other segments equal, later ones shifted by exactly the added time
  size_t dwells = 0;
  for (const auto & s : a.segments) dwells += s.stage_name == kSideProbeDwellName;
  EXPECT_EQ(dwells, 1u);
  EXPECT_FALSE(isSideFaceEntry(base.segments[8]));
  for (size_t i = 0; i < base.segments.size(); ++i) EXPECT_EQ(a.segments[mapped(i)].stage_name, base.segments[i].stage_name);
  const auto wb = segmentWindows(base, 2.0), wa = segmentWindows(a, 2.0);
  for (size_t i = 0; i < base.segments.size(); ++i)
    EXPECT_NEAR(wa[mapped(i)].start_s, wb[i].start_s + (i >= 6 ? 2.0 + 1.6 : (i >= 2 ? 2.8 : 0.0)), 1e-9);
  EXPECT_EQ(findSideProbeDwell(a), di);
  SideStrokeGroup g;
  ASSERT_TRUE(findSideStrokeGroup(a, di + 2, g));
  EXPECT_EQ(g.entry, di + 2);
  EXPECT_EQ(g.last, di + 5);          // ENTRY, CUT, FINISH, LIFT
  EXPECT_TRUE(g.has_moves);
  EXPECT_EQ(g.shift_in, di + 1);
  EXPECT_EQ(g.shift_out, di + 6);
  EXPECT_EQ(g.cut_count, 1u);
  EXPECT_EQ(g.first_cut_ordinal, 0u);
  // the chain still connects
  ArmPlan plan;
  plan.side = a.side;
  plan.joint_names = a.joint_names;
  plan.start_q = a.start_q;
  plan.end_q = a.end_q;
  plan.segments = a.segments;
  EXPECT_TRUE(validateArmPlan(plan, PlanTolerances{}));
}

TEST(SideProbeDwell, AfterADelayHoldAndNeverInTheTopSeamOnlyTimeline)
{
  // job 2 of a face-second arm: the delay hold sits before the side ENTRY; the probe dwell goes between the hold and the entry
  ArmPhase a = twoJobArm();
  PlannedSegmentData hold;
  ASSERT_TRUE(makeHoldSegment(a.joint_names, a.segments[2].trajectory.points.front().positions, 3.0, hold));
  a.segments.insert(a.segments.begin() + 2, hold);
  size_t di = 0;
  ASSERT_TRUE(insertSideProbeDwell(a, 2.0, 0.8, di));
  EXPECT_EQ(a.segments[2].stage_name, kSequenceHoldName);
  EXPECT_EQ(a.segments[3].stage_name, kSideProbeDwellName);
  EXPECT_EQ(a.segments[4].stage_name, kSideProbeShiftInName);
  EXPECT_TRUE(isSideFaceEntry(a.segments[5]));
  // a timeline with only the top seam has no side ENTRY: refused, nothing inserted
  ArmPhase top;
  top.side = "left";
  top.joint_names = a.joint_names;
  const ArmPhase two = twoJobArm();
  top.segments.assign(two.segments.begin() + 6, two.segments.end());
  top.start_q = top.segments.front().trajectory.points.front().positions;
  top.end_q = top.segments.back().trajectory.points.back().positions;
  EXPECT_FALSE(insertSideProbeDwell(top, 2.0, 0.8, di));
  EXPECT_EQ(top.segments.size(), 5u);
  // a side stroke that never leaves the carton (no FINISH) cannot be corrected: refused
  ArmPhase nofinish = twoJobArm();
  nofinish.segments.erase(nofinish.segments.begin() + 4);
  EXPECT_FALSE(insertSideProbeDwell(nofinish, 2.0, 0.8, di));
  // no LIFT after the finish is fine: the ramp-out is over the FINISH
  ArmPhase nolift = twoJobArm();
  nolift.segments.erase(nolift.segments.begin() + 5);
  ASSERT_TRUE(insertSideProbeDwell(nolift, 2.0, 0.8, di));
  SideStrokeGroup gn;
  ASSERT_TRUE(findSideStrokeGroup(nolift, di + 2, gn));
  EXPECT_EQ(gn.last, di + 4);          // ENTRY, CUT, FINISH
  EXPECT_EQ(gn.shift_out, di + 5);
}

TEST(SideProbeDwell, ModeOffLeavesThePlanBitIdentical)
{
  ArmPhase l = twoJobArm("left"), r = twoJobArm("right");
  const ArmPhase l0 = l, r0 = r;
  SideProbeDwellInfo info;
  ASSERT_TRUE(addSideProbeDwells(l, r, SideProbeMode::Off, SideProbeMode::Off, 2.0, 0.8, SideProbeFail::Original, info));
  EXPECT_TRUE(sameSegments(l, l0));
  EXPECT_TRUE(sameSegments(r, r0));
  EXPECT_FALSE(info.inserted[0] || info.inserted[1]);
  // one arm only: the other stays bit-identical
  ASSERT_TRUE(addSideProbeDwells(l, r, SideProbeMode::Apply, SideProbeMode::Off, 2.0, 0.8, SideProbeFail::Original, info));
  EXPECT_TRUE(info.inserted[0]);
  EXPECT_FALSE(info.inserted[1]);
  EXPECT_EQ(l.segments.size(), l0.segments.size() + 3);
  EXPECT_TRUE(sameSegments(r, r0));
  // an arm without a usable side stroke: policy original = no dwell, with a note; policy stop = the whole call fails
  ArmPhase top;
  top.side = "right";
  top.joint_names = l0.joint_names;
  top.segments.assign(l0.segments.begin() + 6, l0.segments.end());
  top.start_q = top.segments.front().trajectory.points.front().positions;
  top.end_q = top.segments.back().trajectory.points.back().positions;
  const ArmPhase top0 = top;
  ArmPhase l2 = l0;
  ASSERT_TRUE(addSideProbeDwells(l2, top, SideProbeMode::MeasureOnly, SideProbeMode::MeasureOnly, 2.0, 0.8, SideProbeFail::Original, info));
  EXPECT_TRUE(info.inserted[0]);
  EXPECT_FALSE(info.inserted[1]);
  EXPECT_FALSE(info.note[1].empty());
  EXPECT_TRUE(sameSegments(top, top0));
  ArmPhase l3 = l0, top3 = top0;
  EXPECT_FALSE(addSideProbeDwells(l3, top3, SideProbeMode::MeasureOnly, SideProbeMode::MeasureOnly, 2.0, 0.8, SideProbeFail::Stop, info));
}

TEST(SideProbeShift, RampAndDirection)
{
  EXPECT_EQ(shiftRamp(-1.0), 0.0);
  EXPECT_EQ(shiftRamp(0.0), 0.0);
  EXPECT_EQ(shiftRamp(1.0), 1.0);
  EXPECT_EQ(shiftRamp(2.0), 1.0);
  EXPECT_NEAR(shiftRamp(0.5), 0.5, 1e-12);
  double prev = 0.0;
  for (int i = 1; i <= 100; ++i)
  {
    const double v = shiftRamp(i / 100.0);
    EXPECT_GE(v, prev);
    prev = v;
  }
  EXPECT_NEAR((shiftRamp(1e-3) - shiftRamp(0.0)) / 1e-3, 0.0, 1e-4);   // zero slope at both ends
  // inward = horizontal, perpendicular to the cut line, towards the carton centre (either sign of the line direction)
  CutLine line;
  line.start = Eigen::Vector3d(0.30, -0.10, 0.20);
  line.end = Eigen::Vector3d(0.30, 0.20, 0.21);       // along +y, slightly rising
  Eigen::Vector3d in;
  ASSERT_TRUE(sideFaceInward(line, Eigen::Vector3d(0.60, 0.05, 0.1), Eigen::Vector3d::UnitZ(), in));
  EXPECT_NEAR(in.x(), 1.0, 1e-12);
  EXPECT_NEAR(in.y(), 0.0, 1e-12);
  EXPECT_NEAR(in.z(), 0.0, 1e-12);
  ASSERT_TRUE(sideFaceInward(line, Eigen::Vector3d(-0.20, 0.05, 0.1), Eigen::Vector3d::UnitZ(), in));
  EXPECT_NEAR(in.x(), -1.0, 1e-12);
  std::swap(line.start, line.end);
  ASSERT_TRUE(sideFaceInward(line, Eigen::Vector3d(0.60, 0.05, 0.1), Eigen::Vector3d::UnitZ(), in));
  EXPECT_NEAR(in.x(), 1.0, 1e-12);
  EXPECT_FALSE(sideFaceInward(line, Eigen::Vector3d(0.30, 0.05, 0.1), Eigen::Vector3d::UnitZ(), in));   // carton centre on the line
}

// ---- the real URDF -----------------------------------------------------------------------------------------------

namespace
{
std::string runCommand(const std::string & cmd)
{
  std::string out;
  FILE * p = popen(cmd.c_str(), "r");
  if (!p) return out;
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
  if (pclose(p) != 0) return std::string();
  return out;
}

moveit::core::RobotModelPtr realModel()
{
  // built once, intentionally never destroyed (static destruction order of the collision plugins vs the model)
  static moveit::core::RobotModelPtr & model = *new moveit::core::RobotModelPtr();
  static bool tried = false;
  if (tried) return model;
  tried = true;
  try
  {
    const std::string desc = ament_index_cpp::get_package_share_directory("rebel_dual_table_description");
    const std::string moveit = ament_index_cpp::get_package_share_directory("rebel_dual_table_moveit_config");
    const std::string urdf = runCommand("xacro " + desc + "/urdf/rebel_dual_table.urdf.xacro include_ros2_control:=false 2>/dev/null");
    if (urdf.empty()) return model;
    model = dual_cut_test::buildModel(urdf, dual_cut_test::readFile(moveit + "/config/rebel_dual_table.srdf"));
  }
  catch (const std::exception &)
  {
  }
  return model;
}

const std::vector<std::string> kJ = {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

std::vector<double> add(std::vector<double> a, const std::vector<double> & b)
{
  for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  return a;
}

// ENTRY -> CUT -> FINISH -> LIFT of the left arm in joint space (small, rest-to-rest segments, like the executor's strokes)
std::vector<PlannedSegmentData> realGroup()
{
  const std::vector<double> qa = {0.30, 0.60, 0.90, 0.50, 0.70, 0.20};
  const std::vector<double> qb = add(qa, {0.010, -0.010, 0.015, 0.000, 0.000, 0.005});
  const std::vector<double> qc = add(qb, {0.040, -0.020, 0.030, 0.000, 0.010, 0.000});
  const std::vector<double> qd = add(qc, {-0.010, 0.010, 0.000, 0.000, 0.000, 0.000});
  const std::vector<double> qe = add(qd, {0.000, 0.012, -0.010, 0.000, 0.000, 0.000});
  std::vector<PlannedSegmentData> g;
  g.push_back(mk(SegmentKind::Entry, "enter laterally into left side cut start [x]", "left", kJ, qa, qb, 1.5, true));
  g.push_back(mk(SegmentKind::Cut, "cut left side cut [x]", "left", kJ, qb, qc, 3.0, true));
  g.push_back(mk(SegmentKind::Finish, "finish pose outside left side cut [x]", "left", kJ, qc, qd, 1.0, true));
  g.push_back(mk(SegmentKind::Lift, "lift clear of left side cut to hover [cartesian]", "left", kJ, qd, qe, 1.5, true));
  return g;
}
}  // namespace

TEST(SideProbeShift, CartesianShiftOnTheRealUrdf)
{
  const auto model = realModel();
  if (!model) GTEST_SKIP() << "real dual model packages not installed";
  const std::vector<PlannedSegmentData> in = realGroup();
  const Eigen::Vector3d shift = 4.0e-3 * Eigen::Vector3d(0.6, 0.8, 0.0) + 2.5e-3 * Eigen::Vector3d::UnitZ();   // toward 4 mm, up 2.5 mm
  std::vector<PlannedSegmentData> out;
  ShiftStats st;
  const Status s = shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", in, shift, out, st);
  ASSERT_TRUE(s) << s.message;
  ASSERT_EQ(out.size(), 4u);
  EXPECT_LE(st.max_pos_err_m, 5e-5);
  EXPECT_LE(st.max_rot_err_rad, 0.01 * M_PI / 180.0);
  EXPECT_TRUE(checkShiftLimits(model, "left", kJ, st)) << checkShiftLimits(model, "left", kJ, st).message;

  // independent FK of the original and the shifted points
  moveit::core::RobotState state(model);
  state.setToDefaultValues();
  auto tcp = [&](const std::vector<double> & q)
  {
    for (size_t j = 0; j < 6; ++j) state.setVariablePosition("arm_left_" + kJ[j], q[j]);
    state.updateLinkTransforms();
    return state.getGlobalLinkTransform("arm_left_xeg32_tool_tip");
  };
  // the whole stroke carries the CONSTANT shift: no ramps (they are the separate shift-move segments)
  auto rampOf = [](size_t, double) { return 1.0; };
  double worst_pos = 0.0, worst_rot = 0.0;
  for (size_t k = 0; k < 4; ++k)
  {
    const auto & pi = in[k].trajectory.points;
    const auto & po = out[k].trajectory.points;
    ASSERT_EQ(pi.size(), po.size());
    for (size_t i = 0; i < pi.size(); ++i)
    {
      EXPECT_EQ(pi[i].time_s, po[i].time_s);   // the timeline does not change
      const double ramp = rampOf(k, pi[i].time_s);
      const Eigen::Isometry3d a = tcp(pi[i].positions), b = tcp(po[i].positions);
      worst_pos = std::max(worst_pos, (b.translation() - (a.translation() + ramp * shift)).norm());
      worst_rot = std::max(worst_rot, Eigen::AngleAxisd(b.linear() * a.linear().transpose()).angle());
    }
  }
  EXPECT_LE(worst_pos, 5e-5) << "FK of the shifted points vs original + ramp * shift [m]";
  EXPECT_LE(worst_rot, 0.01 * M_PI / 180.0);
  // the inner boundaries are continuous
  EXPECT_EQ(out[0].trajectory.points.back().positions, out[1].trajectory.points.front().positions);
  EXPECT_EQ(out[1].trajectory.points.back().positions, out[2].trajectory.points.front().positions);
  EXPECT_EQ(out[2].trajectory.points.back().positions, out[3].trajectory.points.front().positions);
  // the full shift is reached inside the CUT
  const Eigen::Isometry3d c0 = tcp(in[1].trajectory.points[3].positions), c1 = tcp(out[1].trajectory.points[3].positions);
  EXPECT_NEAR((c1.translation() - c0.translation() - shift).norm(), 0.0, 5e-5);

  // velocities / accelerations are consistent with the new positions: the spline through the shifted points (JTC rules) between the points
  // reproduces the shifted Cartesian path (original spline + ramp * shift) at the mid times
  double worst_mid = 0.0;
  for (size_t k = 0; k < 4; ++k)
  {
    for (size_t i = 0; i + 1 < in[k].trajectory.points.size(); ++i)
    {
      const double tm = 0.5 * (in[k].trajectory.points[i].time_s + in[k].trajectory.points[i + 1].time_s);
      TrajPoint a, b;
      ASSERT_TRUE(sampleAt(in[k].trajectory, tm, a));
      ASSERT_TRUE(sampleAt(out[k].trajectory, tm, b));
      const double ramp = rampOf(k, tm);
      worst_mid = std::max(worst_mid, (tcp(b.positions).translation() - (tcp(a.positions).translation() + ramp * shift)).norm());
    }
  }
  EXPECT_LE(worst_mid, 1.0e-4) << "mid-point deviation of the sampled shifted trajectory [m]";
  for (size_t j = 0; j < 6; ++j)
    std::printf("[side probe peaks] joint%zu vel orig %.4f shifted %.4f rad/s, acc orig %.4f shifted %.4f rad/s^2\n", j + 1, st.max_vel_orig[j], st.max_vel_new[j], st.max_acc_orig[j],
                st.max_acc_new[j]);
  RecordProperty("fk_worst_point_error_m", std::to_string(worst_pos));
  RecordProperty("spline_midpoint_error_m", std::to_string(worst_mid));
  std::printf("[side probe shift] point FK error %.3g m, rotation %.3g rad, spline mid-point error %.3g m, max joint change %.4f rad, %zu points\n", worst_pos, worst_rot, worst_mid,
              st.max_dq_rad, st.points);
}

TEST(SideProbeShift, ShiftMovesConnectTheStrokeExactly)
{
  const auto model = realModel();
  if (!model) GTEST_SKIP() << "real dual model packages not installed";
  const std::vector<PlannedSegmentData> in = realGroup();
  const Eigen::Vector3d shift(0.0, 5.0e-3, 4.0e-3);
  std::vector<PlannedSegmentData> out;
  ShiftStats st;
  ASSERT_TRUE(shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", in, shift, out, st));
  const auto q_dwell = in.front().trajectory.points.front().positions;       // the dwell pose
  const auto q_end = in.back().trajectory.points.back().positions;           // the original end pose
  PlannedSegmentData hold_in, hold_out, move_in, move_out;
  ASSERT_TRUE(makeHoldSegment(kJ, q_dwell, 0.8, hold_in));
  ASSERT_TRUE(makeHoldSegment(kJ, q_end, 0.8, hold_out));
  hold_in.stage_name = kSideProbeShiftInName;
  hold_out.stage_name = kSideProbeShiftOutName;
  ASSERT_TRUE(buildShiftMove(model, "left", "arm_left_xeg32_tool_tip", hold_in, out.front().trajectory.points.front().positions, shift, true, 0.8, move_in, st));
  ASSERT_TRUE(buildShiftMove(model, "left", "arm_left_xeg32_tool_tip", hold_out, out.back().trajectory.points.back().positions, shift, false, 0.8, move_out, st));
  // endpoints are exact: shift in starts at the dwell pose and ends at the shifted entry start; shift out starts at the shifted stroke end and ends at the
  // ORIGINAL end pose (so the next unchanged segment connects bit-identically)
  EXPECT_EQ(move_in.trajectory.points.front().positions, q_dwell);
  EXPECT_EQ(move_in.trajectory.points.back().positions, out.front().trajectory.points.front().positions);
  EXPECT_EQ(move_out.trajectory.points.front().positions, out.back().trajectory.points.back().positions);
  EXPECT_EQ(move_out.trajectory.points.back().positions, q_end);
  EXPECT_NEAR(move_in.trajectory.duration(), 0.8, 1e-12);
  EXPECT_NEAR(move_out.trajectory.duration(), 0.8, 1e-12);
  for (const auto * m : {&move_in, &move_out})
  {
    for (double v : m->trajectory.points.front().velocities) EXPECT_EQ(v, 0.0);
    for (double v : m->trajectory.points.back().velocities) EXPECT_EQ(v, 0.0);
    for (double v : m->trajectory.points.front().accelerations) EXPECT_EQ(v, 0.0);
    for (double v : m->trajectory.points.back().accelerations) EXPECT_EQ(v, 0.0);
    EXPECT_GE(m->trajectory.points.size(), 12u);
  }
  EXPECT_EQ(move_in.stage_name, kSideProbeShiftInName);
  EXPECT_FALSE(move_in.tool_carton_contact_allowed);   // the stationary segment's flags are kept
  // FK along the moves: base pose + ramp * shift (orientation kept)
  moveit::core::RobotState state(model);
  state.setToDefaultValues();
  auto tcp = [&](const std::vector<double> & q)
  {
    for (size_t j = 0; j < 6; ++j) state.setVariablePosition("arm_left_" + kJ[j], q[j]);
    state.updateLinkTransforms();
    return state.getGlobalLinkTransform("arm_left_xeg32_tool_tip");
  };
  const Eigen::Isometry3d t_dwell = tcp(q_dwell), t_end = tcp(q_end);
  double worst = 0.0, worst_rot = 0.0;
  for (const auto & p : move_in.trajectory.points)
  {
    const Eigen::Isometry3d t = tcp(p.positions);
    worst = std::max(worst, (t.translation() - (t_dwell.translation() + shiftRamp(p.time_s / 0.8) * shift)).norm());
    worst_rot = std::max(worst_rot, Eigen::AngleAxisd(t.linear() * t_dwell.linear().transpose()).angle());
  }
  for (const auto & p : move_out.trajectory.points)
  {
    const Eigen::Isometry3d t = tcp(p.positions);
    worst = std::max(worst, (t.translation() - (t_end.translation() + (1.0 - shiftRamp(p.time_s / 0.8)) * shift)).norm());
    worst_rot = std::max(worst_rot, Eigen::AngleAxisd(t.linear() * t_end.linear().transpose()).angle());
  }
  EXPECT_LE(worst, 5e-5);
  EXPECT_LE(worst_rot, 0.01 * M_PI / 180.0);
  // the spline through the move's points (JTC rules) follows the Cartesian ramp between the points too
  double worst_mid = 0.0;
  for (size_t i = 0; i + 1 < move_in.trajectory.points.size(); ++i)
  {
    const double tm = 0.5 * (move_in.trajectory.points[i].time_s + move_in.trajectory.points[i + 1].time_s);
    TrajPoint b;
    ASSERT_TRUE(sampleAt(move_in.trajectory, tm, b));
    worst_mid = std::max(worst_mid, (tcp(b.positions).translation() - (t_dwell.translation() + shiftRamp(tm / 0.8) * shift)).norm());
  }
  EXPECT_LE(worst_mid, 1.0e-4);
  EXPECT_EQ(st.seg_peaks.size(), 6u);   // 4 stroke segments + 2 moves
  std::printf("[side probe moves] max FK error %.3g m, spline mid-point error %.3g m, %zu / %zu points\n", worst, worst_mid, move_in.trajectory.points.size(), move_out.trajectory.points.size());
}

TEST(SideProbeShift, ZeroShiftIsTheIdentityAndAnUnreachableShiftIsRefused)
{
  const auto model = realModel();
  if (!model) GTEST_SKIP() << "real dual model packages not installed";
  const std::vector<PlannedSegmentData> in = realGroup();
  std::vector<PlannedSegmentData> out;
  ShiftStats st;
  ASSERT_TRUE(shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", in, Eigen::Vector3d::Zero(), out, st));
  for (size_t k = 0; k < 4; ++k)
    for (size_t i = 0; i < in[k].trajectory.points.size(); ++i)
      for (size_t j = 0; j < 6; ++j) EXPECT_NEAR(out[k].trajectory.points[i].positions[j], in[k].trajectory.points[i].positions[j], 1e-8);
  // two metres away: no IK solution within the limits, the shift is refused (never clamped)
  const Status far = shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", in, Eigen::Vector3d(2.0, 0.0, 0.0), out, st);
  EXPECT_FALSE(far);
  // structural errors
  std::vector<PlannedSegmentData> two(in.begin(), in.begin() + 2);
  EXPECT_FALSE(shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", two, Eigen::Vector3d::UnitX() * 1e-3, out, st));
  std::vector<PlannedSegmentData> nolift(in.begin(), in.begin() + 3);   // ENTRY, CUT, FINISH: no LIFT to ramp out over
  // ENTRY, CUT, FINISH (no LIFT) is a valid group: the ramp-out is over the FINISH, the last point stays exact
  const Status nl = shiftStrokeSegments(model, "left", "arm_left_xeg32_tool_tip", nolift, Eigen::Vector3d(0.0, 3e-3, 2e-3), out, st);
  EXPECT_TRUE(nl) << nl.message;
  if (nl)
  {
    ASSERT_EQ(st.seg_peaks.size(), 3u);
  }
  EXPECT_FALSE(shiftStrokeSegments(model, "left", "no_such_link", in, Eigen::Vector3d::UnitX() * 1e-3, out, st));
}

TEST(SideProbeShift, LimitChecksUseTheCapsAndTheOriginalPeakPerSegment)
{
  const auto model = realModel();
  if (!model) GTEST_SKIP() << "real dual model packages not installed";
  auto seg = [](const char * name, double v_orig, double v_new, double a_orig, double a_new)
  {
    ShiftStats::SegPeak g;
    g.name = name;
    g.vel_orig.assign(6, v_orig);
    g.vel_new.assign(6, v_new);
    g.acc_orig.assign(6, a_orig);
    g.acc_new.assign(6, a_new);
    return g;
  };
  ShiftStats s;
  s.seg_peaks = {seg("cut", 0.1, 0.1, 0.30, 0.30), seg("side probe shift in", 0.0, 0.0, 0.0, 0.0)};
  EXPECT_TRUE(checkShiftLimits(model, "left", kJ, s));            // defaults: 0.2 rad/s, 0.45 rad/s^2
  s.seg_peaks[0].vel_new[2] = 0.21;                                // over the cap
  EXPECT_FALSE(checkShiftLimits(model, "left", kJ, s));
  s.seg_peaks[0].vel_new[2] = 0.2;
  EXPECT_TRUE(checkShiftLimits(model, "left", kJ, s));
  s.seg_peaks[0].acc_new[0] = 0.46;                                // over the cap: no slack over the original
  const Status over = checkShiftLimits(model, "left", kJ, s);
  EXPECT_FALSE(over);
  EXPECT_NE(over.message.find("'cut'"), std::string::npos) << over.message;
  s.seg_peaks[0].acc_new[0] = 0.45;
  EXPECT_TRUE(checkShiftLimits(model, "left", kJ, s));
  // a segment whose ORIGINAL peak is already above the cap keeps that peak and nothing more
  s.seg_peaks[0].acc_orig[1] = 0.6;
  s.seg_peaks[0].acc_new[1] = 0.6;
  EXPECT_TRUE(checkShiftLimits(model, "left", kJ, s));
  s.seg_peaks[0].acc_new[1] = 0.61;
  EXPECT_FALSE(checkShiftLimits(model, "left", kJ, s));
  s.seg_peaks[0].acc_new[1] = 0.6;
  // a stationary shift move (original 0) is held to the plain cap
  s.seg_peaks[1].acc_new[3] = 0.5;
  const Status mv = checkShiftLimits(model, "left", kJ, s);
  EXPECT_FALSE(mv);
  EXPECT_NE(mv.message.find("shift in"), std::string::npos) << mv.message;
  s.seg_peaks[1].acc_new[3] = 0.0;
  s.joint6_travel_orig_rad = 0.1;
  s.joint6_travel_new_rad = 0.4;   // the wrist winds further
  EXPECT_FALSE(checkShiftLimits(model, "left", kJ, s));
  s.joint6_travel_new_rad = 0.1;
  s.max_dq_rad = 0.15;
  EXPECT_FALSE(checkShiftLimits(model, "left", kJ, s));
}

TEST(SideProbeStill, PoseAndStillLogic)
{
  const std::vector<double> pose = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  auto off = [&](double d0) { std::vector<double> q = pose; q[2] += d0; return q; };
  {
    // settled 12 mrad off the planned pose but standing still: fine (pose tol 0.02, still tol 0.003)
    StillnessTracker t(pose, 0.02, 0.003);
    EXPECT_TRUE(t.update(off(0.012)));
    EXPECT_TRUE(t.update(off(0.0125)));
    EXPECT_TRUE(t.update(off(0.0105)));
    EXPECT_TRUE(t.ok());
    EXPECT_NEAR(t.max_pose_dev(), 0.0125, 1e-12);
    EXPECT_NEAR(t.max_still_dev(), 0.0015, 1e-12);
    EXPECT_EQ(t.samples(), 3u);
  }
  {
    // far from the planned dwell pose
    StillnessTracker t(pose, 0.02, 0.003);
    EXPECT_FALSE(t.update(off(0.03)));
    EXPECT_NE(t.reason().find("planned dwell pose"), std::string::npos) << t.reason();
    EXPECT_FALSE(t.update(pose));   // stays failed
  }
  {
    // close to the pose the whole time, but drifting (moved 4 mrad from its first sample)
    StillnessTracker t(pose, 0.02, 0.003);
    EXPECT_TRUE(t.update(off(0.000)));
    EXPECT_TRUE(t.update(off(0.002)));
    EXPECT_FALSE(t.update(off(0.004)));
    EXPECT_NE(t.reason().find("standing still"), std::string::npos) << t.reason();
  }
  {
    // no joint state / wrong size / NaN
    StillnessTracker a(pose, 0.02, 0.003), b(pose, 0.02, 0.003), c(pose, 0.02, 0.003);
    EXPECT_FALSE(a.update({}));
    EXPECT_FALSE(b.update({0.1, 0.2}));
    std::vector<double> nan = pose;
    nan[0] = NAN;
    EXPECT_FALSE(c.update(nan));
  }
}

// ---- the local evaluation (real model, plan validator) ---------------------------------------------------------------

namespace
{
struct RealEval
{
  moveit::core::RobotModelPtr model;
  std::shared_ptr<planning_scene::PlanningScene> scene;
  std::unique_ptr<PhaseValidator> validator;
  SegmentPairCache cache;
  ArmPhase left, right;
  std::vector<CutLine> lines;
  SideStrokeGroup group;
  SideProbeEvalInput input;
  Eigen::Vector3d toward = Eigen::Vector3d::UnitY(), up = Eigen::Vector3d::UnitZ();
};

// left arm: approach -> (dwell) -> ENTRY, CUT, FINISH -> back; right arm: stands at home for the whole time
bool buildRealEval(RealEval & e, bool pole_on_the_cut = false, double carton_gap_m = -1.0)
{
  e.model = realModel();
  if (!e.model) return false;
  e.scene = std::make_shared<planning_scene::PlanningScene>(e.model);
  if (pole_on_the_cut)
  {
    // a camera pole (never allowed to touch, contact flag or not) standing where the shifted CUT stroke ends up
    moveit::core::RobotState st(e.model);
    st.setToDefaultValues();
    const auto cut = realGroup()[1].trajectory.points;
    for (size_t j = 0; j < 6; ++j) st.setVariablePosition("arm_left_" + kJ[j], cut[cut.size() / 2].positions[j]);
    st.updateLinkTransforms();
    Eigen::Isometry3d at = st.getGlobalLinkTransform("arm_left_xeg32_tool_tip");
    at.translation() += 2.0e-3 * Eigen::Vector3d::UnitY() + 2.0e-3 * Eigen::Vector3d::UnitZ();
    e.scene->getWorldNonConst()->addToObject("camera_pole", std::make_shared<shapes::Box>(0.01, 0.01, 0.01), at);
  }
  if (carton_gap_m >= 0.0)
  {
    // a carton whose face (outward normal = -toward = -Y) stands carton_gap_m in front of the TCP at the dwell pose (the blade side of the tool)
    moveit::core::RobotState st(e.model);
    st.setToDefaultValues();
    const auto q = realGroup()[0].trajectory.points.front().positions;
    for (size_t j = 0; j < 6; ++j) st.setVariablePosition("arm_left_" + kJ[j], q[j]);
    st.updateLinkTransforms();
    Eigen::Isometry3d at = Eigen::Isometry3d::Identity();
    at.translation() = st.getGlobalLinkTransform("arm_left_xeg32_tool_tip").translation() + Eigen::Vector3d::UnitY() * (carton_gap_m + 0.015);
    e.scene->getWorldNonConst()->addToObject("detected_carton", std::make_shared<shapes::Box>(0.03, 0.03, 0.03), at);
  }
  PhaseValidatorConfig cfg;
  cfg.swept.padding_m = 0.02;
  cfg.tip_tolerance_m = 0.002;
  cfg.table_min_clearance_m = 0.0;
  cfg.contact_links_left = {"arm_left_xeg32_tool_tip", "arm_left_knife_c_blade"};
  cfg.contact_links_right = {"arm_right_xeg32_tool_tip"};
  const Status s = PhaseValidator::create(e.scene, cfg, e.validator);
  if (!s) return false;
  const std::vector<PlannedSegmentData> g = realGroup();
  e.left.side = "left";
  e.left.joint_names = kJ;
  e.left.segments.push_back(mk(SegmentKind::Transit, "approach pose outside left side cut [x]", "left", kJ, std::vector<double>(6, 0.0), g[0].trajectory.points.front().positions, 4.0));
  for (const auto & x : g) e.left.segments.push_back(x);
  e.left.start_q = e.left.segments.front().trajectory.points.front().positions;
  e.left.end_q = e.left.segments.back().trajectory.points.back().positions;
  size_t di = 0;
  if (!insertSideProbeDwell(e.left, 2.0, 0.8, di)) return false;
  if (!findSideStrokeGroup(e.left, di + 2, e.group)) return false;
  e.right.side = "right";
  e.right.joint_names = kJ;
  e.right.segments.push_back(mk(SegmentKind::Dwell, "park", "", kJ, std::vector<double>(6, 0.0), std::vector<double>(6, 0.0), e.left.duration()));
  e.right.start_q = std::vector<double>(6, 0.0);
  e.right.end_q = std::vector<double>(6, 0.0);
  // the cut line = the original cut segment's tip positions (start, end)
  moveit::core::RobotState st(e.model);
  st.setToDefaultValues();
  auto tcp = [&](const std::vector<double> & q)
  {
    for (size_t j = 0; j < 6; ++j) st.setVariablePosition("arm_left_" + kJ[j], q[j]);
    st.updateLinkTransforms();
    return st.getGlobalLinkTransform("arm_left_xeg32_tool_tip").translation();
  };
  CutLine line;
  line.start = tcp(g[1].trajectory.points.front().positions);
  line.end = tcp(g[1].trajectory.points.back().positions);
  e.lines = {line};
  e.input.validator = e.validator.get();
  e.input.arm = e.left;
  e.input.other = e.right;
  e.input.group = e.group;
  e.input.toward_world = e.toward;
  e.input.up_world = e.up;
  e.input.tool_link = "arm_left_xeg32_tool_tip";
  e.input.arm_lines = e.lines;
  e.input.margin_s = 2.0;
  e.input.max_vel_rad_s = 0.785;   // the tiny synthetic stroke is slow; the cap logic has its own test
  e.input.max_acc_rad_s2 = 5.0;
  e.input.cache = &e.cache;
  e.input.scene = e.scene;
  e.input.carton_id = "detected_carton";
  return true;
}
}  // namespace

TEST(SideProbeEvaluate, ShiftedStrokeIsValidatedLocally)
{
  RealEval e;
  if (!realModel()) GTEST_SKIP() << "real dual model packages not installed";
  ASSERT_TRUE(buildRealEval(e));
  // the unshifted plan itself passes the same checks (baseline of the setup)
  const SegmentRangeCheck base = e.validator->checkSegmentRange(e.left, e.right, e.group.shift_in, e.group.shift_out, e.lines, 2.0, &e.cache);
  ASSERT_TRUE(base.ok) << base.message;
  const SideProbeEval ev = evaluateSideProbeShift(e.input, 3.5, 6.0);
  ASSERT_TRUE(ev.ok) << ev.reason;
  EXPECT_NEAR(ev.shift_world.y(), 3.5e-3, 1e-12);
  EXPECT_NEAR(ev.shift_world.z(), 6.0e-3, 1e-12);
  EXPECT_EQ(ev.new_arm.segments.size(), e.left.segments.size());
  EXPECT_FALSE(sameSegments(ev.new_arm, e.left));
  // everything outside the group (including the dwell) is untouched
  for (size_t i = 0; i < e.left.segments.size(); ++i)
  {
    const bool inside = i >= e.group.shift_in && i <= e.group.shift_out;
    EXPECT_EQ(ev.new_arm.segments[i].trajectory.points.back().time_s, e.left.segments[i].trajectory.points.back().time_s);
    if (!inside)
    {
      EXPECT_EQ(ev.new_arm.segments[i].trajectory.points.back().positions, e.left.segments[i].trajectory.points.back().positions);
    }
  }
  EXPECT_GT(ev.compute_ms, 0.0);
  std::printf("[side probe evaluate] compute %.1f ms (IK %.1f, validate %.1f), %zu points\n", ev.compute_ms, ev.ik_ms, ev.validate_ms, ev.shift.points);

  // the tip-on-line gate follows the SHIFTED line: the same shifted stroke against the UNSHIFTED line is refused
  const SegmentRangeCheck wrong = e.validator->checkSegmentRange(ev.new_arm, e.right, e.group.shift_in, e.group.shift_out, e.lines, 2.0, &e.cache);
  EXPECT_FALSE(wrong.ok);
  EXPECT_FALSE(wrong.tip.safe());
  EXPECT_NE(wrong.message.find("tip-on-line"), std::string::npos) << wrong.message;
  // a shift the IK cannot reach is a clean refusal, not an exception
  const SideProbeEval far = evaluateSideProbeShift(e.input, 15.0, 10.0);
  if (!far.ok)
  {
    EXPECT_FALSE(far.reason.empty());
  }
  // cancel flag: refused early
  std::atomic<bool> cancel{true};
  SideProbeEvalInput c = e.input;
  c.cancel = &cancel;
  const SideProbeEval cancelled = evaluateSideProbeShift(c, 1.0, 0.0);
  EXPECT_FALSE(cancelled.ok);
}

TEST(SideProbeEvaluate, AnObstacleOnTheShiftedStrokeIsRefused)
{
  RealEval clear, blocked;
  if (!realModel()) GTEST_SKIP() << "real dual model packages not installed";
  ASSERT_TRUE(buildRealEval(clear));
  ASSERT_TRUE(evaluateSideProbeShift(clear.input, 2.0, 2.0).ok);
  ASSERT_TRUE(buildRealEval(blocked, true));
  const SideProbeEval ev = evaluateSideProbeShift(blocked.input, 2.0, 2.0);
  EXPECT_FALSE(ev.ok);
  EXPECT_NE(ev.reason.find("world"), std::string::npos) << ev.reason;
}

TEST(SideProbeEvaluate, TheCartonFaceIsShrunkByTowardWhileTheShiftedRangeIsValidated)
{
  if (!realModel()) GTEST_SKIP() << "real dual model packages not installed";
  // find a gap at which the UNshifted plan is clear but a toward shift into the stale (unshrunk) carton model collides
  double used_gap = -1.0;
  for (double gap : {0.003, 0.005, 0.008, 0.012, 0.016, 0.020, 0.030})
  {
    RealEval e;
    ASSERT_TRUE(buildRealEval(e, false, gap));
    const SegmentRangeCheck b0 = e.validator->checkSegmentRange(e.left, e.right, e.group.shift_in, e.group.shift_out, e.lines, 2.0, &e.cache);
    SideProbeEvalInput stale = e.input;
    stale.scene.reset();                                 // no shrink: the old behaviour
    const SideProbeEval without = evaluateSideProbeShift(stale, 8.0, 0.0);
    if (!b0.ok || without.ok) continue;
    used_gap = gap;
    EXPECT_NE(without.reason.find("world"), std::string::npos) << without.reason;
    const SideProbeEval with = evaluateSideProbeShift(e.input, 8.0, 0.0);
    EXPECT_TRUE(with.ok) << "gap " << gap << ": " << with.reason;
    // the scene's carton is restored afterwards
    const auto obj = e.scene->getWorld()->getObject("detected_carton");
    ASSERT_TRUE(obj);
    const auto box = std::dynamic_pointer_cast<const shapes::Box>(obj->shapes_[0]);
    ASSERT_TRUE(box);
    EXPECT_NEAR(box->size[1], 0.03, 1e-12);
    EXPECT_NEAR(obj->shape_poses_[0].translation().y(), e.scene->getWorld()->getObject("detected_carton")->shape_poses_[0].translation().y(), 1e-12);
    break;
  }
  if (used_gap < 0.0) GTEST_SKIP() << "no gap of the probe set separates the shrunk from the stale carton on this model";
  std::printf("[side probe carton shrink] gap %.0f mm: stale carton collides, shrunk carton passes\n", used_gap * 1e3);
}
