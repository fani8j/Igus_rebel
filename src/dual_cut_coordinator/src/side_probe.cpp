#include "dual_cut_coordinator/side_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>

#include <moveit/robot_model/revolute_joint_model.h>
#include <moveit/robot_state/robot_state.h>
#include <geometric_shapes/shapes.h>
#include <nlohmann/json.hpp>

#include "dual_cut_coordinator/sequence_plan.hpp"

namespace dual_cut
{

const char * const kSideProbeDwellName = "side probe measure";
const char * const kSideProbeShiftInName = "side probe shift in";
const char * const kSideProbeShiftOutName = "side probe shift out";

namespace
{
using Clock = std::chrono::steady_clock;

double msSince(const Clock::time_point & t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool startsWith(const std::string & s, const char * prefix) { return s.rfind(prefix, 0) == 0; }

std::string num(double v, int prec = 3)
{
  std::ostringstream o;
  o.setf(std::ios::fixed);
  o.precision(prec);
  o << v;
  return o.str();
}

double median(std::vector<double> v)
{
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double robustSd(const std::vector<double> & v)
{
  const double m = median(v);
  std::vector<double> d;
  d.reserve(v.size());
  for (double x : v) d.push_back(std::abs(x - m));
  return 1.4826 * median(d);
}

bool finite(double v) { return std::isfinite(v); }
}  // namespace

// ---------------------------------------------------------------------------------------------
// modes and parameters
// ---------------------------------------------------------------------------------------------

const char * toString(SideProbeMode mode)
{
  switch (mode)
  {
    case SideProbeMode::Off: return "off";
    case SideProbeMode::MeasureOnly: return "measure_only";
    case SideProbeMode::Apply: return "apply";
  }
  return "?";
}

const char * toString(SideProbeFail fail)
{
  switch (fail)
  {
    case SideProbeFail::Original: return "original";
    case SideProbeFail::Stop: return "stop";
  }
  return "?";
}

Status sideProbeModeFromString(const std::string & text, SideProbeMode & out)
{
  if (text == "off") out = SideProbeMode::Off;
  else if (text == "measure_only") out = SideProbeMode::MeasureOnly;
  else if (text == "apply") out = SideProbeMode::Apply;
  else return Status::Error("side_probe_mode must be 'off', 'measure_only' or 'apply', got '" + text + "'");
  return Status::Ok();
}

Status sideProbeFailFromString(const std::string & text, SideProbeFail & out)
{
  if (text == "original") out = SideProbeFail::Original;
  else if (text == "stop") out = SideProbeFail::Stop;
  else return Status::Error("side_probe_on_fail must be 'original' or 'stop', got '" + text + "'");
  return Status::Ok();
}

Status validateSideProbeParams(const SideProbeParams & p)
{
  auto in = [](double v, double lo, double hi) { return finite(v) && v >= lo && v <= hi; };
  if (!in(p.dwell_s, 0.5, 30.0)) return Status::Error("side_probe_dwell_s must be within [0.5, 30] s");
  if (!in(p.shift_move_s, 0.2, 5.0)) return Status::Error("side_probe_shift_move_s must be within [0.2, 5] s");
  if (!in(p.settle_s, 0.0, 10.0) || !(p.settle_s < p.dwell_s)) return Status::Error("side_probe_settle_s must be within [0, 10] s and shorter than the dwell");
  if (p.min_frames < 1 || p.min_frames > 100) return Status::Error("side_probe_min_frames must be within [1, 100]");
  if (!in(p.max_sd_mm, 1e-3, 5.0)) return Status::Error("side_probe_max_sd_mm must be within [0.001, 5] mm");
  if (!in(p.max_dev_mm, 1e-3, 10.0)) return Status::Error("side_probe_max_dev_mm must be within [0.001, 10] mm");
  if (!in(p.target_below_edge_mm, -10.0, 10.0)) return Status::Error("side_probe_target_below_edge_mm must be within [-10, 10] mm");
  // the executor's own operator-offset ranges are the hard bounds (side_cut_offset.hpp: toward [-10, 15], up [-8, 10] mm)
  if (!in(p.toward_min_mm, -10.0, 15.0) || !in(p.toward_max_mm, -10.0, 15.0) || !(p.toward_min_mm <= p.toward_max_mm))
    return Status::Error("side_probe_toward_mm_min/max must be within [-10, 15] mm with min <= max");
  if (!in(p.up_min_mm, -8.0, 10.0) || !in(p.up_max_mm, -8.0, 10.0) || !(p.up_min_mm <= p.up_max_mm))
    return Status::Error("side_probe_up_mm_min/max must be within [-8, 10] mm with min <= max");
  if (!in(p.pose_tol_rad, 1e-4, 0.1)) return Status::Error("side_probe_pose_tol_rad must be within [1e-4, 0.1] rad");
  if (!in(p.still_tol_rad, 1e-5, 0.05)) return Status::Error("side_probe_still_tol_rad must be within [1e-5, 0.05] rad");
  if (!in(p.reserve_s, 0.0, 30.0) || !(p.reserve_s < p.dwell_s - p.settle_s)) return Status::Error("side_probe_reserve_s must be 0 (automatic) or within (0, dwell - settle)");
  if (!in(p.max_vel_rad_s, 0.02, 0.785)) return Status::Error("side_probe_max_vel_rad_s must be within [0.02, 0.785] rad/s (the hardware limit)");
  if (!in(p.max_acc_rad_s2, 0.05, 5.24)) return Status::Error("side_probe_max_acc_rad_s2 must be within [0.05, 5.24] rad/s^2 (the hardware limit)");
  return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// dwell insertion and the stroke group
// ---------------------------------------------------------------------------------------------

bool isSideFaceEntry(const PlannedSegmentData & seg)
{
  if (seg.kind != SegmentKind::Entry) return false;
  if (seg.cut_id == "middle" || seg.physical_cut == "middle") return false;
  return startsWith(seg.stage_name, "enter laterally into ");
}

size_t findSideFaceEntry(const ArmPhase & arm)
{
  for (size_t i = 0; i < arm.segments.size(); ++i)
    if (isSideFaceEntry(arm.segments[i])) return i;
  return arm.segments.size();
}

size_t findSideProbeDwell(const ArmPhase & arm)
{
  for (size_t i = 0; i < arm.segments.size(); ++i)
    if (arm.segments[i].kind == SegmentKind::Dwell && arm.segments[i].stage_name == kSideProbeDwellName) return i;
  return arm.segments.size();
}

Status findSideStrokeGroup(const ArmPhase & arm, size_t entry_index, SideStrokeGroup & out)
{
  out = SideStrokeGroup{};
  const size_t n = arm.segments.size();
  if (entry_index >= n || !isSideFaceEntry(arm.segments[entry_index])) return Status::Error("no side-face ENTRY at segment " + std::to_string(entry_index));
  const std::string cut = arm.segments[entry_index].cut_id;
  out.entry = entry_index;
  size_t k = entry_index + 1;
  size_t cuts = 0;
  while (k < n && arm.segments[k].kind == SegmentKind::Cut && arm.segments[k].cut_id == cut) { ++cuts; ++k; }
  if (cuts == 0) return Status::Error("the side-face ENTRY is not followed by a CUT of the same cut");
  size_t finishes = 0;
  while (k < n && arm.segments[k].kind == SegmentKind::Finish && arm.segments[k].cut_id == cut) { ++finishes; ++k; }
  if (finishes == 0) return Status::Error("the side-face CUT is not followed by a FINISH segment (the arm does not leave the carton there)");
  while (k < n && arm.segments[k].kind == SegmentKind::Lift) ++k;   // a LIFT after the finish, if there is one, is part of the stroke
  out.last = k - 1;
  out.cut_count = cuts;
  out.has_moves = entry_index >= 1 && out.last + 1 < n && arm.segments[entry_index - 1].stage_name == kSideProbeShiftInName &&
                  arm.segments[out.last + 1].stage_name == kSideProbeShiftOutName;
  if (out.has_moves)
  {
    out.shift_in = entry_index - 1;
    out.shift_out = out.last + 1;
  }
  size_t ordinal = 0;
  for (size_t i = 0; i < entry_index; ++i) ordinal += arm.segments[i].kind == SegmentKind::Cut;
  out.first_cut_ordinal = ordinal;
  return Status::Ok();
}

Status insertSideProbeDwell(ArmPhase & arm, double dwell_s, double move_s, size_t & dwell_index)
{
  dwell_index = arm.segments.size();
  const size_t e = findSideFaceEntry(arm);
  if (e >= arm.segments.size()) return Status::Error("the arm timeline has no side-face ENTRY");
  if (findSideProbeDwell(arm) < arm.segments.size()) return Status::Error("the arm timeline already has a side probe dwell");
  SideStrokeGroup g;
  Status s = findSideStrokeGroup(arm, e, g);
  if (!s) return s;
  auto stationary = [&](const char * name, const std::vector<double> & pose, double secs, const PlannedSegmentData & like, PlannedSegmentData & seg) -> Status
  {
    Status st = makeHoldSegment(arm.joint_names, pose, secs, seg);
    if (!st) return st;
    seg.stage_name = name;
    seg.cut_id = like.cut_id;
    seg.physical_cut = like.physical_cut;
    return Status::Ok();
  };
  PlannedSegmentData dwell, move_in, move_out;
  s = stationary(kSideProbeDwellName, arm.segments[e].trajectory.points.front().positions, dwell_s, arm.segments[e], dwell);
  if (s) s = stationary(kSideProbeShiftInName, arm.segments[e].trajectory.points.front().positions, move_s, arm.segments[e], move_in);
  if (s) s = stationary(kSideProbeShiftOutName, arm.segments[g.last].trajectory.points.back().positions, move_s, arm.segments[e], move_out);
  if (!s) return s;
  // after the stroke first (higher index), then the dwell + shift in before the entry
  arm.segments.insert(arm.segments.begin() + static_cast<std::ptrdiff_t>(g.last) + 1, std::move(move_out));
  arm.segments.insert(arm.segments.begin() + static_cast<std::ptrdiff_t>(e), std::move(move_in));
  arm.segments.insert(arm.segments.begin() + static_cast<std::ptrdiff_t>(e), std::move(dwell));
  dwell_index = e;
  return Status::Ok();
}

Status addSideProbeDwells(ArmPhase & left, ArmPhase & right, SideProbeMode mode_left, SideProbeMode mode_right, double dwell_s, double move_s, SideProbeFail fail, SideProbeDwellInfo & info)
{
  info = SideProbeDwellInfo{};
  const SideProbeMode modes[2] = {mode_left, mode_right};
  ArmPhase * arms[2] = {&left, &right};
  for (int i = 0; i < 2; ++i)
  {
    if (modes[i] == SideProbeMode::Off) continue;
    ArmPhase copy = *arms[i];
    size_t idx = 0;
    const Status s = insertSideProbeDwell(copy, dwell_s, move_s, idx);
    if (!s)
    {
      info.note[i] = s.message;
      if (fail == SideProbeFail::Stop) return Status::Error(std::string(i == 0 ? "left" : "right") + " side probe cannot be set up: " + s.message);
      continue;
    }
    *arms[i] = std::move(copy);
    info.inserted[i] = true;
    info.dwell_index[i] = idx;
  }
  return Status::Ok();
}

bool StillnessTracker::update(const std::vector<double> & q)
{
  if (!ok_) return false;
  ++n_;
  if (q.empty() || q.size() != pose_.size())
  {
    ok_ = false;
    reason_ = "no fresh joint state during the measure window";
    return false;
  }
  for (double v : q)
    if (!std::isfinite(v))
    {
      ok_ = false;
      reason_ = "non-finite joint state during the measure window";
      return false;
    }
  if (first_.empty()) first_ = q;
  double dp = 0.0, ds = 0.0;
  for (size_t k = 0; k < q.size(); ++k)
  {
    dp = std::max(dp, std::abs(q[k] - pose_[k]));
    ds = std::max(ds, std::abs(q[k] - first_[k]));
  }
  max_pose_ = std::max(max_pose_, dp);
  max_still_ = std::max(max_still_, ds);
  if (dp > pose_tol_)
  {
    ok_ = false;
    reason_ = "the arm is " + num(dp, 4) + " rad from the planned dwell pose (limit " + num(pose_tol_, 4) + ")";
  }
  else if (ds > still_tol_)
  {
    ok_ = false;
    reason_ = "the arm is not standing still: it moved " + num(ds, 4) + " rad during the measure window (limit " + num(still_tol_, 4) + ")";
  }
  return ok_;
}

// ---------------------------------------------------------------------------------------------
// probe frames
// ---------------------------------------------------------------------------------------------

namespace
{
const nlohmann::json * member(const nlohmann::json & j, const char * key)
{
  if (!j.is_object()) return nullptr;
  auto it = j.find(key);
  return it == j.end() ? nullptr : &*it;
}
bool getNum(const nlohmann::json & j, const char * key, double & out)
{
  const nlohmann::json * v = member(j, key);
  if (!v || !v->is_number()) return false;
  out = v->get<double>();
  return finite(out);
}
bool getStr(const nlohmann::json & j, const char * key, std::string & out)
{
  const nlohmann::json * v = member(j, key);
  if (!v || !v->is_string()) return false;
  out = v->get<std::string>();
  return true;
}
}  // namespace

Status parseProbeFrame(const std::string & text, ProbeFrame & out)
{
  out = ProbeFrame{};
  const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
  if (j.is_discarded() || !j.is_object()) return Status::Error("not a JSON object");
  if (!getNum(j, "stamp", out.stamp_s) || !(out.stamp_s > 0.0)) return Status::Error("no finite image stamp");
  if (const auto * v = member(j, "ok")) out.ok = v->is_boolean() && v->get<bool>();
  if (const auto * bc = member(j, "blade_check"))
    if (const auto * v = member(*bc, "ok")) out.blade_ok = v->is_boolean() && v->get<bool>();
  getStr(j, "tip_source", out.tip_source);
  if (const auto * meta = member(j, "meta")) getStr(*meta, "snapshot_id", out.snapshot_id);
  // view_mode: top level (newer probe) or quality.view_mode (the running one); height_reference: top level or tip_vs_carton.measured
  if (getStr(j, "view_mode", out.view_mode)) out.has_view_mode = true;
  else if (const auto * q = member(j, "quality")) out.has_view_mode = getStr(*q, "view_mode", out.view_mode);
  if (getStr(j, "height_reference", out.height_reference)) out.has_height_reference = true;
  if (const auto * tc = member(j, "tip_vs_carton"))
  {
    if (const auto * m = member(*tc, "measured"))
    {
      if (m->is_object())
      {
        out.has_standoff = getNum(*m, "standoff_mm", out.standoff_mm);
        // newer probe: below_face_edge_mm (same number, honest name); the running one: below_top_edge_mm
        if (getNum(*m, "below_face_edge_mm", out.below_mm)) { out.has_below = true; out.below_source = "below_face_edge_mm"; }
        else if (getNum(*m, "below_top_edge_mm", out.below_mm)) { out.has_below = true; out.below_source = "below_top_edge_mm"; }
        if (!out.has_height_reference) out.has_height_reference = getStr(*m, "height_reference", out.height_reference);
      }
    }
    if (const auto * mo = member(*tc, "model"))
      if (mo->is_object()) out.has_planned = getNum(*mo, "standoff_mm", out.planned_standoff_mm);
  }
  return Status::Ok();
}

std::string rejectReason(const ProbeFrame & f, const FrameFilter & flt)
{
  if (f.stamp_s < flt.min_stamp_s) return "before_window";
  if (f.stamp_s > flt.max_stamp_s) return "after_window";
  if (f.recv_s > 0.0 && f.stamp_s > f.recv_s + flt.max_future_s) return "future_stamp";
  if (!f.ok) return "not_ok";
  if (!f.blade_ok) return "blade_check";
  if (f.tip_source != "blade_calib") return "tip_source";   // TCP-tip and blade-tip numbers differ by ~8 mm and must never be mixed
  if (f.has_view_mode && f.view_mode != "side") return "view_mode";
  if (f.has_height_reference && f.height_reference != "face_edge") return "height_reference";
  if (f.snapshot_id != flt.snapshot_id || flt.snapshot_id.empty()) return "other_snapshot";
  if (!f.has_standoff) return "no_standoff";
  if (!f.has_below) return "no_below";
  if (!f.has_planned) return "no_planned_standoff";
  return std::string();
}

Status windowStatistics(std::vector<ProbeFrame> frames, const SideProbeParams & p, WindowStats & out)
{
  out = WindowStats{};
  if (frames.size() < static_cast<size_t>(std::max(1, p.min_frames)))
    return Status::Error("only " + std::to_string(frames.size()) + " usable frame(s), need " + std::to_string(p.min_frames));
  std::sort(frames.begin(), frames.end(), [](const ProbeFrame & a, const ProbeFrame & b) { return a.stamp_s < b.stamp_s; });
  std::vector<double> st, bl, pl;
  for (const auto & f : frames)
  {
    if (!f.has_standoff || !f.has_below || !f.has_planned || !finite(f.standoff_mm) || !finite(f.below_mm) || !finite(f.planned_standoff_mm))
      return Status::Error("a frame without finite standoff / below-edge / planned standoff reached the statistics");
    st.push_back(f.standoff_mm);
    bl.push_back(f.below_mm);
    pl.push_back(f.planned_standoff_mm);
    if (f.below_source != frames.front().below_source) out.below_source = "mixed";
  }
  if (out.below_source != "mixed") out.below_source = frames.front().below_source;
  out.n = frames.size();
  out.standoff_median_mm = median(st);
  out.below_median_mm = median(bl);
  out.planned_standoff_median_mm = median(pl);
  out.standoff_sd_mm = robustSd(st);
  out.below_sd_mm = robustSd(bl);
  out.planned_sd_mm = robustSd(pl);
  for (size_t i = 0; i < st.size(); ++i)
    out.max_dev_mm = std::max({out.max_dev_mm, std::abs(st[i] - out.standoff_median_mm), std::abs(bl[i] - out.below_median_mm)});
  out.t_first_s = frames.front().stamp_s;
  out.t_last_s = frames.back().stamp_s;
  if (std::max({out.standoff_sd_mm, out.below_sd_mm, out.planned_sd_mm}) > p.max_sd_mm)
    return Status::Error("probe too noisy: robust sd standoff " + num(out.standoff_sd_mm, 2) + ", below-edge " + num(out.below_sd_mm, 2) +
                         ", planned standoff " + num(out.planned_sd_mm, 2) + " mm > " + num(p.max_sd_mm, 2));
  if (out.max_dev_mm > p.max_dev_mm)
    return Status::Error("a frame is " + num(out.max_dev_mm, 2) + " mm from the median (> " + num(p.max_dev_mm, 2) + "): the arm or the reading moved");
  return Status::Ok();
}

Status computeSideProbeCorrection(const WindowStats & w, const SideProbeParams & p, const ExecutorDepth & depth, SideProbeCorrection & out)
{
  out = SideProbeCorrection{};
  out.toward_mm = w.standoff_median_mm - w.planned_standoff_median_mm;
  // up is ABSOLUTE on purpose (operator-validated rule): up = below_face_edge_measured - target_below_edge. It must NOT be made relative to the probe's
  // model below-edge: that one refers to the true top, while the measured edge is the corrugation border a few mm lower, so a relative up would fold
  // that bias into the correction.
  out.up_mm = w.below_median_mm - p.target_below_edge_mm;
  if (!finite(out.toward_mm) || !finite(out.up_mm)) return Status::Error("non-finite correction");
  if (out.toward_mm < p.toward_min_mm || out.toward_mm > p.toward_max_mm)
    return Status::Error("toward " + num(out.toward_mm, 2) + " mm is outside the cap [" + num(p.toward_min_mm, 1) + ", " + num(p.toward_max_mm, 1) + "]");
  if (out.up_mm < p.up_min_mm || out.up_mm > p.up_max_mm)
    return Status::Error("up " + num(out.up_mm, 2) + " mm is outside the cap [" + num(p.up_min_mm, 1) + ", " + num(p.up_max_mm, 1) + "]");
  if (!depth.valid) return Status::Error("the executor's side-cut depth parameters could not be read at plan time (fail closed)");
  out.max_total_inward_mm = depth.max_total_m * 1e3;
  out.total_inward_mm = (depth.inward_m + depth.start_extra_m + std::max(0.0, depth.offset_toward_m)) * 1e3 + std::max(0.0, out.toward_mm);
  if (out.total_inward_mm > out.max_total_inward_mm + 1e-9)
    return Status::Error("total side-cut depth " + num(out.total_inward_mm, 2) + " mm (left_cut_inward_m " + num(depth.inward_m * 1e3, 1) +
                         " + start extra " + num(depth.start_extra_m * 1e3, 1) + " + offset toward " + num(std::max(0.0, depth.offset_toward_m) * 1e3, 1) +
                         " + toward " + num(std::max(0.0, out.toward_mm), 2) + ") exceeds the executor's side_cut_max_total_inward_m " + num(out.max_total_inward_mm, 1) + " mm");
  return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// the Cartesian shift
// ---------------------------------------------------------------------------------------------

Status sideFaceInward(const CutLine & line, const Eigen::Vector3d & carton_center, const Eigen::Vector3d & up_in, Eigen::Vector3d & inward)
{
  const Eigen::Vector3d up = up_in.normalized();
  Eigen::Vector3d along = line.end - line.start;
  along -= along.dot(up) * up;
  if (!(along.norm() > 1e-6)) return Status::Error("the side cut line is degenerate (no horizontal extent)");
  along.normalize();
  Eigen::Vector3d across = up.cross(along);
  across.normalize();
  const Eigen::Vector3d mid = 0.5 * (line.start + line.end);
  const double side = across.dot(carton_center - mid);
  if (!(std::abs(side) > 1e-3)) return Status::Error("cannot tell which side of the cut line the carton is on");
  inward = side > 0.0 ? across : Eigen::Vector3d(-across);
  return Status::Ok();
}

double shiftRamp(double u)
{
  if (u <= 0.0) return 0.0;
  if (u >= 1.0) return 1.0;
  return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
}

namespace
{
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

// FK / Jacobian / IK of one arm of the dual model (6 revolute joints, plan joint order).
class ArmKin
{
public:
  ArmKin(const moveit::core::RobotModelConstPtr & model, const std::string & prefix, const std::vector<std::string> & plain_joint_names, const std::string & tool)
  : model_(model), state_(model)
  {
    state_.setToDefaultValues();
    for (const auto & n : plain_joint_names)
    {
      const moveit::core::JointModel * jm = model->getJointModel(prefix + n);   // throws? getJointModel(name) throws if unknown
      joints_.push_back(jm);
      const auto * rev = dynamic_cast<const moveit::core::RevoluteJointModel *>(jm);
      revolute_.push_back(rev);
      if (!rev) ok_ = false;
      idx_.push_back(jm->getFirstVariableIndex());
    }
    tool_ = model->getLinkModel(tool);
    if (!tool_) ok_ = false;
  }
  bool ok() const { return ok_; }
  size_t n() const { return joints_.size(); }

  Eigen::Isometry3d fk(const std::vector<double> & q)
  {
    set(q);
    return state_.getGlobalLinkTransform(tool_);
  }
  // after fk(q): 6 x n Jacobian of the tool frame origin / orientation, world frame
  Eigen::Matrix<double, 6, Eigen::Dynamic> jacobian()
  {
    Eigen::Matrix<double, 6, Eigen::Dynamic> J(6, static_cast<Eigen::Index>(n()));
    const Eigen::Vector3d p = state_.getGlobalLinkTransform(tool_).translation();
    for (size_t j = 0; j < n(); ++j)
    {
      const Eigen::Isometry3d & T = state_.getGlobalLinkTransform(joints_[j]->getChildLinkModel());
      const Eigen::Vector3d axis = T.linear() * revolute_[j]->getAxis();
      J.block<3, 1>(0, static_cast<Eigen::Index>(j)) = axis.cross(p - T.translation());
      J.block<3, 1>(3, static_cast<Eigen::Index>(j)) = axis;
    }
    return J;
  }
  bool withinBounds(const std::vector<double> & q) const
  {
    for (size_t j = 0; j < n(); ++j)
    {
      const double v = q[j];
      if (!joints_[j]->satisfiesPositionBounds(&v)) return false;
    }
    return true;
  }
  const moveit::core::JointModel * joint(size_t j) const { return joints_[j]; }

private:
  void set(const std::vector<double> & q)
  {
    for (size_t j = 0; j < n(); ++j) state_.setVariablePosition(idx_[j], q[j]);
    state_.updateLinkTransforms();
  }
  moveit::core::RobotModelConstPtr model_;
  moveit::core::RobotState state_;
  std::vector<const moveit::core::JointModel *> joints_;
  std::vector<const moveit::core::RevoluteJointModel *> revolute_;
  std::vector<int> idx_;
  const moveit::core::LinkModel * tool_ = nullptr;
  bool ok_ = true;
};

// Damped-least-squares IK from `q` (modified in place) to the pose (p, R). Returns the final errors.
bool solveIk(ArmKin & kin, std::vector<double> & q, const Eigen::Vector3d & p, const Eigen::Matrix3d & R, double & pos_err, double & rot_err)
{
  const size_t n = kin.n();
  for (int it = 0; it < 60; ++it)
  {
    const Eigen::Isometry3d T = kin.fk(q);
    const Eigen::Vector3d ep = p - T.translation();
    const Eigen::AngleAxisd aa(R * T.linear().transpose());
    const Eigen::Vector3d er = aa.axis() * aa.angle();
    pos_err = ep.norm();
    rot_err = er.norm();
    if (pos_err < 1e-9 && rot_err < 1e-9) return true;
    Vec6 e;
    e << ep, er;
    const Eigen::Matrix<double, 6, Eigen::Dynamic> J = kin.jacobian();
    const Mat6 A = J * J.transpose() + 1e-10 * Mat6::Identity();
    Eigen::VectorXd dq = J.transpose() * A.ldlt().solve(e);
    const double step = dq.norm();
    if (step > 0.1) dq *= 0.1 / step;
    for (size_t j = 0; j < n; ++j) q[j] += dq[static_cast<Eigen::Index>(j)];
    if (it > 8 && step < 1e-13) break;
  }
  const Eigen::Isometry3d T = kin.fk(q);
  pos_err = (p - T.translation()).norm();
  rot_err = Eigen::AngleAxisd(R * T.linear().transpose()).angle();
  return pos_err < 5e-6 && rot_err < 8.7e-5;   // the contract is 0.05 mm / 0.01 deg; converge ten times tighter
}
}  // namespace

Status shiftStrokeSegments(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::string & tool_link,
  const std::vector<PlannedSegmentData> & in, const Eigen::Vector3d & shift, std::vector<PlannedSegmentData> & out, ShiftStats & stats,
  const std::atomic<bool> * cancel)
{
  out.clear();
  stats = ShiftStats{};
  if (in.size() < 3) return Status::Error("a stroke group needs at least ENTRY, CUT and FINISH");
  if (in.front().kind != SegmentKind::Entry || (in.back().kind != SegmentKind::Finish && in.back().kind != SegmentKind::Lift)) return Status::Error("a stroke group must start with an ENTRY and end with a FINISH or LIFT");
  {
    // ENTRY, CUT+, FINISH+, LIFT+ in that order
    int phase = 0;   // 0 cuts, 1 finishes, 2 lifts (optional)
    size_t cuts = 0, finishes = 0;
    for (size_t k = 1; k < in.size(); ++k)
    {
      const SegmentKind kd = in[k].kind;
      if (kd == SegmentKind::Cut && phase == 0) ++cuts;
      else if (kd == SegmentKind::Finish && phase <= 1) { phase = 1; ++finishes; }
      else if (kd == SegmentKind::Lift && phase >= 1) phase = 2;
      else return Status::Error("a stroke group is ENTRY, CUT(s), FINISH(es), optional LIFT(s) in that order");
    }
    if (cuts == 0 || finishes == 0) return Status::Error("a stroke group needs at least ENTRY, CUT and FINISH");
  }
  if (!shift.allFinite()) return Status::Error("non-finite shift");
  const std::string prefix = armPrefix(side);
  if (prefix.empty()) return Status::Error("side must be 'left' or 'right'");
  const std::vector<std::string> & names = in.front().trajectory.joint_names;
  for (const auto & seg : in)
    if (seg.trajectory.joint_names != names) return Status::Error("the segments of a group use different joints");
  std::unique_ptr<ArmKin> kinp;
  try
  {
    kinp = std::make_unique<ArmKin>(model, prefix, names, tool_link);
  }
  catch (const std::exception & e)
  {
    return Status::Error(std::string("model lookup failed: ") + e.what());
  }
  ArmKin & kin = *kinp;
  if (!kin.ok()) return Status::Error("the arm joints are not all revolute joints of the model / unknown tool link " + tool_link);
  const size_t nj = names.size();

  // ---- unique chain of points (the first point of every later segment duplicates the previous segment's last point)
  struct CP
  {
    size_t seg, pt;
    double t;       // global time
    double s;       // ramp value
  };
  std::vector<CP> chain;
  std::vector<std::vector<size_t>> chain_of(in.size());   // chain index of every point (duplicates map to the previous last point)
  double t_off = 0.0;
  for (size_t k = 0; k < in.size(); ++k)
  {
    const auto & pts = in[k].trajectory.points;
    if (pts.size() < 2) return Status::Error("segment '" + in[k].stage_name + "' has fewer than two points");
    const double t0 = pts.front().time_s, T = pts.back().time_s - t0;
    chain_of[k].resize(pts.size());
    for (size_t i = 0; i < pts.size(); ++i)
    {
      if (k > 0 && i == 0)
      {
        chain_of[k][0] = chain_of[k - 1].back();
        continue;
      }
      const double s = 1.0;   // the stroke carries the full CONSTANT shift (the ramps are the separate shift-move segments)
      chain.push_back(CP{k, i, t_off + (pts[i].time_s - t0), s});
      chain_of[k][i] = chain.size() - 1;
    }
    t_off += T;
  }

  // ---- IK of every chain point
  std::vector<std::vector<double>> dq(chain.size(), std::vector<double>(nj, 0.0));
  std::vector<double> seed_dq(nj, 0.0);
  stats.points = chain.size();
  for (size_t c = 0; c < chain.size(); ++c)
  {
    if (cancel && cancel->load()) return Status::Error("cancelled");
    const auto & pt = in[chain[c].seg].trajectory.points[chain[c].pt];
    if (pt.positions.size() != nj) return Status::Error("a point has the wrong number of joints");
    if (chain[c].s == 0.0) continue;   // exactly the original point
    const Eigen::Isometry3d T0 = kin.fk(pt.positions);
    const Eigen::Vector3d target = T0.translation() + chain[c].s * shift;
    std::vector<double> q = pt.positions;
    for (size_t j = 0; j < nj; ++j) q[j] += seed_dq[j];
    double pe = 0.0, re = 0.0;
    if (!solveIk(kin, q, target, T0.linear(), pe, re))
      return Status::Error("IK did not converge at segment '" + in[chain[c].seg].stage_name + "' point " + std::to_string(chain[c].pt) + " (residual " +
                           num(pe * 1e3, 4) + " mm, " + num(re * 180.0 / M_PI, 4) + " deg)");
    if (!kin.withinBounds(q)) return Status::Error("shifted point outside the joint position limits at segment '" + in[chain[c].seg].stage_name + "' point " + std::to_string(chain[c].pt));
    for (size_t j = 0; j < nj; ++j)
    {
      dq[c][j] = q[j] - pt.positions[j];
      seed_dq[j] = dq[c][j];
    }
  }

  // ---- time derivatives of the joint change (3-point non-uniform finite differences; zero at the two ends where the change is zero)
  std::vector<std::vector<double>> d1(chain.size(), std::vector<double>(nj, 0.0)), d2 = d1;
  for (size_t c = 1; c + 1 < chain.size(); ++c)
  {
    const double ha = chain[c].t - chain[c - 1].t, hb = chain[c + 1].t - chain[c].t;
    if (!(ha > 0.0) || !(hb > 0.0)) return Status::Error("non-increasing time inside the group");
    for (size_t j = 0; j < nj; ++j)
    {
      const double fa = dq[c - 1][j], f0 = dq[c][j], fb = dq[c + 1][j];
      d1[c][j] = -hb / (ha * (ha + hb)) * fa + (hb - ha) / (ha * hb) * f0 + ha / (hb * (ha + hb)) * fb;
      d2[c][j] = 2.0 * (fa / (ha * (ha + hb)) - f0 / (ha * hb) + fb / (hb * (ha + hb)));
    }
  }

  // ---- build the output and the statistics
  out = in;
  stats.max_vel_orig.assign(nj, 0.0);
  stats.max_vel_new.assign(nj, 0.0);
  stats.max_acc_orig.assign(nj, 0.0);
  stats.max_acc_new.assign(nj, 0.0);
  for (size_t k = 0; k < in.size(); ++k)
  {
    auto & pts = out[k].trajectory.points;
    ShiftStats::SegPeak sg;
    sg.name = in[k].stage_name;
    sg.kind = in[k].kind;
    sg.vel_orig.assign(nj, 0.0); sg.vel_new = sg.vel_orig; sg.acc_orig = sg.vel_orig; sg.acc_new = sg.vel_orig;
    for (size_t i = 0; i < pts.size(); ++i)
    {
      const size_t c = chain_of[k][i];
      const auto & o = in[k].trajectory.points[i];
      for (size_t j = 0; j < nj; ++j)
      {
        pts[i].positions[j] = o.positions[j] + dq[c][j];
        if (!o.velocities.empty()) pts[i].velocities[j] = o.velocities[j] + d1[c][j];
        if (!o.accelerations.empty()) pts[i].accelerations[j] = o.accelerations[j] + d2[c][j];
        stats.max_dq_rad = std::max(stats.max_dq_rad, std::abs(dq[c][j]));
        if (!o.velocities.empty())
        {
          stats.max_vel_orig[j] = std::max(stats.max_vel_orig[j], std::abs(o.velocities[j]));
          stats.max_vel_new[j] = std::max(stats.max_vel_new[j], std::abs(pts[i].velocities[j]));
          sg.vel_orig[j] = std::max(sg.vel_orig[j], std::abs(o.velocities[j]));
          sg.vel_new[j] = std::max(sg.vel_new[j], std::abs(pts[i].velocities[j]));
        }
        if (!o.accelerations.empty())
        {
          stats.max_acc_orig[j] = std::max(stats.max_acc_orig[j], std::abs(o.accelerations[j]));
          stats.max_acc_new[j] = std::max(stats.max_acc_new[j], std::abs(pts[i].accelerations[j]));
          sg.acc_orig[j] = std::max(sg.acc_orig[j], std::abs(o.accelerations[j]));
          sg.acc_new[j] = std::max(sg.acc_new[j], std::abs(pts[i].accelerations[j]));
        }
      }
    }
    stats.seg_peaks.push_back(std::move(sg));
  }
  const size_t j6 = static_cast<size_t>(std::find(names.begin(), names.end(), "joint6") - names.begin());
  if (j6 < nj)
    for (size_t c = 1; c < chain.size(); ++c)
    {
      const double a = in[chain[c - 1].seg].trajectory.points[chain[c - 1].pt].positions[j6];
      const double b = in[chain[c].seg].trajectory.points[chain[c].pt].positions[j6];
      stats.joint6_travel_orig_rad += std::abs(b - a);
      stats.joint6_travel_new_rad += std::abs((b + dq[c][j6]) - (a + dq[c - 1][j6]));
    }
  // FK check of the OUTPUT positions against the target (original FK + ramp * shift, original orientation)
  for (size_t k = 0; k < out.size(); ++k)
    for (size_t i = 0; i < out[k].trajectory.points.size(); ++i)
    {
      const size_t c = chain_of[k][i];
      const Eigen::Isometry3d T0 = kin.fk(in[k].trajectory.points[i].positions);
      const Eigen::Isometry3d T1 = kin.fk(out[k].trajectory.points[i].positions);
      stats.max_pos_err_m = std::max(stats.max_pos_err_m, (T1.translation() - (T0.translation() + chain[c].s * shift)).norm());
      stats.max_rot_err_rad = std::max(stats.max_rot_err_rad, Eigen::AngleAxisd(T1.linear() * T0.linear().transpose()).angle());
    }
  if (!(stats.max_pos_err_m <= 5e-5)) return Status::Error("IK residual " + num(stats.max_pos_err_m * 1e3, 4) + " mm exceeds 0.05 mm");
  if (!(stats.max_rot_err_rad <= 0.01 * M_PI / 180.0)) return Status::Error("IK orientation residual " + num(stats.max_rot_err_rad * 180.0 / M_PI, 4) + " deg exceeds 0.01 deg");
  return Status::Ok();
}

Status buildShiftMove(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::string & tool_link, const PlannedSegmentData & st,
  const std::vector<double> & q_shifted_exact, const Eigen::Vector3d & shift, bool shifting_in, double move_s, PlannedSegmentData & out, ShiftStats & stats,
  const std::atomic<bool> * cancel)
{
  out = st;
  if (st.trajectory.points.size() < 2) return Status::Error("shift move: the stationary segment has fewer than two points");
  const double T = st.trajectory.duration();
  if (!(T > 0.0) || std::abs(T - move_s) > 1e-6) return Status::Error("shift move: the stationary segment's duration differs from side_probe_shift_move_s");
  const std::string prefix = armPrefix(side);
  if (prefix.empty()) return Status::Error("side must be 'left' or 'right'");
  const std::vector<std::string> & names = st.trajectory.joint_names;
  const size_t nj = names.size();
  const std::vector<double> q_base = st.trajectory.points.front().positions;
  if (q_shifted_exact.size() != nj || q_base.size() != nj || !shift.allFinite()) return Status::Error("shift move: bad inputs");
  std::unique_ptr<ArmKin> kinp;
  try
  {
    kinp = std::make_unique<ArmKin>(model, prefix, names, tool_link);
  }
  catch (const std::exception & e)
  {
    return Status::Error(std::string("model lookup failed: ") + e.what());
  }
  ArmKin & kin = *kinp;
  if (!kin.ok()) return Status::Error("the arm joints are not all revolute joints of the model / unknown tool link " + tool_link);
  const Eigen::Isometry3d T0 = kin.fk(q_base);
  // number of points from the joint distance of the whole move (about 0.5 deg of joint motion per point)
  double dist = 0.0;
  for (size_t j = 0; j < nj; ++j) dist = std::max(dist, std::abs(q_shifted_exact[j] - q_base[j]));
  const size_t N = std::clamp<size_t>(static_cast<size_t>(std::ceil(dist / 0.0087)), 12, 400);
  const double inv_n = 1.0 / static_cast<double>(N);
  std::vector<std::vector<double>> q(N + 1);
  const std::vector<double> & q_first = shifting_in ? q_base : q_shifted_exact;
  const std::vector<double> & q_last = shifting_in ? q_shifted_exact : q_base;
  q[0] = q_first;
  q[N] = q_last;
  double worst_pos = 0.0, worst_rot = 0.0;
  for (size_t k = 1; k < N; ++k)
  {
    if (cancel && cancel->load()) return Status::Error("cancelled");
    const double sr = shiftRamp(static_cast<double>(k) * inv_n);
    const double off = shifting_in ? sr : 1.0 - sr;
    const Eigen::Vector3d target = T0.translation() + off * shift;
    q[k] = q[k - 1];
    double pe = 0.0, re = 0.0;
    if (!solveIk(kin, q[k], target, T0.linear(), pe, re))
      return Status::Error("shift move: IK did not converge at point " + std::to_string(k) + " (residual " + num(pe * 1e3, 4) + " mm)");
    if (!kin.withinBounds(q[k])) return Status::Error("shift move: a point is outside the joint position limits");
    worst_pos = std::max(worst_pos, pe);
    worst_rot = std::max(worst_rot, re);
  }
  // the two exact end poses must be (numerically) the poses the ramp starts / ends at
  {
    const Eigen::Isometry3d Te = kin.fk(q_shifted_exact);
    worst_pos = std::max(worst_pos, (Te.translation() - (T0.translation() + shift)).norm());
    worst_rot = std::max(worst_rot, Eigen::AngleAxisd(Te.linear() * T0.linear().transpose()).angle());
  }
  stats.max_pos_err_m = std::max(stats.max_pos_err_m, worst_pos);
  stats.max_rot_err_rad = std::max(stats.max_rot_err_rad, worst_rot);
  if (!(worst_pos <= 5e-5)) return Status::Error("shift move: IK residual " + num(worst_pos * 1e3, 4) + " mm exceeds 0.05 mm");
  if (!(worst_rot <= 0.01 * M_PI / 180.0)) return Status::Error("shift move: orientation residual exceeds 0.01 deg");
  // times, velocities, accelerations
  out.trajectory.points.clear();
  ShiftStats::SegPeak sg;
  sg.name = st.stage_name;
  sg.kind = st.kind;
  sg.vel_orig.assign(nj, 0.0); sg.vel_new = sg.vel_orig; sg.acc_orig = sg.vel_orig; sg.acc_new = sg.vel_orig;
  for (size_t k = 0; k <= N; ++k)
  {
    TrajPoint p;
    p.time_s = k == N ? T : T * static_cast<double>(k) * inv_n;
    p.positions = q[k];
    p.velocities.assign(nj, 0.0);
    p.accelerations.assign(nj, 0.0);
    if (k > 0 && k < N)
    {
      const double ha = T * inv_n, hb = T * inv_n;   // uniform time grid
      for (size_t j = 0; j < nj; ++j)
      {
        p.velocities[j] = (q[k + 1][j] - q[k - 1][j]) / (ha + hb);
        p.accelerations[j] = 2.0 * (q[k - 1][j] / (ha * (ha + hb)) - q[k][j] / (ha * hb) + q[k + 1][j] / (hb * (ha + hb)));
        sg.vel_new[j] = std::max(sg.vel_new[j], std::abs(p.velocities[j]));
        sg.acc_new[j] = std::max(sg.acc_new[j], std::abs(p.accelerations[j]));
      }
    }
    out.trajectory.points.push_back(std::move(p));
  }
  stats.seg_peaks.push_back(std::move(sg));
  return Status::Ok();
}

Status checkShiftLimits(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::vector<std::string> & joint_names, const ShiftStats & s, double max_vel_rad_s,
  double max_acc_rad_s2)
{
  const std::string prefix = armPrefix(side);
  for (const auto & g : s.seg_peaks)
    for (size_t j = 0; j < joint_names.size() && j < g.vel_new.size(); ++j)
    {
      // per segment the cap is the parameter, or that segment's ORIGINAL peak if that is already higher (and nothing more)
      const double vmax = std::max(max_vel_rad_s, g.vel_orig[j]);
      const double amax = std::max(max_acc_rad_s2, g.acc_orig[j]);
      if (g.vel_new[j] > vmax + 1e-9)
        return Status::Error("'" + g.name + "' joint " + joint_names[j] + " peak velocity " + num(g.vel_new[j], 4) + " rad/s exceeds " + num(vmax, 4) + " (cap " + num(max_vel_rad_s, 3) +
                             ", original peak " + num(g.vel_orig[j], 4) + ")");
      if (g.acc_new[j] > amax + 1e-9)
        return Status::Error("'" + g.name + "' joint " + joint_names[j] + " peak acceleration " + num(g.acc_new[j], 4) + " rad/s^2 exceeds " + num(amax, 4) + " (cap " + num(max_acc_rad_s2, 3) +
                             ", original peak " + num(g.acc_orig[j], 4) + ")");
      const moveit::core::JointModel * jm = model->getJointModel(prefix + joint_names[j]);
      if (jm && !jm->getVariableBounds().empty() && jm->getVariableBounds()[0].velocity_bounded_ && g.vel_new[j] > jm->getVariableBounds()[0].max_velocity_)
        return Status::Error("'" + g.name + "' joint " + joint_names[j] + " peak velocity " + num(g.vel_new[j], 4) + " rad/s exceeds the model's velocity limit");
    }
  // wrist rule (the executor's validateFreeSpaceTransitWrist rejects > pi rad of joint6 travel in a transit; a shift moves joint6 out and back, so it adds
  // about twice its own joint6 change, <= 0.2 rad given the 0.1 rad bound below)
  if (s.joint6_travel_new_rad > s.joint6_travel_orig_rad + 0.2 || s.joint6_travel_new_rad > M_PI)
    return Status::Error("joint6 travel along the group grows from " + num(s.joint6_travel_orig_rad, 3) + " to " + num(s.joint6_travel_new_rad, 3) + " rad");
  if (s.max_dq_rad > 0.1) return Status::Error("a joint moves " + num(s.max_dq_rad, 3) + " rad away from the original (limit 0.1 rad)");
  return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// the whole local evaluation
// ---------------------------------------------------------------------------------------------

namespace
{
// Shrinks the carton of `scene` on the cut face by toward_m for the lifetime of the object (exactly the executor's carton_face_shrink for
// left_cut_offset_toward_m > 0: the face moves INWARD by toward, size[axis] -= toward, the centre moves toward / 2 away from the face), then restores it.
class CartonShrinkGuard
{
public:
  CartonShrinkGuard(const std::shared_ptr<planning_scene::PlanningScene> & scene, const std::string & id, const Eigen::Vector3d & toward_world, double toward_m)
  {
    if (!scene || id.empty() || !(toward_m > 0.0)) return;
    const auto obj = scene->getWorld()->getObject(id);
    if (!obj) return;   // no carton in the scene (require_carton off): nothing stale to shrink
    if (obj->shapes_.size() != 1 || obj->global_shape_poses_.size() != 1)
    {
      error_ = "the carton '" + id + "' is not a single shape in the validator's scene";
      return;
    }
    const auto box = std::dynamic_pointer_cast<const shapes::Box>(obj->shapes_[0]);
    if (!box)
    {
      error_ = "the carton '" + id + "' is not a box";
      return;
    }
    // global pose: the carton is re-added below as a new object with identity object pose
    Eigen::Isometry3d pose = obj->global_shape_poses_[0];
    Eigen::Vector3d size(box->size[0], box->size[1], box->size[2]);
    // only x/y faces are shrunk: the box's local z must be vertical (a tilted box would shrink the wrong face)
    if (!(std::abs(pose.linear().col(2).z()) > 0.98))
    {
      error_ = "the carton '" + id + "' is not upright in the validator's scene (local z not vertical): cannot shrink its cut face";
      return;
    }
    // the face of the box (local x or y axis, side) the cut goes through: its outward direction is -toward
    const Eigen::Vector3d outward = -toward_world;
    const double dx = outward.dot(pose.linear().col(0)), dy = outward.dot(pose.linear().col(1));
    const int axis = std::abs(dx) >= std::abs(dy) ? 0 : 1;
    const double sign = (axis == 0 ? dx : dy) > 0.0 ? 1.0 : -1.0;
    shiftBoxFace(pose, size, axis, sign, toward_m);
    if (!(size.minCoeff() > 0.0))
    {
      error_ = "the shrunk carton would have a non-positive size";
      return;
    }
    scene_ = scene;
    id_ = id;
    orig_shape_ = obj->shapes_[0];
    orig_pose_ = obj->global_shape_poses_[0];
    // armed BEFORE the world is touched: if anything below throws, the destructor still restores the original carton
    // (a scene left without the carton would let the other arm's evaluation pass against empty space)
    applied_ = true;
    scene->getWorldNonConst()->removeObject(id);
    scene->getWorldNonConst()->addToObject(id, std::make_shared<shapes::Box>(size.x(), size.y(), size.z()), pose);
  }
  ~CartonShrinkGuard()
  {
    if (!applied_) return;
    scene_->getWorldNonConst()->removeObject(id_);
    scene_->getWorldNonConst()->addToObject(id_, orig_shape_, orig_pose_);
  }
  CartonShrinkGuard(const CartonShrinkGuard &) = delete;
  CartonShrinkGuard & operator=(const CartonShrinkGuard &) = delete;
  const std::string & error() const { return error_; }

private:
  std::shared_ptr<planning_scene::PlanningScene> scene_;
  std::string id_, error_;
  shapes::ShapeConstPtr orig_shape_;
  Eigen::Isometry3d orig_pose_ = Eigen::Isometry3d::Identity();
  bool applied_ = false;
};
}  // namespace

SideProbeEval evaluateSideProbeShift(const SideProbeEvalInput & in, double toward_mm, double up_mm)
{
  SideProbeEval r;
  const auto t0 = Clock::now();
  auto fail = [&](const std::string & why)
  {
    r.ok = false;
    r.reason = why;
    r.compute_ms = msSince(t0);
    return r;
  };
  try
  {
    if (!in.validator) return fail("no validator");
    const SideStrokeGroup & g = in.group;
    const ArmPhase & arm = in.arm;
    if (!g.has_moves) return fail("the timeline has no shift-move segments");
    if (g.entry >= arm.segments.size() || g.shift_out >= arm.segments.size() || g.last < g.entry + 2 || g.shift_in + 1 != g.entry || g.shift_out != g.last + 1)
      return fail("bad stroke group");
    if (!finite(toward_mm) || !finite(up_mm)) return fail("non-finite correction");
    r.shift_world = toward_mm * 1e-3 * in.toward_world + up_mm * 1e-3 * in.up_world;
    const auto model = in.validator->scene()->getRobotModel();

    // 1. the stroke (ENTRY ... last) carries the full CONSTANT shift
    std::vector<PlannedSegmentData> group(arm.segments.begin() + static_cast<std::ptrdiff_t>(g.entry), arm.segments.begin() + static_cast<std::ptrdiff_t>(g.last) + 1), shifted;
    Status s = shiftStrokeSegments(model, arm.side, in.tool_link, group, r.shift_world, shifted, r.shift, in.cancel);
    if (!s) return fail("IK: " + s.message);
    // 2. the two shift moves: from the dwell pose to the shifted entry start, and from the shifted stroke end back to the original end pose
    const PlannedSegmentData & st_in = arm.segments[g.shift_in];
    const PlannedSegmentData & st_out = arm.segments[g.shift_out];
    PlannedSegmentData move_in, move_out;
    s = buildShiftMove(model, arm.side, in.tool_link, st_in, shifted.front().trajectory.points.front().positions, r.shift_world, true, st_in.trajectory.duration(), move_in, r.shift, in.cancel);
    if (!s) return fail("IK: " + s.message);
    s = buildShiftMove(model, arm.side, in.tool_link, st_out, shifted.back().trajectory.points.back().positions, r.shift_world, false, st_out.trajectory.duration(), move_out, r.shift, in.cancel);
    if (!s) return fail("IK: " + s.message);
    r.ik_ms = msSince(t0);
    s = checkShiftLimits(model, arm.side, arm.joint_names, r.shift, in.max_vel_rad_s, in.max_acc_rad_s2);
    if (!s) return fail("limits: " + s.message);
    if (in.cancel && in.cancel->load()) return fail("cancelled");

    r.new_arm = arm;
    r.new_arm.segments[g.shift_in] = move_in;
    for (size_t k = 0; k < shifted.size(); ++k) r.new_arm.segments[g.entry + k] = shifted[k];
    r.new_arm.segments[g.shift_out] = move_out;
    // chain continuity of the whole timeline (existing tolerance): shift-in connects to the dwell, shift-out to the next unchanged segment, bit-exactly
    {
      ArmPlan plan;
      plan.side = arm.side;
      plan.joint_names = arm.joint_names;
      plan.start_q = r.new_arm.start_q;
      plan.end_q = r.new_arm.end_q;
      plan.segments = r.new_arm.segments;
      s = validateArmPlan(plan, PlanTolerances{});
      if (!s) return fail("continuity: " + s.message);
    }
    // cut lines of the segment range [shift_in - 1, shift_out + 1]: the stroke's CUT lines are the original lines moved by the shift
    std::vector<CutLine> lines;
    {
      const size_t lo = g.shift_in > 0 ? g.shift_in - 1 : 0, hi = std::min(g.shift_out + 1, arm.segments.size() - 1);
      size_t ordinal = 0;
      for (size_t i = 0; i < lo; ++i) ordinal += arm.segments[i].kind == SegmentKind::Cut;
      for (size_t i = lo; i <= hi; ++i)
      {
        if (arm.segments[i].kind != SegmentKind::Cut) continue;
        if (ordinal >= in.arm_lines.size()) return fail("fewer cut lines than CUT segments");
        CutLine line = in.arm_lines[ordinal++];
        if (i >= g.entry && i <= g.last)
        {
          line.start += r.shift_world;
          line.end += r.shift_world;
        }
        lines.push_back(line);
      }
    }
    if (in.cancel && in.cancel->load()) return fail("cancelled");
    const auto tv = Clock::now();
    {
      // the validator's carton is shrunk on the cut face by `toward` (the executor does the same for its own toward offset), so the shift moves
      // (stationary segments' flags: no contact allowed) are not reported as a collision with the stale model
      CartonShrinkGuard guard(in.scene, in.carton_id, in.toward_world, toward_mm * 1e-3);
      if (!guard.error().empty()) return fail("carton: " + guard.error());
      r.check = in.validator->checkSegmentRange(r.new_arm, in.other, g.shift_in, g.shift_out, lines, in.margin_s, in.cache, in.cancel);
    }
    r.validate_ms = msSince(tv);
    if (!r.check.ok) return fail("validation: " + r.check.message);
  }
  catch (const std::exception & e)
  {
    return fail(std::string("exception: ") + e.what());
  }
  r.ok = true;
  r.compute_ms = msSince(t0);
  return r;
}

std::string sideProbeJsonEscape(const std::string & in)
{
  std::string out;
  for (char c : in)
  {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
    else out += c;
  }
  return out;
}

}  // namespace dual_cut
