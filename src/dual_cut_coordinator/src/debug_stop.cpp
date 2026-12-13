#include "dual_cut_coordinator/debug_stop.hpp"

#include <algorithm>
#include <cmath>

namespace dual_cut
{

const char * toString(DebugStop mode)
{
  switch (mode)
  {
    case DebugStop::None: return "none";
    case DebugStop::Approach: return "approach";
    case DebugStop::CutStart: return "cut_start";
  }
  return "none";
}

Status debugStopFromString(const std::string & text, DebugStop & out)
{
  if (text == "none") out = DebugStop::None;
  else if (text == "approach") out = DebugStop::Approach;
  else if (text == "cut_start") out = DebugStop::CutStart;
  else return Status::Error("debug_stop_at must be 'none', 'approach' or 'cut_start' (got '" + text + "')");
  return Status::Ok();
}

namespace
{
/// Terminal rest: velocities AND accelerations present and zero (|x| <= 1e-6): the arm stands still there and a goal starting or ending
/// there needs no controller bridge. Nothing is rewritten.
Status restPoint(const std::string & what, const TrajPoint & p)
{
  for (const std::vector<double> * v : {&p.velocities, &p.accelerations})
  {
    if (v->empty() || v->size() != p.positions.size()) return Status::Error(what + ": velocities / accelerations missing, rest cannot be proven");
    for (double x : *v)
      if (!(std::abs(x) <= 1e-6)) return Status::Error(what + " is not at rest (velocity or acceleration not zero)");
  }
  return Status::Ok();
}

/// Velocity-only rest (the planner's time parameterisation leaves a nominal |a| up to its 0.4 rad/s^2 cap at a segment end
/// where the velocity is zero; mock 2026-11-30). The acceleration is zeroed by restAccelToZero() BEFORE validation.
Status restVelocity(const std::string & what, const TrajPoint & p)
{
  if (p.velocities.empty() || p.velocities.size() != p.positions.size())
    return Status::Error(what + ": velocities missing, rest cannot be proven");
  for (double x : p.velocities)
    if (!(std::abs(x) <= 1e-6)) return Status::Error(what + " is not at rest (velocity not zero)");
  return Status::Ok();
}

/// 2026-11-30 lead: at a zero-velocity end point set the accelerations to exactly 0 (only if each |a| <= 1.0 rad/s^2, otherwise
/// refuse). Done on the joined goal BEFORE the views are built, so the validated, dispatched and reversed goals all carry it.
Status restAccelToZero(const std::string & what, TrajPoint & p)
{
  Status s = restVelocity(what, p);
  if (!s) return s;
  if (p.accelerations.empty()) p.accelerations.assign(p.positions.size(), 0.0);
  if (p.accelerations.size() != p.positions.size()) return Status::Error(what + ": accelerations of the wrong size");
  for (double & a : p.accelerations)
  {
    if (!(std::abs(a) <= 1.0)) return Status::Error(what + ": acceleration above 1.0 rad/s^2 at a rest point, refused");
    a = 0.0;
  }
  return Status::Ok();
}

Status checkPrefix(const ArmPhase & arm, DebugStop mode, size_t count)
{
  for (size_t i = 0; i < count; ++i)
  {
    const auto & s = arm.segments[i];
    const bool allowed = s.kind == SegmentKind::Transit || s.kind == SegmentKind::Dwell || s.kind == SegmentKind::Align ||
                         (s.kind == SegmentKind::Entry && mode == DebugStop::CutStart);
    if (!allowed) return Status::Error(arm.side + ": segment '" + s.stage_name + "' (" + toString(s.kind) + ") may not be part of the " + toString(mode) + " prefix");
    if (mode == DebugStop::Approach && s.tool_carton_contact_allowed)
      return Status::Error(arm.side + ": contact-capable segment '" + s.stage_name + "' inside the approach prefix");
  }
  return restVelocity(arm.side + " prefix end", arm.segments[count - 1].trajectory.points.back());
}
}  // namespace

static Status debugPrefixLengthRaw(const ArmPhase & arm, DebugStop mode, size_t & count);

Status debugModeForExecute(bool plan_retained, const std::string & plan_mode, const std::string & exec_mode, DebugStop & out)
{
  out = DebugStop::None;
  DebugStop m = DebugStop::None;
  const Status ps = debugStopFromString(exec_mode, m);
  if (!ps) return ps;
  if (plan_retained && plan_mode != exec_mode)
    return Status::Error("debug_stop_at is '" + exec_mode + "' but the plan was made with '" + plan_mode + "': plan again (nothing executed)");
  out = m;
  return Status::Ok();
}

Status debugExecuteGate(
  DebugStop mode, const std::string & checked_mode, bool side_probe_active, bool stop_ok, bool return_ok, const std::string & validation_message)
{
  if (mode == DebugStop::None) return Status::Error("no debug stop requested");
  if (side_probe_active) return Status::Error("the plan has a side probe");
  if (checked_mode != toString(mode))
    return Status::Error("debug_stop_at was '" + (checked_mode.empty() ? std::string("none") : checked_mode) +
                         "' when the plan was made: its debug phases were not validated, plan again");
  if (!stop_ok) return Status::Error("the truncated phase did not validate at plan time: " + validation_message);
  if (!return_ok)   // lead 2026-11-30: never stop at the box without a validated way back
    return Status::Error("the reversed return did not validate at plan time (the arms would be left at the stop point): " + validation_message);
  return Status::Ok();
}

Status debugPrefixLength(const ArmPhase & arm, DebugStop mode, size_t & count)
{
  Status s = debugPrefixLengthRaw(arm, mode, count);
  if (s) s = checkPrefix(arm, mode, count);
  if (!s) count = 0;
  return s;
}

static Status debugPrefixLengthRaw(const ArmPhase & arm, DebugStop mode, size_t & count)
{
  count = 0;
  const auto & segs = arm.segments;
  if (mode == DebugStop::None) return Status::Error("no debug stop requested");
  if (mode == DebugStop::Approach)
  {
    size_t first_contact = segs.size();
    for (size_t i = 0; i < segs.size(); ++i)
    {
      const auto & s = segs[i];
      if (s.tool_carton_contact_allowed || s.kind == SegmentKind::Entry || s.kind == SegmentKind::Cut ||
          s.kind == SegmentKind::Finish || s.kind == SegmentKind::Lift)
      {
        first_contact = i;
        break;
      }
    }
    if (first_contact == segs.size()) return Status::Error(arm.side + ": no contact stage (entry / cut) in this phase: no approach point to stop at");
    for (size_t i = first_contact; i-- > 0;)
      if (segs[i].kind == SegmentKind::Transit)
      {
        count = i + 1;
        return Status::Ok();
      }
    return Status::Error(arm.side + ": no free-space transit before the first contact stage '" + segs[first_contact].stage_name + "'");
  }
  // cut_start
  size_t first_cut = segs.size();
  for (size_t i = 0; i < segs.size(); ++i)
    if (segs[i].kind == SegmentKind::Cut)
    {
      first_cut = i;
      break;
    }
  if (first_cut == segs.size()) return Status::Error(arm.side + ": no cut stroke in this phase: no cut start to stop at");
  bool entry = false;
  for (size_t i = 0; i < first_cut; ++i) entry = entry || segs[i].kind == SegmentKind::Entry;
  if (!entry) return Status::Error(arm.side + ": no entry stage before the first cut stroke '" + segs[first_cut].stage_name + "'");
  count = first_cut;
  return Status::Ok();
}

JointTrajectory reverseTrajectory(const JointTrajectory & traj)
{
  JointTrajectory out;
  out.joint_names = traj.joint_names;
  if (traj.points.empty()) return out;
  const double T = traj.points.back().time_s;
  for (size_t k = traj.points.size(); k-- > 0;)
  {
    TrajPoint p = traj.points[k];
    p.time_s = T - p.time_s;
    for (double & v : p.velocities) v = v == 0.0 ? 0.0 : -v;
    out.points.push_back(std::move(p));
  }
  return out;
}

Status truncateArmPhase(const ArmPhase & arm, size_t count, ArmPhase & out)
{
  if (count == 0 || count > arm.segments.size()) return Status::Error("prefix length out of range");
  out = arm;
  out.segments.resize(count);
  out.cut_targets.clear();
  out.start_q = out.segments.front().trajectory.points.front().positions;
  out.end_q = out.segments.back().trajectory.points.back().positions;
  return Status::Ok();
}

namespace
{
Status goalOfArm(const ArmPhase & prefix, ArmPhase & exec, ArmPhase & val, ArmPhase & ret, ArmPhase & val_ret)
{
  std::vector<JointTrajectory> segs;
  for (const auto & s : prefix.segments) segs.push_back(s.trajectory);
  JointTrajectory joined;
  std::vector<size_t> first;
  Status s = concatenate(segs, ConcatOptions{}, joined, &first);   // exactly what buildGoal dispatches
  if (!s) return s;
  // the dispatched outbound goal and its exact reverse both start and end at rest (no controller bridge from a non-zero state)
  s = restAccelToZero(prefix.side + " outbound goal start", joined.points.front());
  if (s) s = restAccelToZero(prefix.side + " outbound goal end", joined.points.back());
  if (s) s = restPoint(prefix.side + " outbound goal start", joined.points.front());   // now provably at rest
  if (s) s = restPoint(prefix.side + " outbound goal end", joined.points.back());
  if (!s) return s;
  auto one = [&](const JointTrajectory & t, const std::string & name)
  {
    ArmPhase a = prefix;
    a.cut_targets.clear();
    PlannedSegmentData seg;
    seg.kind = SegmentKind::Transit;
    seg.stage_name = name;
    seg.trajectory = t;
    a.segments = {seg};
    a.start_q = t.points.front().positions;
    a.end_q = t.points.back().positions;
    return a;
  };
  exec = one(joined, "debug stop goal");
  ret = one(reverseTrajectory(joined), "debug return goal");
  val = prefix;
  val.cut_targets.clear();
  for (size_t k = 0; k < prefix.segments.size(); ++k)
  {
    JointTrajectory slice;
    slice.joint_names = joined.joint_names;
    const double t0 = joined.points[first[k]].time_s;
    for (size_t i = first[k]; i <= first[k + 1]; ++i)
    {
      TrajPoint p = joined.points[i];
      p.time_s -= t0;
      slice.points.push_back(std::move(p));
    }
    if (slice.points.size() < 2) return Status::Error("segment '" + prefix.segments[k].stage_name + "' has fewer than two points");
    val.segments[k].trajectory = std::move(slice);
  }
  val_ret = val;
  std::reverse(val_ret.segments.begin(), val_ret.segments.end());
  for (auto & seg : val_ret.segments) seg.trajectory = reverseTrajectory(seg.trajectory);
  val_ret.start_q = val_ret.segments.front().trajectory.points.front().positions;
  val_ret.end_q = val_ret.segments.back().trajectory.points.back().positions;
  return Status::Ok();
}
}  // namespace

Status buildDebugGoals(const ArmPhase & left, const ArmPhase & right, DebugStop mode, DebugGoals & out)
{
  out = DebugGoals{};
  Status s = debugPrefixLength(left, mode, out.n_left);
  if (s) s = debugPrefixLength(right, mode, out.n_right);
  ArmPhase pl, pr;
  if (s) s = truncateArmPhase(left, out.n_left, pl);
  if (s) s = truncateArmPhase(right, out.n_right, pr);
  if (s) s = goalOfArm(pl, out.out_left, out.val_out_left, out.ret_left, out.val_ret_left);
  if (s) s = goalOfArm(pr, out.out_right, out.val_out_right, out.ret_right, out.val_ret_right);
  if (!s) return s;
  return Status::Ok();
}

}  // namespace dual_cut
