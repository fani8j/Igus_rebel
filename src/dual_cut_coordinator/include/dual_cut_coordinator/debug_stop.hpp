// Debug stop (test a cut up to a chosen point, then return). Pure logic: no ROS node.
//
//   "approach"  : each arm runs its segments up to and INCLUDING the last free-space TRANSIT before the first
//                 contact-capable segment (first segment of kind Entry / Cut / Finish / Lift or with
//                 tool_carton_contact_allowed). Needs such a transit and such a contact segment, else fail closed.
//   "cut_start" : each arm runs every segment before the first CUT stroke (kind Cut), i.e. the approach transit(s),
//                 dwell / align and the ENTRY stage(s). Needs an ENTRY segment before the first CUT, else fail closed.
//
// The return motion is the executed prefix played backwards in time (reversePrefix).
#pragma once

#include <string>

#include "dual_cut_coordinator/phase_plan.hpp"

namespace dual_cut
{

enum class DebugStop
{
  None,
  Approach,
  CutStart
};
const char * toString(DebugStop mode);
Status debugStopFromString(const std::string & text, DebugStop & out);

/// Number of leading segments of the arm that form the prefix for the mode (mode must not be None).
Status debugPrefixLength(const ArmPhase & arm, DebugStop mode, size_t & count);

/// Reverse of one trajectory in time: same waypoints backwards, point times T - t, velocities negated,
/// accelerations unchanged (second derivative is even in time).
JointTrajectory reverseTrajectory(const JointTrajectory & traj);

/// STOP decision of goal dispatch: no goal is sent, and an accepted goal is cancelled, once a STOP was requested OR is latched.
inline bool stopBlocksGoal(bool stop_requested, bool stop_latched) { return stop_requested || stop_latched; }

/// The mode an execute runs with: `exec_mode` (read ONCE by the caller) must parse and equal the mode the retained plan was validated
/// for (`plan_mode`, "none" included). With no retained plan any parsable mode passes here (the "no plan" refusal comes later).
Status debugModeForExecute(bool plan_retained, const std::string & plan_mode, const std::string & exec_mode, DebugStop & out);

/// Execute gate of a debug stop (fail closed). The proof is the plan-time validation of the two STORED goal pairs, outbound and return:
/// time-independent all-pairs, a serial verdict already counts as not ok (debugValidate). These goals are always dispatched in parallel and
/// the arms never run the rest of the phase, so it does not matter that the FULL phase A may only be valid one arm after the other.
/// `mode` is the mode of this execute (not None), `checked_mode` the one the goals were validated for.
Status debugExecuteGate(
  DebugStop mode, const std::string & checked_mode, bool side_probe_active, bool stop_ok, bool return_ok, const std::string & validation_message);

/// The arm's first `count` segments as an ArmPhase of the same side (start_q / end_q updated, cut_targets cleared).
Status truncateArmPhase(const ArmPhase & arm, size_t count, ArmPhase & out);

/// The goals of a debug stop, built ONCE (at plan time) and then validated and dispatched as they are:
///  - out_*: the outbound goal of each arm = concatenate(prefix segments) exactly as the coordinator's buildGoal does, held as ONE segment
///    (dispatched as is);
///  - ret_*: the exact reverse (reverseTrajectory) of that concatenated goal, one segment (dispatched as is). Both arms' return goals start
///    together at the same stamp (no per-arm delay: all-pairs validation needs no timing, and a delayed start would make the controller
///    interpolate from the current state to the first future point);
///  - the first and last point of every outbound goal have zero velocity AND zero acceleration (else build fails), so the return's first
///    and last points do too;
///  - val_*: the SAME trajectories cut at the segment boundaries (points shared, times from 0) so the validator keeps the per-segment contact
///    flags while it samples exactly the spline that is dispatched. Validation only.
struct DebugGoals
{
  size_t n_left = 0, n_right = 0;   // prefix lengths (segments of the planned phase A)
  ArmPhase out_left, out_right, ret_left, ret_right;
  ArmPhase val_out_left, val_out_right, val_ret_left, val_ret_right;
};
Status buildDebugGoals(const ArmPhase & left, const ArmPhase & right, DebugStop mode, DebugGoals & out);

}  // namespace dual_cut
