// Side-probe correction (sequence schedule mode only): a planned stationary MEASURE DWELL in front of each arm's side-face cut ENTRY, the
// knife-camera probe measurement taken during that dwell, and a Cartesian shift of ONLY that arm's side-cut stroke (entry, cut, finish)
// by a few mm, re-validated locally before it is dispatched. Pure logic (no ROS node); the node (sequence_mode.cpp) only supplies the
// measurement messages, the clock, the executor depth parameters and the plan's validator.
//
// SIGN CONVENTIONS (match the executor's operator offsets left_cut_offset_toward_m / left_cut_offset_up_m, side_cut_offset.hpp):
//   toward = INTO the carton face = minus the face's outward normal, horizontal; toward >= 0 pushes the blade deeper into the carton.
//   up     = along the arm planning frame +z (the executor uses the snapshot surface normal, which is +z for a level carton top).
//   toward_mm = standoff_measured - standoff_planned   (same blade tip: tip calibration errors cancel)
//   up_mm     = below_face_edge_measured - target_below_edge   (target -1.8 mm = blade 1.8 mm ABOVE the face edge)
// Never used: along / corner / delta_mm.along / from_corner_mm.
#pragma once

#include <atomic>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model/robot_model.h>

#include "dual_cut_coordinator/gates.hpp"
#include "dual_cut_coordinator/phase_plan.hpp"
#include "dual_cut_coordinator/phase_validator.hpp"
#include "dual_cut_coordinator/trajectory_tools.hpp"

namespace dual_cut
{

/// Stage name of the planned measure dwell (a stationary DWELL segment, NOT kSequenceHoldName; the execution does not dispatch it).
extern const char * const kSideProbeDwellName;
/// The two stationary segments that become the shift moves when a correction is applied: directly after the dwell, and directly after the last FINISH / LIFT.
extern const char * const kSideProbeShiftInName;
extern const char * const kSideProbeShiftOutName;

/// Time after the measure window closes during which frames stamped INSIDE the window are still accepted (probe latency); part of the compute reserve.
constexpr double kSideProbeGraceS = 0.15;

enum class SideProbeMode
{
  Off,           // default: nothing is inserted, plan and goals are bit-identical to a build without this feature
  MeasureOnly,   // dwell + measure + compute + validate + report; the ORIGINAL segments are dispatched
  Apply          // dwell + measure + compute + validate; the validated shifted segments are dispatched
};
enum class SideProbeFail
{
  Original,      // dispatch the original validated segments, loudly reported
  Stop           // stop both arms
};
const char * toString(SideProbeMode mode);
const char * toString(SideProbeFail fail);
Status sideProbeModeFromString(const std::string & text, SideProbeMode & out);
Status sideProbeFailFromString(const std::string & text, SideProbeFail & out);

struct SideProbeParams
{
  double dwell_s = 4.0;                   // planned dwell length
  double shift_move_s = 1.2;              // duration of each shift move ("side probe shift in" after the dwell, "shift out" after the stroke)
  double settle_s = 0.8;                  // frames stamped before dwell start + settle are not used
  int min_frames = 4;
  double max_sd_mm = 0.3;                 // robust sd (1.4826 MAD) limit of the standoff, the below-edge height and the planned standoff
  double max_dev_mm = 2.0;                // no frame further than this from the median
  double target_below_edge_mm = -1.8;     // wanted blade height below the face edge (negative = above it)
  double toward_min_mm = 0.0, toward_max_mm = 12.0;
  double up_min_mm = -3.0, up_max_mm = 10.0;
  double pose_tol_rad = 0.02;             // the arm must be within this of the planned dwell pose for the whole window (JTC goal tolerance 0.02)
  double still_tol_rad = 0.003;           // ... and within this of its own first in-window sample (the arm is standing still)
  // Joint limits of the SHIFTED stroke: per joint peak |v'| <= max(max_vel_rad_s, the ORIGINAL group's own peak) and likewise |a'| <= max(max_acc_rad_s2,
  // original peak): the cap is the parameter, unless the original already exceeds it, then the original's own peak and nothing more. Defaults 0.2 rad/s and
  // 0.4 rad/s^2 (the executors cap planned accelerations at 0.4; the real arm misbehaves above ~0.55).
  double max_vel_rad_s = 0.2;
  double max_acc_rad_s2 = 0.45;
  // Time kept before the dwell's planned end for compute + validate (the measure window closes that long before the dwell ends). 0 = automatic: 1.5 x the
  // plan-time trial compute + 0.1 s, at least 0.25 s. A value > 0 replaces it (an operator override; too small a value makes the evaluation miss the dwell's
  // end, which takes side_probe_on_fail).
  double reserve_s = 0.0;
};
/// Finite values and sane ranges (fail closed): the parameter callback and the plan both call it.
Status validateSideProbeParams(const SideProbeParams & p);

// ---- dwell insertion and the stroke group --------------------------------------------------------------

/// ENTRY segment of a SIDE-FACE cut ("enter laterally into <side cut> start": kind ENTRY, cut_id / physical_cut not the top seam
/// "middle"). The top seam's "descend from aligned ..." entry is NOT one.
bool isSideFaceEntry(const PlannedSegmentData & seg);

/// ONE side-face stroke: the segments that carry the CONSTANT shift (ENTRY, the CUT segment(s) of the same cut, the FINISH segment(s) after the last CUT and,
/// if there is one, the LIFT segment(s) after the last FINISH) and, when the timeline has them, the two stationary shift-move segments around them:
/// "side probe shift in" directly before the ENTRY (after the dwell) and "side probe shift out" directly after the last segment of the stroke. When a
/// correction is applied the shift moves are quintic moves between the unshifted and the shifted pose; the stroke itself is shifted by a constant.
struct SideStrokeGroup
{
  size_t entry = 0;
  size_t last = 0;                  // last segment of the stroke (the last LIFT if there is one, else the last FINISH)
  size_t first_cut_ordinal = 0;     // ordinal of the group's first CUT among all CUT segments of the arm timeline
  size_t cut_count = 0;
  bool has_moves = false;           // the timeline has "shift in" at entry - 1 and "shift out" at last + 1
  size_t shift_in = 0, shift_out = 0;
};
/// Group of the side-face ENTRY at entry_index. Needs ENTRY, >= 1 CUT of the same cut_id, >= 1 FINISH, in that order and contiguous,
/// (ENTRY, >= 1 CUT, >= 1 FINISH, optional LIFT) else an error saying what is missing.
Status findSideStrokeGroup(const ArmPhase & arm, size_t entry_index, SideStrokeGroup & out);
/// Index of the first side-face ENTRY of the arm timeline (arm.segments.size() if none).
size_t findSideFaceEntry(const ArmPhase & arm);
/// Inserts three stationary segments (zero velocity / acceleration; none is kSequenceHoldName): the measure dwell (dwell_s) and "side probe shift in"
/// (move_s) IMMEDIATELY before the first side-face ENTRY, at the entry's start pose, and "side probe shift out" (move_s) directly after the stroke's last
/// segment, at its end pose. Requires findSideStrokeGroup() to succeed for that entry. dwell_index receives its index.
/// An existing delay hold ("sequence delay hold") stays before the dwell.
Status insertSideProbeDwell(ArmPhase & arm, double dwell_s, double move_s, size_t & dwell_index);
/// Index of the measure dwell of the arm timeline (arm.segments.size() if none).
size_t findSideProbeDwell(const ArmPhase & arm);

/// Result of addSideProbeDwells(): per arm (0 = left, 1 = right) whether a dwell was inserted, where, and why not.
struct SideProbeDwellInfo
{
  bool inserted[2] = {false, false};
  size_t dwell_index[2] = {0, 0};
  std::string note[2];
};
/// The plan-time step: inserts the measure dwell into each arm timeline whose mode is not Off. Both Off: nothing is touched (the timelines
/// are bit-identical). An arm without a usable side-face stroke gets NO dwell (note says why) with fail == Original; with fail == Stop the
/// whole call fails (fail closed: a requested probe that cannot be set up).
Status addSideProbeDwells(ArmPhase & left, ArmPhase & right, SideProbeMode mode_left, SideProbeMode mode_right, double dwell_s, double move_s, SideProbeFail fail, SideProbeDwellInfo & info);

/// Pose / still check of the arm during the measure window (joint values in the plan's joint order or any fixed order, same on every call):
/// pose: every sample within pose_tol of the planned dwell pose; still: every sample within still_tol of the FIRST sample taken in the window.
/// A sample that is missing / the wrong size / non-finite fails the window. The first failure's reason is kept.
class StillnessTracker
{
public:
  StillnessTracker() = default;
  StillnessTracker(std::vector<double> dwell_pose, double pose_tol_rad, double still_tol_rad)
  : pose_(std::move(dwell_pose)), pose_tol_(pose_tol_rad), still_tol_(still_tol_rad) {}
  /// q empty = no fresh joint state. Returns false once the window has failed.
  bool update(const std::vector<double> & q);
  bool ok() const { return ok_; }
  const std::string & reason() const { return reason_; }
  size_t samples() const { return n_; }
  double max_pose_dev() const { return max_pose_; }
  double max_still_dev() const { return max_still_; }

private:
  std::vector<double> pose_, first_;
  double pose_tol_ = 0.02, still_tol_ = 0.003;
  bool ok_ = true;
  std::string reason_;
  size_t n_ = 0;
  double max_pose_ = 0.0, max_still_ = 0.0;
};

// ---- probe measurement frames ---------------------------------------------------------------------------

/// One /side_cut_vision/arm_<side>/measurement message (std_msgs/String JSON of side_cut_vision's probe node) reduced to what the
/// correction reads. Missing fields stay unset; judging them is rejectReason()'s job.
struct ProbeFrame
{
  double stamp_s = 0.0;                    // image stamp (host clock seconds), NOT the receive time
  double recv_s = 0.0;                     // coordinator receive time (system clock), set by the caller
  bool ok = false;
  bool blade_ok = false;
  std::string tip_source;
  std::string snapshot_id;
  bool has_view_mode = false, has_height_reference = false;
  std::string view_mode, height_reference;
  bool has_standoff = false, has_below = false, has_planned = false;
  double standoff_mm = 0.0, below_mm = 0.0, planned_standoff_mm = 0.0;
  std::string below_source;                // "below_face_edge_mm" | "below_top_edge_mm"
};
/// Parses the JSON text. Error = not a JSON object / no finite image stamp.
Status parseProbeFrame(const std::string & json_text, ProbeFrame & out);

struct FrameFilter
{
  double min_stamp_s = 0.0;                // dwell start + settle (inclusive)
  double max_stamp_s = 0.0;                // frames stamped later are not used (the arm is about to move)
  double max_future_s = 0.25;              // image stamp later than receive time + this: bad clock, rejected
  std::string snapshot_id;                 // the plan's snapshot id
};
/// "" if the frame may be used, else a short reason code: before_window, after_window, future_stamp, not_ok, blade_check, tip_source,
/// view_mode, height_reference, other_snapshot, no_standoff, no_below, no_planned_standoff.
std::string rejectReason(const ProbeFrame & f, const FrameFilter & filter);

struct WindowStats
{
  size_t n = 0;
  double standoff_median_mm = 0.0, below_median_mm = 0.0, planned_standoff_median_mm = 0.0;
  double standoff_sd_mm = 0.0, below_sd_mm = 0.0, planned_sd_mm = 0.0;   // robust: 1.4826 * MAD
  double max_dev_mm = 0.0;                                                 // largest |value - median| of any frame (standoff, below)
  double t_first_s = 0.0, t_last_s = 0.0;                                  // image stamps of the frames used
  std::string below_source;
};
/// Window statistics of the ACCEPTED frames (all of them, newest last): >= p.min_frames, robust sd of the standoff / below-edge height /
/// planned standoff <= p.max_sd_mm, no frame further than p.max_dev_mm from the median.
Status windowStatistics(std::vector<ProbeFrame> accepted, const SideProbeParams & p, WindowStats & out);

/// Executor depth parameters of the arm's side cut (read at plan time): the total inward push left_cut_inward_m +
/// left_varying_start_extra_inward_m + max(0, left_cut_offset_toward_m) + toward must stay <= side_cut_max_total_inward_m.
struct ExecutorDepth
{
  bool valid = false;
  double inward_m = 0.0, start_extra_m = 0.0, offset_toward_m = 0.0, max_total_m = 0.012;
};
struct SideProbeCorrection
{
  double toward_mm = 0.0, up_mm = 0.0;
  double total_inward_mm = 0.0;            // inward + start extra + max(0, offset toward) + toward
  double max_total_inward_mm = 0.0;
};
/// toward = standoff_median - planned_standoff_median, up = below_median - target_below_edge; refused (with the numbers) if outside the
/// caps, if the executor depth is unknown, or if the total inward push exceeds the executor cap.
Status computeSideProbeCorrection(const WindowStats & w, const SideProbeParams & p, const ExecutorDepth & depth, SideProbeCorrection & out);

// ---- the Cartesian shift --------------------------------------------------------------------------------

/// Horizontal unit vector INTO the carton at the side cut line: perpendicular to the cut line and to `up`, pointing to the carton centre.
Status sideFaceInward(const CutLine & line, const Eigen::Vector3d & carton_center_world, const Eigen::Vector3d & up_world, Eigen::Vector3d & inward);

/// Smooth ramp 0 -> 1 for u in [0, 1] (quintic: zero first and second derivative at both ends).
double shiftRamp(double u);

struct ShiftStats
{
  size_t points = 0;
  double max_pos_err_m = 0.0;              // FK of the shifted point vs (original FK + ramp * shift), worst point
  double max_rot_err_rad = 0.0;            // orientation change vs the original, worst point
  double max_dq_rad = 0.0;                 // largest joint change from the original, any point
  double joint6_travel_orig_rad = 0.0, joint6_travel_new_rad = 0.0;   // sum |dq6| along the group
  std::vector<double> max_vel_orig, max_vel_new, max_acc_orig, max_acc_new;   // per joint (plan joint order), whole group
  struct SegPeak
  {
    std::string name;
    SegmentKind kind = SegmentKind::Cut;
    std::vector<double> vel_orig, vel_new, acc_orig, acc_new;   // per joint
  };
  std::vector<SegPeak> seg_peaks;                              // per segment of the group
  std::string message;
};
/// The stroke `in` (ENTRY, CUT..., FINISH..., optional LIFT...; one arm; plan joint names) with every point's TCP translated by the CONSTANT shift_world and its
/// orientation unchanged. Points are solved by a damped-least-squares Jacobian IK (moveit RobotState, seeded with the original joint values), to <= 0.05 mm
/// and <= 0.01 deg, else an error. time_from_start of every point is kept; velocities / accelerations are the original ones plus the time derivatives of the
/// joint change (zero at the two ends, where the arm is at rest), so they are consistent with the new positions.
Status shiftStrokeSegments(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::string & tool_link_full_name,
  const std::vector<PlannedSegmentData> & in, const Eigen::Vector3d & shift_world, std::vector<PlannedSegmentData> & out,
  ShiftStats & stats, const std::atomic<bool> * cancel = nullptr);

/// One shift MOVE: a stationary pose of the arm (q_base, the original pose of the move's segment) moved by a quintic Cartesian ramp (time-based, duration
/// move_s, orientation kept, DLS IK per point, ~0.5 deg of joint motion per point) to / from the pose translated by shift_world.
///   shifting_in == true : q_base -> pose + shift;  the first point is q_base exactly, the last is q_shifted_exact (the shifted stroke's first point)
///   shifting_in == false: pose + shift -> q_base;  the first point is q_shifted_exact (the shifted stroke's last point), the last is q_base exactly
/// Velocities / accelerations are the time derivatives of the joint path, zero at both ends. `stats.seg_peaks` gets the move's peaks (original = 0).
Status buildShiftMove(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::string & tool_link_full_name, const PlannedSegmentData & stationary,
  const std::vector<double> & q_shifted_exact, const Eigen::Vector3d & shift_world, bool shifting_in, double move_s, PlannedSegmentData & out, ShiftStats & stats,
  const std::atomic<bool> * cancel = nullptr);

/// Limits of the shifted group (the coordinator's own validation has none): per joint max |v'| <= max(max_vel, the original group's peak) and max |a'| <=
/// max(max_acc, the original peak), |v'| within the model's velocity bound where it has one, joint6 travel not larger than the original by more than
/// 0.2 rad (nor above pi), no joint more than 0.1 rad from the original. (Joint POSITION limits are checked per point inside shiftStrokeSegments.)
Status checkShiftLimits(
  const moveit::core::RobotModelConstPtr & model, const std::string & side, const std::vector<std::string> & joint_names, const ShiftStats & s,
  double max_vel_rad_s = 0.2, double max_acc_rad_s2 = 0.45);

// ---- the whole local evaluation --------------------------------------------------------------------------

struct SideProbeEvalInput
{
  const PhaseValidator * validator = nullptr;
  ArmPhase arm;                            // this arm's CURRENT timeline (with the measure dwell, earlier replacements applied)
  ArmPhase other;                          // the other arm's CURRENT timeline
  SideStrokeGroup group;                   // of `arm`
  Eigen::Vector3d toward_world = Eigen::Vector3d::UnitX();   // unit, horizontal, into the carton
  Eigen::Vector3d up_world = Eigen::Vector3d::UnitZ();       // unit
  std::string tool_link;                   // full link name, e.g. arm_left_xeg32_tool_tip
  std::vector<CutLine> arm_lines;          // world cut line of every CUT segment of `arm`, in order
  double margin_s = 2.0;                   // the plan's segment-window margin
  // The detected_carton of `scene` is shrunk on the cut face by `toward` while the replaced range is validated (exactly as the executor shrinks it for
  // left_cut_offset_toward_m > 0), then restored. Evaluations must be serialised (one at a time per scene).
  std::shared_ptr<planning_scene::PlanningScene> scene;
  std::string carton_id;
  double max_vel_rad_s = 0.2, max_acc_rad_s2 = 0.45;   // SideProbeParams limits of the shifted stroke
  SegmentPairCache * cache = nullptr;      // the plan's pair cache (unchanged pairs are hits)
  const std::atomic<bool> * cancel = nullptr;
};
struct SideProbeEval
{
  bool ok = false;
  std::string reason;
  ArmPhase new_arm;                        // `arm` with the group replaced (valid when ok)
  Eigen::Vector3d shift_world = Eigen::Vector3d::Zero();
  ShiftStats shift;
  SegmentRangeCheck check;
  double compute_ms = 0.0;                 // IK + all validation of this evaluation
  double ik_ms = 0.0, validate_ms = 0.0;
};
/// shift = toward_mm * toward_world + up_mm * up_world; IK; limits; chain continuity (validateArmPlan, chain_tol); local re-validation
/// (PhaseValidator::checkSegmentRange: world / table, tip-on-line against the SHIFTED cut line, segment-window cross-arm). Never throws; any
/// failure is ok == false with the reason.
SideProbeEval evaluateSideProbeShift(const SideProbeEvalInput & in, double toward_mm, double up_mm);

// ---- what the plan keeps for the execution ----------------------------------------------------------------

/// Per arm: everything fixed at plan time that the execution needs (the arm's timeline itself is the retained plan's).
struct SideProbeArmPlan
{
  bool enabled = false;                    // a measure dwell is in the arm's timeline
  SideProbeMode mode = SideProbeMode::Off;
  size_t dwell_index = 0;
  SideStrokeGroup group;                   // of the timeline WITH the dwell and the two shift-move segments
  std::string setup_note;                  // why not enabled / what is unavailable
  Eigen::Vector3d toward_world = Eigen::Vector3d::UnitX();
  Eigen::Vector3d up_world = Eigen::Vector3d::UnitZ();
  ExecutorDepth depth;
  std::string depth_note;
  std::string tool_link;                   // full link name
  std::vector<CutLine> lines;              // world cut lines of the arm's CUT segments, in order
  std::string snapshot_id;                 // frames must carry the plan's snapshot id
  bool dry_run_ok = false;                 // plan-time trial shift (1 mm toward, 0 up) validated
  double dry_run_ms = 0.0;
  std::string dry_run_reason;
  double reserve_s = 0.5;                  // time kept before the dwell's planned end for compute + validate (from the dry run)
};
struct SideProbePlan
{
  bool active = false;                     // any arm enabled
  SideProbeParams params;
  SideProbeFail on_fail = SideProbeFail::Original;
  SideProbeArmPlan arm[2];                 // 0 = left, 1 = right
  std::shared_ptr<PhaseValidator> validator;        // the plan's own validator (scene with the carton)
  std::shared_ptr<planning_scene::PlanningScene> scene;   // that scene (non-const: the carton is shrunk temporarily while a shifted range is validated)
  std::string carton_id;
  std::shared_ptr<SegmentPairCache> cache;          // its pair cache after the plan's final validation
  double margin_s = 2.0;
};

/// Small JSON helpers for the reports (numbers only; strings are escaped by the caller).
std::string sideProbeJsonEscape(const std::string & in);

}  // namespace dual_cut
