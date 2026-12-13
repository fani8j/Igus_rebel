// Pure helpers of middle_debug_stop_at_cut_start (box_h_cut_executor, top / middle seam cut, 2026-12-08).
//
// The top-cut twin of left_debug_stop_at_cut_start: plan_h_cut plans and validates the FULL middle_only cut as usual,
// then plans a second task over the same segments that ends after the PENETRATION stage ("descend from aligned ...
// start" plus the top_cut_post_penetration_dwell_s hold), so the blade stops at the start of the cut stroke inside the
// material. These helpers hold the parts that need no MoveIt: the parameter conflict rule, the joint-equality check
// between the truncated and the full plan, and the numbers of the stop report.
#pragma once

#include <Eigen/Dense>

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace middle_cut_start_stop
{
/// Empty when the flag combination is allowed, otherwise the refusal text.
///   - mutually exclusive with both left debug stops;
///   - only valid with cut_pattern middle_only.
/// With `middle_flag` false the result is always empty (the flag changes nothing then).
inline std::string conflict(
  bool middle_flag, bool left_stop_at_approach, bool left_stop_at_cut_start, const std::string & pattern)
{
  if (!middle_flag) return std::string();
  if (left_stop_at_approach || left_stop_at_cut_start)
  {
    return "middle_debug_stop_at_cut_start and left_debug_stop_at_approach / left_debug_stop_at_cut_start are "
           "mutually exclusive";
  }
  if (pattern != "middle_only")
  {
    return "middle_debug_stop_at_cut_start refused: it is only valid with cut_pattern middle_only (current "
           "cut_pattern '" +
           pattern + "'); set it false or cut_pattern middle_only";
  }
  return std::string();
}

struct JointCheck
{
  bool ok = false;
  bool size_mismatch = false;
  std::size_t index = 0;   // first differing joint (when !ok && !size_mismatch)
  double truncated = 0.0;
  double full = 0.0;
};

/// The truncated plan must end on exactly the joints the full plan has at the end of its penetration stage. Empty
/// vectors (the full plan has no such stage) and any non-finite value fail closed.
inline JointCheck compareEndJoints(
  const std::vector<double> & truncated_end, const std::vector<double> & full_end, double tolerance_rad)
{
  JointCheck out;
  if (truncated_end.empty() || truncated_end.size() != full_end.size())
  {
    out.size_mismatch = true;
    return out;
  }
  for (std::size_t i = 0; i < truncated_end.size(); ++i)
  {
    if (!(std::abs(truncated_end[i] - full_end[i]) <= tolerance_rad))   // also false for NaN
    {
      out.index = i;
      out.truncated = truncated_end[i];
      out.full = full_end[i];
      return out;
    }
  }
  out.ok = true;
  return out;
}

struct StopReport
{
  bool valid = false;
  double depth_below_plane_m = 0.0;   // + = tip below the top plane through seam_start (along -normal)
  double along_m = 0.0;               // from seam_start along the seam direction projected into the top plane
  double seam_length_m = 0.0;         // seam_start -> seam_end
  double lateral_m = 0.0;             // in-plane distance of the tip from the seam line
};

/// Where the tip stands relative to the detected top plane (through `seam_start`, normal `normal`, pointing out of the
/// carton) and the seam line. Invalid on a degenerate seam / zero normal / non-finite input.
inline StopReport stopReport(
  const Eigen::Vector3d & tip, const Eigen::Vector3d & seam_start, const Eigen::Vector3d & seam_end,
  const Eigen::Vector3d & normal)
{
  StopReport out;
  if (!tip.allFinite() || !seam_start.allFinite() || !seam_end.allFinite() || !normal.allFinite() ||
      !(normal.norm() > 1e-9))
  {
    return out;
  }
  const Eigen::Vector3d n = normal.normalized();
  Eigen::Vector3d along = seam_end - seam_start;
  along -= along.dot(n) * n;
  const double length = along.norm();
  if (!(length > 1e-6)) return out;
  along /= length;
  const Eigen::Vector3d delta = tip - seam_start;
  out.depth_below_plane_m = -delta.dot(n);
  out.along_m = delta.dot(along);
  out.seam_length_m = (seam_end - seam_start).norm();
  const Eigen::Vector3d in_plane = delta - delta.dot(n) * n - out.along_m * along;
  out.lateral_m = in_plane.norm();
  out.valid = true;
  return out;
}

inline std::string reportText(const StopReport & report, double cut_fraction)
{
  std::ostringstream out;
  out << std::fixed << std::setprecision(1);
  if (!report.valid)
  {
    out << "stop report unavailable (degenerate seam / non-finite input)";
    return out.str();
  }
  out << "tip depth below the detected top plane " << report.depth_below_plane_m * 1000.0 << " mm, position along the seam "
      << report.along_m * 1000.0 << " mm from seam_start (planned stroke seam length " << report.seam_length_m * 1000.0
      << " mm), " << report.lateral_m * 1000.0 << " mm off the seam line, cut fraction kept in the full plan "
      << cut_fraction * 100.0 << " % of the seam (the cut stroke itself is NOT retained)";
  return out.str();
}
}  // namespace middle_cut_start_stop
