// Pure (ROS/MoveIt-free, Eigen only) operator offsets of the varying-orientation SIDE cut of
// box_h_cut_executor (planning parameters left_cut_offset_toward_m, left_cut_offset_up_m,
// left_cut_offset_end_out_m). Both dual arms cut their side face through this path (the right
// executor relabels the snapshot by 180 deg, so its face is its "left" cut).
//
// All three are added to every station position of the varying search (the same place as
// left_cut_inward_m), so the hover/approach, lateral entry, stroke, finish, lift and the exported
// cut targets follow; the middle/top cut never reads them.
//
//   toward   shift INTO the carton along the face's inward horizontal normal (negative = out).
//   up       shift along the snapshot surface normal (negative = down). Replaces editing the
//            read-only cut_clearance_m for the side cut only.
//   back_up  (left_cut_offset_back_up_m) extra height at the face's ORIGINAL back corner, linear to
//            0 at the face middle; applied per station by the caller via backUpHeight().
//   end_out  the stroke END is this much further OUT than the start: linear in the arc fraction
//            f of the SEARCHED line (0 at its first station, 1 at its last), i.e. a yaw of the
//            cut line about its start. With left_cut_extend_to_corners the searched line is the
//            extended span: the kept START (not necessarily station 0) already carries end_out * fraction and the kept end slightly less than the full value.
//
// Zero offsets: shift() returns the exact zero vector and callers skip the addition, so plans are
// bit-identical to a build without this feature.
#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>

namespace side_cut_offset
{
constexpr double kTowardMin = -0.010, kTowardMax = 0.015;
constexpr double kUpMin = -0.008, kUpMax = 0.010;
constexpr double kEndOutMin = -0.010, kEndOutMax = 0.010;
constexpr double kBackUpMin = -0.010, kBackUpMax = 0.010;

struct Offsets
{
  double toward_m{0.0};
  double up_m{0.0};
  double end_out_m{0.0};
  // Extra height (+ = up along the surface normal) at the face's ORIGINAL back corner, tapering
  // linearly to 0 at the middle of the face (see backUpHeight()).
  double back_up_m{0.0};
  bool isZero() const
  {
    return toward_m == 0.0 && up_m == 0.0 && end_out_m == 0.0 && back_up_m == 0.0;
  }
};

// Empty when every value is finite and inside its range, otherwise the reason.
inline std::string validate(const Offsets& o)
{
  const auto bad = [](double v, double lo, double hi) {
      return !std::isfinite(v) || v < lo || v > hi;
    };
  if (bad(o.toward_m, kTowardMin, kTowardMax)) {
    return "left_cut_offset_toward_m must be finite and within [-0.010,0.015] m";
  }
  if (bad(o.up_m, kUpMin, kUpMax)) {
    return "left_cut_offset_up_m must be finite and within [-0.008,0.010] m";
  }
  if (bad(o.end_out_m, kEndOutMin, kEndOutMax)) {
    return "left_cut_offset_end_out_m must be finite and within [-0.010,0.010] m";
  }
  if (bad(o.back_up_m, kBackUpMin, kBackUpMax)) {
    return "left_cut_offset_back_up_m must be finite and within [-0.010,0.010] m";
  }
  return std::string();
}

// Height (m, along the surface normal) added by back_up at a station, independent of the travel
// direction and of snapshot_relabel. `original_back`/`original_front` are the face corners that
// are the BACK / FRONT corner of the face in the ORIGINAL snapshot (the detector's labels). With
// relabel rotate_180 the executor's labelled back_left is the original FRONT corner, so the caller
// passes (front_left, back_left) instead of (back_left, front_left). The value is back_up at the
// original back corner, falls linearly to 0 at half the face length and is 0 beyond; stations
// before the back corner clamp to the full value. Degenerate faces (< 1 mm) give exactly 0.
inline double backUpHeight(
  const Offsets& o, const Eigen::Vector3d& original_back, const Eigen::Vector3d& original_front,
  const Eigen::Vector3d& station)
{
  if (o.back_up_m == 0.0) return 0.0;
  const Eigen::Vector3d axis = original_front - original_back;
  const double length = axis.norm();
  if (!std::isfinite(length) || length < 1e-3) return 0.0;
  const double distance = (station - original_back).dot(axis / length);
  const double weight = std::min(1.0, std::max(0.0, 1.0 - distance / (0.5 * length)));
  return o.back_up_m * weight;
}

// Displacement of the station at arc fraction `fraction` in [0,1] of the searched line.
// `inward_unit`: horizontal unit vector into the carton; `normal`: unit snapshot surface normal.
inline Eigen::Vector3d shift(
  const Offsets& o, const Eigen::Vector3d& inward_unit, const Eigen::Vector3d& normal,
  double fraction)
{
  if (o.isZero()) return Eigen::Vector3d::Zero();
  return inward_unit * (o.toward_m - o.end_out_m * fraction) + normal * o.up_m;
}

// Combined depth cap (read-only parameter side_cut_max_total_inward_m, default 0.012, hard bound kMaxTotalInwardHardM): the whole
// inward push of the side cut, left_cut_inward_m + left_varying_start_extra_inward_m + max(0, toward), must stay within `cap_m`.
// Only checked while toward > 0, so a configuration without a positive toward offset validates exactly as before.
constexpr double kMaxTotalInwardHardM = 0.020;

inline std::string validateDepth(const Offsets& o, double inward_m, double start_extra_m, double cap_m)
{
  if (!std::isfinite(cap_m) || cap_m < 0.0 || cap_m > kMaxTotalInwardHardM) {
    return "side_cut_max_total_inward_m must be within [0,0.020] m";
  }
  if (!(o.toward_m > 0.0)) return std::string();
  const double total = inward_m + start_extra_m + o.toward_m;
  if (total > cap_m) {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(1);
    text << "combined side-cut depth " << total * 1000.0 << " mm (left_cut_inward_m " << inward_m * 1000.0
         << " + left_varying_start_extra_inward_m " << start_extra_m * 1000.0 << " + left_cut_offset_toward_m "
         << o.toward_m * 1000.0 << ") exceeds side_cut_max_total_inward_m " << cap_m * 1000.0
         << " mm: lower left_cut_offset_toward_m (or the depth parameters)";
    return text.str();
  }
  return std::string();
}

// Plan-message text (empty for zero offsets).
inline std::string describe(const Offsets& o)
{
  if (o.isZero()) return std::string();
  std::ostringstream text;
  text.setf(std::ios::fixed);
  text.precision(2);
  text << "side-cut offsets (left_cut_offset_*): toward " << o.toward_m * 1000.0 << " mm, up "
       << o.up_m * 1000.0 << " mm, end out " << o.end_out_m * 1000.0 << " mm, back up "
       << o.back_up_m * 1000.0 << " mm (full at the original back corner, 0 from the face middle)";
  return text.str();
}
}  // namespace side_cut_offset
