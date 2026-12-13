// Pure geometry of the opt-in DIAGONAL entry of the left side cut (left_entry_mode diagonal): the hover is above
// the top edge and the entry stroke runs IN THE BLADE PLANE, perpendicular to the cut line, inward and down.
//
// Tool frame (CONTEXT.md "Blade parallelism"): tool X is the blade-plane normal, tool Y the blade length (along the
// cut line), tool Z the edge / insertion direction. The in-plane direction perpendicular to the cut line is
// dir = normalize(X x t) (t = cut line direction), signed to point inward; for a blade at down-angle a it descends
// at a below horizontal. The hover is `station - d * dir` with d chosen so the hover TCP stands `hover_height_m`
// above the top plane. Refusals (no silent fallback): a below the minimum angle, d above the maximum length,
// degenerate inputs.
#pragma once

#include <Eigen/Geometry>

#include <cmath>
#include <string>

namespace left_diagonal_entry
{

struct Params
{
  double hover_height_m{0.020};   // hover TCP height above the top plane
  double min_angle_deg{10.0};     // smallest accepted down-angle of the diagonal
  double max_length_m{0.20};      // longest accepted entry stroke
};

struct Result
{
  Eigen::Vector3d dir{Eigen::Vector3d::Zero()};      // unit, in the blade plane, inward + down
  Eigen::Vector3d offset{Eigen::Vector3d::Zero()};   // hover - station = -length * dir
  double length_m{0.0};
  double angle_deg{0.0};                             // below horizontal (the plane of the top face)
  double plane_normal_component{0.0};                // dir . tool X (must be ~0)
  double hover_height_m{0.0};                        // resulting hover height above the top plane
};

// rotation: tool orientation at the cut start station; cut_dir: cut line direction (any length); inward_h: horizontal
// unit vector pointing into the carton; surface_normal: top face normal (pointing up/out); station_height_m: height of
// the station above the top plane (negative: below it).
inline bool compute(
  const Eigen::Matrix3d & rotation, const Eigen::Vector3d & cut_dir, const Eigen::Vector3d & inward_h,
  const Eigen::Vector3d & surface_normal, double station_height_m, const Params & params, Result & out,
  std::string & error)
{
  const auto finite = [](const Eigen::Vector3d & v) { return v.allFinite(); };
  if (!finite(cut_dir) || !finite(inward_h) || !finite(surface_normal) || !rotation.allFinite() ||
      !std::isfinite(station_height_m) || !std::isfinite(params.hover_height_m) || !(params.hover_height_m > 0.0)) {
    error = "diagonal entry: non-finite or non-positive input";
    return false;
  }
  const Eigen::Vector3d normal = surface_normal.normalized();
  const Eigen::Vector3d blade_normal = rotation.col(0);
  Eigen::Vector3d dir = blade_normal.cross(cut_dir.normalized());
  if (dir.norm() < 1e-6) {
    error = "diagonal entry: the cut line is parallel to the blade-plane normal";
    return false;
  }
  dir.normalize();
  if (dir.dot(inward_h) < 0.0) dir = -dir;
  if (std::abs(dir.dot(inward_h)) < 1e-3) {
    error = "diagonal entry: the in-plane direction has no inward component";
    return false;
  }
  const double sine = -dir.dot(normal);   // > 0: descending
  const double angle_deg = std::asin(std::max(-1.0, std::min(1.0, sine))) * 180.0 / 3.14159265358979323846;
  if (!(sine > 0.0) || angle_deg < params.min_angle_deg) {
    error = "diagonal entry: the blade's in-plane down-angle at the cut start is " + std::to_string(angle_deg) +
      " deg, below the minimum " + std::to_string(params.min_angle_deg) +
      " deg: the diagonal cannot rise to the hover height within a sane length; use left_entry_mode lateral or a steeper blade";
    return false;
  }
  const double rise = params.hover_height_m - station_height_m;
  const double length = rise / sine;
  if (!(rise > 0.0) || !std::isfinite(length) || length > params.max_length_m) {
    error = "diagonal entry: the entry stroke would be " + std::to_string(length * 1000.0) + " mm long (limit " +
      std::to_string(params.max_length_m * 1000.0) + " mm) at a down-angle of " + std::to_string(angle_deg) + " deg";
    return false;
  }
  out.dir = dir;
  out.length_m = length;
  out.offset = -length * dir;
  out.angle_deg = angle_deg;
  out.plane_normal_component = dir.dot(blade_normal);
  out.hover_height_m = station_height_m + length * sine;
  return true;
}

// left_entry_mode raised: the ORIGINAL lateral hover (station + lateral_offset, horizontal, outward) moved `raise_m` up along the
// surface normal; the entry is the straight line from there to the station (NOT in the blade plane).
struct RaisedResult
{
  Eigen::Vector3d offset{Eigen::Vector3d::Zero()};   // hover - station
  double length_m{0.0};                              // entry stroke length
  double angle_deg{0.0};                             // below horizontal = atan(raise / horizontal distance)
  double hover_height_m{0.0};                        // hover height above the top plane
  double hover_in_front_m{0.0};                      // hover distance in front of the face plane
  double face_crossing_height_m{0.0};                // height above the top plane where the entry line crosses the face plane
};

// lateral_offset: horizontal outward offset hover - station (left_lateral_standoff_m long); station_height_m: station height above
// the top plane (negative below it); station_inside_face_m: how far the station is inside the face plane (+ = inside).
inline bool computeRaised(
  const Eigen::Vector3d & lateral_offset, const Eigen::Vector3d & surface_normal, double raise_m, double station_height_m,
  double station_inside_face_m, RaisedResult & out, std::string & error)
{
  if (!lateral_offset.allFinite() || !surface_normal.allFinite() || !std::isfinite(raise_m) || !std::isfinite(station_height_m) ||
      !std::isfinite(station_inside_face_m) || !(raise_m > 0.0)) {
    error = "raised entry: non-finite input or a raise that is not positive";
    return false;
  }
  const Eigen::Vector3d normal = surface_normal.normalized();
  const double horizontal = (lateral_offset - lateral_offset.dot(normal) * normal).norm();
  if (!(horizontal > 1e-4)) {
    error = "raised entry: the lateral standoff has no horizontal extent";
    return false;
  }
  out.offset = lateral_offset + raise_m * normal;
  out.length_m = out.offset.norm();
  out.angle_deg = std::atan2(out.offset.dot(normal), horizontal) * 180.0 / 3.14159265358979323846;
  out.hover_height_m = station_height_m + out.offset.dot(normal);
  out.hover_in_front_m = horizontal - station_inside_face_m;
  const double fraction_to_face = out.hover_in_front_m / horizontal;     // 0 at the hover, 1 at the station
  out.face_crossing_height_m = out.hover_height_m - (out.hover_height_m - station_height_m) * fraction_to_face;
  return true;
}

}  // namespace left_diagonal_entry
