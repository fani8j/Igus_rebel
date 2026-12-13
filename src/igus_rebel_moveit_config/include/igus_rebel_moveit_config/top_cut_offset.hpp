// Pure (Eigen only) operator across-the-seam offset of the TOP (middle seam) cut of
// box_h_cut_executor (planning parameter middle_cut_offset_across_m, default 0).
//
// Sign, independent of snapshot_relabel: positive = toward the box FRONT of the ORIGINAL snapshot
// (the front_left/front_right corners as written by the detector). The executor sees the
// RELABELLED snapshot; rotate_180 swaps front and back, so the original front is then the
// relabelled back. The shift is along across = normal x (seam_end - seam_start) (the same math as
// applyTopCutTaughtOffsets), signed so that across . front_direction > 0.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <string>

namespace top_cut_offset
{
constexpr double kAcrossMin = -0.010, kAcrossMax = 0.010;

// Empty when finite and within [-0.010, 0.010] m, otherwise the reason.
inline std::string validate(double across_m)
{
  if (!std::isfinite(across_m) || across_m < kAcrossMin || across_m > kAcrossMax) {
    return "middle_cut_offset_across_m must be finite and within [-0.010,0.010] m";
  }
  return std::string();
}

// Direction toward the ORIGINAL snapshot's front, from the labelled (post relabel) corners.
inline Eigen::Vector3d originalFrontDirection(
  const Eigen::Vector3d& back_left, const Eigen::Vector3d& back_right,
  const Eigen::Vector3d& front_left, const Eigen::Vector3d& front_right, bool relabel_rotate_180)
{
  const Eigen::Vector3d direction = (front_left + front_right) / 2.0 - (back_left + back_right) / 2.0;
  return relabel_rotate_180 ? Eigen::Vector3d(-direction) : direction;
}

// Displacement to add to seam_start AND seam_end. Exact zero vector for a zero offset or a
// degenerate geometry (seam parallel to the normal, or across perpendicular to the front).
inline Eigen::Vector3d shift(
  double across_m, const Eigen::Vector3d& seam_start, const Eigen::Vector3d& seam_end,
  const Eigen::Vector3d& surface_normal, const Eigen::Vector3d& original_front_direction)
{
  if (across_m == 0.0) return Eigen::Vector3d::Zero();
  const Eigen::Vector3d normal = surface_normal.normalized();
  Eigen::Vector3d along = seam_end - seam_start;
  along -= along.dot(normal) * normal;
  if (!(along.norm() > 1e-9)) return Eigen::Vector3d::Zero();
  along.normalize();
  const Eigen::Vector3d across = normal.cross(along).normalized();
  const double alignment = across.dot(original_front_direction);
  if (!(std::abs(alignment) > 1e-9)) return Eigen::Vector3d::Zero();
  return across * (alignment > 0.0 ? across_m : -across_m);
}
}  // namespace top_cut_offset
