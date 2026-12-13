// Pure (ROS/MoveIt-free, Eigen only) helpers of the opt-in ANGLED blade of the left side cut of
// box_h_cut_executor (planning parameter left_parallel_target_down_deg, default 0 = off).
//
// Down-angle alpha of a candidate tool rotation: the tilt of the blade tip BELOW the horizontal
// about the travel axis. In the left cut frame tool Z points from the handpiece toward the tip
// (into the carton) and `normal` is the detected face normal (up), so Z . normal = -sin(alpha):
//   alpha = -asin(Z . normal)   (+ = tip lower than the handpiece, - = tip raised).
// For the candidate grid with pitch = yaw = 0 this is -tilt (Rot(along, tilt) * reference).
//
// Ranking: target 0 keeps today's primary key theta_p (bit-identical order); target > 0 uses
// |alpha - target| instead. The other terms (blade deviation, total rotation, grid values) stay
// the tie-breakers in the caller.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace left_angled_blade
{

constexpr double kPi = 3.14159265358979323846;

inline double downAngleDeg(const Eigen::Matrix3d& tool_rotation, const Eigen::Vector3d& normal)
{
  return -std::asin(std::clamp(tool_rotation.col(2).dot(normal), -1.0, 1.0)) * 180.0 / kPi;
}

// Primary ranking value of a candidate (smaller = earlier). target_down_deg <= 0: theta_p.
inline double primaryRank(double theta_p_deg, double down_deg, double target_down_deg)
{
  return target_down_deg > 0.0 ? std::abs(down_deg - target_down_deg) : theta_p_deg;
}

inline std::string fmt(double value)
{
  std::ostringstream o;
  o << std::fixed << std::setprecision(1) << value;
  return o.str();
}

// Empty when planning with the target may proceed, else the refusal text. Nothing is capped or
// loosened automatically. `caps_apply` is true for the varying search (the theta_p caps are
// only applied there); start_cap_deg == 0 means "off".
inline std::string validateTarget(
  double target_down_deg, double max_tilt_deg, double band_cap_deg, double end_cap_deg,
  double start_cap_deg, bool caps_apply)
{
  if (!(target_down_deg > 0.0)) return std::string();
  if (max_tilt_deg + 1e-9 < target_down_deg) {
    return "left_parallel_target_down_deg (" + fmt(target_down_deg) +
           ") is above left_parallel_max_tilt_deg (" + fmt(max_tilt_deg) +
           "): the orientation grid cannot contain the target; raise left_parallel_max_tilt_deg";
  }
  if (caps_apply) {
    if (band_cap_deg + 1e-9 < target_down_deg) {
      return "left_parallel_target_down_deg (" + fmt(target_down_deg) +
             ") is above left_varying_max_theta_p_deg (" + fmt(band_cap_deg) +
             "): the band cap would exclude the target blade angle; raise the cap";
    }
    if (end_cap_deg + 1e-9 < target_down_deg) {
      return "left_parallel_target_down_deg (" + fmt(target_down_deg) +
             ") is above left_varying_end_max_theta_p_deg (" + fmt(end_cap_deg) +
             "): the end cap would exclude the target blade angle; raise the cap";
    }
    if (start_cap_deg != 0.0 && start_cap_deg + 1e-9 < target_down_deg) {
      return "left_parallel_target_down_deg (" + fmt(target_down_deg) +
             ") is above left_varying_start_max_theta_p_deg (" + fmt(start_cap_deg) +
             "): the start cap would exclude the target blade angle; raise the cap";
    }
  }
  return std::string();
}

// Opt-in levers for a rotated carton (executor parameters left_parallel_max_theta_p_deg,
// left_parallel_max_pitch_deg, left_varying_start_shallower_m). All 0 = OFF = today's behaviour.
// Empty string when valid, else the refusal text. Nothing is loosened.
//  - max_theta_p_deg: 0 (off) or within [target_down_deg, 60]; > 0 needs target_down_deg > 0.
//  - max_pitch_deg:   0 (off) or within [0, 45]; the pitch grid only reaches max_tilt_deg.
inline std::string validateThetaPLever(
  double target_down_deg, double max_theta_p_deg, double max_pitch_deg)
{
  if (!std::isfinite(max_theta_p_deg) || !std::isfinite(max_pitch_deg) ||
      !std::isfinite(target_down_deg)) {
    return "left_parallel_max_theta_p_deg and left_parallel_max_pitch_deg must be finite";
  }
  if (max_theta_p_deg != 0.0) {
    if (!(target_down_deg > 0.0)) {
      return "left_parallel_max_theta_p_deg > 0 needs left_parallel_target_down_deg > 0 (it only "
             "applies to the angled blade)";
    }
    if (!(max_theta_p_deg >= target_down_deg && max_theta_p_deg <= 60.0)) {
      return "left_parallel_max_theta_p_deg must be 0 (off) or within "
             "[left_parallel_target_down_deg, 60] deg";
    }
  }
  if (!(max_pitch_deg >= 0.0 && max_pitch_deg <= 45.0)) {
    return "left_parallel_max_pitch_deg must be 0 (off) or within (0, 45] deg";
  }
  return std::string();
}

// left_varying_start_shallower_m: [0, 0.004] m, 0 = off. > 0 needs the angled blade, the extended
// (corner to corner) varying left cut, no reverse patch, and may not exceed left_cut_inward_m (the tip
// is never moved outside the detected face).
inline std::string validateStartShallower(
  double shallower_m, double target_down_deg, double inward_m, bool varying_enabled,
  bool extend_to_corners, bool patch_enabled)
{
  if (!std::isfinite(shallower_m) || !(shallower_m >= 0.0 && shallower_m <= 0.004)) {
    return "left_varying_start_shallower_m must be within [0,0.004] m";
  }
  if (shallower_m == 0.0) return std::string();
  if (!varying_enabled || !extend_to_corners) {
    return "left_varying_start_shallower_m > 0 needs left_parallel_varying_orientation_enabled and "
           "left_cut_extend_to_corners (the tape band is only known on the extended span)";
  }
  if (!(target_down_deg > 0.0)) {
    return "left_varying_start_shallower_m > 0 needs left_parallel_target_down_deg > 0 (angled blade only)";
  }
  if (patch_enabled) {
    return "left_varying_start_shallower_m > 0 is refused with left_cut_patch_enabled=true (the "
           "reverse patch does not apply it)";
  }
  if (shallower_m > inward_m + 1e-12) {
    return "left_varying_start_shallower_m is above left_cut_inward_m: the tip would leave the "
           "detected face";
  }
  return std::string();
}

struct Stats
{
  double min{0.0}, median{0.0}, max{0.0};
  std::size_t count{0};
};

inline Stats stats(std::vector<double> values)
{
  Stats s;
  s.count = values.size();
  if (values.empty()) return s;
  std::sort(values.begin(), values.end());
  s.min = values.front();
  s.max = values.back();
  const std::size_t n = values.size();
  s.median = n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
  return s;
}

inline std::string describe(double target_down_deg, const Stats& s)
{
  return "angled blade: requested down-angle " + fmt(target_down_deg) + " deg, achieved min " +
         fmt(s.min) + " / median " + fmt(s.median) + " / max " + fmt(s.max) + " deg over " +
         std::to_string(s.count) + " stations";
}

}  // namespace left_angled_blade
