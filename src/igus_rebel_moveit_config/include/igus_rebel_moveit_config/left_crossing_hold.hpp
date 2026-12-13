// Pure (ROS/MoveIt-free, Eigen only) geometry of the BLADE CROSSING of the angled left/side cut of
// box_h_cut_executor, and of the opt-in lift that holds it (planning parameters
// left_cut_hold_crossing_enabled, default false, and left_cut_crossing_max_lift_m).
//
// The cut depth is set at the TCP (tool_link, the blade tip), which sits d_in inside the side face.
// The tape is cut where the blade edge crosses the face plane. The blade edge is taken to be the
// knife axis through the TCP (tool Z, pointing from the handpiece to the point):
//   face plane  : through the detected top edge line (back_middle_left -> front_middle_left),
//                 containing the surface normal `up`; `inward` is its horizontal unit normal into
//                 the carton. d_in(p) = (p - edge_point) . inward.
//   crossing    : C = TCP + t * a, t = -d_in / (a . inward)   (a = unit knife axis; t < 0 = toward the
//                 handpiece, outside the carton).
//   crossing depth = distance of C BELOW the edge line along `up` (negative = above the edge).
// With the elevation of the axis seen in the plane normal to the edge, phi = atan2(-a.up, a.inward)
// (+ = point lower than the handpiece), and a horizontal edge this is  depth(TCP) - d_in * tan(phi).
//
// Reference: a stroke at the requested down-angle with ZERO blade deviation has the knife axis
// a_ref = cos(target) * inward - sin(target) * up (tool Y = -travel leaves tool Z in the plane normal
// to the cut line). Holding the crossing moves the TCP along `up` by
//   lift = depth(C(a)) - depth(C(a_ref)) = d_in * (tan(target) - tan(phi))
// which keeps d_in and the position along the cut. Nothing is ever clamped: a lift above the cap, or
// one that leaves the TCP less than kMinTcpBelowEdgeM below the edge, is REFUSED.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace left_crossing_hold
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kMinTcpBelowEdgeM = 0.001;   // a held stroke keeps the TCP at least this far below the edge
constexpr double kMaxLiftLimitM = 0.010;      // upper bound of left_cut_crossing_max_lift_m
// The knife axis must point into the face at least this much (cos 75 deg); otherwise the crossing is far
// from the TCP / undefined.
constexpr double kMinAxisInward = 0.2588;
constexpr double kSlackM = 1e-9;              // rounding slack of the cap / depth comparisons

struct Face
{
  Eigen::Vector3d edge_point{Eigen::Vector3d::Zero()};   // a point of the detected top edge line
  Eigen::Vector3d edge_dir{Eigen::Vector3d::UnitX()};    // unit direction of that line
  Eigen::Vector3d along{Eigen::Vector3d::UnitX()};       // edge_dir made perpendicular to `up`
  Eigen::Vector3d inward{Eigen::Vector3d::UnitY()};      // horizontal unit face normal, into the carton
  Eigen::Vector3d up{Eigen::Vector3d::UnitZ()};          // unit surface normal
};

// edge_a / edge_b: two points of the detected top edge; inward_hint: any vector pointing into the carton;
// surface_normal: the top face normal. Returns false (reason in `error`) for degenerate input.
inline bool makeFace(
  const Eigen::Vector3d & edge_a, const Eigen::Vector3d & edge_b, const Eigen::Vector3d & inward_hint,
  const Eigen::Vector3d & surface_normal, Face & face, std::string & error)
{
  if (!edge_a.allFinite() || !edge_b.allFinite() || !inward_hint.allFinite() || !surface_normal.allFinite()) {
    error = "blade crossing: non-finite face input";
    return false;
  }
  if (surface_normal.norm() < 1e-9 || (edge_b - edge_a).norm() < 1e-4) {
    error = "blade crossing: degenerate surface normal or top edge";
    return false;
  }
  face.up = surface_normal.normalized();
  face.edge_point = edge_a;
  face.edge_dir = (edge_b - edge_a).normalized();
  Eigen::Vector3d along = face.edge_dir - face.edge_dir.dot(face.up) * face.up;
  if (along.norm() < 0.5) {
    error = "blade crossing: the top edge is not roughly in the top plane";
    return false;
  }
  face.along = along.normalized();
  Eigen::Vector3d inward = inward_hint - inward_hint.dot(face.up) * face.up;
  inward -= inward.dot(face.along) * face.along;
  if (inward.norm() < 1e-9) {
    error = "blade crossing: the inward direction has no component normal to the face";
    return false;
  }
  face.inward = inward.normalized();
  return true;
}

// Distance of `point` below the top edge line (negative = above), measured along `up` against the edge
// point at the same position along the cut.
inline double depthBelowEdge(const Face & face, const Eigen::Vector3d & point)
{
  const Eigen::Vector3d relative = point - face.edge_point;
  const double u = relative.dot(face.along);
  const double slope = face.edge_dir.dot(face.up) / face.edge_dir.dot(face.along);
  return slope * u - relative.dot(face.up);
}

// How far `point` is inside the face plane (negative = in front of it, outside the carton).
inline double insideFace(const Face & face, const Eigen::Vector3d & point)
{
  return (point - face.edge_point).dot(face.inward);
}

struct Crossing
{
  bool valid{false};              // false: the knife axis does not point into the face
  double depth_m{0.0};            // crossing below the top edge (+) / above it (-)
  double tcp_depth_m{0.0};        // TCP below the top edge
  double inside_m{0.0};           // TCP inside the face
  double elevation_deg{0.0};      // phi, + = point lower than the handpiece
  double along_blade_m{0.0};      // t: crossing = tcp + t * axis (negative = toward the handpiece)
  Eigen::Vector3d point{Eigen::Vector3d::Zero()};
};

inline Crossing crossing(const Face & face, const Eigen::Vector3d & tcp, const Eigen::Vector3d & knife_axis)
{
  Crossing result;
  if (!tcp.allFinite() || !knife_axis.allFinite() || knife_axis.norm() < 1e-9) return result;
  const Eigen::Vector3d axis = knife_axis.normalized();
  result.tcp_depth_m = depthBelowEdge(face, tcp);
  result.inside_m = insideFace(face, tcp);
  const double into = axis.dot(face.inward);
  result.elevation_deg = std::atan2(-axis.dot(face.up), into) * 180.0 / kPi;
  if (!(into >= kMinAxisInward)) return result;
  result.along_blade_m = -result.inside_m / into;
  result.point = tcp + result.along_blade_m * axis;
  result.depth_m = depthBelowEdge(face, result.point);
  result.valid = true;
  return result;
}

// Knife axis of the reference stroke: the requested down-angle with zero blade deviation.
inline Eigen::Vector3d referenceAxis(const Face & face, double target_down_deg)
{
  const double a = target_down_deg * kPi / 180.0;
  return std::cos(a) * face.inward - std::sin(a) * face.up;
}

enum class Status { kOk, kBadInput, kAxisNotInward, kTcpOutsideFace, kAboveCap, kTcpTooShallow };

struct Lift
{
  Status status{Status::kBadInput};
  double lift_m{0.0};              // required TCP shift along `up` (also reported when refused by cap/depth)
  double elevation_deg{0.0};       // phi of the actual knife axis
  double reference_depth_m{0.0};   // crossing depth the reference stroke has at this station
  double tcp_depth_after_m{0.0};   // TCP below the edge after the lift
  bool ok() const { return status == Status::kOk; }
};

// The lift that gives `tool_axis` at the nominal TCP position `tcp_nominal` the crossing height of the
// reference stroke. Never clamped: |lift| > max_lift_m or a TCP less than min_below_m under the edge is
// reported as a refusal.
inline Lift solveLift(
  const Face & face, const Eigen::Vector3d & tcp_nominal, const Eigen::Vector3d & tool_axis,
  double target_down_deg, double max_lift_m, double min_below_m = kMinTcpBelowEdgeM)
{
  Lift result;
  if (!tcp_nominal.allFinite() || !tool_axis.allFinite() || tool_axis.norm() < 1e-9 ||
      !std::isfinite(target_down_deg) || !(target_down_deg >= 0.0 && target_down_deg < 75.0) ||
      !std::isfinite(max_lift_m) || max_lift_m < 0.0 || !std::isfinite(min_below_m)) {
    return result;
  }
  const Crossing actual = crossing(face, tcp_nominal, tool_axis);
  const Crossing reference = crossing(face, tcp_nominal, referenceAxis(face, target_down_deg));
  result.elevation_deg = actual.elevation_deg;
  result.tcp_depth_after_m = actual.tcp_depth_m;
  if (!actual.valid || !reference.valid) {
    result.status = Status::kAxisNotInward;
    return result;
  }
  result.reference_depth_m = reference.depth_m;
  if (actual.inside_m < -kSlackM) {
    result.status = Status::kTcpOutsideFace;
    return result;
  }
  // Moving the TCP by +d along `up` moves the crossing up by d (same d_in, same axis).
  result.lift_m = actual.depth_m - reference.depth_m;
  result.tcp_depth_after_m = actual.tcp_depth_m - result.lift_m;
  if (std::abs(result.lift_m) > max_lift_m + kSlackM) {
    result.status = Status::kAboveCap;
  } else if (result.tcp_depth_after_m < min_below_m - kSlackM) {
    result.status = Status::kTcpTooShallow;
  } else {
    result.status = Status::kOk;
  }
  return result;
}

inline std::string fmt(double value, int precision = 2)
{
  std::ostringstream o;
  o << std::fixed << std::setprecision(precision) << value;
  return o.str();
}

// One refusal, for messages. Empty when ok.
inline std::string refusalText(const Lift & lift, double max_lift_m)
{
  switch (lift.status) {
    case Status::kOk: return std::string();
    case Status::kBadInput: return "invalid input";
    case Status::kAxisNotInward:
      return "the knife axis does not point into the side face (elevation " + fmt(lift.elevation_deg, 1) + " deg)";
    case Status::kTcpOutsideFace: return "the TCP is not inside the side face";
    case Status::kAboveCap:
      return "needs a lift of " + fmt(lift.lift_m * 1000.0) + " mm, above left_cut_crossing_max_lift_m " +
             fmt(max_lift_m * 1000.0) + " mm";
    case Status::kTcpTooShallow:
      return "a lift of " + fmt(lift.lift_m * 1000.0) + " mm leaves the TCP " +
             fmt(lift.tcp_depth_after_m * 1000.0) + " mm below the detected top edge (minimum " +
             fmt(kMinTcpBelowEdgeM * 1000.0) + " mm)";
  }
  return "unknown";
}

// Station/orientation pairs a search refused, for its failure message / plan summary.
struct Refusals
{
  std::size_t above_cap{0}, too_shallow{0}, geometry{0};
  double max_abs_lift_above_cap_m{0.0};
  double min_tcp_depth_refused_m{std::numeric_limits<double>::infinity()};
  std::size_t total() const { return above_cap + too_shallow + geometry; }
  void add(const Lift & lift)
  {
    switch (lift.status) {
      case Status::kOk: break;
      case Status::kAboveCap:
        ++above_cap;
        max_abs_lift_above_cap_m = std::max(max_abs_lift_above_cap_m, std::abs(lift.lift_m));
        break;
      case Status::kTcpTooShallow:
        ++too_shallow;
        min_tcp_depth_refused_m = std::min(min_tcp_depth_refused_m, lift.tcp_depth_after_m);
        break;
      default: ++geometry; break;
    }
  }
  std::string describe(double max_lift_m) const
  {
    std::string text = "orientation candidates excluded by the hold (never clamped): " + std::to_string(total()) +
      " station/orientation pairs, of which " + std::to_string(above_cap) +
      " need a shift above left_cut_crossing_max_lift_m " + fmt(max_lift_m * 1000.0) + " mm";
    if (above_cap > 0U) text += " (largest needed " + fmt(max_abs_lift_above_cap_m * 1000.0) + " mm)";
    text += ", " + std::to_string(too_shallow) + " with the TCP less than " + fmt(kMinTcpBelowEdgeM * 1000.0) +
      " mm below the detected top edge";
    if (too_shallow > 0U) text += " (worst " + fmt(min_tcp_depth_refused_m * 1000.0) + " mm)";
    text += ", " + std::to_string(geometry) + " with no usable face crossing";
    return text;
  }
};

// ---- measurement of a finished stroke ----------------------------------------------------------
struct Sample
{
  double s_m{0.0};     // position of the TCP along the travel (same coordinate as seam / band)
  Crossing crossing;
};

struct Summary
{
  std::size_t count{0}, invalid{0};
  // At the seam (interpolated between the two samples around it).
  bool seam_valid{false};
  double seam_depth_m{0.0}, seam_tcp_depth_m{0.0}, seam_elevation_deg{0.0};
  // Over the seam band (samples inside it plus the interpolated band limits the stroke covers).
  bool band_valid{false};
  double band_min_m{0.0}, band_max_m{0.0};
  // Over the whole stroke.
  bool stroke_valid{false};
  double stroke_min_m{0.0}, stroke_max_m{0.0};
  double min_tcp_depth_m{0.0}, max_tcp_depth_m{0.0};
  double max_behind_tcp_m{0.0};  // largest distance of the crossing from the TCP along the knife axis
};

// Linear interpolation of the valid samples at `s` (samples sorted by s). false when s is outside them.
inline bool interpolate(
  const std::vector<Sample> & samples, double s, double & depth, double & tcp_depth, double & elevation)
{
  constexpr double kEndSlackM = 1e-5;
  const Sample * previous = nullptr;
  for (const Sample & sample : samples) {
    if (!sample.crossing.valid) continue;
    if (sample.s_m >= s) {
      if (previous == nullptr) {
        if (sample.s_m - s > kEndSlackM) return false;
        previous = &sample;
      }
      const double span = sample.s_m - previous->s_m;
      const double u = span > 1e-12 ? (s - previous->s_m) / span : 0.0;
      const auto mix = [u](double a, double b) { return a + u * (b - a); };
      depth = mix(previous->crossing.depth_m, sample.crossing.depth_m);
      tcp_depth = mix(previous->crossing.tcp_depth_m, sample.crossing.tcp_depth_m);
      elevation = mix(previous->crossing.elevation_deg, sample.crossing.elevation_deg);
      return true;
    }
    previous = &sample;
  }
  if (previous != nullptr && s - previous->s_m <= kEndSlackM) {
    depth = previous->crossing.depth_m;
    tcp_depth = previous->crossing.tcp_depth_m;
    elevation = previous->crossing.elevation_deg;
    return true;
  }
  return false;
}

inline Summary summarize(
  std::vector<Sample> samples, double seam_s_m, double band_lo_m, double band_hi_m)
{
  std::stable_sort(
    samples.begin(), samples.end(), [](const Sample & a, const Sample & b) { return a.s_m < b.s_m; });
  Summary out;
  out.count = samples.size();
  const auto include = [](bool & valid, double & lo, double & hi, double value) {
      if (!valid) {
        lo = hi = value;
        valid = true;
      } else {
        lo = std::min(lo, value);
        hi = std::max(hi, value);
      }
    };
  bool tcp_valid = false;
  for (const Sample & sample : samples) {
    include(tcp_valid, out.min_tcp_depth_m, out.max_tcp_depth_m, sample.crossing.tcp_depth_m);
    if (!sample.crossing.valid) {
      ++out.invalid;
      continue;
    }
    include(out.stroke_valid, out.stroke_min_m, out.stroke_max_m, sample.crossing.depth_m);
    out.max_behind_tcp_m = std::max(out.max_behind_tcp_m, -sample.crossing.along_blade_m);
    if (sample.s_m >= band_lo_m && sample.s_m <= band_hi_m) {
      include(out.band_valid, out.band_min_m, out.band_max_m, sample.crossing.depth_m);
    }
  }
  out.seam_valid = interpolate(
    samples, seam_s_m, out.seam_depth_m, out.seam_tcp_depth_m, out.seam_elevation_deg);
  for (const double limit : {band_lo_m, band_hi_m}) {
    double depth = 0.0, tcp_depth = 0.0, elevation = 0.0;
    if (interpolate(samples, limit, depth, tcp_depth, elevation)) {
      include(out.band_valid, out.band_min_m, out.band_max_m, depth);
    }
  }
  return out;
}

// "crossing at the seam X mm, band A..B mm, stroke C..D mm; ..." (mm below the detected top edge).
inline std::string describe(const Summary & s)
{
  const auto mm = [](double m) { return fmt(m * 1000.0); };
  std::string text = "mm below the detected top edge (negative = above): crossing at the seam " +
    (s.seam_valid ? mm(s.seam_depth_m) : std::string("n/a")) + ", seam band " +
    (s.band_valid ? mm(s.band_min_m) + " .. " + mm(s.band_max_m) : std::string("n/a")) + ", whole stroke " +
    (s.stroke_valid ? mm(s.stroke_min_m) + " .. " + mm(s.stroke_max_m) : std::string("n/a")) +
    "; TCP at the seam " + (s.seam_valid ? mm(s.seam_tcp_depth_m) : std::string("n/a")) + ", TCP over the stroke " +
    (s.count > 0U ? mm(s.min_tcp_depth_m) + " .. " + mm(s.max_tcp_depth_m) : std::string("n/a")) +
    "; knife-axis elevation at the seam " + (s.seam_valid ? fmt(s.seam_elevation_deg, 1) : std::string("n/a")) +
    " deg; crossing up to " + mm(s.max_behind_tcp_m) + " mm behind the TCP along the knife axis";
  if (s.invalid > 0U) text += "; " + std::to_string(s.invalid) + " waypoints without a face crossing";
  return text;
}

}  // namespace left_crossing_hold
