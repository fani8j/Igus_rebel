// Pure (ROS/MoveIt-free) helpers of the opt-in "side edge lift" of the varying-orientation SIDE
// cut of box_h_cut_executor (planning parameter left_cut_side_edge_lift_enabled, default false).
//
// The detector may write an optional top-level snapshot field
//   "side_edge_lift_m": {"left": <m>, "right": <m>}
// = metres the lid, measured 5-25 mm inside each side edge, sits ABOVE the published top plane,
// along the plane normal (positive = lid higher). `left`/`right` are the FILE's names (the same
// sides as back_middle_left / back_middle_right). With snapshot_relabel rotate_180 the executor's
// "left" cut is the FILE's right face; the caller swaps the values (see parseFileField users).
//
// When enabled the side cut's `up` offset becomes operator up + lift (a sum outside the
// side_cut_offset up range refuses planning); disabled = the operator up unchanged and nothing reported (plans bit-identical to a
// build without this feature). The middle/top cut never reads any of it.
#pragma once

#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <sstream>
#include <string>

#include "igus_rebel_moveit_config/side_cut_offset.hpp"

namespace side_edge_lift
{
// A measured lift outside this range is a bogus measurement: planning is refused (not clamped).
constexpr double kLiftMin = -0.003, kLiftMax = 0.008;

struct FileField
{
  bool present{false};
  double left_m{0.0};   // FILE left face
  double right_m{0.0};  // FILE right face
  std::string note;     // non-empty when the field existed but was malformed (treated as absent)
};

// Reads "side_edge_lift_m" from a parsed snapshot document. Absent = not present, no note.
// Malformed (not an object, a key missing, a value not a finite number) = not present + note.
inline FileField parseFileField(const boost::property_tree::ptree& document)
{
  FileField out;
  const auto node = document.get_child_optional("side_edge_lift_m");
  if (!node) return out;
  const auto malformed = [&](const std::string& why) {
      out = FileField{};
      out.note = "side_edge_lift_m ignored (malformed: " + why + ")";
      return out;
    };
  if (!node->data().empty() || node->empty()) return malformed("not an object");
  const auto left = node->get_child_optional("left");
  const auto right = node->get_child_optional("right");
  if (!left || !right) return malformed("needs both \"left\" and \"right\"");
  const auto number = [](const boost::property_tree::ptree& value) -> std::optional<double> {
      if (!value.empty()) return std::nullopt;
      const auto parsed = value.get_value_optional<double>();
      if (!parsed || !std::isfinite(*parsed)) return std::nullopt;
      return std::optional<double>(*parsed);
    };
  const auto left_value = number(*left);
  const auto right_value = number(*right);
  if (!left_value || !right_value) return malformed("\"left\"/\"right\" must be finite numbers");
  out.present = true;
  out.left_m = *left_value;
  out.right_m = *right_value;
  return out;
}

struct Result
{
  bool enabled{false};
  bool has_lift{false};      // the snapshot carried a (valid) lift for this face
  double operator_up_m{0.0};
  double lift_m{0.0};        // used lift (0 when absent)
  double effective_up_m{0.0};
  bool clamped{false};       // never set (sums outside the range are refused); kept for callers
  double unclamped_up_m{0.0};
  std::string refusal;       // non-empty = planning must be refused
};

inline Result edgeLiftUp(double operator_up_m, bool enabled, bool has_lift, double lift_m)
{
  Result r;
  r.enabled = enabled;
  r.operator_up_m = operator_up_m;
  r.effective_up_m = operator_up_m;
  r.unclamped_up_m = operator_up_m;
  if (!enabled) return r;
  if (!has_lift) return r;
  r.has_lift = true;
  if (!std::isfinite(lift_m) || lift_m < kLiftMin || lift_m > kLiftMax) {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(1);
    text << "side edge lift refused: snapshot side_edge_lift_m " << lift_m * 1000.0
         << " mm is outside the plausible range [-3.0, +8.0] mm (bogus measurement); re-detect the "
            "carton or set left_cut_side_edge_lift_enabled false";
    r.refusal = text.str();
    return r;
  }
  r.lift_m = lift_m;
  r.unclamped_up_m = operator_up_m + lift_m;
  // Fail closed (review 2026-11-19): a sum outside the up range is usually a double correction
  // (manual up still holding the lift), so refuse instead of clamping it to a plausible value.
  if (r.unclamped_up_m < side_cut_offset::kUpMin - 1e-12 ||
    r.unclamped_up_m > side_cut_offset::kUpMax + 1e-12)
  {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(1);
    text << "side edge lift refused: left_cut_offset_up_m " << operator_up_m * 1000.0
         << " mm + snapshot lift " << lift_m * 1000.0 << " mm = " << r.unclamped_up_m * 1000.0
         << " mm is outside [-8.0, +10.0] mm; lower left_cut_offset_up_m by the lift (the "
            "manual up must not also hold it) or set left_cut_side_edge_lift_enabled false";
    r.refusal = text.str();
    return r;
  }
  r.effective_up_m = r.unclamped_up_m;
  return r;
}

namespace detail
{
// Millimetres with one decimal and an explicit sign ("+3.2", "-0.4", "+0.0").
inline std::string signedMm(double metres)
{
  double mm = std::round(metres * 10000.0) / 10.0;
  if (mm == 0.0) mm = 0.0;  // no "-0.0"
  std::ostringstream text;
  text.setf(std::ios::fixed);
  text.precision(1);
  text << std::showpos << mm;
  return text.str();
}
}  // namespace detail

// One report line; the dual UI parses /rosout for the exact prefix "side edge lift:". Empty when
// disabled or refused. `file_face_right`: the face is the FILE's right face (snapshot_relabel
// rotate_180), otherwise the FILE's left face.
inline std::string describe(const Result& r, bool file_face_right)
{
  if (!r.enabled || !r.refusal.empty()) return std::string();
  std::ostringstream text;
  text << "side edge lift: on, ";
  if (r.has_lift) {
    text << "snapshot lift " << detail::signedMm(r.lift_m) << " mm (file face "
         << (file_face_right ? "right" : "left") << ")";
  } else {
    text << "snapshot has no side_edge_lift_m (0 mm)";
  }
  text << ", operator up " << detail::signedMm(r.operator_up_m) << " mm, effective up "
       << detail::signedMm(r.effective_up_m) << " mm";
  return text.str();
}
}  // namespace side_edge_lift
