// Pure (Eigen only) collision-model counterpart of the operator side-cut offset
// left_cut_offset_toward_m (side_cut_offset.hpp): the detected_carton box is shrunk by `toward_m`
// on the face the executor's left cut runs on, so the phantom slab between the (real, deeper)
// face and the detected face does not collide with the tool. Only that face moves; the opposite
// face, top and the other faces stay. toward <= 0 (or non-finite) returns the box unchanged.
#pragma once

#include <Eigen/Core>

#include <cmath>
#include <cstdio>
#include <string>

namespace carton_face_shrink
{
struct Box
{
  Eigen::Vector3d center{Eigen::Vector3d::Zero()};
  Eigen::Vector3d axis_x{Eigen::Vector3d::UnitX()};  // unit; dims[0] is the extent along it
  Eigen::Vector3d axis_y{Eigen::Vector3d::UnitY()};  // unit; dims[1]
  Eigen::Vector3d dims{Eigen::Vector3d::Zero()};     // x, y, z extents
};

// The face that moved: local box axis (0 = x, 1 = y) and the side of the centre (+1/-1).
struct Face
{
  int axis{-1};
  double sign{0.0};
  bool valid() const { return axis == 0 || axis == 1; }
};

// Face selected by `face_outward` (direction from the centre out through the face; only its
// component along axis_x / axis_y is used, the dominant one wins). Invalid if it has none.
inline Face selectFace(const Box & box, const Eigen::Vector3d & face_outward)
{
  const double px = face_outward.dot(box.axis_x), py = face_outward.dot(box.axis_y);
  if (!std::isfinite(px) || !std::isfinite(py) || (px == 0.0 && py == 0.0)) return Face{};
  const bool use_x = std::abs(px) >= std::abs(py);
  return Face{use_x ? 0 : 1, (use_x ? px : py) > 0.0 ? 1.0 : -1.0};
}

// Moves `face` inward by `toward_m`: that extent shrinks by toward_m and the centre shifts by
// toward_m / 2 away from the face. Never shrinks below `min_dim_m`.
inline Box shrinkFaceAt(const Box & box, const Face & face, double toward_m, double min_dim_m = 0.02)
{
  if (!std::isfinite(toward_m) || !(toward_m > 0.0) || !face.valid()) return box;
  if (box.dims[face.axis] - toward_m < min_dim_m) return box;
  Box out = box;
  out.dims[face.axis] -= toward_m;
  out.center -= (face.axis == 0 ? box.axis_x : box.axis_y) * (face.sign * toward_m / 2.0);
  return out;
}

inline Box shrinkFace(
  const Box & box, const Eigen::Vector3d & face_outward, double toward_m, double min_dim_m = 0.02)
{
  return shrinkFaceAt(box, selectFace(box, face_outward), toward_m, min_dim_m);
}

// Text the executor puts in CollisionObject.type.key of a shrunk carton so that the dual
// coordinator can undo the shrink (dual_cut_coordinator parses exactly this format).
inline std::string tag(const Face & face, double toward_m)
{
  char text[96];
  std::snprintf(
    text, sizeof(text), "carton_shrink/v1 axis=%d sign=%d toward_m=%.9f", face.axis,
    face.sign > 0.0 ? 1 : -1, toward_m);
  return text;
}
}  // namespace carton_face_shrink
