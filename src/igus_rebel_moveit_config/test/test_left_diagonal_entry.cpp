#include <gtest/gtest.h>

#include <cmath>

#include "igus_rebel_moveit_config/left_diagonal_entry.hpp"

namespace
{
constexpr double kPi = 3.14159265358979323846;
// World: z up (surface normal), cut line along +x, inward = +y (horizontal). Tool X is the blade-plane normal.
// A blade whose plane contains the cut line and is tilted down by `a` about x: tool Y = +x (along the cut), tool Z =
// insertion direction = (0, cos a, -sin a), tool X = Y x Z.
Eigen::Matrix3d bladeRotation(double a_deg)
{
  const double a = a_deg * kPi / 180.0;
  const Eigen::Vector3d y(1, 0, 0), z(0, std::cos(a), -std::sin(a));
  const Eigen::Vector3d x = y.cross(z);
  Eigen::Matrix3d r;
  r.col(0) = x; r.col(1) = y; r.col(2) = z;
  return r;
}
const Eigen::Vector3d kCut(1, 0, 0), kInward(0, 1, 0), kUp(0, 0, 1);
}  // namespace

TEST(LeftDiagonalEntry, DirectionIsInPlanePerpendicularToTheCutAndDescendsAtTheBladeAngle)
{
  for (const double a : {10.0, 14.5, 25.0, 35.0, 45.0}) {
    left_diagonal_entry::Result r;
    std::string error;
    ASSERT_TRUE(left_diagonal_entry::compute(bladeRotation(a), kCut, kInward, kUp, -0.0075, {}, r, error)) << error;
    EXPECT_NEAR(r.plane_normal_component, 0.0, 1e-12) << a;            // exactly in the blade plane
    EXPECT_NEAR(r.dir.dot(kCut), 0.0, 1e-12);                          // perpendicular to the cut line
    EXPECT_NEAR(r.angle_deg, a, 1e-9);
    EXPECT_GT(r.dir.dot(kInward), 0.0);
    EXPECT_NEAR(r.dir.norm(), 1.0, 1e-12);
    EXPECT_NEAR(r.dir.dot(bladeRotation(a).col(2)), 1.0, 1e-12);       // = tool Z for this blade
  }
}

TEST(LeftDiagonalEntry, HoverIsTwentyMillimetresAboveTheTopPlane)
{
  left_diagonal_entry::Result r;
  std::string error;
  const Eigen::Vector3d station(0.5, 0.0, 0.0);                        // 7.5 mm below the top plane z = 0.0075
  const double station_height = -0.0075;
  ASSERT_TRUE(left_diagonal_entry::compute(bladeRotation(25.0), kCut, kInward, kUp, station_height, {}, r, error)) << error;
  const Eigen::Vector3d hover = station + r.offset;
  EXPECT_NEAR(hover.z() - 0.0075, 0.020, 1e-12);
  EXPECT_NEAR(r.hover_height_m, 0.020, 1e-12);
  EXPECT_NEAR(r.length_m, 0.0275 / std::sin(25.0 * kPi / 180.0), 1e-12);
  EXPECT_LT(hover.y(), station.y());                                   // outside (opposite to the inward direction)
  // the stroke from the hover to the station is a straight line along dir
  EXPECT_NEAR(((station - hover).normalized() - r.dir).norm(), 0.0, 1e-12);
}

TEST(LeftDiagonalEntry, RefusesSmallAnglesLongStrokesAndBadInput)
{
  left_diagonal_entry::Result r;
  std::string error;
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(9.0), kCut, kInward, kUp, -0.0075, {}, r, error));
  EXPECT_NE(error.find("minimum"), std::string::npos);
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(0.0), kCut, kInward, kUp, -0.0075, {}, r, error));
  // 10 deg: 27.5 mm / sin(10) = 158 mm: allowed under the 200 mm default, refused with a 150 mm limit
  EXPECT_TRUE(left_diagonal_entry::compute(bladeRotation(10.0), kCut, kInward, kUp, -0.0075, {}, r, error)) << error;
  left_diagonal_entry::Params tight;
  tight.max_length_m = 0.150;
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(10.0), kCut, kInward, kUp, -0.0075, tight, r, error));
  EXPECT_NE(error.find("long"), std::string::npos);
  // a blade tilted the other way (ascends inward) is refused, not flipped
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(-25.0), kCut, kInward, kUp, -0.0075, {}, r, error));
  // degenerate: cut line parallel to the blade-plane normal; non-finite
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(25.0), bladeRotation(25.0).col(0), kInward, kUp, -0.0075, {}, r, error));
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(25.0), kCut, kInward, kUp, NAN, {}, r, error));
  left_diagonal_entry::Params zero;
  zero.hover_height_m = 0.0;
  EXPECT_FALSE(left_diagonal_entry::compute(bladeRotation(25.0), kCut, kInward, kUp, -0.0075, zero, r, error));
}

TEST(LeftDiagonalEntry, TiltedBladeWithYawStaysInPlane)
{
  // blade yawed about the surface normal by 8 deg: the cut line is no longer exactly tool Y; still in plane, perpendicular to the cut
  const Eigen::Matrix3d r0 = Eigen::AngleAxisd(8.0 * kPi / 180.0, kUp).toRotationMatrix() * bladeRotation(25.0);
  left_diagonal_entry::Result r;
  std::string error;
  ASSERT_TRUE(left_diagonal_entry::compute(r0, kCut, kInward, kUp, -0.0075, {}, r, error)) << error;
  EXPECT_NEAR(r.plane_normal_component, 0.0, 1e-12);
  EXPECT_NEAR(r.dir.dot(kCut), 0.0, 1e-12);
  EXPECT_GT(r.angle_deg, 10.0);
}

TEST(LeftRaisedEntry, RaisedLateralHoverGeometry)
{
  // lateral standoff 16.5 mm outward (-y), station 7.5 mm below the top plane and 8.0 mm inside the face
  const Eigen::Vector3d lateral(0.0, -0.0165, 0.0);
  left_diagonal_entry::RaisedResult r;
  std::string error;
  ASSERT_TRUE(left_diagonal_entry::computeRaised(lateral, kUp, 0.020, -0.0075, 0.008, r, error)) << error;
  EXPECT_NEAR(r.offset.x(), 0.0, 1e-15);
  EXPECT_NEAR(r.offset.y(), -0.0165, 1e-15);                      // horizontal position = today's hover
  EXPECT_NEAR(r.offset.z(), 0.020, 1e-15);                        // raised by exactly 20 mm
  EXPECT_NEAR(r.length_m, std::sqrt(0.0165 * 0.0165 + 0.02 * 0.02), 1e-12);
  EXPECT_NEAR(r.angle_deg, std::atan2(0.020, 0.0165) * 180.0 / kPi, 1e-9);
  EXPECT_NEAR(r.hover_height_m, 0.0125, 1e-12);                   // 12.5 mm above the top edge plane
  EXPECT_NEAR(r.hover_in_front_m, 0.0085, 1e-12);                 // 8.5 mm in front of the face (as today's hover)
  EXPECT_NEAR(r.face_crossing_height_m, 0.0125 - 0.020 * 0.0085 / 0.0165, 1e-12);
  EXPECT_FALSE(left_diagonal_entry::computeRaised(lateral, kUp, 0.0, -0.0075, 0.008, r, error));
  EXPECT_FALSE(left_diagonal_entry::computeRaised(Eigen::Vector3d(0, 0, 0.01), kUp, 0.02, -0.0075, 0.008, r, error));
}
