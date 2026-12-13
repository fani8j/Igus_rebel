// Tests for the pure blade-crossing maths (left_crossing_hold.hpp).
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "igus_rebel_moveit_config/left_angled_blade.hpp"
#include "igus_rebel_moveit_config/left_crossing_hold.hpp"
#include "igus_rebel_moveit_config/left_cut_direction.hpp"

namespace
{
namespace lch = left_crossing_hold;
constexpr double kDeg = lch::kPi / 180.0;

// Left cut frame as the executor builds it: along = back -> front, normal = up, across = normal x along = into the box.
struct Cut
{
  Eigen::Vector3d along{Eigen::Vector3d::UnitX()}, normal{Eigen::Vector3d::UnitZ()};
  Eigen::Vector3d across{Eigen::Vector3d::UnitY()};
  // R = Rot(n, yaw) * Rot(across, pitch) * Rot(along, tilt) * F0, as buildLeftParallelCandidates.
  Eigen::Matrix3d rotation(double tilt, double pitch, double yaw) const
  {
    left_cut_direction::Basis basis;
    basis.along = along;
    basis.across = across;
    basis.normal = normal;
    return (Eigen::AngleAxisd(yaw * kDeg, normal) * Eigen::AngleAxisd(pitch * kDeg, across) *
           Eigen::AngleAxisd(tilt * kDeg, along)).toRotationMatrix() *
           left_cut_direction::referenceFrame(basis, left_cut_direction::Convention::kStandard);
  }
};

lch::Face flatFace(const Cut & cut)
{
  lch::Face face;
  std::string error;
  EXPECT_TRUE(lch::makeFace(
      Eigen::Vector3d(0.30, 0.0, 0.070), Eigen::Vector3d(0.45, 0.0, 0.070), cut.across, cut.normal, face, error))
    << error;
  return face;
}

// Nominal TCP of the real cell (2026-11-30): cut_clearance -7.5 mm + operator up, 8.0 - 0.4 mm inside the face.
Eigen::Vector3d nominalTcp(double up_m, double s_m = 0.05, double inside_m = 0.0076)
{
  return Eigen::Vector3d(0.30 + s_m, inside_m, 0.070 - 0.0075 + up_m);
}
}  // namespace

TEST(LeftCrossingHold, FaceAndDepthConventions)
{
  const Cut cut;
  const auto face = flatFace(cut);
  EXPECT_NEAR((face.inward - Eigen::Vector3d::UnitY()).norm(), 0.0, 1e-12);
  EXPECT_NEAR(lch::depthBelowEdge(face, nominalTcp(0.0017)), 0.0058, 1e-12);
  EXPECT_NEAR(lch::insideFace(face, nominalTcp(0.0017)), 0.0076, 1e-12);
  EXPECT_LT(lch::depthBelowEdge(face, Eigen::Vector3d(0.3, 0.0, 0.071)), 0.0);  // above the edge
}

TEST(LeftCrossingHold, AxisElevationIsTheDownAngleAtZeroDeviation)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Matrix3d r = cut.rotation(-30.0, 0.0, 0.0);
  const auto c = lch::crossing(face, nominalTcp(0.0017), r.col(2));
  ASSERT_TRUE(c.valid);
  EXPECT_NEAR(left_angled_blade::downAngleDeg(r, cut.normal), 30.0, 1e-9);
  EXPECT_NEAR(c.elevation_deg, 30.0, 1e-9);
  EXPECT_NEAR((r.col(2) - lch::referenceAxis(face, 30.0)).norm(), 0.0, 1e-12);
  EXPECT_NEAR(c.depth_m, 0.0058 - 0.0076 * std::tan(30.0 * kDeg), 1e-12);
  EXPECT_NEAR(lch::insideFace(face, c.point), 0.0, 1e-15);                       // on the face plane
  EXPECT_LT(c.along_blade_m, 0.0);                                               // toward the handpiece
  EXPECT_NEAR(-c.along_blade_m, 0.0076 / std::cos(30.0 * kDeg), 1e-12);
}

TEST(LeftCrossingHold, TargetAngleWithoutDeviationNeedsNoLift)
{
  const Cut cut;
  const auto face = flatFace(cut);
  for (const double up : {0.0017, 0.0037}) {
    const auto lift = lch::solveLift(face, nominalTcp(up), cut.rotation(-30.0, 0.0, 0.0).col(2), 30.0, 0.005);
    EXPECT_EQ(lift.status, lch::Status::kOk);
    EXPECT_NEAR(lift.lift_m, 0.0, 1e-15);
    EXPECT_NEAR(lift.tcp_depth_after_m, 0.0075 - up, 1e-12);
  }
  // Even with a zero cap: the reference stroke itself is never refused.
  EXPECT_TRUE(lch::solveLift(face, nominalTcp(0.0017), cut.rotation(-30.0, 0.0, 0.0).col(2), 30.0, 0.0).ok());
}

// run24 of 2026-11-30 (box_h_cut_executor log): knots "tilt +0 pitch +30 yaw +20" (station 1) and
// "tilt -20 pitch +20 yaw +20" (station 10); evidence at the seam: down 8.2 / elevation 8.9 deg, crossing 4.84 mm.
TEST(LeftCrossingHold, Run24LikeOrientationLiftsThreeToFourMillimetres)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Quaterniond first(cut.rotation(0.0, 30.0, 20.0)), last(cut.rotation(-20.0, 20.0, 20.0));
  // pitch about `across` and yaw about the normal leave the knife axis horizontal: elevation 0.
  const auto start = lch::solveLift(face, nominalTcp(0.0017), first.toRotationMatrix().col(2), 30.0, 0.005);
  EXPECT_EQ(start.status, lch::Status::kOk);
  EXPECT_NEAR(start.elevation_deg, 0.0, 1e-9);
  EXPECT_NEAR(start.lift_m, 0.0076 * std::tan(30.0 * kDeg), 1e-12);   // +4.39 mm
  EXPECT_NEAR(start.tcp_depth_after_m, 0.0058 - start.lift_m, 1e-12);
  EXPECT_GT(start.tcp_depth_after_m, lch::kMinTcpBelowEdgeM);
  // At the seam (station 5 = 4/9 of the way between the two knots).
  const Eigen::Vector3d axis = first.slerp(4.0 / 9.0, last).toRotationMatrix().col(2);
  const auto seam = lch::solveLift(face, nominalTcp(0.0017), axis, 30.0, 0.005);
  EXPECT_EQ(seam.status, lch::Status::kOk);
  EXPECT_NEAR(seam.elevation_deg, 8.9, 0.6);
  EXPECT_GT(seam.lift_m, 0.003);
  EXPECT_LT(seam.lift_m, 0.004);
  // OFF crossing there matches the evidence (4.84 mm below the edge, TCP 6.1 mm).
  EXPECT_NEAR(lch::crossing(face, nominalTcp(0.0014), axis).depth_m, 0.00484, 0.0003);
}

TEST(LeftCrossingHold, LiftRestoresTheReferenceCrossingHeight)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Vector3d tcp = nominalTcp(0.0010);
  const double reference = lch::crossing(face, tcp, lch::referenceAxis(face, 30.0)).depth_m;
  for (const double tilt : {-30.0, -20.0, -10.0, 0.0}) {
    for (const double pitch : {-10.0, 0.0, 20.0}) {
      for (const double yaw : {-30.0, 0.0, 15.0}) {
        const Eigen::Vector3d axis = cut.rotation(tilt, pitch, yaw).col(2);
        const auto lift = lch::solveLift(face, tcp, axis, 30.0, 0.010, -1.0);
        ASSERT_TRUE(lift.ok()) << tilt << " " << pitch << " " << yaw;
        const auto after = lch::crossing(face, tcp + lift.lift_m * face.up, axis);
        EXPECT_NEAR(after.depth_m, reference, 1e-12);
        EXPECT_NEAR(after.inside_m, 0.0076, 1e-15);                               // depth into the face unchanged
        EXPECT_NEAR(lift.reference_depth_m, reference, 1e-15);
        // the closed form on a horizontal edge: d_in * (tan(target) - tan(elevation))
        EXPECT_NEAR(
          lift.lift_m, 0.0076 * (std::tan(30.0 * kDeg) - std::tan(lift.elevation_deg * kDeg)), 1e-12);
      }
    }
  }
}

TEST(LeftCrossingHold, SteeperSeenFromTheFaceMovesDown)
{
  const Cut cut;
  const auto face = flatFace(cut);
  // yaw at the target tilt: elevation = atan(tan 30 / cos 30) = 33.69 deg > target.
  const auto lift = lch::solveLift(face, nominalTcp(0.0037), cut.rotation(-30.0, 0.0, 30.0).col(2), 30.0, 0.005);
  EXPECT_EQ(lift.status, lch::Status::kOk);
  EXPECT_NEAR(lift.elevation_deg, std::atan(std::tan(30.0 * kDeg) / std::cos(30.0 * kDeg)) / kDeg, 1e-9);
  EXPECT_NEAR(lift.lift_m, -0.000679, 2e-6);
}

TEST(LeftCrossingHold, TiltedFrameAndSlopedEdgeStillHoldTheCrossing)
{
  // run24 snapshot geometry (base_link), plus an artificial slope of the edge out of the top plane.
  const Eigen::Vector3d back(0.53026758, -0.00309532, 0.06955577), front(0.37662286, 0.01527078, 0.06667136);
  const Eigen::Vector3d normal = Eigen::Vector3d(-0.016959, 0.015138, 0.999742).normalized();
  for (const double slope_m : {0.0, 0.004}) {
    Cut cut;
    cut.normal = normal;
    cut.along = (front - back - (front - back).dot(normal) * normal).normalized();
    cut.across = normal.cross(cut.along);
    lch::Face face;
    std::string error;
    ASSERT_TRUE(lch::makeFace(back, front + slope_m * normal, cut.across, normal, face, error)) << error;
    EXPECT_NEAR(face.inward.dot(normal), 0.0, 1e-12);
    EXPECT_NEAR(face.inward.dot(face.edge_dir), 0.0, 1e-12);
    const Eigen::Vector3d tcp = back + 0.5 * (front - back) + 0.0076 * face.inward - 0.0058 * normal;
    const Eigen::Vector3d axis = cut.rotation(-10.0, 25.0, 20.0).col(2);
    const auto lift = lch::solveLift(face, tcp, axis, 30.0, 0.010, -1.0);
    ASSERT_TRUE(lift.ok());
    const double reference = lch::crossing(face, tcp, lch::referenceAxis(face, 30.0)).depth_m;
    EXPECT_NEAR(lch::crossing(face, tcp + lift.lift_m * face.up, axis).depth_m, reference, 1e-12);
  }
}

TEST(LeftCrossingHold, CapIsRefusedNotClamped)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Vector3d flat_axis = cut.rotation(0.0, 30.0, 20.0).col(2);   // needs +4.39 mm
  const auto refused = lch::solveLift(face, nominalTcp(0.0017), flat_axis, 30.0, 0.004);
  EXPECT_EQ(refused.status, lch::Status::kAboveCap);
  EXPECT_NEAR(refused.lift_m, 0.0076 * std::tan(30.0 * kDeg), 1e-12);        // the required value, not 4 mm
  EXPECT_NE(lch::refusalText(refused, 0.004).find("above left_cut_crossing_max_lift_m 4.00 mm"), std::string::npos);
  // exactly at the cap is allowed
  EXPECT_TRUE(lch::solveLift(face, nominalTcp(0.0017), flat_axis, 30.0, refused.lift_m).ok());
  // a downward shift is capped by its magnitude too
  const auto down = lch::solveLift(
    face, nominalTcp(0.0017), cut.rotation(-30.0, 0.0, 30.0).col(2), 30.0, 0.0005);
  EXPECT_EQ(down.status, lch::Status::kAboveCap);
  EXPECT_LT(down.lift_m, 0.0);
}

TEST(LeftCrossingHold, TcpMustStayOneMillimetreBelowTheEdge)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Vector3d flat_axis = cut.rotation(0.0, 30.0, 20.0).col(2);
  // run21-like up 3.7 mm: the TCP is 3.8 mm below the edge, a 4.39 mm lift would put it above it.
  const auto lift = lch::solveLift(face, nominalTcp(0.0037), flat_axis, 30.0, 0.005);
  EXPECT_EQ(lift.status, lch::Status::kTcpTooShallow);
  EXPECT_NEAR(lift.tcp_depth_after_m, 0.0038 - 0.0076 * std::tan(30.0 * kDeg), 1e-12);
  // boundary: exactly 1 mm left is allowed, a micrometre less is not
  const double needed = 0.0076 * std::tan(30.0 * kDeg);
  const double up_limit = 0.0075 - needed - lch::kMinTcpBelowEdgeM;
  EXPECT_TRUE(lch::solveLift(face, nominalTcp(up_limit), flat_axis, 30.0, 0.005).ok());
  EXPECT_EQ(
    lch::solveLift(face, nominalTcp(up_limit + 1e-6), flat_axis, 30.0, 0.005).status, lch::Status::kTcpTooShallow);
  // the reference orientation on a TCP that is already too shallow is refused as well
  EXPECT_EQ(
    lch::solveLift(face, nominalTcp(0.0070), cut.rotation(-30.0, 0.0, 0.0).col(2), 30.0, 0.005).status,
    lch::Status::kTcpTooShallow);
}

TEST(LeftCrossingHold, UnusableGeometryAndInputsAreRefused)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Vector3d good = cut.rotation(-30.0, 0.0, 0.0).col(2);
  EXPECT_EQ(
    lch::solveLift(face, nominalTcp(0.0), -good, 30.0, 0.005).status, lch::Status::kAxisNotInward);
  EXPECT_EQ(
    lch::solveLift(face, nominalTcp(0.0), cut.along, 30.0, 0.005).status, lch::Status::kAxisNotInward);
  EXPECT_EQ(
    lch::solveLift(face, nominalTcp(0.0, 0.05, -0.001), good, 30.0, 0.005).status, lch::Status::kTcpOutsideFace);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(lch::solveLift(face, nominalTcp(0.0), good, nan, 0.005).status, lch::Status::kBadInput);
  EXPECT_EQ(lch::solveLift(face, nominalTcp(0.0), good, 30.0, -0.001).status, lch::Status::kBadInput);
  EXPECT_EQ(
    lch::solveLift(face, Eigen::Vector3d(nan, 0, 0), good, 30.0, 0.005).status, lch::Status::kBadInput);
  lch::Face degenerate;
  std::string error;
  EXPECT_FALSE(lch::makeFace(face.edge_point, face.edge_point, cut.across, cut.normal, degenerate, error));
  EXPECT_FALSE(lch::makeFace(
      face.edge_point, face.edge_point + cut.along, cut.along, cut.normal, degenerate, error));
  EXPECT_FALSE(error.empty());
}

TEST(LeftCrossingHold, RefusalCounts)
{
  const Cut cut;
  const auto face = flatFace(cut);
  const Eigen::Vector3d flat_axis = cut.rotation(0.0, 30.0, 20.0).col(2);
  lch::Refusals refusals;
  refusals.add(lch::solveLift(face, nominalTcp(0.0017), cut.rotation(-30.0, 0.0, 0.0).col(2), 30.0, 0.005));
  refusals.add(lch::solveLift(face, nominalTcp(0.0017), flat_axis, 30.0, 0.004));
  refusals.add(lch::solveLift(face, nominalTcp(0.0037), flat_axis, 30.0, 0.005));
  EXPECT_EQ(refusals.total(), 2U);
  EXPECT_EQ(refusals.above_cap, 1U);
  EXPECT_EQ(refusals.too_shallow, 1U);
  EXPECT_NE(refusals.describe(0.005).find("largest needed 4.39 mm"), std::string::npos);
}

TEST(LeftCrossingHold, StrokeSummaryAtSeamAndBand)
{
  const Cut cut;
  const auto face = flatFace(cut);
  std::vector<lch::Sample> samples;
  // elevation ramps 0 -> 30 deg over 0..100 mm: the crossing rises along the stroke.
  for (int i = 0; i <= 10; ++i) {
    lch::Sample sample;
    sample.s_m = 0.01 * i;
    sample.crossing = lch::crossing(
      face, nominalTcp(0.0017, sample.s_m), cut.rotation(-3.0 * i, 0.0, 0.0).col(2));
    samples.push_back(sample);
  }
  const auto depth = [](double degrees) { return 0.0058 - 0.0076 * std::tan(degrees * kDeg); };
  const auto summary = lch::summarize(samples, 0.055, 0.025, 0.075);
  ASSERT_TRUE(summary.seam_valid);
  ASSERT_TRUE(summary.band_valid);
  EXPECT_NEAR(summary.seam_depth_m, 0.5 * (depth(15.0) + depth(18.0)), 1e-12);
  EXPECT_NEAR(summary.band_max_m, 0.5 * (depth(6.0) + depth(9.0)), 1e-12);     // interpolated band entry
  EXPECT_NEAR(summary.band_min_m, 0.5 * (depth(21.0) + depth(24.0)), 1e-12);   // interpolated band exit
  EXPECT_NEAR(summary.stroke_max_m, depth(0.0), 1e-12);
  EXPECT_NEAR(summary.stroke_min_m, depth(30.0), 1e-12);
  EXPECT_NEAR(summary.min_tcp_depth_m, 0.0058, 1e-12);
  EXPECT_EQ(summary.invalid, 0U);
  EXPECT_NE(lch::describe(summary).find("crossing at the seam"), std::string::npos);
  // outside the stroke: no seam value, no crash
  const auto outside = lch::summarize(samples, 0.2, 0.15, 0.25);
  EXPECT_FALSE(outside.seam_valid);
  EXPECT_FALSE(outside.band_valid);
  EXPECT_NE(lch::describe(outside).find("n/a"), std::string::npos);
  EXPECT_FALSE(lch::summarize({}, 0.0, 0.0, 0.0).stroke_valid);
}
