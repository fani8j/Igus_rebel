// Tests for the pure helpers of middle_debug_stop_at_cut_start (middle_cut_start_stop.hpp).
#include <gtest/gtest.h>

#include <limits>
#include <string>
#include <vector>

#include "igus_rebel_moveit_config/middle_cut_start_stop.hpp"

namespace
{
using namespace middle_cut_start_stop;
}

TEST(MiddleCutStartStopConflict, FlagOffNeverConflicts)
{
  EXPECT_TRUE(conflict(false, true, true, "left_only").empty());
  EXPECT_TRUE(conflict(false, false, false, "t_cut").empty());
}

TEST(MiddleCutStartStopConflict, OnlyMiddleOnlyIsAllowed)
{
  EXPECT_TRUE(conflict(true, false, false, "middle_only").empty());
  for (const char * pattern : {"left_only", "right_only", "t_cut", "t_cut_handoff", "h", "combined", "middle_entry_debug",
                               "middle_debug_short"})
  {
    const auto text = conflict(true, false, false, pattern);
    EXPECT_NE(text.find("only valid with cut_pattern middle_only"), std::string::npos) << pattern;
    EXPECT_NE(text.find(pattern), std::string::npos) << pattern;
  }
}

TEST(MiddleCutStartStopConflict, MutuallyExclusiveWithBothLeftStops)
{
  EXPECT_NE(conflict(true, true, false, "middle_only").find("mutually exclusive"), std::string::npos);
  EXPECT_NE(conflict(true, false, true, "middle_only").find("mutually exclusive"), std::string::npos);
  EXPECT_NE(conflict(true, true, true, "left_only").find("mutually exclusive"), std::string::npos);
}

TEST(MiddleCutStartStopJoints, EqualWithinToleranceIsOk)
{
  const std::vector<double> a{0.1, -0.5, 1.0, 0.0, 0.3, 2.0};
  std::vector<double> b = a;
  b[3] += 1.5e-3;
  EXPECT_TRUE(compareEndJoints(a, b, 2e-3).ok);
}

TEST(MiddleCutStartStopJoints, OneJointOffFailsAndNamesIt)
{
  const std::vector<double> a{0.1, -0.5, 1.0, 0.0, 0.3, 2.0};
  std::vector<double> b = a;
  b[4] += 0.01;
  const auto check = compareEndJoints(a, b, 2e-3);
  EXPECT_FALSE(check.ok);
  EXPECT_FALSE(check.size_mismatch);
  EXPECT_EQ(check.index, 4U);
  EXPECT_DOUBLE_EQ(check.truncated, a[4]);
  EXPECT_DOUBLE_EQ(check.full, b[4]);
}

TEST(MiddleCutStartStopJoints, EmptyOrMismatchedSizeFailsClosed)
{
  const std::vector<double> a{0.1, 0.2};
  EXPECT_TRUE(compareEndJoints(a, {}, 2e-3).size_mismatch);
  EXPECT_TRUE(compareEndJoints({}, a, 2e-3).size_mismatch);
  EXPECT_TRUE(compareEndJoints({}, {}, 2e-3).size_mismatch);
  EXPECT_TRUE(compareEndJoints(a, {0.1}, 2e-3).size_mismatch);
}

TEST(MiddleCutStartStopJoints, NanFailsClosed)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto check = compareEndJoints({0.1, nan}, {0.1, 0.2}, 2e-3);
  EXPECT_FALSE(check.ok);
  EXPECT_EQ(check.index, 1U);
}

TEST(MiddleCutStartStopReport, DepthAlongAndLateral)
{
  // Top plane z = 0.30 (normal +z), seam along +x from x=0.10 to x=0.50 at y=0.
  const Eigen::Vector3d start(0.10, 0.0, 0.30), end(0.50, 0.0, 0.30), normal(0.0, 0.0, 1.0);
  const Eigen::Vector3d tip(0.1255, 0.002, 0.30 - 0.0062);
  const auto report = stopReport(tip, start, end, normal);
  ASSERT_TRUE(report.valid);
  EXPECT_NEAR(report.depth_below_plane_m, 0.0062, 1e-9);
  EXPECT_NEAR(report.along_m, 0.0255, 1e-9);
  EXPECT_NEAR(report.lateral_m, 0.002, 1e-9);
  EXPECT_NEAR(report.seam_length_m, 0.40, 1e-9);
}

TEST(MiddleCutStartStopReport, TipAboveThePlaneIsNegativeDepth)
{
  const auto report = stopReport({0.1, 0, 0.31}, {0.1, 0, 0.30}, {0.5, 0, 0.30}, {0, 0, 2.0});
  ASSERT_TRUE(report.valid);
  EXPECT_NEAR(report.depth_below_plane_m, -0.01, 1e-9);
}

TEST(MiddleCutStartStopReport, TiltedPlaneUsesTheNormal)
{
  // Plane tilted 10 deg about y: normal (sin, 0, cos); seam runs in the plane.
  const double a = 10.0 * M_PI / 180.0;
  const Eigen::Vector3d normal(std::sin(a), 0.0, std::cos(a));
  const Eigen::Vector3d dir(std::cos(a), 0.0, -std::sin(a));
  const Eigen::Vector3d start(0.2, 0.1, 0.3), end = start + 0.4 * dir;
  const Eigen::Vector3d tip = start + 0.05 * dir - 0.004 * normal;
  const auto report = stopReport(tip, start, end, normal);
  ASSERT_TRUE(report.valid);
  EXPECT_NEAR(report.depth_below_plane_m, 0.004, 1e-9);
  EXPECT_NEAR(report.along_m, 0.05, 1e-9);
  EXPECT_NEAR(report.lateral_m, 0.0, 1e-9);
}

TEST(MiddleCutStartStopReport, DegenerateInputIsInvalid)
{
  EXPECT_FALSE(stopReport({0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 1}).valid);
  EXPECT_FALSE(stopReport({0, 0, 0}, {0, 0, 0}, {1, 0, 0}, {0, 0, 0}).valid);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(stopReport({nan, 0, 0}, {0, 0, 0}, {1, 0, 0}, {0, 0, 1}).valid);
  EXPECT_FALSE(stopReport({0, 0, 0}, {0, 0, 0}, {0, 0, 1}, {0, 0, 1}).valid);   // seam along the normal
}

TEST(MiddleCutStartStopReport, TextNamesAllThreeNumbers)
{
  const auto report = stopReport({0.1255, 0, 0.2938}, {0.1, 0, 0.3}, {0.5, 0, 0.3}, {0, 0, 1});
  const auto text = reportText(report, 0.85);
  EXPECT_NE(text.find("6.2 mm"), std::string::npos) << text;
  EXPECT_NE(text.find("25.5 mm from seam_start"), std::string::npos) << text;
  EXPECT_NE(text.find("85.0 %"), std::string::npos) << text;
  EXPECT_NE(reportText(StopReport{}, 1.0).find("unavailable"), std::string::npos);
}
