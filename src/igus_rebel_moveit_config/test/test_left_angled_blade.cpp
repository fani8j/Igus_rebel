// Tests for the pure angled-blade helpers (left_angled_blade.hpp).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#include "igus_rebel_moveit_config/left_angled_blade.hpp"

namespace
{
constexpr double kDeg = 3.14159265358979323846 / 180.0;
using namespace left_angled_blade;

struct Cand { double tilt, pitch, yaw, theta_p, dev, total, down; };

// Same construction as buildLeftParallelCandidates for pitch = yaw = 0 (normal up, along +X).
Cand make(double tilt)
{
  const Eigen::Vector3d normal(0, 0, 1), along(1, 0, 0);
  Eigen::Matrix3d ref;
  ref.col(0) = -normal;
  ref.col(1) = -along;
  ref.col(2) = ref.col(0).cross(ref.col(1));
  const Eigen::Matrix3d r = Eigen::AngleAxisd(tilt * kDeg, along).toRotationMatrix() * ref;
  Cand c;
  c.tilt = tilt; c.pitch = 0; c.yaw = 0;
  c.theta_p = std::acos(std::min(1.0, std::abs(r.col(0).dot(normal)))) / kDeg;
  c.dev = std::acos(std::clamp(r.col(1).dot(-along), -1.0, 1.0)) / kDeg;
  c.total = std::abs(tilt);
  c.down = downAngleDeg(r, normal);
  return c;
}

std::vector<double> order(double target)
{
  std::vector<Cand> v;
  for (int t = -25; t <= 25; t += 5) v.push_back(make(t));
  const auto rounded = [](double x) { return std::round(x * 1e6); };
  std::sort(v.begin(), v.end(), [&](const Cand& a, const Cand& b) {
      const auto key = [&](const Cand& c) {
        return std::make_tuple(rounded(primaryRank(c.theta_p, c.down, target)), rounded(c.dev),
                 rounded(c.total), c.tilt, c.pitch, c.yaw);
      };
      return key(a) < key(b);
    });
  std::vector<double> out;
  for (const auto& c : v) out.push_back(c.tilt);
  return out;
}
}  // namespace

TEST(LeftAngledBlade, DownAngleSignIsTiltBelowHorizontal)
{
  EXPECT_NEAR(make(0).down, 0.0, 1e-9);
  EXPECT_NEAR(make(-20).down, 20.0, 1e-9);   // tilt -alpha = tip down alpha
  EXPECT_NEAR(make(15).down, -15.0, 1e-9);
}

TEST(LeftAngledBlade, TargetZeroOrderEqualsThetaPKey)
{
  // today's key: theta_p, deviation, total, tilt ascending
  const std::vector<double> expected{0, -5, 5, -10, 10, -15, 15, -20, 20, -25, 25};
  EXPECT_EQ(order(0.0), expected);
  EXPECT_EQ(order(-1.0), expected);  // never active below 0
}

TEST(LeftAngledBlade, Target20RanksNearestToTwentyFirst)
{
  const auto o = order(20.0);
  ASSERT_EQ(o.size(), 11U);
  EXPECT_EQ(o[0], -20.0);
  EXPECT_EQ(o[1], -15.0);  // -15 and -25 are both 5 deg away; smaller total rotation first
  EXPECT_EQ(o[2], -25.0);
  EXPECT_NE(o[0], 0.0);
}

TEST(LeftAngledBlade, RefusalCases)
{
  EXPECT_TRUE(validateTarget(0.0, 0.0, 5.0, 5.0, 0.0, true).empty());  // off: no refusal
  EXPECT_TRUE(validateTarget(20.0, 25.0, 25.0, 25.0, 0.0, true).empty());
  const auto grid = validateTarget(20.0, 15.0, 25.0, 25.0, 0.0, true);
  EXPECT_NE(grid.find("left_parallel_max_tilt_deg"), std::string::npos);
  EXPECT_NE(grid.find("left_parallel_target_down_deg"), std::string::npos);
  const auto cap = validateTarget(20.0, 25.0, 15.0, 25.0, 0.0, true);
  EXPECT_NE(cap.find("left_varying_max_theta_p_deg"), std::string::npos);
  EXPECT_NE(cap.find("20.0"), std::string::npos);
  EXPECT_NE(cap.find("15.0"), std::string::npos);
  EXPECT_FALSE(validateTarget(20.0, 25.0, 25.0, 25.0, 10.0, true).empty());  // start cap 10
  EXPECT_TRUE(validateTarget(20.0, 25.0, 15.0, 15.0, 0.0, false).empty());   // fixed search: no caps
}

TEST(LeftAngledBlade, Stats)
{
  const auto s = stats({18.0, 20.0, 22.0, 30.0});
  EXPECT_EQ(s.min, 18.0);
  EXPECT_EQ(s.max, 30.0);
  EXPECT_DOUBLE_EQ(s.median, 21.0);
  EXPECT_EQ(stats({}).count, 0U);
}

// ---- rotated-carton lever parameter validation -------------------------------------------------
TEST(LeftAngledLevers, ThetaPAndPitchValidation)
{
  // Defaults (all 0) are always valid, with or without a target.
  EXPECT_TRUE(validateThetaPLever(0.0, 0.0, 0.0).empty());
  EXPECT_TRUE(validateThetaPLever(30.0, 0.0, 0.0).empty());
  EXPECT_TRUE(validateThetaPLever(30.0, 45.0, 30.0).empty());
  EXPECT_TRUE(validateThetaPLever(30.0, 30.0, 0.0).empty());   // lower bound = target
  EXPECT_TRUE(validateThetaPLever(30.0, 60.0, 45.0).empty());  // upper bounds
  EXPECT_FALSE(validateThetaPLever(30.0, 29.0, 0.0).empty());  // below the target
  EXPECT_FALSE(validateThetaPLever(30.0, 61.0, 0.0).empty());
  EXPECT_FALSE(validateThetaPLever(0.0, 45.0, 0.0).empty());   // needs the angled blade
  EXPECT_FALSE(validateThetaPLever(30.0, 45.0, -1.0).empty());
  EXPECT_FALSE(validateThetaPLever(30.0, 45.0, 46.0).empty());
  EXPECT_FALSE(validateThetaPLever(30.0, std::nan(""), 0.0).empty());
}

TEST(LeftAngledLevers, StartShallowerValidation)
{
  EXPECT_TRUE(validateStartShallower(0.0, 0.0, 0.0, false, false, true).empty());  // off: nothing needed
  EXPECT_TRUE(validateStartShallower(0.003, 30.0, 0.007, true, true, false).empty());
  EXPECT_TRUE(validateStartShallower(0.004, 30.0, 0.007, true, true, false).empty());
  EXPECT_FALSE(validateStartShallower(0.0041, 30.0, 0.007, true, true, false).empty());
  EXPECT_FALSE(validateStartShallower(-0.001, 30.0, 0.007, true, true, false).empty());
  EXPECT_FALSE(validateStartShallower(0.003, 30.0, 0.007, false, true, false).empty());
  EXPECT_FALSE(validateStartShallower(0.003, 30.0, 0.007, true, false, false).empty());
  EXPECT_FALSE(validateStartShallower(0.003, 0.0, 0.007, true, true, false).empty());
  EXPECT_FALSE(validateStartShallower(0.003, 30.0, 0.007, true, true, true).empty());   // patch
  EXPECT_FALSE(validateStartShallower(0.003, 30.0, 0.002, true, true, false).empty());  // outside the face
  EXPECT_FALSE(validateStartShallower(std::nan(""), 30.0, 0.007, true, true, false).empty());
}
