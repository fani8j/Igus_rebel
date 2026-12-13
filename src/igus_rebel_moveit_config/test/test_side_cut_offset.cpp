// Tests for the pure side-cut offset maths (side_cut_offset.hpp).
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "igus_rebel_moveit_config/side_cut_offset.hpp"

namespace
{
using side_cut_offset::Offsets;

// A synthetic horizontal side cut along world +Y at x = 0.5, inward = -X (carton behind the face
// is at smaller x), surface normal +Z. Mirrors the station construction of the search.
std::vector<Eigen::Vector3d> stations(const Offsets& o, std::size_t intervals = 20)
{
  const Eigen::Vector3d start(0.5, 0.0, 0.1), end(0.5, 0.3, 0.1);
  const Eigen::Vector3d inward(-1, 0, 0), normal(0, 0, 1);
  std::vector<Eigen::Vector3d> out;
  for (std::size_t k = 0; k <= intervals; ++k) {
    const double f = static_cast<double>(k) / static_cast<double>(intervals);
    out.push_back(start + (end - start) * f);
    if (!o.isZero()) out.back() += side_cut_offset::shift(o, inward, normal, f);
  }
  return out;
}
}  // namespace

TEST(SideCutOffset, ZeroOffsetsGiveIdenticalStations)
{
  const auto base = stations(Offsets{});
  const auto zero = stations(Offsets{0.0, 0.0, 0.0});
  ASSERT_EQ(base.size(), zero.size());
  for (std::size_t i = 0; i < base.size(); ++i) EXPECT_EQ(base[i], zero[i]);
  EXPECT_EQ(
    side_cut_offset::shift(Offsets{}, Eigen::Vector3d(-1, 0, 0), Eigen::Vector3d(0, 0, 1), 0.7),
    Eigen::Vector3d::Zero());
  EXPECT_TRUE(side_cut_offset::describe(Offsets{}).empty());
}

TEST(SideCutOffset, TowardAndUpMoveEveryStationByExactlyThatVector)
{
  const auto base = stations(Offsets{});
  const auto moved = stations(Offsets{0.003, 0.004, 0.0});
  for (std::size_t i = 0; i < base.size(); ++i) {
    const Eigen::Vector3d d = moved[i] - base[i];
    EXPECT_NEAR(d.x(), -0.003, 1e-12);  // inward = -X
    EXPECT_NEAR(d.y(), 0.0, 1e-12);
    EXPECT_NEAR(d.z(), 0.004, 1e-12);
  }
}

TEST(SideCutOffset, EndOutMovesLastStationFullAndFirstNot)
{
  const auto base = stations(Offsets{});
  const auto moved = stations(Offsets{0.0, 0.0, 0.005});
  EXPECT_NEAR((moved.front() - base.front()).norm(), 0.0, 1e-15);
  const Eigen::Vector3d last = moved.back() - base.back();
  EXPECT_NEAR(last.x(), 0.005, 1e-12);  // OUTWARD = +X
  EXPECT_NEAR(last.y(), 0.0, 1e-12);
  EXPECT_NEAR(last.z(), 0.0, 1e-12);
  // Linear in the arc fraction.
  const std::size_t mid = base.size() / 2;
  EXPECT_NEAR((moved[mid] - base[mid]).x(), 0.0025, 1e-12);
}

TEST(SideCutOffset, CombinedOffsetsAdd)
{
  const auto base = stations(Offsets{});
  const auto moved = stations(Offsets{0.003, 0.004, 0.005});
  const Eigen::Vector3d first = moved.front() - base.front();
  const Eigen::Vector3d last = moved.back() - base.back();
  EXPECT_NEAR(first.x(), -0.003, 1e-12);
  EXPECT_NEAR(last.x(), -0.003 + 0.005, 1e-12);
  EXPECT_NEAR(last.z(), 0.004, 1e-12);
}

TEST(SideCutOffset, RangeValidation)
{
  EXPECT_TRUE(side_cut_offset::validate(Offsets{}).empty());
  EXPECT_TRUE(side_cut_offset::validate(Offsets{0.015, 0.010, 0.010}).empty());
  EXPECT_TRUE(side_cut_offset::validate(Offsets{-0.010, -0.008, -0.010}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0151, 0.0, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{-0.0101, 0.0, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, 0.0101, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, -0.0081, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, 0.0, 0.0101}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, 0.0, -0.0101}).empty());
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(side_cut_offset::validate(Offsets{nan, 0.0, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, inf, 0.0}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0.0, 0.0, -inf}).empty());
}

TEST(SideCutOffset, CombinedDepthCap)
{
  using side_cut_offset::validateDepth;
  // inward 8 mm + extra 0 + toward 4 = 12 mm: exactly the default cap
  EXPECT_TRUE(validateDepth(Offsets{0.004, 0.0, 0.0}, 0.008, 0.0, 0.012).empty());
  const std::string msg = validateDepth(Offsets{0.0041, 0.0, 0.0}, 0.008, 0.0, 0.012);
  EXPECT_FALSE(msg.empty());
  EXPECT_NE(msg.find("exceeds side_cut_max_total_inward_m"), std::string::npos);
  // the start-extra counts
  EXPECT_FALSE(validateDepth(Offsets{0.003, 0.0, 0.0}, 0.007, 0.003, 0.012).empty());
  // a negative toward never counts, and nothing is checked without a positive toward (existing configs unchanged)
  EXPECT_TRUE(validateDepth(Offsets{-0.005, 0.0, 0.0}, 0.008, 0.005, 0.012).empty());
  EXPECT_TRUE(validateDepth(Offsets{}, 0.008, 0.005, 0.012).empty());
  // the cap itself is bounded by the hard limit 20 mm
  EXPECT_TRUE(validateDepth(Offsets{0.015, 0.0, 0.0}, 0.005, 0.0, 0.020).empty());
  EXPECT_FALSE(validateDepth(Offsets{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0201).empty());
  EXPECT_FALSE(validateDepth(Offsets{0.0, 0.0, 0.0}, 0.0, 0.0, -0.001).empty());
  EXPECT_FALSE(validateDepth(Offsets{0.0, 0.0, 0.0}, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN()).empty());
  EXPECT_FALSE(validateDepth(Offsets{0.015, 0.0, 0.0}, 0.008, 0.0, 0.020).empty());   // 23 mm even at the hard bound
}

TEST(SideCutOffset, BackUpTaperAndRelabel)
{
  using side_cut_offset::backUpHeight;
  Offsets o{0.0, 0.0, 0.0, 0.004};
  EXPECT_FALSE(o.isZero());
  EXPECT_TRUE(side_cut_offset::validate(o).empty());
  // Face along +Y, length 0.4: original back at y=0, original front at y=0.4.
  const Eigen::Vector3d back(0.5, 0.0, 0.1), front(0.5, 0.4, 0.1);
  const auto at = [&](double y) { return Eigen::Vector3d(0.5, y, 0.1); };
  EXPECT_DOUBLE_EQ(backUpHeight(o, back, front, at(0.0)), 0.004);
  EXPECT_DOUBLE_EQ(backUpHeight(o, back, front, at(-0.02)), 0.004);  // before the corner clamps
  EXPECT_NEAR(backUpHeight(o, back, front, at(0.1)), 0.002, 1e-12);  // 1/4 face: half
  EXPECT_NEAR(backUpHeight(o, back, front, at(0.2)), 0.0, 1e-12);    // middle
  EXPECT_DOUBLE_EQ(backUpHeight(o, back, front, at(0.3)), 0.0);
  EXPECT_DOUBLE_EQ(backUpHeight(o, back, front, at(0.45)), 0.0);
  EXPECT_EQ(backUpHeight(Offsets{}, back, front, at(0.0)), 0.0);
  // rotate_180: the executor's labelled back_left is the original FRONT, so the caller swaps the
  // corners; the same physical station gets the same height as with relabel none.
  const Eigen::Vector3d labelled_back = front, labelled_front = back;
  for (double y : {-0.02, 0.0, 0.1, 0.2, 0.3, 0.4}) {
    EXPECT_DOUBLE_EQ(
      backUpHeight(o, labelled_front, labelled_back, at(y)), backUpHeight(o, back, front, at(y)));
  }
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0, 0, 0, 0.0101}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0, 0, 0, -0.0101}).empty());
  EXPECT_FALSE(side_cut_offset::validate(Offsets{0, 0, 0, std::nan("")}).empty());
  EXPECT_TRUE(side_cut_offset::validate(Offsets{0, 0, 0, 0.010}).empty());
  EXPECT_NE(side_cut_offset::describe(o).find("back up 4.00"), std::string::npos);
}
