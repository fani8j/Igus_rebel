// Tests for the pure top-cut across offset (top_cut_offset.hpp).
#include <gtest/gtest.h>

#include <limits>

#include "igus_rebel_moveit_config/top_cut_offset.hpp"

namespace
{
using V = Eigen::Vector3d;
// Detector frame: carton x 0..0.4 (left..right), y 0 = back, 0.3 = front, top z = 0.2, normal +Z.
// Seam runs along x at y = 0.15.
struct Geo
{
  V bl{0, 0, 0.2}, br{0.4, 0, 0.2}, fl{0, 0.3, 0.2}, fr{0.4, 0.3, 0.2};
  V ss{0.0, 0.15, 0.2}, se{0.4, 0.15, 0.2}, n{0, 0, 1};
};
// rotate 180 deg about the vertical axis through the carton centre.
V rot(const V& p) { return V(0.4 - p.x(), 0.3 - p.y(), p.z()); }
}  // namespace

TEST(TopCutOffset, ZeroIsExactlyZero)
{
  Geo g;
  const V front = top_cut_offset::originalFrontDirection(g.bl, g.br, g.fl, g.fr, false);
  EXPECT_EQ(top_cut_offset::shift(0.0, g.ss, g.se, g.n, front), V::Zero());
}

TEST(TopCutOffset, RelabelNoneMovesTowardFrontWithExactMagnitude)
{
  Geo g;
  const V front = top_cut_offset::originalFrontDirection(g.bl, g.br, g.fl, g.fr, false);
  const V d = top_cut_offset::shift(0.003, g.ss, g.se, g.n, front);
  EXPECT_NEAR(d.norm(), 0.003, 1e-12);
  EXPECT_NEAR(d.y(), 0.003, 1e-12);
  EXPECT_NEAR(top_cut_offset::shift(-0.003, g.ss, g.se, g.n, front).y(), -0.003, 1e-12);
  // Reversed seam order must not change the physical direction.
  EXPECT_NEAR(top_cut_offset::shift(0.003, g.se, g.ss, g.n, front).y(), 0.003, 1e-12);
}

TEST(TopCutOffset, Rotate180StillMovesTowardOriginalFront)
{
  Geo g;
  // Relabelled snapshot: every point rotated, front<->back and left<->right labels swapped, and
  // seam start/end swapped.
  const V bl = rot(g.fr), br = rot(g.fl), fl = rot(g.br), fr = rot(g.bl);
  const V ss = rot(g.se), se = rot(g.ss);
  const V front = top_cut_offset::originalFrontDirection(bl, br, fl, fr, true);
  const V d = top_cut_offset::shift(0.003, ss, se, g.n, front);
  EXPECT_NEAR(d.norm(), 0.003, 1e-12);
  // Original front is +y in the detector frame; after the rotation that is -y.
  EXPECT_NEAR(d.y(), -0.003, 1e-12);
  // Back in the detector frame the physical shift is +y (toward the original front).
  EXPECT_NEAR((rot(ss + d) - rot(ss)).y(), 0.003, 1e-12);
}

// The executor's rotate_180 relabel swaps LABELS only (snapshot_frame::relabelRotate180; Fable review 2026-11-16);
// the coordinates are changed only by the separate fixed_transform. Labels swapped, points fixed: the shift must still
// point to the ORIGINAL front (+y here).
TEST(TopCutOffset, Rotate180LabelSwapOnlyMovesTowardOriginalFront)
{
  Geo g;
  const V bl = g.fr, br = g.fl, fl = g.br, fr = g.bl;
  const V ss = g.se, se = g.ss;
  const V front = top_cut_offset::originalFrontDirection(bl, br, fl, fr, true);
  const V d = top_cut_offset::shift(0.003, ss, se, g.n, front);
  EXPECT_NEAR(d.norm(), 0.003, 1e-12);
  EXPECT_NEAR(d.y(), 0.003, 1e-12);
  EXPECT_NEAR(top_cut_offset::shift(-0.003, ss, se, g.n, front).y(), -0.003, 1e-12);
}

TEST(TopCutOffset, RangeRefusal)
{
  EXPECT_TRUE(top_cut_offset::validate(0.0).empty());
  EXPECT_TRUE(top_cut_offset::validate(0.010).empty());
  EXPECT_TRUE(top_cut_offset::validate(-0.010).empty());
  EXPECT_FALSE(top_cut_offset::validate(0.0101).empty());
  EXPECT_FALSE(top_cut_offset::validate(-0.0101).empty());
  EXPECT_FALSE(top_cut_offset::validate(std::numeric_limits<double>::quiet_NaN()).empty());
  EXPECT_FALSE(top_cut_offset::validate(std::numeric_limits<double>::infinity()).empty());
}
