// Tests for the pure side edge lift helpers (side_edge_lift.hpp).
#include <gtest/gtest.h>

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <cmath>
#include <limits>
#include <sstream>
#include <string>

#include "igus_rebel_moveit_config/side_edge_lift.hpp"

namespace
{
using namespace side_edge_lift;

boost::property_tree::ptree json(const std::string& text)
{
  std::istringstream input(text);
  boost::property_tree::ptree tree;
  boost::property_tree::read_json(input, tree);
  return tree;
}

TEST(SideEdgeLift, DisabledIsExactPassthroughAndSilent)
{
  for (const double up : {0.0, 0.001, -0.008, 0.010, 0.0123456789}) {
    const Result r = edgeLiftUp(up, false, true, 0.0032);
    EXPECT_EQ(r.effective_up_m, up);  // bit-identical, not just near
    EXPECT_TRUE(r.refusal.empty());
    EXPECT_FALSE(r.clamped);
    EXPECT_EQ(describe(r, false), "");
  }
  // A bogus lift is irrelevant while disabled.
  EXPECT_TRUE(edgeLiftUp(0.001, false, true, 0.5).refusal.empty());
}

TEST(SideEdgeLift, EnabledWithoutFieldKeepsOperatorUp)
{
  const Result r = edgeLiftUp(0.001, true, false, 123.0);
  EXPECT_EQ(r.effective_up_m, 0.001);
  EXPECT_EQ(r.lift_m, 0.0);
  EXPECT_FALSE(r.has_lift);
  EXPECT_TRUE(r.refusal.empty());
  EXPECT_EQ(
    describe(r, false),
    "side edge lift: on, snapshot has no side_edge_lift_m (0 mm), operator up +1.0 mm, effective up +1.0 mm");
}

TEST(SideEdgeLift, NormalSum)
{
  const Result r = edgeLiftUp(0.001, true, true, 0.0032);
  EXPECT_NEAR(r.effective_up_m, 0.0042, 1e-12);
  EXPECT_FALSE(r.clamped);
  EXPECT_EQ(
    describe(r, true),
    "side edge lift: on, snapshot lift +3.2 mm (file face right), operator up +1.0 mm, effective up +4.2 mm");
  EXPECT_NE(describe(r, false).find("(file face left)"), std::string::npos);
}

TEST(SideEdgeLift, SumOutsideUpRangeRefused)
{
  const Result high = edgeLiftUp(0.009, true, true, 0.0032);
  EXPECT_FALSE(high.refusal.empty());
  EXPECT_NE(high.refusal.find("= 12.2 mm is outside [-8.0, +10.0] mm"), std::string::npos) << high.refusal;
  EXPECT_TRUE(describe(high, false).empty());
  const Result low = edgeLiftUp(-0.007, true, true, -0.003);
  EXPECT_FALSE(low.refusal.empty());
  const Result edge = edgeLiftUp(0.006, true, true, 0.004);  // exactly +10.0 mm: allowed
  EXPECT_TRUE(edge.refusal.empty()) << edge.refusal;
  EXPECT_NEAR(edge.effective_up_m, 0.010, 1e-12);
  EXPECT_FALSE(edge.clamped);
}

TEST(SideEdgeLift, RefusalBounds)
{
  EXPECT_TRUE(edgeLiftUp(0.0, true, true, kLiftMax).refusal.empty());
  EXPECT_TRUE(edgeLiftUp(0.0, true, true, kLiftMin).refusal.empty());
  EXPECT_FALSE(edgeLiftUp(0.0, true, true, 0.012).refusal.empty());
  EXPECT_FALSE(edgeLiftUp(0.0, true, true, 0.0081).refusal.empty());
  EXPECT_FALSE(edgeLiftUp(0.0, true, true, -0.0031).refusal.empty());
  EXPECT_FALSE(edgeLiftUp(0.0, true, true, std::numeric_limits<double>::quiet_NaN()).refusal.empty());
  EXPECT_FALSE(edgeLiftUp(0.0, true, true, std::numeric_limits<double>::infinity()).refusal.empty());
  const Result r = edgeLiftUp(0.0, true, true, 0.012);
  EXPECT_NE(r.refusal.find("12.0 mm"), std::string::npos);
  EXPECT_NE(r.refusal.find("re-detect"), std::string::npos);
  EXPECT_NE(r.refusal.find("left_cut_side_edge_lift_enabled false"), std::string::npos);
  EXPECT_EQ(describe(r, false), "");
}

TEST(SideEdgeLift, DescribeSignsAndPrefix)
{
  const std::string text = describe(edgeLiftUp(-0.0004, true, true, -0.0021), false);
  EXPECT_EQ(text.rfind("side edge lift:", 0), 0U);
  EXPECT_EQ(
    text,
    "side edge lift: on, snapshot lift -2.1 mm (file face left), operator up -0.4 mm, effective up -2.5 mm");
  EXPECT_NE(describe(edgeLiftUp(0.0, true, true, 0.0), false).find("operator up +0.0 mm, effective up +0.0 mm"),
    std::string::npos);
}

TEST(SideEdgeLiftParse, AbsentAndValid)
{
  const FileField absent = parseFileField(json(R"({"a": 1})"));
  EXPECT_FALSE(absent.present);
  EXPECT_TRUE(absent.note.empty());
  const FileField ok = parseFileField(json(R"({"side_edge_lift_m": {"left": 0.0032, "right": 0.0021}})"));
  ASSERT_TRUE(ok.present);
  EXPECT_DOUBLE_EQ(ok.left_m, 0.0032);
  EXPECT_DOUBLE_EQ(ok.right_m, 0.0021);
  EXPECT_TRUE(ok.note.empty());
}

TEST(SideEdgeLiftParse, MalformedIsAbsentWithNote)
{
  for (const char* text : {
      R"({"side_edge_lift_m": 0.003})", R"({"side_edge_lift_m": "x"})", R"({"side_edge_lift_m": [1, 2]})",
      R"({"side_edge_lift_m": {}})", R"({"side_edge_lift_m": {"left": 0.003}})",
      R"({"side_edge_lift_m": {"right": 0.003}})", R"({"side_edge_lift_m": {"left": "a", "right": 0.001}})",
      R"({"side_edge_lift_m": {"left": "nan", "right": 0.001}})",
      R"({"side_edge_lift_m": {"left": 0.001, "right": {"x": 1}}})",
      R"({"side_edge_lift_m": {"left": null, "right": 0.001}})"}) {
    const FileField f = parseFileField(json(text));
    EXPECT_FALSE(f.present) << text;
    EXPECT_FALSE(f.note.empty()) << text;
  }
}
}  // namespace
