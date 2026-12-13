#include <gtest/gtest.h>

#include <cmath>

#include "igus_rebel_moveit_config/carton_face_shrink.hpp"

namespace
{
using carton_face_shrink::Box;
using carton_face_shrink::shrinkFace;

Box box()
{
  Box b;
  b.center = Eigen::Vector3d(1.0, 2.0, 0.5);
  b.dims = Eigen::Vector3d(0.40, 0.30, 0.20);
  return b;
}
}  // namespace

TEST(CartonFaceShrink, ZeroAndNegativeUnchanged)
{
  for (double t : {0.0, -0.005, std::nan("")}) {
    const Box r = shrinkFace(box(), Eigen::Vector3d(1, 0, 0), t);
    EXPECT_EQ(r.dims, box().dims);
    EXPECT_EQ(r.center, box().center);
  }
}

TEST(CartonFaceShrink, PlusXFaceOnly)
{
  const Box r = shrinkFace(box(), Eigen::Vector3d(1, 0.1, 0), 0.009);
  EXPECT_NEAR(r.dims[0], 0.391, 1e-12);
  EXPECT_DOUBLE_EQ(r.dims[1], 0.30);
  EXPECT_DOUBLE_EQ(r.dims[2], 0.20);
  EXPECT_NEAR(r.center.x(), 1.0 - 0.0045, 1e-12);
  EXPECT_DOUBLE_EQ(r.center.y(), 2.0);
  EXPECT_DOUBLE_EQ(r.center.z(), 0.5);
  // opposite (-x) face stays; +x face moved by exactly toward
  EXPECT_NEAR(r.center.x() - r.dims[0] / 2, box().center.x() - 0.2, 1e-12);
  EXPECT_NEAR(r.center.x() + r.dims[0] / 2, box().center.x() + 0.2 - 0.009, 1e-12);
}

TEST(CartonFaceShrink, RotatedAxesFaceOnly)
{
  Box b = box();
  b.axis_x = Eigen::Vector3d(0, 1, 0);
  b.axis_y = Eigen::Vector3d(-1, 0, 0);
  // outward = +X world = -axis_y
  const Box r = shrinkFace(b, Eigen::Vector3d(1, 0, 0), 0.004);
  EXPECT_NEAR(r.dims[1], 0.296, 1e-12);
  EXPECT_DOUBLE_EQ(r.dims[0], 0.40);
  EXPECT_NEAR(r.center.x(), 1.0 - 0.002, 1e-12);  // moved away from the +X face
  EXPECT_DOUBLE_EQ(r.center.y(), 2.0);
}

TEST(CartonFaceShrink, RefusesToCollapse)
{
  const Box r = shrinkFace(box(), Eigen::Vector3d(0, 1, 0), 0.29, 0.02);
  EXPECT_EQ(r.dims, box().dims);
}

TEST(CartonFaceShrink, FaceAndTag)
{
  const auto face = carton_face_shrink::selectFace(box(), Eigen::Vector3d(-0.2, 1.0, 0));
  EXPECT_EQ(face.axis, 1);
  EXPECT_EQ(face.sign, 1.0);
  EXPECT_EQ(carton_face_shrink::tag(face, 0.009), "carton_shrink/v1 axis=1 sign=1 toward_m=0.009000000");
  const auto neg = carton_face_shrink::selectFace(box(), Eigen::Vector3d(0.1, -1.0, 0));
  EXPECT_EQ(carton_face_shrink::tag(neg, 0.004), "carton_shrink/v1 axis=1 sign=-1 toward_m=0.004000000");
  EXPECT_FALSE(carton_face_shrink::selectFace(box(), Eigen::Vector3d(0, 0, 1)).valid());
}
