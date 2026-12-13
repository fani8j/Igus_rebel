cmake_minimum_required(VERSION 3.8)
project(igus_rebel_moveit_config)

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(control_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_srvs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Boost REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(igus_rebel_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(moveit_task_constructor_core REQUIRED)
find_package(moveit_task_constructor_msgs REQUIRED)
find_package(dual_cut_msgs REQUIRED)
find_package(igus_step_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories(include)

# Closed-form (Pieper-style) IK for the ReBeL arm + xeg32_tool_tip TCP. No ROS/MoveIt
# dependency: Eigen only, so it is unit-testable in isolation (see test/).
add_library(rebel_analytic_ik src/rebel_analytic_ik.cpp)
target_include_directories(rebel_analytic_ik PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(rebel_analytic_ik Eigen3)
target_compile_features(rebel_analytic_ik PUBLIC cxx_std_17)

add_executable(rebel_servo_teleop_keyboard src/rebel_servo_teleop_keyboard.cpp)
ament_target_dependencies(rebel_servo_teleop_keyboard
  rclcpp
  control_msgs
  geometry_msgs
  std_msgs
  moveit_msgs
  igus_rebel_msgs
  std_srvs
)

add_executable(rebel_servo_teleop_gamepad src/rebel_servo_teleop_gamepad.cpp)
ament_target_dependencies(rebel_servo_teleop_gamepad
  rclcpp
  sensor_msgs
  geometry_msgs
  std_msgs
  moveit_msgs
  std_srvs
)

add_executable(box_h_cut_executor src/box_h_cut_executor.cpp)
ament_target_dependencies(box_h_cut_executor
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  control_msgs
  geometry_msgs
  moveit_core
  moveit_msgs
  shape_msgs
  visualization_msgs
  moveit_task_constructor_core
  moveit_task_constructor_msgs
  dual_cut_msgs
  igus_step_msgs
  rclcpp_action
)
# boost::property_tree (header-only) parses the external snapshot JSON.
target_link_libraries(box_h_cut_executor Boost::boost rebel_analytic_ik)
target_compile_features(box_h_cut_executor PUBLIC cxx_std_17)

add_executable(calibration_verification src/calibration_verification.cpp)
ament_target_dependencies(calibration_verification
  rclcpp rclcpp_action std_srvs sensor_msgs geometry_msgs visualization_msgs
  control_msgs moveit_core moveit_msgs moveit_ros_planning shape_msgs
  moveit_task_constructor_core moveit_task_constructor_msgs
)
target_compile_features(calibration_verification PUBLIC cxx_std_17)
install(TARGETS
  rebel_servo_teleop_keyboard
  rebel_servo_teleop_gamepad
  box_h_cut_executor
  calibration_verification
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  rebel_analytic_ik
  EXPORT rebel_analytic_ik_targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(PROGRAMS
  scripts/camera_pole_collision.py
  scripts/check_tcp_match.py
  scripts/start_servo.py
  DESTINATION lib/${PROJECT_NAME}
)


install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(kdl_parser QUIET)
  find_package(orocos_kdl QUIET)
  find_package(urdf QUIET)
  find_package(ament_index_cpp REQUIRED)
  find_package(igus_rebel_description QUIET)

  # launch/move_group.launch.py: the automatic cut recorder (backends, fallback, camera names); no process is started.
  ament_add_pytest_test(test_move_group_cut_recorder_launch test/test_move_group_cut_recorder_launch.py)
  # launch/move_group.launch.py speed_profile + config/speed_profile_fast.yaml (no process is started).
  ament_add_pytest_test(test_speed_profile test/test_speed_profile.py)
  # scripts/check_tcp_match.py: pure parse/compare of the driver-vs-MoveIt knife TCP guard (no ROS graph).
  ament_add_pytest_test(test_tcp_match test/test_tcp_match.py)

  # Eigen-only / std-only pure helpers of box_h_cut_executor (snapshot frame, plan export).
  ament_add_gtest(test_snapshot_frame test/test_snapshot_frame.cpp)
  target_include_directories(test_snapshot_frame PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_snapshot_frame Eigen3::Eigen)
  target_compile_features(test_snapshot_frame PUBLIC cxx_std_17)

  ament_add_gtest(test_plan_export test/test_plan_export.cpp)
  target_include_directories(test_plan_export PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_compile_features(test_plan_export PUBLIC cxx_std_17)

  ament_add_gtest(test_left_varying_chain test/test_left_varying_chain.cpp)
  target_include_directories(test_left_varying_chain PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_compile_features(test_left_varying_chain PUBLIC cxx_std_17)

  ament_add_gtest(test_left_contact_travel test/test_left_contact_travel.cpp)
  target_include_directories(test_left_contact_travel PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_contact_travel rebel_analytic_ik Eigen3::Eigen)
  target_compile_features(test_left_contact_travel PUBLIC cxx_std_17)

  ament_add_gtest(test_left_blade_cap test/test_left_blade_cap.cpp)
  target_include_directories(test_left_blade_cap PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_blade_cap Eigen3::Eigen)
  target_compile_features(test_left_blade_cap PUBLIC cxx_std_17)

  ament_add_gtest(test_left_angled_blade test/test_left_angled_blade.cpp)
  target_include_directories(test_left_angled_blade PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_angled_blade Eigen3::Eigen)
  target_compile_features(test_left_angled_blade PUBLIC cxx_std_17)

  ament_add_gtest(test_side_edge_lift test/test_side_edge_lift.cpp)
  target_include_directories(test_side_edge_lift PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_side_edge_lift Eigen3::Eigen)
  target_compile_features(test_side_edge_lift PUBLIC cxx_std_17)

  ament_add_gtest(test_side_cut_offset test/test_side_cut_offset.cpp)
  target_include_directories(test_side_cut_offset PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_side_cut_offset Eigen3::Eigen)
  target_compile_features(test_side_cut_offset PUBLIC cxx_std_17)

  ament_add_gtest(test_left_crossing_hold test/test_left_crossing_hold.cpp)
  target_include_directories(test_left_crossing_hold PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_crossing_hold Eigen3::Eigen)
  target_compile_features(test_left_crossing_hold PUBLIC cxx_std_17)

  ament_add_gtest(test_carton_face_shrink test/test_carton_face_shrink.cpp)
  target_include_directories(test_carton_face_shrink PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_carton_face_shrink Eigen3::Eigen)
  target_compile_features(test_carton_face_shrink PUBLIC cxx_std_17)

  ament_add_gtest(test_top_cut_offset test/test_top_cut_offset.cpp)
  target_include_directories(test_top_cut_offset PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_top_cut_offset Eigen3::Eigen)
  target_compile_features(test_top_cut_offset PUBLIC cxx_std_17)

  ament_add_gtest(test_left_cut_patch test/test_left_cut_patch.cpp)
  target_include_directories(test_left_cut_patch PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_cut_patch Eigen3::Eigen)
  target_compile_features(test_left_cut_patch PUBLIC cxx_std_17)

  ament_add_gtest(test_left_cut_direction test/test_left_cut_direction.cpp)
  target_include_directories(test_left_cut_direction PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_cut_direction Eigen3::Eigen)
  target_compile_features(test_left_cut_direction PUBLIC cxx_std_17)

  ament_add_gtest(test_left_cut_gate_trim test/test_left_cut_gate_trim.cpp)
  target_include_directories(test_left_cut_gate_trim PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_cut_gate_trim Eigen3::Eigen)
  target_compile_features(test_left_cut_gate_trim PUBLIC cxx_std_17)

  ament_add_gtest(test_middle_cut_sag test/test_middle_cut_sag.cpp)
  target_include_directories(test_middle_cut_sag PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_middle_cut_sag Eigen3::Eigen)
  target_compile_features(test_middle_cut_sag PUBLIC cxx_std_17)

  ament_add_gtest(test_transit_unwind test/test_transit_unwind.cpp)
  target_include_directories(test_transit_unwind PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_transit_unwind Eigen3::Eigen)
  target_compile_features(test_transit_unwind PUBLIC cxx_std_17)

  ament_add_gtest(test_top_cut_descent test/test_top_cut_descent.cpp)
  target_include_directories(test_top_cut_descent PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_compile_features(test_top_cut_descent PUBLIC cxx_std_17)

  ament_add_gtest(test_middle_cut_start_stop test/test_middle_cut_start_stop.cpp)
  target_include_directories(test_middle_cut_start_stop PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_middle_cut_start_stop Eigen3::Eigen)
  target_compile_features(test_middle_cut_start_stop PUBLIC cxx_std_17)

  ament_add_gtest(test_snapshot_top_face test/test_snapshot_top_face.cpp)
  target_include_directories(test_snapshot_top_face PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_snapshot_top_face Eigen3::Eigen)
  target_compile_features(test_snapshot_top_face PUBLIC cxx_std_17)

  ament_add_gtest(test_probe_scene_objects test/test_probe_scene_objects.cpp)
  target_include_directories(test_probe_scene_objects PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  ament_target_dependencies(test_probe_scene_objects moveit_core moveit_msgs shape_msgs geometry_msgs)
  target_compile_features(test_probe_scene_objects PUBLIC cxx_std_17)

  ament_add_gtest(test_left_diagonal_entry test/test_left_diagonal_entry.cpp)
  target_include_directories(test_left_diagonal_entry PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_left_diagonal_entry Eigen3::Eigen)
  target_compile_features(test_left_diagonal_entry PUBLIC cxx_std_17)

  ament_add_gtest(test_step_exec test/test_step_exec.cpp)
  target_include_directories(test_step_exec PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_step_exec Eigen3::Eigen)
  target_compile_features(test_step_exec PUBLIC cxx_std_17)

  ament_add_gtest(test_rebel_analytic_ik test/test_rebel_analytic_ik.cpp)
  target_link_libraries(test_rebel_analytic_ik rebel_analytic_ik)
  ament_target_dependencies(test_rebel_analytic_ik ament_index_cpp)

  ament_add_gtest(test_carton_height test/test_carton_height.cpp)
  target_include_directories(test_carton_height PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

  if(kdl_parser_FOUND AND orocos_kdl_FOUND AND urdf_FOUND AND igus_rebel_description_FOUND)
    message(STATUS "igus_rebel_moveit_config: KDL comparison IK test enabled")
    target_compile_definitions(test_rebel_analytic_ik PRIVATE REBEL_ANALYTIC_IK_HAVE_KDL=1)
    ament_target_dependencies(test_rebel_analytic_ik kdl_parser urdf)
    target_link_libraries(test_rebel_analytic_ik ${orocos_kdl_LIBRARIES})
    target_include_directories(test_rebel_analytic_ik PRIVATE ${orocos_kdl_INCLUDE_DIRS})
  else()
    message(WARNING
      "igus_rebel_moveit_config: kdl_parser/orocos_kdl/urdf/igus_rebel_description not all "
      "found; skipping the analytic-vs-KDL IK comparison gtest (self-consistency and "
      "unreachable-pose tests still run)")
    target_compile_definitions(test_rebel_analytic_ik PRIVATE REBEL_ANALYTIC_IK_HAVE_KDL=0)
  endif()
endif()

# Declare ament package
ament_package()
