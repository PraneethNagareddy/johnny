cmake_minimum_required(VERSION 3.22)
project(johnny_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(JOHNNY_BUILD_TESTS "Build unit tests (GoogleTest)" ON)
set(JOHNNY_RL_EXPORTS "${CMAKE_CURRENT_SOURCE_DIR}/../johnny-rl/rl/exports" CACHE PATH
    "johnny-rl policy exports (golden tests are skipped if missing)")

include(FetchContent)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(nlohmann_json)

find_package(Threads REQUIRED)

# ---- optional MuJoCo (exact mesh self-collision). Pi: the official aarch64 Linux release (include/, lib/).
# Mac dev: the pip wheel of johnny-rl's venv ships include/ and libmujoco.<ver>.dylib.
set(MUJOCO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../johnny-rl/.mjvenv/lib/python3.12/site-packages/mujoco" CACHE PATH
    "MuJoCo root (contains include/mujoco/mujoco.h and libmujoco)")
option(JOHNNY_MUJOCO "Build the MuJoCo self-collision checker" ON)
if(JOHNNY_MUJOCO)
  find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h PATHS ${MUJOCO_ROOT}/include NO_DEFAULT_PATH)
  file(GLOB _mj_candidates ${MUJOCO_ROOT}/libmujoco*.dylib ${MUJOCO_ROOT}/lib/libmujoco.so* ${MUJOCO_ROOT}/lib/libmujoco*.dylib)
  if(MUJOCO_INCLUDE_DIR AND _mj_candidates)
    list(GET _mj_candidates 0 MUJOCO_LIBRARY)
    if(APPLE)
      # The pip wheel's dylib has a framework install name (@rpath/mujoco.framework/...): use a copy with a plain
      # install id inside the build tree (the venv is never modified).
      get_filename_component(_mj_name ${MUJOCO_LIBRARY} NAME)
      set(_mj_copy ${CMAKE_BINARY_DIR}/mujoco/${_mj_name})
      if(NOT EXISTS ${_mj_copy})
        file(COPY ${MUJOCO_LIBRARY} DESTINATION ${CMAKE_BINARY_DIR}/mujoco)
        execute_process(COMMAND install_name_tool -id @rpath/${_mj_name} ${_mj_copy})
        execute_process(COMMAND codesign -f -s - ${_mj_copy} OUTPUT_QUIET ERROR_QUIET)
      endif()
      set(MUJOCO_LIBRARY ${_mj_copy})
    endif()
    message(STATUS "MuJoCo: ${MUJOCO_LIBRARY}")
  else()
    message(STATUS "MuJoCo not found under MUJOCO_ROOT=${MUJOCO_ROOT}: self-collision disabled")
    set(JOHNNY_MUJOCO OFF)
  endif()
endif()

add_library(johnny STATIC
  src/core/clock.cpp
  src/core/rt.cpp
  src/hw/posix_serial.cpp
  src/hw/i2c.cpp
  src/bus/sts_protocol.cpp
  src/bus/sts_bus.cpp
  src/bus/mock_sts.cpp
  src/joints/joint_map.cpp
  src/sensors/mahony.cpp
  src/sensors/icm45686.cpp
  src/sensors/ina226.cpp
  src/sensors/mock_sensors.cpp
  src/alerts/alert_bus.cpp
  src/robot/joint_bus.cpp
  src/robot/imu.cpp
  src/robot/battery_manager.cpp
  src/robot/state_estimator.cpp
  src/robot/telemetry_manager.cpp
  src/robot/robot.cpp
  src/control/rate_loop.cpp
  src/control/safety.cpp
  src/control/pipeline.cpp
  src/control/rt_config.cpp
  src/control/control_loop.cpp
  src/policy/policy.cpp
  src/kinematics/kinematics.cpp
  src/kinematics/leg_odometry.cpp
  src/skills/skill.cpp
  src/skills/basic_skills.cpp
  src/skills/policy_skill.cpp
  src/skills/skill_manager.cpp
  src/control/servo_guard.cpp
  src/robot/contact_detector.cpp
  src/sysid/sysid_signal.cpp
  src/goals/goal_manager.cpp
  src/goals/planner_server.cpp
  src/net/ws_server.cpp
  src/net/studio_server.cpp
)
target_include_directories(johnny PUBLIC src)
target_link_libraries(johnny PUBLIC nlohmann_json::nlohmann_json Threads::Threads)
target_compile_options(johnny PRIVATE -Wall -Wextra -Wpedantic)
if(JOHNNY_MUJOCO)
  target_sources(johnny PRIVATE src/collision/self_collision.cpp)
  target_include_directories(johnny PUBLIC ${MUJOCO_INCLUDE_DIR})
  target_link_libraries(johnny PUBLIC ${MUJOCO_LIBRARY})
  target_compile_definitions(johnny PUBLIC JOHNNY_HAVE_MUJOCO=1)
endif()

add_executable(johnny-core apps/johnny_core.cpp)
target_link_libraries(johnny-core PRIVATE johnny)
target_compile_definitions(johnny-core PRIVATE JOHNNY_DEFAULT_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/robot_config.json"
                                              JOHNNY_RL_EXPORTS_DEFAULT="${JOHNNY_RL_EXPORTS}")

add_executable(johnny-bus-bench apps/bus_bench.cpp)
target_link_libraries(johnny-bus-bench PRIVATE johnny)
add_executable(johnny-sysid apps/sysid.cpp)
target_link_libraries(johnny-sysid PRIVATE johnny)

if(JOHNNY_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  add_executable(johnny-tests
    tests/test_sts_protocol.cpp
    tests/test_sts_bus.cpp
    tests/test_joint_map.cpp
    tests/test_sensors.cpp
    tests/test_safety.cpp
    tests/test_rate_loop.cpp
    tests/test_alerts.cpp
    tests/test_robot.cpp
    tests/test_policy.cpp
    tests/test_skills.cpp
    tests/test_posture.cpp
    tests/test_kinematics.cpp
    tests/test_goals.cpp
    tests/test_ws.cpp
    tests/test_servo_guard.cpp
    tests/test_contact.cpp
    tests/test_sysid.cpp
    tests/test_odometry.cpp
    tests/test_studio.cpp)
  if(JOHNNY_MUJOCO)
    target_sources(johnny-tests PRIVATE tests/test_collision.cpp)
  endif()
  target_link_libraries(johnny-tests PRIVATE johnny GTest::gtest_main)
  target_compile_definitions(johnny-tests PRIVATE JOHNNY_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    JOHNNY_RL_EXPORTS="${JOHNNY_RL_EXPORTS}")
  include(GoogleTest)
  gtest_discover_tests(johnny-tests)
endif()
