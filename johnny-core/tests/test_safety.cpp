#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "control/safety.h"

using namespace johnny;

namespace {
RobotConfig cfg() {
  return RobotConfig::parse(R"({"joints":[
    {"name":"left-knee","id":4,"min_deg":-90,"max_deg":90},
    {"name":"left-hip-pitch","id":3,"min_deg":-120,"max_deg":37}]})");
}
SafetyInput upright(Nanos t) {
  SafetyInput in;
  in.t = t;
  in.imu.ok = true;
  in.imu.t = t;
  in.imu.gravity_b = {0, 0, -1};
  in.power.ok = true;
  in.power.t = t;
  in.power.bus_v = 11.8;
  return in;
}
constexpr double dt = 0.02;
constexpr Nanos tick = 20'000'000;
}  // namespace

TEST(Safety, RateLimitThenClamp) {
  RobotConfig c = cfg();
  Safety s(c);
  std::array<double, kNumJoints> q{};
  s.reset(q);
  SafetyInput in = upright(1);
  in.desired[9] = 1.0;  // knee: wants +1 rad at once
  auto out = s.step(in, dt);
  EXPECT_NEAR(out.targets[9], 4.0 * dt, 1e-12);
  EXPECT_TRUE(out.flags & kFlagRateLimited);
  for (int i = 0; i < 100; ++i) out = s.step(in, dt);
  EXPECT_NEAR(out.targets[9], 1.0, 1e-12);
  in.desired[8] = 2.0;  // hip-pitch max 37 deg
  for (int i = 0; i < 100; ++i) out = s.step(in, dt);
  EXPECT_NEAR(out.targets[8], 37 * std::numbers::pi / 180, 1e-12);
  EXPECT_TRUE(out.flags & kFlagClamped);
  EXPECT_GT(s.clamp_counts()[8], 0u);
}

TEST(Safety, FallLatchesFreezesThenTorqueOff) {
  RobotConfig c = cfg();
  Safety s(c);
  s.reset({});
  Nanos t = 1;
  SafetyInput in = upright(t);
  auto out = s.step(in, dt);
  EXPECT_FALSE(out.flags & kFlagFallen);
  // 60 deg tilt
  in.imu.gravity_b = {std::sin(60 * std::numbers::pi / 180), 0, -std::cos(60 * std::numbers::pi / 180)};
  in.desired[9] = 0.5;
  int ticks_to_fall = 0;
  while (!(out.flags & kFlagFallen) && ticks_to_fall < 50) {
    t += tick;
    in.t = in.imu.t = in.power.t = t;
    out = s.step(in, dt);
    ++ticks_to_fall;
  }
  EXPECT_EQ(ticks_to_fall, 3);  // 60 ms hold
  EXPECT_NEAR(out.tilt_deg, 60.0, 1e-6);
  double frozen = out.targets[9];
  int ticks_to_off = 0;
  while (!out.torque_off && ticks_to_off < 50) {
    t += tick;
    in.t = in.imu.t = in.power.t = t;
    out = s.step(in, dt);
    EXPECT_DOUBLE_EQ(out.targets[9], frozen);
    ++ticks_to_off;
  }
  EXPECT_NEAR(ticks_to_off * dt, 0.3 - dt, 1e-9);
  // stays latched even when upright again
  in.imu.gravity_b = {0, 0, -1};
  out = s.step(in, dt);
  EXPECT_TRUE(out.torque_off);
  s.clear_latched();
  out = s.step(in, dt);
  EXPECT_FALSE(out.torque_off);
}

TEST(Safety, FallDetectionCanBeDisabledPerSkill) {
  RobotConfig c = cfg();
  SafetyConfig sc;
  sc.fall_detection = false;
  Safety s(c, sc);
  SafetyInput in = upright(1);
  in.imu.gravity_b = {1, 0, 0};
  SafetyOutput out;
  for (int i = 0; i < 100; ++i) out = s.step(in, dt);
  EXPECT_FALSE(out.flags & kFlagFallen);
  EXPECT_FALSE(out.torque_off);
}

TEST(Safety, BatterySagIgnoredButSustainedCutoff) {
  RobotConfig c = cfg();
  Safety s(c);
  Nanos t = 1;
  SafetyInput in = upright(t);
  in.power.bus_v = 9.0;
  SafetyOutput out;
  for (int i = 0; i < 10; ++i) {  // 0.2 s sag: ignored
    t += tick;
    in.t = in.imu.t = in.power.t = t;
    out = s.step(in, dt);
  }
  EXPECT_FALSE(out.torque_off);
  in.power.bus_v = 11.8;
  out = s.step(in, dt);
  in.power.bus_v = 10.0;  // critical but above cutoff
  for (int i = 0; i < 60; ++i) {
    t += tick;
    in.t = in.imu.t = in.power.t = t;
    out = s.step(in, dt);
  }
  EXPECT_TRUE(out.flags & kFlagBatteryCritical);
  EXPECT_FALSE(out.torque_off);
  in.power.bus_v = 9.4;
  for (int i = 0; i < 60; ++i) {
    t += tick;
    in.t = in.imu.t = in.power.t = t;
    out = s.step(in, dt);
  }
  EXPECT_TRUE(out.flags & kFlagBatteryCutoff);
  EXPECT_TRUE(out.torque_off);
}

TEST(Safety, StaleImuHoldsTargets) {
  RobotConfig c = cfg();
  Safety s(c);
  s.reset({});
  SafetyInput in = upright(1);
  in.t = 1 + 100'000'000;  // IMU sample 100 ms old
  in.desired[9] = 0.3;
  auto out = s.step(in, dt);
  EXPECT_TRUE(out.flags & kFlagImuStale);
  EXPECT_DOUBLE_EQ(out.targets[9], 0.0);
  EXPECT_FALSE(out.torque_off);
}
