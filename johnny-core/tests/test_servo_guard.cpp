// safety.servo_temperature_guard / servo_overload_guard: unit (synthetic state) and in the loop (mock bus).
#include <gtest/gtest.h>

#include "control/control_loop.h"
#include "control/servo_guard.h"
#include "robot/robot.h"

using namespace johnny;

namespace {
JohnnyState healthy() {
  JohnnyState s;
  for (int j = 0; j < kNumJoints; ++j) {
    s.enabled[j] = s.online[j] = s.torque[j] = true;
    s.temp_c[j] = 35;
    s.q[j] = 0.1 * j;
  }
  return s;
}
}  // namespace

TEST(ServoGuard, TemperatureAlertsOnceLimpsArmsNeverLegs) {
  ServoGuard g;
  JohnnyState s = healthy();
  std::array<double, kNumJoints> w{};
  w.fill(1.0);
  EXPECT_EQ(g.temperature(s, w), 0u);
  EXPECT_EQ(g.n_events(), 0);
  s.temp_c[1] = 63;   // arm: over the limit
  s.temp_c[9] = 64;   // left knee: over the limit
  std::uint32_t f = g.temperature(s, w);
  EXPECT_TRUE(f & kFlagServoHot);
  ASSERT_EQ(g.n_events(), 2);
  EXPECT_EQ(g.event(0).type, AlertType::ServoOverheat);
  EXPECT_EQ(g.event(0).sev, Severity::Critical);
  EXPECT_EQ(g.event(1).joint, 9);
  EXPECT_EQ(w[1], 1.0);  // below shutdown: targets untouched
  g.clear_events();
  g.temperature(s, w);
  EXPECT_EQ(g.n_events(), 0);  // once per joint
  s.temp_c[1] = 68;            // arm over shutdown -> limp (target = measured)
  s.temp_c[9] = 69;            // leg over shutdown -> never limped
  g.temperature(s, w);
  EXPECT_DOUBLE_EQ(w[1], s.q[1]);
  EXPECT_EQ(w[9], 1.0);
  EXPECT_EQ(g.limp_joints(), 1u << 1);
  // re-armed only after cooling below limit - hyst
  s.temp_c[1] = 60;
  g.temperature(s, w);
  s.temp_c[1] = 63;
  g.clear_events();
  g.temperature(s, w);
  EXPECT_EQ(g.n_events(), 0);
  s.temp_c[1] = 55;
  g.temperature(s, w);
  s.temp_c[1] = 63;
  g.temperature(s, w);
  EXPECT_EQ(g.n_events(), 1);
}

TEST(ServoGuard, OverloadSustainedEasesScriptedAlertsPolicy) {
  ServoGuard g;
  const GuardProfile scripted{}, policy{OverloadMode::Alert, 0, false}, sit{OverloadMode::Alert, 5, false},
      off{OverloadMode::Off, 0, false};
  JohnnyState s = healthy();
  std::array<double, kNumJoints> w{};
  for (int j = 0; j < kNumJoints; ++j) w[j] = s.q[j] + 0.3;  // targets far from the measured pose
  s.load[4] = -0.95;
  int t = 0;
  for (; t < 49; ++t) EXPECT_EQ(g.overload(s, w, scripted, 0.02), 0u);  // < 1 s
  EXPECT_TRUE(g.overload(s, w, scripted, 0.02) & kFlagServoOverload);  // 1 s
  ASSERT_EQ(g.n_events(), 1);
  EXPECT_EQ(g.event(0).type, AlertType::ServoOverload);
  EXPECT_NEAR(w[4], s.q[4] + 0.05, 1e-12);  // eased to within backoff of the measured position
  EXPECT_NEAR(w[3], s.q[3] + 0.3, 1e-12);   // others untouched
  // a brief dip does not re-alert; recovery below clear_frac re-arms
  g.clear_events();
  s.load[4] = 0.7;
  g.overload(s, w, scripted, 0.02);
  s.load[4] = 0.95;
  for (int i = 0; i < 50; ++i) g.overload(s, w, scripted, 0.02);
  EXPECT_EQ(g.n_events(), 0);
  // a learned policy: alert only, targets untouched
  ServoGuard p;
  std::array<double, kNumJoints> w2{};
  for (int j = 0; j < kNumJoints; ++j) w2[j] = s.q[j] + 0.3;
  for (int i = 0; i < 60; ++i) p.overload(s, w2, policy, 0.02);
  EXPECT_EQ(p.n_events(), 1);
  EXPECT_NEAR(w2[4], s.q[4] + 0.3, 1e-12);
  EXPECT_EQ(p.eased_joints(), 0u);
  // a skill that saturates on purpose (sit): 5 s before the alert; off: nothing
  ServoGuard q;
  int n = 0;
  for (; n < 400 && q.n_events() == 0; ++n) q.overload(s, w2, sit, 0.02);
  EXPECT_NEAR(n, 250, 1);
  ServoGuard o;
  for (int i = 0; i < 400; ++i) EXPECT_EQ(o.overload(s, w2, off, 0.02), 0u);
  EXPECT_EQ(o.n_events(), 0);
  // alert cooldown: clear + re-saturate within 10 s does not re-alert
  ServoGuard c;
  for (int i = 0; i < 60; ++i) c.overload(s, w2, policy, 0.02);
  c.clear_events();
  JohnnyState lo = s;
  lo.load[4] = 0.1;
  c.overload(lo, w2, policy, 0.02);
  for (int i = 0; i < 60; ++i) c.overload(s, w2, policy, 0.02);
  EXPECT_EQ(c.n_events(), 0);
}

TEST(ServoGuard, HotArmServoInTheLoopAlertsAndGoesLimp) {
  RobotConfig cfg = RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json");
  Robot robot(cfg, RobotHardware::mock(cfg, false));
  std::vector<Alert> alerts;
  auto sub = robot.alerts().subscribe_all([&](const Alert& a) { alerts.push_back(a); });
  robot.imu().calibrate(0.05);
  robot.imu().start();
  robot.battery().start();
  sleep_until_ns(now_ns() + 30'000'000);
  ControlLoop loop(robot);
  auto run = [&](int n) {
    for (int i = 0; i < n; ++i) {
      loop.tick();
      sleep_until_ns(now_ns() + 2'000'000);
    }
    robot.alerts().dispatch_pending();
  };
  run(2);
  loop.post({Command::Kind::Hold});
  run(5);
  const int j = 1;  // an arm joint
  const int id = robot.joint(j).servo().id();
  robot.hardware().mock_port->servo(static_cast<std::uint8_t>(id))->temp = 68.5;
  run(60);  // the slow round-robin read reaches every servo within ~1 s
  bool saw = false;
  for (auto& a : alerts)
    if (a.type == AlertType::ServoOverheat && a.severity == Severity::Critical && a.joint == j) saw = true;
  EXPECT_TRUE(saw);
  EXPECT_TRUE(loop.lastState().safety_flags & kFlagServoHot);
  EXPECT_TRUE(loop.servoGuard().limp_joints() & (1u << j));
  robot.imu().stop();
  robot.battery().stop();
}
