#include <gtest/gtest.h>

#include <atomic>
#include <map>
#include <numbers>
#include <vector>

#include "control/control_loop.h"
#include "control/rt_config.h"
#include "robot/robot.h"

using namespace johnny;
constexpr double kDeg = std::numbers::pi / 180.0;

namespace {
RobotConfig studio_cfg() { return RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json"); }

struct World {
  std::unique_ptr<Robot> robot;
  std::vector<Alert> alerts;
  Subscription sub;
  explicit World(RobotConfig cfg = studio_cfg()) {
    robot = std::make_unique<Robot>(cfg, RobotHardware::mock(cfg, false));
    sub = robot->alerts().subscribe_all([this](const Alert& a) { alerts.push_back(a); });
    robot->imu().calibrate(0.05);
    robot->imu().start();
    robot->battery().start();
    sleep_until_ns(now_ns() + 30'000'000);
  }
  ~World() {
    robot->imu().stop();
    robot->battery().stop();
  }
  bool saw(AlertType t) {
    robot->alerts().dispatch_pending();
    for (auto& a : alerts)
      if (a.type == t) return true;
    return false;
  }
  void run(ControlLoop& loop, int ticks) {
    for (int i = 0; i < ticks; ++i) {
      loop.tick();
      sleep_until_ns(now_ns() + 2'000'000);  // let the IMU thread produce fresh samples
    }
  }
};
}  // namespace

TEST(Robot, LimbGroupingByPhysicalAxis) {
  World w;
  Robot& r = *w.robot;
  EXPECT_EQ(r.hand(Side::Right).roll().name(), "right-arm-roll");
  EXPECT_EQ(r.hand(Side::Left).elbow().index(), 5);
  // the MJCF naming quirk stays inside Hip
  EXPECT_EQ(r.leg(Side::Left).hip().abduction().name(), "left-hip-yaw");
  EXPECT_EQ(r.leg(Side::Left).hip().yaw().name(), "left-hip-roll");
  EXPECT_EQ(r.leg(Side::Right).hip().pitch().index(), 14);
  EXPECT_EQ(r.leg(Side::Right).ankleRoll().index(), 17);
  auto lj = r.leg(Side::Left).joints();
  for (int k = 0; k < 6; ++k) EXPECT_EQ(lj[k]->index(), 6 + k);
  for (int j = 0; j < kNumJoints; ++j) EXPECT_EQ(r.joints()[j]->index(), j);
  EXPECT_EQ(r.jointById(12)->name(), "right-hip-pitch");
  EXPECT_EQ(r.jointByName("left-knee")->servo().id(), 4);
}

TEST(ControlLoop, MonitorReadsButNeverWrites) {
  World w;
  ControlLoop loop(*w.robot);
  std::size_t writes_before = w.robot->hardware().mock_port->writes_seen();
  w.run(loop, 10);
  const JohnnyState& s = loop.lastState();
  int online = 0;
  for (bool o : s.online) online += o;
  EXPECT_EQ(online, 18);
  EXPECT_TRUE(s.imu_fresh);
  EXPECT_EQ(s.skill(), "monitor");
  for (int j = 0; j < kNumJoints; ++j) EXPECT_FALSE(s.torque[j]);
  // only reads went out: fast (2 chunks) + slow per tick
  EXPECT_GT(w.robot->hardware().mock_port->writes_seen(), writes_before);
  auto* sv = w.robot->hardware().mock_port->servo(1);
  EXPECT_EQ(sv->mem[40], 0);  // torque never enabled
  EXPECT_GT(s.t_write, s.t_obs);
}

TEST(ControlLoop, HoldEnablesTorqueAndEStopCutsIt) {
  World w;
  ControlLoop loop(*w.robot);
  w.run(loop, 2);
  loop.post({Command::Kind::Hold});
  w.run(loop, 5);
  EXPECT_EQ(loop.sourceName(), "hold");
  EXPECT_EQ(w.robot->hardware().mock_port->servo(4)->mem[40], 1);
  EXPECT_TRUE(w.saw(AlertType::SkillChanged));
  loop.post({Command::Kind::EStop});
  w.run(loop, 2);
  EXPECT_EQ(w.robot->hardware().mock_port->servo(4)->mem[40], 0);
  EXPECT_TRUE(loop.lastState().safety_flags & kFlagEStop);
  EXPECT_TRUE(w.saw(AlertType::EStop));
  EXPECT_TRUE(w.saw(AlertType::TorqueOff));
  loop.post({Command::Kind::Hold});  // refused while latched
  w.run(loop, 2);
  EXPECT_NE(loop.sourceName(), "hold");
  loop.post({Command::Kind::ClearFaults});
  loop.post({Command::Kind::Hold});
  w.run(loop, 3);
  EXPECT_EQ(loop.sourceName(), "hold");
}

TEST(ControlLoop, FallTriggersTorqueOffAndAlerts) {
  World w;
  ControlLoop loop(*w.robot);
  w.run(loop, 2);
  loop.post({Command::Kind::Hold});
  w.run(loop, 15);  // standing still for the debounce
  EXPECT_EQ(loop.lastState().posture, Posture::Standing);
  w.robot->hardware().mock_imu->set_rpy(0, 80 * kDeg, 0);  // tip over
  // The mock teleports the orientation with zero gyro rate, so only the accel correction (kp = 1, ~1 s time
  // constant) moves the estimate; a real fall is tracked at once through the gyro. Let it converge in real time,
  // then 3 ticks (60 ms) to latch the fall and 15 ticks (0.3 s) to torque off.
  sleep_until_ns(now_ns() + 2'000'000'000);
  w.run(loop, 30);
  const JohnnyState& s = loop.lastState();
  EXPECT_TRUE(s.safety_flags & kFlagFallen);
  EXPECT_TRUE(s.safety_flags & kFlagTorqueOff);
  EXPECT_EQ(s.posture, Posture::Fallen);
  EXPECT_EQ(w.robot->hardware().mock_port->servo(4)->mem[40], 0);
  EXPECT_TRUE(w.saw(AlertType::FellDown));
  EXPECT_TRUE(w.saw(AlertType::TorqueOff));
  EXPECT_EQ(s.health, Health::Fault);
}

TEST(ControlLoop, ServoFaultAndRecoveryAlerts) {
  World w;
  ControlLoop loop(*w.robot);
  w.run(loop, 3);
  w.robot->hardware().mock_port->set_silent(4, true);  // left knee stops answering
  w.run(loop, 8);
  EXPECT_TRUE(loop.lastState().faulty_joints & (1u << 9));
  EXPECT_EQ(loop.lastState().health, Health::Fault);
  EXPECT_TRUE(w.saw(AlertType::ServoFault));
  w.robot->hardware().mock_port->set_silent(4, false);
  sleep_until_ns(now_ns() + 1'050'000'000);  // backed-off servo is retried once a second
  w.run(loop, 3);
  EXPECT_TRUE(w.saw(AlertType::ServoRecovered));
}

TEST(ControlLoop, LowBatteryFlowsToStateAndAlerts) {
  World w;
  w.robot->hardware().mock_power->volts = 10.0;
  ControlLoop loop(*w.robot);
  sleep_until_ns(now_ns() + 1'300'000'000);  // BatteryManager hold time 1 s at 10 Hz
  w.run(loop, 60);
  EXPECT_TRUE(loop.lastState().battery.low);
  EXPECT_TRUE(loop.lastState().battery.critical);
  EXPECT_TRUE(w.saw(AlertType::LowBattery));
  EXPECT_TRUE(w.saw(AlertType::CriticalBattery));
  EXPECT_TRUE(loop.lastState().safety_flags & kFlagBatteryCritical);
}

TEST(TelemetryManager, ReceivesEveryTickAndAlerts) {
  struct Count final : TelemetrySink {
    int states = 0, alerts = 0;
    std::uint64_t last_tick = 0;
    void onState(const JohnnyState& s) override {
      ++states;
      last_tick = s.tick;
    }
    void onAlert(const Alert&) override { ++alerts; }
  };
  World w;
  auto sink = std::make_shared<Count>();
  w.robot->telemetry().addSink(sink);
  ControlLoop loop(*w.robot);
  w.run(loop, 20);
  loop.post({Command::Kind::EStop});
  w.run(loop, 1);
  w.robot->alerts().dispatch_pending();
  w.robot->telemetry().pump();
  EXPECT_EQ(sink->states, 21);
  EXPECT_EQ(sink->last_tick, 21u);
  EXPECT_GE(sink->alerts, 2);  // EStop + TorqueOff
  EXPECT_EQ(w.robot->telemetry().latest().tick, 21u);
}

TEST(StateEstimator, PostureClassifier) {
  StateEstimator est(nullptr);
  JohnnyState s;
  s.imu.ok = true;
  s.imu.gravity_b = {0, 0, -1};
  s.tilt_deg = 2;
  EXPECT_EQ(est.classify(s), Posture::Standing);
  s.motion = Motion::Moving;
  EXPECT_EQ(est.classify(s), Posture::Walking);
  s.motion = Motion::Still;
  s.q[9] = s.q[15] = 1.2;  // both knees bent
  EXPECT_EQ(est.classify(s), Posture::Squatting);
  s.q[15] = 0.2;  // one knee bent
  EXPECT_EQ(est.classify(s), Posture::OneLeg);
  s.q = {};
  s.tilt_deg = 85;
  s.imu.gravity_b = {0, 1, 0};  // forward axis (-y) points up: face up
  EXPECT_EQ(est.classify(s), Posture::LyingFaceUp);
  s.imu.gravity_b = {0, -1, 0};
  EXPECT_EQ(est.classify(s), Posture::LyingFaceDown);
  s.safety_flags = kFlagFallen;
  EXPECT_EQ(est.classify(s), Posture::Fallen);
}

TEST(Pipeline, TreeOrderEssentialsAndInheritance) {
  World w;
  ControlLoop loop(*w.robot);
  RtLoopConfig cfg = RtLoopConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/../../config/rt_loop.json");
  EXPECT_EQ(cfg.imu.rate_hz, 400);
  // disable the whole safety group, decimate housekeeping (inherited by bus_read_slow), unknown node
  auto& kids = cfg.tree["children"];
  for (auto& g : kids) {
    if (g["name"] == "safety") g["enabled"] = false;
    if (g["name"] == "housekeeping") g["every_n_ticks"] = 5;
  }
  kids.push_back({{"name", "nonsense"}});
  auto warn = loop.configure(cfg);
  bool unknown = false;
  for (auto& s : warn) unknown |= s.find("unknown node 'nonsense'") != std::string::npos;
  EXPECT_TRUE(unknown);
  w.run(loop, 250);
  LoopStats st = loop.pipeline().stats();
  std::map<std::string, StageStat> by;
  std::vector<std::string> order;
  for (int i = 0; i < st.n; ++i) {
    by[st.nodes[i].path.data()] = st.nodes[i];
    order.push_back(st.nodes[i].path.data());
  }
  // depth-first order: groups then their leaves
  std::vector<std::string> want{"input", "input.drain_commands", "sensing", "sensing.bus_read_fast",
                                "sensing.imu_snapshot", "estimation", "estimation.core", "estimation.foot_contact",
                                "estimation.posture_classify", "estimation.unexpected_contact", "control",
                                "control.skill_step", "safety", "safety.watchdogs", "safety.estop",
                                "safety.fall_detect", "safety.battery_cutoff", "safety.servo_temperature_guard",
                                "safety.servo_overload_guard", "safety.rate_limit", "safety.joint_limits",
                                "safety.self_collision", "output", "output.bus_write", "output.publish_state",
                                "housekeeping", "housekeeping.bus_read_slow", "housekeeping.log_frame"};
  EXPECT_EQ(order, want);
  // essential leaves of a disabled group still run every tick; its optional ones don't
  EXPECT_EQ(by["safety.joint_limits"].runs, 250u);
  EXPECT_EQ(by["safety.battery_cutoff"].runs, 250u);
  EXPECT_EQ(by["safety.fall_detect"].runs, 0u);
  EXPECT_FALSE(by["safety.fall_detect"].enabled);
  EXPECT_EQ(by["safety"].runs, 250u);  // the group ran (through its essentials)
  // inherited decimation
  EXPECT_EQ(by["housekeeping.bus_read_slow"].runs, 50u);
  EXPECT_EQ(by["housekeeping.bus_read_slow"].every_n, 5);
  // planned leaves never run
  EXPECT_FALSE(by["safety.self_collision"].implemented);
  EXPECT_EQ(by["safety.self_collision"].runs, 0u);
  // params inherit and merge
  EXPECT_EQ(loop.pipeline().params("housekeeping.bus_read_slow").value("servos_per_tick", 0), 3);
  EXPECT_EQ(loop.pipeline().params("safety.self_collision").value("mode_policy", ""), "alert");
  std::string table = loop.loop_stats();
  EXPECT_NE(table.find("RT loop: 21 stages"), std::string::npos) << table;
  EXPECT_NE(table.find("planned"), std::string::npos);
}

TEST(Pipeline, DisabledPostureStageKeepsLoopRunning) {
  World w;
  ControlLoop loop(*w.robot);
  RtLoopConfig cfg;
  cfg.tree = nlohmann::json::parse(R"({"name":"rt_loop","children":[{"name":"estimation","children":[
      {"name":"posture_classify","enabled":false},{"name":"core","enabled":false}]}]})");
  auto warn = loop.configure(cfg);
  ASSERT_EQ(warn.size(), 1u);  // core is essential
  w.run(loop, 20);
  EXPECT_EQ(loop.lastState().posture, Posture::Unknown);  // never classified
  EXPECT_EQ(loop.lastState().tick, 20u);
}

TEST(Pipeline, LoopStatsJson) {
  World w;
  ControlLoop loop(*w.robot);
  w.run(loop, 5);
  loop.pipeline();  // stats are published every stats_every ticks and at the end of run(); force via run(seconds)
  std::atomic<bool> stop{false};
  loop.run(stop, 0.2);
  nlohmann::json j = loop.pipeline().stats().to_json();
  EXPECT_EQ(j["type"], "loop_stats");
  ASSERT_GT(j["nodes"].size(), 20u);
  bool saw_guard = false;
  for (auto& n : j["nodes"])
    if (n["path"] == "safety.servo_temperature_guard") saw_guard = n["implemented"].get<bool>();
  EXPECT_TRUE(saw_guard);
  EXPECT_GT(j["tick"]["ticks"].get<std::uint64_t>(), 0u);
}
