#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "bus/mock_sts.h"
#include "joints/joint_map.h"
#include <optional>
#include <set>

#include "robot/joint_bus.h"

using namespace johnny;
constexpr double kPi = std::numbers::pi;

static const char* kCfg = R"({
  "buses": {"main": {"port": "/dev/ttyACM0", "baud": 1000000}},
  "imu": {"i2c_bus": 1, "address": 104, "mount_rpy_deg": [0, 0, 90]},
  "joints": [
    {"name": "left-knee", "id": 4, "sign": -1, "zero_ticks": 1707, "min_deg": -90, "max_deg": 90, "square_deg": -30},
    {"name": "left-hip-pitch", "id": 3, "sign": 1, "zero_ticks": 1991, "min_deg": -120, "max_deg": 37, "square_deg": 5},
    {"name": "right-hip-pitch", "id": 12, "sign": 1, "zero_ticks": 1991, "min_deg": -120, "max_deg": 37,
     "square_deg": 5, "disabled": true, "some_studio_field": 1},
    {"name": "not-a-joint", "id": 40}
  ]})";

TEST(JointMap, MjcfOrder) {
  EXPECT_EQ(mjcf_index("right-arm-roll"), 0);
  EXPECT_EQ(mjcf_index("left-knee"), 9);
  EXPECT_EQ(mjcf_index("right-ankle-roll"), 17);
  EXPECT_EQ(mjcf_index("nope"), -1);
}

TEST(JointMap, ParseAndConvert) {
  RobotConfig c = RobotConfig::parse(kCfg);
  const JointConfig& knee = c.joints[9];
  EXPECT_TRUE(knee.present);
  EXPECT_EQ(knee.id, 4);
  EXPECT_DOUBLE_EQ(c.imu.mount_rpy_deg[2], 90.0);
  // same as sts.rad_to_ticks / ticks_to_rad in Studio
  JointConfig j;
  j.zero_ticks = 2048;
  j.sign = 1;
  j.min_rad = -kPi;
  j.max_rad = kPi;
  EXPECT_EQ(j.rad_to_ticks(kPi / 2), 3072);
  j.sign = -1;
  EXPECT_EQ(j.rad_to_ticks(kPi / 2), 1024);
  j.sign = 1;
  EXPECT_NEAR(j.ticks_to_rad(3072), kPi / 2, 1e-12);
}

TEST(JointMap, SquareCalibrationReadsSquareDeg) {
  RobotConfig c = RobotConfig::parse(kCfg);
  // EEPROM-calibrated servo reads 2048 in the square pose -> q must be square_deg
  for (int idx : {8, 9}) {
    const JointConfig& j = c.joints[idx];
    EXPECT_NEAR(j.ticks_to_rad(2048), j.square_rad, 1.6e-3) << j.name;
    EXPECT_NEAR(j.square_calibrated_zero(), j.zero_ticks, 1.0) << j.name;
  }
  EXPECT_NEAR(c.joints[9].ticks_to_rad(2048) * 180 / kPi, -30.0, 0.1);
}

TEST(JointMap, ClampsToLimitsAndTravel) {
  RobotConfig c = RobotConfig::parse(kCfg);
  const JointConfig& hp = c.joints[8];
  EXPECT_EQ(hp.rad_to_ticks(10.0), hp.rad_to_ticks(hp.max_rad));
  EXPECT_EQ(hp.rad_to_ticks(-10.0), hp.rad_to_ticks(hp.min_rad));
  JointConfig wide;
  wide.zero_ticks = 2048;
  wide.min_rad = -250 * kPi / 180;
  wide.max_rad = 90 * kPi / 180;
  EXPECT_EQ(wide.rad_to_ticks(-240 * kPi / 180), 0);  // single-turn travel, never negative
}

TEST(JointMap, WarningsDisabledAndErrors) {
  RobotConfig c = RobotConfig::parse(kCfg);
  EXPECT_TRUE(c.joints[14].disabled);
  auto act = c.active_joints();
  EXPECT_EQ(act, (std::vector<int>{8, 9}));
  bool saw_unknown = false, saw_missing = false;
  for (auto& w : c.warnings) {
    saw_unknown |= w.find("not-a-joint") != std::string::npos;
    saw_missing |= w.find("missing") != std::string::npos;
  }
  EXPECT_TRUE(saw_unknown && saw_missing);
  EXPECT_THROW(RobotConfig::parse(R"({"joints":[{"name":"left-knee","id":1},{"name":"right-knee","id":1}]})"),
               std::runtime_error);
  EXPECT_THROW(RobotConfig::parse(R"({"joints":[{"name":"left-knee","id":1,"sign":2}]})"), std::runtime_error);
}

TEST(JointMap, LoadsStudioConfigFile) {
  RobotConfig c = RobotConfig::load_file(std::string(JOHNNY_TEST_DATA) + "/robot_config.json");
  EXPECT_EQ(c.active_joints().size(), 18u);
  EXPECT_EQ(c.buses.at(0).baud, 1000000);
}

// JointBus / Joint round trip (was ServoIO)
namespace {
struct Rig {
  RobotConfig cfg;
  sts::MockStsPort port;
  sts::StsBus bus;
  std::array<std::optional<Joint>, kNumJoints> store;
  JointArray joints{};
  std::optional<JointBus> jb;
  Rig(const char* json, std::set<std::uint8_t> ids, sts::BusOptions bo = {})
      : cfg(RobotConfig::parse(json)), port(ids, opts()), bus(port, bo) {
    for (int j = 0; j < kNumJoints; ++j) {
      store[j].emplace(cfg.joints[j], &bus);
      joints[j] = &*store[j];
    }
    jb.emplace(bus, joints);
  }
  static sts::MockStsPort::Options opts() {
    sts::MockStsPort::Options o;
    o.model_wire_time = false;
    return o;
  }
};
}  // namespace

TEST(JointBus, ReadWriteRoundTripInMjcfSpace) {
  Rig r(kCfg, {3, 4, 12});
  r.joints[8]->setTarget(0.2);
  r.joints[9]->setTarget(-0.5);
  r.jb->writeTargets();
  r.jb->setTorque(true);
  sleep_until_ns(now_ns() + 400'000'000);
  EXPECT_EQ(r.jb->readFast(), 2);
  EXPECT_NEAR(r.joints[8]->position(), 0.2, 0.01);
  EXPECT_NEAR(r.joints[9]->position(), -0.5, 0.01);
  EXPECT_FALSE(r.joints[14]->enabled());  // disabled: never polled
  EXPECT_FALSE(r.joints[14]->online());
  EXPECT_TRUE(r.joints[8]->servo().torqueEnabled());
  EXPECT_EQ(r.jb->readSlow(2), 2);
  EXPECT_NEAR(r.joints[8]->servo().voltage(), 12.0, 1e-9);
}

TEST(JointBus, TargetsClampToLimits) {
  Rig r(kCfg, {3, 4});
  r.joints[8]->setTarget(5.0);
  EXPECT_NEAR(r.joints[8]->target(), 37 * kPi / 180, 1e-12);
}

TEST(JointBus, VelocityIsFiniteDifference) {
  Rig r(kCfg, {3, 4});
  r.jb->readFast();
  sts::MockServo* s = r.port.servo(3);
  s->pos += 20;  // 20 ticks between reads
  r.jb->readFast();
  EXPECT_NEAR(r.joints[8]->velocity(), 20 * 2 * kPi / 4096 / 0.02, 0.05);
}

TEST(JointBus, DeadServoBacksOff) {
  sts::BusOptions bo;
  bo.sync_read_base_timeout = 1'000'000;
  Rig r(kCfg, {3, 4}, bo);
  r.port.set_silent(4, true);
  for (int i = 0; i < 5; ++i) r.jb->readFast();
  EXPECT_EQ(r.joints[9]->servo().misses(), 5);
  EXPECT_FALSE(r.joints[9]->online());
  Nanos t = now_ns();
  r.jb->readFast();  // id 4 skipped now: no timeout cost
  EXPECT_LT(ns_to_us(now_ns() - t), 900.0);
  EXPECT_TRUE(r.joints[8]->online());
}
