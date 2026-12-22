#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <numbers>

#include "sensors/icm45686.h"
#include "sensors/ina226.h"
#include "sensors/mahony.h"
#include "robot/imu.h"
#include "sensors/mock_sensors.h"

using namespace johnny;
constexpr double kDeg = std::numbers::pi / 180.0;

namespace {
/// Register-file I2C fake.
class FakeI2c final : public I2cDevice {
 public:
  std::map<std::uint8_t, std::uint8_t> regs;
  std::vector<std::vector<std::uint8_t>> writes;
  void write(std::span<const std::uint8_t> d) override {
    writes.emplace_back(d.begin(), d.end());
    for (std::size_t i = 1; i < d.size(); ++i) regs[static_cast<std::uint8_t>(d[0] + i - 1)] = d[i];
  }
  void write_read(std::span<const std::uint8_t> w, std::span<std::uint8_t> r) override {
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = regs[static_cast<std::uint8_t>(w[0] + i)];
  }
};
}  // namespace

TEST(Icm45686, DecodeScales) {
  std::array<std::uint8_t, 14> b{};
  // accel z = +4096 LSB at 8 g -> 1 g ; gyro x = -16384 LSB at 2000 dps -> -1000 dps ; temp 0 -> 25 C
  b[4] = 0x00; b[5] = 0x10;
  b[6] = 0x00; b[7] = 0xC0;
  ImuRaw r = Icm45686::decode(b, true, Icm45686::accel_lsb(2), Icm45686::gyro_lsb(1));
  EXPECT_NEAR(r.accel[2], 9.80665, 1e-9);
  EXPECT_NEAR(r.gyro[0], -1000 * kDeg, 1e-9);
  EXPECT_NEAR(r.temp_c, 25.0, 1e-9);
}

TEST(Icm45686, InitChecksWhoAmIAndPicksEndian) {
  auto dev = std::make_unique<FakeI2c>();
  dev->regs[0x72] = 0xE9;
  dev->regs[0x04] = 0x10; dev->regs[0x05] = 0x00;  // big-endian 0x1000 on z
  FakeI2c* raw = dev.get();
  Icm45686 imu(std::move(dev));
  EXPECT_FALSE(imu.little_endian());
  EXPECT_EQ(raw->regs[0x1B], (2 << 4) | 0x08);
  ImuRaw s;
  ASSERT_TRUE(imu.read(s));
  EXPECT_NEAR(s.accel[2], 9.80665, 1e-6);

  auto bad = std::make_unique<FakeI2c>();
  bad->regs[0x72] = 0x12;
  EXPECT_THROW(Icm45686{std::move(bad)}, std::runtime_error);
}

TEST(Ina226, ConfigAndConversion) {
  auto dev = std::make_unique<FakeI2c>();
  FakeI2c* raw = dev.get();
  // shunt 2 mOhm, 1.0 A -> 2 mV -> 800 LSB (0x0320); bus 12.0 V -> 9600 LSB (0x2580)
  Ina226 ina(std::move(dev), 0.002);
  ASSERT_EQ(raw->writes.at(0), (std::vector<std::uint8_t>{0x00, 0x45, 0x27}));
  // registers are 16 bit: emulate by placing bytes at the register pointer
  raw->regs[0x01] = 0x03; raw->regs[0x02] = 0x20;
  PowerReading p;
  ASSERT_TRUE(ina.read(p));
  EXPECT_NEAR(p.current_a, 1.0, 1e-9);
  EXPECT_NEAR(Ina226::bus_volts(0x2580), 12.0, 1e-9);
  EXPECT_NEAR(Ina226::shunt_volts(0xFFFF), -2.5e-6, 1e-12);  // negative = charging
}

TEST(Mahony, UprightGravityAndTiltConvergence) {
  Mahony m;
  m.reset_from_accel({0, 0, 9.81});
  Vec3 g = m.gravity_base();
  EXPECT_NEAR(g[2], -1.0, 1e-9);
  // tilted 20 deg about x: specific force in body = R^T (0,0,g)
  Mat3 r = rpy_to_mat(20 * kDeg, 0, 0);
  Vec3 a{r[2][0] * 9.81, r[2][1] * 9.81, r[2][2] * 9.81};
  for (int i = 0; i < 4000; ++i) m.update({0, 0, 0}, a, 0.0025);
  g = m.gravity_base();
  for (int k = 0; k < 3; ++k) EXPECT_NEAR(g[k], -a[k] / 9.81, 0.01) << k;
}

TEST(Mahony, ResetFromAccelMatchesGravity) {
  for (auto [roll, pitch] : {std::pair{10.0, -25.0}, {-40.0, 15.0}, {0.0, 60.0}}) {
    Mat3 r = rpy_to_mat(roll * kDeg, pitch * kDeg, 0);
    Vec3 a{r[2][0], r[2][1], r[2][2]};
    Mahony m;
    m.reset_from_accel(a);
    Vec3 g = m.gravity_base();
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(g[k], -a[k], 1e-9);
  }
}

TEST(Mahony, YawFollowsGyro) {
  Mahony m;
  m.reset_from_accel({0, 0, 9.81});
  Vec3 fwd{0, -1, 0};
  double y0 = m.yaw(fwd);
  for (int i = 0; i < 400; ++i) m.update({0, 0, 0.5}, {0, 0, 9.81}, 0.0025);  // 0.5 rad/s for 1 s
  double dy = std::remainder(m.yaw(fwd) - y0, 2 * std::numbers::pi);
  EXPECT_NEAR(dy, 0.5, 0.01);
}

TEST(Imu, MountRotationAndBias) {
  auto dev = std::make_unique<MockImu>();
  MockImu* mi = dev.get();
  mi->gyro_bias_z = 0.05;
  Imu::Options o;
  o.mount_rpy_deg = {180, 0, 0};  // chip mounted upside down
  mi->set_rpy(180 * kDeg, 0, 0);  // ... so it is upside down while the base is upright
  Imu imu(std::move(dev), o);
  Vec3 bias = imu.gyro().calibrate(0.1);
  EXPECT_NEAR(bias[2], -0.05, 0.005);  // chip z = -base z
  imu.start();
  sleep_until_ns(now_ns() + 100'000'000);
  ImuState s = imu.state();
  imu.stop();
  EXPECT_TRUE(s.ok);
  EXPECT_GT(s.samples, 10u);
  EXPECT_NEAR(s.gravity_b[2], -1.0, 0.01);
  EXPECT_NEAR(imu.gyro().rate()[2], 0.0, 0.005);
  EXPECT_NEAR(imu.accelerometer().specificForce()[2], 9.80665, 0.05);
}
