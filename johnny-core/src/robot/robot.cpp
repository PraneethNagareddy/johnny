#include "robot/robot.h"

#include <set>

#include "sensors/icm45686.h"
#include "sensors/ina226.h"

namespace johnny {

RobotHardware RobotHardware::real(const RobotConfig& cfg) {
  RobotHardware hw;
  if (cfg.buses.empty()) throw std::runtime_error("config has no buses");
  hw.port = open_posix_serial(cfg.buses.front().port, cfg.buses.front().baud);
  Icm45686::Options io;
  hw.imu = std::make_unique<Icm45686>(open_i2c(cfg.imu.i2c_bus, cfg.imu.address), io);
  try {
    hw.power = std::make_unique<Ina226>(open_i2c(cfg.ina226.i2c_bus, cfg.ina226.address), cfg.ina226.shunt_ohm);
  } catch (const std::exception&) {
    hw.power = nullptr;  // reported by the caller: no battery monitoring
  }
  return hw;
}

RobotHardware RobotHardware::mock(const RobotConfig& cfg, bool model_wire_time) {
  RobotHardware hw;
  std::set<std::uint8_t> ids;
  for (auto& j : cfg.joints)
    if (j.present) ids.insert(static_cast<std::uint8_t>(j.id));
  sts::MockStsPort::Options mo;
  mo.model_wire_time = model_wire_time;
  auto port = std::make_unique<sts::MockStsPort>(ids, mo);
  hw.mock_port = port.get();
  hw.port = std::move(port);
  auto imu = std::make_unique<MockImu>();
  hw.mock_imu = imu.get();
  hw.imu = std::move(imu);
  auto pw = std::make_unique<MockPower>();
  hw.mock_power = pw.get();
  hw.power = std::move(pw);
  return hw;
}

Robot::Robot(RobotConfig cfg, RobotHardware hw, Options opt)
    : opt_(opt), cfg_(std::move(cfg)), hw_(std::move(hw)), bus_(*hw_.port, opt_.bus),
      voltage_(std::move(hw_.power)), battery_(voltage_, &alerts_, opt_.battery), state_(&alerts_, opt_.posture),
      telemetry_(&alerts_) {
  for (int j = 0; j < kNumJoints; ++j) {
    joint_store_[j].emplace(cfg_.joints[j], &bus_);
    joint_ptrs_[j] = &*joint_store_[j];
  }
  auto J = [this](int i) -> Joint& { return *joint_ptrs_[i]; };
  using L = LimbIndex;
  for (Side s : {Side::Left, Side::Right}) {
    auto& hand = s == Side::Left ? left_hand_ : right_hand_;
    hand.emplace(s, J(L::armRoll(s)), J(L::armPitch(s)), J(L::elbow(s)));
    auto& leg = s == Side::Left ? left_leg_ : right_leg_;
    leg.emplace(s, Hip(J(L::hipAbduction(s)), J(L::hipYaw(s)), J(L::hipPitch(s))), J(L::knee(s)),
                J(L::anklePitch(s)), J(L::ankleRoll(s)));
  }
  joint_bus_.emplace(bus_, joint_ptrs_, opt_.dt);
  Imu::Options io = opt_.imu;
  io.mount_rpy_deg = cfg_.imu.mount_rpy_deg;
  imu_.emplace(std::move(hw_.imu), io);
}

Robot::~Robot() { stop(); }

Joint* Robot::jointById(int id) {
  for (auto* j : joint_ptrs_)
    if (j->enabled() && j->servo().id() == id) return j;
  return nullptr;
}

Joint* Robot::jointByName(std::string_view name) {
  int i = mjcf_index(name);
  return i < 0 ? nullptr : joint_ptrs_[i];
}

void Robot::start(double gyro_calib_s) {
  if (started_) return;
  alerts_.start();
  if (gyro_calib_s > 0) imu_->calibrate(gyro_calib_s);
  imu_->start();
  battery_.start();
  telemetry_.start();
  started_ = true;
}

void Robot::stop() {
  if (!started_) return;
  imu_->stop();
  battery_.stop();
  alerts_.stop();     // delivers the last alerts (telemetry still subscribed)
  telemetry_.stop();
  started_ = false;
}

}  // namespace johnny
