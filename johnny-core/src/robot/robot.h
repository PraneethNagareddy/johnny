#pragma once
// Robot: composes Johnny's components. Exposes the joints in MJCF order (the policy runtime's view) and grouped as
// Hand[2] / Leg[2] (the human view), plus Imu (Gyro, Accelerometer), VoltageSensor, BatteryManager, StateEstimator,
// TelemetryManager and the system-wide AlertBus. Hardware comes from a RobotHardware bundle (real or mock), so the
// same Robot runs on the Pi and on the Mac.
#include <array>
#include <memory>
#include <optional>

#include "alerts/alert_bus.h"
#include "bus/mock_sts.h"
#include "bus/sts_bus.h"
#include "joints/joint_map.h"
#include "robot/battery_manager.h"
#include "robot/imu.h"
#include "robot/joint.h"
#include "robot/joint_bus.h"
#include "robot/limbs.h"
#include "robot/state_estimator.h"
#include "robot/telemetry_manager.h"
#include "robot/voltage_sensor.h"
#include "sensors/mock_sensors.h"

namespace johnny {

struct RobotHardware {
  std::unique_ptr<SerialPort> port;
  std::unique_ptr<ImuDevice> imu;
  std::unique_ptr<PowerDevice> power;  ///< may be null (no INA226)
  // set by mock(): handles for tests and simulations
  sts::MockStsPort* mock_port = nullptr;
  MockImu* mock_imu = nullptr;
  MockPower* mock_power = nullptr;

  /// Serial port from config.buses[0], ICM-45686 and INA226 from config.imu / config.ina226.
  static RobotHardware real(const RobotConfig& cfg);
  /// Byte-level mock bus with a servo for every configured joint, mock IMU (upright, still), mock INA226 (11.8 V).
  static RobotHardware mock(const RobotConfig& cfg, bool model_wire_time = true);
};

class Robot {
 public:
  struct Options {
    double dt = 0.02;
    sts::BusOptions bus{};
    Imu::Options imu{};
    BatteryManager::Options battery{};
    PostureParams posture{};
  };
  Robot(RobotConfig cfg, RobotHardware hw, Options opt);
  Robot(RobotConfig cfg, RobotHardware hw) : Robot(std::move(cfg), std::move(hw), Options{}) {}
  ~Robot();
  Robot(const Robot&) = delete;
  Robot& operator=(const Robot&) = delete;

  /// Calibrate the gyro (robot still!), then start the IMU, battery, alert and telemetry threads.
  void start(double gyro_calib_s = 2.0);
  void stop();

  const RobotConfig& config() const { return cfg_; }
  /// Studio calibration edits (zero / sign / limits; not id / bus). Only while the control loop is paused
  /// (ControlLoop::acquire_bus) or not running.
  void setJointConfig(int mjcf_index, const JointConfig& c) {
    cfg_.joints.at(static_cast<std::size_t>(mjcf_index)) = c;
    if (Joint* j = joint_ptrs_.at(static_cast<std::size_t>(mjcf_index))) j->setConfig(c);
  }
  double dt() const { return opt_.dt; }

  const JointArray& joints() const { return joint_ptrs_; }  ///< MJCF order
  Joint& joint(int mjcf_index) { return *joint_ptrs_.at(static_cast<std::size_t>(mjcf_index)); }
  Joint* jointById(int servo_id);
  Joint* jointByName(std::string_view name);
  Hand& hand(Side s) { return s == Side::Left ? *left_hand_ : *right_hand_; }
  Leg& leg(Side s) { return s == Side::Left ? *left_leg_ : *right_leg_; }

  Imu& imu() { return *imu_; }
  Gyro& gyro() { return imu_->gyro(); }
  Accelerometer& accelerometer() { return imu_->accelerometer(); }
  VoltageSensor& voltageSensor() { return voltage_; }
  BatteryManager& battery() { return battery_; }
  StateEstimator& state() { return state_; }
  TelemetryManager& telemetry() { return telemetry_; }
  AlertBus& alerts() { return alerts_; }
  JointBus& jointBus() { return *joint_bus_; }
  sts::StsBus& bus() { return bus_; }
  const RobotHardware& hardware() const { return hw_; }

 private:
  // declaration order = construction order
  Options opt_;
  AlertBus alerts_;
  RobotConfig cfg_;
  RobotHardware hw_;
  sts::StsBus bus_;
  std::array<std::optional<Joint>, kNumJoints> joint_store_;
  JointArray joint_ptrs_{};
  std::optional<Hand> left_hand_, right_hand_;
  std::optional<Leg> left_leg_, right_leg_;
  std::optional<JointBus> joint_bus_;
  std::optional<Imu> imu_;
  VoltageSensor voltage_;
  BatteryManager battery_;
  StateEstimator state_;
  TelemetryManager telemetry_;
  bool started_ = false;
};

}  // namespace johnny
