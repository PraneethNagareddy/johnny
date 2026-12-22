#pragma once
#include <atomic>
#include <mutex>

#include "sensors/imu.h"

namespace johnny {

/// Mock IMU: a still robot at a settable orientation, with a little noise and a settable gyro bias.
class MockImu final : public ImuDevice {
 public:
  bool read(ImuRaw& out) override;
  void set_rpy(double roll, double pitch, double yaw);  ///< sensor-frame orientation in the world
  std::atomic<double> gyro_bias_z{0.002};
  std::atomic<double> yaw_rate{0.0};  ///< rad/s added to gyro z (the app's --mock world follows commanded turns)
  std::atomic<bool> fail{false};

 private:
  std::mutex mu_;
  Mat3 r_ws_ = rpy_to_mat(0, 0, 0);
  std::uint32_t rng_ = 12345;
  double noise();
};

/// Mock INA226: settable bus voltage and current (+ = discharging).
class MockPower final : public PowerDevice {
 public:
  bool read(PowerReading& out) override;
  std::atomic<double> volts{11.8};
  std::atomic<double> amps{0.6};
  std::atomic<bool> fail{false};
};

}  // namespace johnny
