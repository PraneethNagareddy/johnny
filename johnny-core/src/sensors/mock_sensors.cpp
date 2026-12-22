#include "sensors/mock_sensors.h"

namespace johnny {

double MockImu::noise() {
  rng_ = rng_ * 1664525u + 1013904223u;
  return static_cast<double>(rng_ >> 8) / 16777216.0 - 0.5;
}

void MockImu::set_rpy(double roll, double pitch, double yaw) {
  std::lock_guard lk(mu_);
  r_ws_ = rpy_to_mat(roll, pitch, yaw);
}

bool MockImu::read(ImuRaw& out) {
  if (fail) return false;
  std::lock_guard lk(mu_);
  for (int k = 0; k < 3; ++k) out.accel[k] = r_ws_[2][k] * 9.80665 + 0.02 * noise();  // R_ws^T (0,0,+g)
  out.gyro = {0.002 * noise(), 0.002 * noise(), gyro_bias_z + yaw_rate + 0.002 * noise()};
  out.temp_c = 32;
  out.t = now_ns();
  return true;
}

bool MockPower::read(PowerReading& out) {
  if (fail) {
    out.ok = false;
    return false;
  }
  out.bus_v = volts;
  out.current_a = amps;
  out.power_w = out.bus_v * out.current_a;
  out.t = now_ns();
  out.ok = true;
  return true;
}

}  // namespace johnny
