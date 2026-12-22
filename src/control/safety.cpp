#include "control/safety.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace johnny {

std::string flags_to_string(std::uint32_t f) {
  static constexpr std::pair<std::uint32_t, const char*> names[] = {
      {kFlagFallen, "FALLEN"}, {kFlagTorqueOff, "TORQUE_OFF"}, {kFlagBatteryWarn, "batt_warn"},
      {kFlagBatteryCritical, "BATT_CRITICAL"}, {kFlagBatteryCutoff, "BATT_CUTOFF"}, {kFlagImuStale, "IMU_STALE"},
      {kFlagPowerStale, "power_stale"}, {kFlagEStop, "ESTOP"}, {kFlagSelfCollision, "self_collision"}, {kFlagClamped, "clamped"}, {kFlagRateLimited, "rate_limited"}};
  std::string s;
  for (auto [bit, n] : names)
    if (f & bit) s += (s.empty() ? "" : ",") + std::string(n);
  return s.empty() ? "ok" : s;
}

Safety::Safety(const RobotConfig& cfg, SafetyConfig sc) : sc_(sc) {
  for (int j = 0; j < kNumJoints; ++j) {
    lo_[j] = cfg.joints[j].min_rad;
    hi_[j] = cfg.joints[j].max_rad;
  }
  base_lo_ = lo_;
  base_hi_ = hi_;
}

void Safety::set_limits(const std::array<double, kNumJoints>& lo, const std::array<double, kNumJoints>& hi) {
  lo_ = lo;
  hi_ = hi;
}

void Safety::reset(const std::array<double, kNumJoints>& q) {
  prev_ = q;
  have_prev_ = true;
  tilt_time_ = fallen_time_ = 0;
}

void Safety::clear_latched() {
  latched_ = 0;
  tilt_time_ = fallen_time_ = low_batt_time_ = crit_batt_time_ = warn_batt_time_ = 0;
}

SafetyOutput Safety::step(const SafetyInput& in, double dt) {
  begin(in, dt);
  watchdogs();
  estop();
  if (sc_.fall_detection) fall_detect();
  battery_cutoff();
  rate_limit();
  joint_limits();
  return finish();
}

void Safety::begin(const SafetyInput& in, double dt) {
  in_ = in;
  dt_ = dt;
  f_ = 0;
  out_ = SafetyOutput{};
  if (!have_prev_) reset(in.desired);
  work_ = in.desired;
}

void Safety::watchdogs() {
  imu_fresh_ = in_.imu.ok && in_.imu.t > 0 && ns_to_s(in_.t - in_.imu.t) < sc_.imu_stale_s;
  if (!imu_fresh_) f_ |= kFlagImuStale;
  const Vec3& g = in_.imu.gravity_b;
  const Vec3& n = sc_.gravity_nominal;
  double c = (g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) / std::max(1e-9, norm(g) * norm(n));
  out_.tilt_deg = std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / std::numbers::pi;
  if (!in_.power.ok || in_.power.t <= 0 || ns_to_s(in_.t - in_.power.t) > 1.0) f_ |= kFlagPowerStale;
}

void Safety::fall_detect() {
  if (imu_fresh_ && !(latched_ & kFlagFallen)) {
    tilt_time_ = out_.tilt_deg > sc_.fall_tilt_deg ? tilt_time_ + dt_ : 0.0;
    if (tilt_time_ >= sc_.fall_hold_s) latched_ |= kFlagFallen;
  }
}

void Safety::battery_cutoff() {
  if (!in_.power.ok || in_.power.t <= 0) return;
  double v = in_.power.bus_v;
  warn_batt_time_ = v < sc_.battery_warn_v ? warn_batt_time_ + dt_ : 0.0;
  crit_batt_time_ = v < sc_.battery_critical_v ? crit_batt_time_ + dt_ : 0.0;
  low_batt_time_ = v < sc_.battery_cutoff_v ? low_batt_time_ + dt_ : 0.0;
  if (warn_batt_time_ >= sc_.battery_hold_s) f_ |= kFlagBatteryWarn;
  if (crit_batt_time_ >= sc_.battery_hold_s) f_ |= kFlagBatteryCritical;
  if (low_batt_time_ >= sc_.battery_hold_s) latched_ |= kFlagBatteryCutoff | kFlagTorqueOff;
}

void Safety::rate_limit() {
  const bool freeze = (latched_ & kFlagFallen) || (f_ & kFlagImuStale);
  const double step = sc_.rate_limit_rad_s * dt_;
  for (int j = 0; j < kNumJoints; ++j) {
    double t = freeze ? prev_[j] : work_[j];
    double r = std::clamp(t, prev_[j] - step, prev_[j] + step);
    if (r != t) f_ |= kFlagRateLimited;
    work_[j] = r;
  }
}

void Safety::joint_limits() {
  for (int j = 0; j < kNumJoints; ++j) {
    double c = std::clamp(work_[j], lo_[j], hi_[j]);
    if (c != work_[j]) {
      f_ |= kFlagClamped;
      ++clamp_counts_[j];
    }
    work_[j] = c;
  }
}

const SafetyOutput& Safety::finish() {
  if (latched_ & kFlagFallen) {
    fallen_time_ += dt_;
    if (fallen_time_ >= sc_.torque_off_delay_s) latched_ |= kFlagTorqueOff;
  }
  out_.targets = work_;
  prev_ = work_;
  out_.flags = f_ | latched_;
  out_.torque_off = (latched_ & kFlagTorqueOff) != 0;
  return out_;
}

}  // namespace johnny
