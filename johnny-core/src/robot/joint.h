#pragma once
// Joint: a Servo plus its calibration. API in radians, MJCF coordinates (= policy coordinates).
#include <cmath>
#include <string>

#include "joints/joint_map.h"
#include "robot/servo.h"

namespace johnny {

class Joint {
 public:
  Joint(JointConfig cfg, sts::StsBus* bus) : cfg_(std::move(cfg)), servo_(cfg_.id, bus), target_(cfg_.clamp(0.0)) {}

  const std::string& name() const { return cfg_.name; }
  int index() const { return cfg_.index; }  ///< MJCF index 0..17
  const JointConfig& config() const { return cfg_; }
  /// New calibration / limits (same servo id). Only while nothing else uses the joint (the loop paused).
  void setConfig(const JointConfig& c) {
    const int id = cfg_.id;
    cfg_ = c;
    cfg_.id = id;
    target_ = cfg_.clamp(target_);
    have_prev_ = false;
  }
  Servo& servo() { return servo_; }
  const Servo& servo() const { return servo_; }

  /// Present position, rad (MJCF). Valid if online().
  double position() const { return cfg_.ticks_to_rad(servo_.presentTicks()); }
  /// Finite difference of positions over one control tick, rad/s (what the policy sees, see ARCHITECTURE §4).
  double velocity() const { return velocity_; }
  /// STS present-speed register converted to rad/s (coarse).
  double velocityRegister() const { return cfg_.sign * servo_.presentSpeedRaw() * (2.0 * 3.14159265358979323846 / 4096.0); }
  /// Load as a signed fraction of max torque, in the MJCF joint direction.
  double load() const { return cfg_.sign * servo_.load(); }

  void setTarget(double rad) { target_ = cfg_.clamp(rad); }
  double target() const { return target_; }
  int targetTicks() const { return cfg_.rad_to_ticks(target_); }

  double minLimit() const { return cfg_.min_rad; }
  double maxLimit() const { return cfg_.max_rad; }
  /// Listed in the config and not disabled: takes part in bus transactions.
  bool enabled() const { return cfg_.present && !cfg_.disabled; }
  bool online() const { return enabled() && servo_.online(); }
  /// Zero consistent with EEPROM calibration in the square pose (Studio "Mark zero").
  bool calibrated() const { return cfg_.present && std::abs(cfg_.zero_ticks - cfg_.square_calibrated_zero()) <= 1.0; }

  /// JointBus hook after a fresh fast read.
  void onFastRead(double dt) {
    double q = position();
    velocity_ = have_prev_ ? (q - prev_q_) / dt : 0.0;
    prev_q_ = q;
    have_prev_ = true;
  }
  void onMissedRead() {
    servo_.markMissed();
    have_prev_ = false;
    velocity_ = 0.0;
  }

 private:
  JointConfig cfg_;
  Servo servo_;
  double target_ = 0;
  double velocity_ = 0, prev_q_ = 0;
  bool have_prev_ = false;
};

}  // namespace johnny
